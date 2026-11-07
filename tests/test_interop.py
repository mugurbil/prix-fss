#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""prix.save / load / save_shares / load_shares and prix.nn.from_pytorch."""

import functools
import os
import tempfile
import unittest

import numpy as np

import prix

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # CI installs only the core dependencies
    HAVE_TORCH = False


def _io_party(d):
    rank = prix.comm.get().get_rank()
    w = {
        "a": np.arange(6, dtype=np.float32).reshape(2, 3),
        "b": [np.ones(2, dtype=np.float32) * 0.5, 3],
        "n": None,
    }
    prix.save(w if rank == 0 else None, os.path.join(d, "w.npz"), src=0)
    prix.comm.get().barrier()
    enc = prix.load(os.path.join(d, "w.npz"), src=0)
    plain = prix.load(os.path.join(d, "w.npz"), src=0, private=False)
    x = prix.array(np.array([1.5, -2.25], dtype=np.float32), src=1)
    prix.save_shares(
        {"x": x, "k": [x * 2.0, "tag"]}, os.path.join(d, "ckpt.npz")
    )
    back = prix.load_shares(os.path.join(d, "ckpt.npz"))
    prix.comm.get().barrier()
    files = sorted(os.listdir(d))
    return dict(
        a=np.asarray(enc["a"].reconstruct()),
        b0=np.asarray(enc["b"][0].reconstruct()),
        b1=enc["b"][1],
        n=enc["n"],
        plain_a=None if plain is None else plain["a"],
        x=np.asarray(back["x"].reconstruct()),
        k0=np.asarray(back["k"][0].reconstruct()),
        tag=back["k"][1],
        files=files,
    )


class TestIO(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            r = prix.run(
                functools.partial(_io_party, d), world_size=2, timeout=300
            )
        np.testing.assert_allclose(
            r["a"], np.arange(6).reshape(2, 3), atol=1e-4
        )
        np.testing.assert_allclose(r["b0"], [0.5, 0.5], atol=1e-4)
        self.assertEqual((r["b1"], r["n"]), (3, None))
        np.testing.assert_array_equal(
            r["plain_a"], np.arange(6, dtype=np.float32).reshape(2, 3)
        )
        np.testing.assert_allclose(r["x"], [1.5, -2.25], atol=1e-4)
        np.testing.assert_allclose(r["k0"], [3.0, -4.5], atol=1e-3)
        self.assertEqual(r["tag"], "tag")
        self.assertEqual(
            r["files"], ["ckpt.party0.npz", "ckpt.party1.npz", "w.npz"]
        )


def _torch_models():
    torch.manual_seed(0)
    nn = torch.nn

    class LeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.c2 = nn.Conv2d(1, 4, 3, padding=1), nn.Conv2d(4, 6, 3)
            self.bn = nn.BatchNorm2d(4)
            self.fc = nn.Linear(6 * 2 * 2, 3)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            x = nn.functional.relu(self.bn(self.c1(x)))
            x = self.pool(x)
            x = self.c2(x).relu()
            return self.fc(torch.flatten(x, 1))

    class Encoder(nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.ln = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, 2, batch_first=True)
            self.ff = nn.Sequential(
                nn.Linear(d, 16), nn.GELU(), nn.Linear(16, d)
            )

        def forward(self, x):
            h = self.ln(x)
            x = x + self.attn(h, h, h)[0]
            return x + self.ff(x)

    class Custom(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 3) * 0.5)

        def forward(self, x):
            y = x @ self.w
            return torch.softmax(y.view(-1, 3) * 2.0 + 1.0, dim=-1).sum(0)

    mlp = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(8, 2),
        nn.Sigmoid(),
    )
    lenet = LeNet()
    lenet.bn.running_mean.uniform_(-0.2, 0.2)
    lenet.bn.running_var.uniform_(0.5, 1.5)
    return {
        "mlp": (mlp.eval(), (5, 4)),
        "lenet": (lenet.eval(), (2, 1, 8, 8)),
        "encoder": (Encoder().eval(), (1, 5, 8)),
        "custom": (Custom().eval(), (2, 4)),
    }


def _convert_party(name):
    model, shape = _torch_models()[name]
    x = np.random.default_rng(0).uniform(-1, 1, size=shape).astype(np.float32)
    pm = prix.nn.from_pytorch(model, torch.from_numpy(x)).make_private(src=0)
    pm.eval()
    y = pm(prix.array(x, src=1))
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    return np.asarray(y.reconstruct()), ref


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestFromPyTorch(unittest.TestCase):
    def test_models(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            for name, tol in (
                ("mlp", 1e-2),
                ("lenet", 3e-2),
                ("encoder", 5e-2),
                ("custom", 2e-2),
            ):
                y, ref = prix.run(
                    functools.partial(_convert_party, name),
                    world_size=2,
                    timeout=600,
                )
                np.testing.assert_allclose(
                    y, ref, atol=tol * (1 + np.abs(ref).max()), err_msg=name
                )

    def test_unsupported(self):
        class Odd(torch.nn.Module):
            def forward(self, x):
                return torch.fft.fft(x).real

        model = prix.nn.from_pytorch(Odd())
        with self.assertRaisesRegex(NotImplementedError, "fft"):
            model.forward(np.zeros(3))
        with self.assertRaisesRegex(NotImplementedError, "LSTM"):
            prix.nn.from_pytorch(torch.nn.Sequential(torch.nn.LSTM(3, 3)))


if __name__ == "__main__":
    unittest.main()

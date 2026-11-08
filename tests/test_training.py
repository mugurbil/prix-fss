#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private training: losses go down, gradients match JAX, replay works."""

import functools
import os
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.nn as nn

# Fission reveals permuted plaintext to its evaluator; tests opt in per case.
fission_opt_in = mock.patch.dict(os.environ, {"PRIX_ALLOW_FISSION_REVEAL": "1"})


jax.config.update("jax_enable_x64", True)


def _data(n=32, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(np.int64)
    return x, np.eye(2, dtype=np.float32)[y]


def _mlp():
    prix.nn.module._PARAM_KEY = None
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))


def _train_party(opt_name, steps):
    x_np, t_np = _data()
    model = _mlp().make_private(src=0)
    model.train()
    x = prix.array(x_np, src=1)
    t = prix.array(t_np, src=1)
    loss_fn = nn.CrossEntropyLoss()
    if opt_name == "sgd":
        opt = prix.optim.SGD(model.parameters(), lr=0.5, momentum=0.5)
    elif opt_name == "adam":
        opt = prix.optim.Adam(model.parameters(), lr=0.05)
    else:
        opt = None
    losses = []
    for _ in range(steps):
        if opt is None:
            model.zero_grad()
        else:
            opt.zero_grad()
        loss = loss_fn(model(x), t)
        loss.backward()
        if opt is None:
            model.update_parameters(0.5)
        else:
            opt.step()
        losses.append(float(loss.reconstruct()))
    return losses


def _run(fn, mode="crypten", world_size=2):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        return prix.run(fn, world_size=world_size, timeout=900)


class TestTrainingConverges(unittest.TestCase):
    def test_sgd_momentum(self):
        losses = _run(functools.partial(_train_party, "sgd", 20))
        self.assertLess(losses[-1], 0.5 * losses[0], losses)

    def test_update_parameters(self):
        losses = _run(functools.partial(_train_party, None, 20))
        self.assertLess(losses[-1], 0.5 * losses[0], losses)

    def test_adam(self):
        losses = _run(functools.partial(_train_party, "adam", 20))
        self.assertLess(losses[-1], 0.7 * losses[0], losses)

    def test_default_mode(self):
        losses = _run(
            functools.partial(_train_party, "sgd", 15), mode="default"
        )
        self.assertLess(losses[-1], 0.6 * losses[0], losses)

    @unittest.skipIf(
        __import__("os").environ.get("PRIX_SLOW_TESTS", "1") == "0", "slow test"
    )
    @fission_opt_in
    def test_every_mode_trains(self):
        """The same SGD run in every preset using each mode's approximations."""
        bad = []
        for mode in (
            "wave",
            "sigma",
            "curl",
            "poly",
            "shaft",
            "fission",
        ):
            losses = _run(functools.partial(_train_party, "sgd", 10), mode=mode)
            if not losses[-1] < 0.8 * losses[0]:
                bad.append(f"{mode}: {losses[0]:.3f} -> {losses[-1]:.3f}")
        self.assertFalse(bad, "; ".join(bad))


class _Block(nn.Module):
    def __init__(self, d=8, h=2, ffn=16):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h)
        self.fc1, self.act, self.fc2 = (
            nn.Linear(d, ffn),
            nn.GELU(),
            nn.Linear(ffn, d),
        )

    def forward(self, x):
        x = self.ln(x)
        x = x + self.attn(x, x, x)
        return x + self.fc2(self.act(self.fc1(x)))


def _models():
    return {"mlp": (_mlp, (6, 4)), "block": (_Block, (1, 5, 8))}


def _model_and_input(name):
    import prix.nn.module as mod

    mod._PARAM_KEY = None
    build, shape = _models()[name]
    model = build()
    x = np.random.default_rng(1).uniform(-1, 1, size=shape).astype(np.float32)
    return model, x, None


def _grad_party(name):
    model, x_np, _ = _model_and_input(name)
    plain = [np.asarray(p) for p in model.parameters()]
    model.make_private(src=0).train()
    x = prix.array(x_np, src=1)
    out = model(x)
    c = (
        np.random.default_rng(3)
        .uniform(-1, 1, size=out.share.shape)
        .astype(np.float32)
    )
    (out * c).sum().backward()
    got = [np.asarray(p.grad.reconstruct()) for p in model.parameters()]
    # JAX reference in the party process (keeps JAX uninitialized in runner).
    return got, [np.asarray(r) for r in _jax_grads(name, plain, c)]


def _jax_grads(name, plain, c):
    model, x_np, _ = _model_and_input(name)
    slots = [
        (m, k) for _, m in model.named_modules() for k in list(m._parameters)
    ]

    def f(params):
        for (m, k), v in zip(slots, params, strict=True):
            m._parameters[k] = v
        return jnp.sum(model(jnp.asarray(x_np, dtype=jnp.float64)) * c)

    return jax.grad(f)([jnp.asarray(p, dtype=jnp.float64) for p in plain])


class TestModuleGradients(unittest.TestCase):
    def _check(self, name, tol):
        got, ref = _run(functools.partial(_grad_party, name))
        self.assertEqual(len(got), len(ref))
        for i, (g, r) in enumerate(zip(got, ref, strict=True)):
            r = np.asarray(r)
            np.testing.assert_allclose(
                g,
                r,
                atol=tol * (1 + np.abs(r).max()),
                err_msg=f"{name}/param{i}",
            )

    def test_mlp(self):
        self._check("mlp", 2e-2)

    def test_transformer_block(self):
        self._check("block", 6e-2)


def _replay_party():
    import prix.preprocessing as pp

    model, x_np, _ = _model_and_input("mlp")
    model.make_private(src=0).train()
    x = prix.array(x_np, src=1)

    def grads():
        model.zero_grad()
        model(x).square().sum().backward()
        return [np.asarray(p.grad.reconstruct()) for p in model.parameters()]

    pre = pp.record(grads)
    with pp.replay(pre):
        g = grads()
    return pre.result, g, len(pre)


class TestTrainingReplay(unittest.TestCase):
    def test_record_replay_training_step(self):
        rec, rep, left = _run(_replay_party)
        self.assertEqual(left, 0)
        for a, b in zip(rec, rep, strict=True):
            np.testing.assert_allclose(a, b, atol=2e-2 * (1 + np.abs(a).max()))


if __name__ == "__main__":
    unittest.main()

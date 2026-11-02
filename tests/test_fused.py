#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Fused on-device correlated-randomness kernels (default on GPU / TPU) vs. the host NumPy path
(default on CPU). Both must consume the shared PRNG streams identically, because on a
single-chip TPU host one party runs on the TPU (fused) and the other on the CPU (host path).
Here the paths are forced per party with PRIX_FUSED_KERNELS; any stream mismatch turns the
reconstructed outputs into garbage, far outside the tolerances below.
"""

import os
import unittest

import numpy as np

import prix

_COMBOS = [("0", "0"), ("1", "1"), ("1", "0"), ("0", "1")]  # (party 0, party 1)


def _ops(combo, scale=3.0):
    os.environ["PRIX_FUSED_KERNELS"] = combo[prix.comm.get().get_rank()]
    rng = np.random.default_rng(0)
    xn = rng.uniform(-scale, scale, size=(4, 16)).astype(np.float32)
    yn = rng.uniform(-scale, scale, size=(4, 16)).astype(np.float32)
    wn = rng.uniform(-1, 1, size=(16, 8)).astype(np.float32)
    x, y, w = (
        prix.array(xn, src=0),
        prix.array(yn, src=1),
        prix.array(wn, src=1),
    )
    out = {
        "mul": x * y,
        "matmul": x @ w,
        "square": x.square(),
        "relu": x.relu(),
        "gt": x > y,
        "gelu": x.gelu(),
        "softmax": x.softmax(dim=-1),
        "exp": ((x - scale) / 2).exp(),  # default/sigma exp assumes x <= 0
    }
    return {k: np.asarray(v.reconstruct()) for k, v in out.items()}


def _reference(scale=3.0):
    from scipy.special import erf

    rng = np.random.default_rng(0)
    xn = rng.uniform(-scale, scale, size=(4, 16))
    yn = rng.uniform(-scale, scale, size=(4, 16))
    wn = rng.uniform(-1, 1, size=(16, 8))
    e = np.exp(xn - xn.max(-1, keepdims=True))
    return {
        "mul": xn * yn,
        "matmul": xn.astype(np.float32).astype(np.float64)
        @ wn.astype(np.float32),
        "square": xn**2,
        "relu": np.maximum(xn, 0),
        "gt": (xn > yn).astype(np.float64),
        "gelu": 0.5 * xn * (1 + erf(xn / np.sqrt(2))),
        "softmax": e / e.sum(-1, keepdims=True),
        "exp": np.exp((xn - scale) / 2),
    }


_TOL = {
    "mul": 0.01,
    "matmul": 0.02,
    "square": 0.01,
    "relu": 0.01,
    "gt": 0.0,
    "gelu": 0.05,
    "softmax": 0.02,
    "exp": 0.1,
}


class TestFusedKernelsInterop(unittest.TestCase):
    def _check(self, mode, scale=3.0):
        ref = _reference(scale)
        for combo in _COMBOS:
            got = prix.run(
                _ops, combo, scale, world_size=2, mode=mode, device="cpu"
            )
            for k, v in got.items():
                err = float(np.abs(v - ref[k]).max())
                self.assertLessEqual(
                    err,
                    _TOL[k] + 1e-9,
                    f"mode={mode} fused={combo} op={k}: max err {err}",
                )

    def test_default_mode(self):
        self._check(None)

    def test_sigma_mode(self):
        self._check("sigma_ext")

    def test_crypten_mode(self):
        # CrypTen's 8-term Taylor GeLU diverges for |x| > ~3 (as in CrypTen); stay inside its range.
        self._check("crypten", scale=2.0)


if __name__ == "__main__":
    unittest.main()

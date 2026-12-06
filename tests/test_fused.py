#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Fused on-device correlated-randomness kernels (default on GPU / TPU) vs. the
host NumPy path (default on CPU). Both must consume the shared PRNG streams
identically, because on a single-chip TPU host one party runs on the TPU
(fused) and the other on the CPU (host path). Here the paths are forced per
party with PRIX_FUSED_KERNELS; any stream mismatch turns the reconstructed
outputs into garbage, far outside the tolerances below.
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
        self._check("sigma")

    def test_crypten_mode(self):
        # CrypTen's 8-term Taylor GeLU diverges for |x| > ~3; stay in range.
        self._check("crypten", scale=2.0)

    def test_chacha_cpu_barrier_parity_and_no_duplication(self):
        import jax
        import jax.numpy as jnp

        from prix.fss.primitives import _chacha_core
        from prix.fss.truncation import _dcf_gen_arith_xla_jit

        rng = np.random.default_rng(42)
        init = [
            jnp.asarray(rng.integers(0, 2**32, size=(2, 32), dtype=np.uint32))
            for _ in range(16)
        ]
        for rounds in (12, 20):
            unrolled = _chacha_core(init, rounds, looped=False)
            looped = _chacha_core(init, rounds, looped=True)
            for idx, (u_w, l_w) in enumerate(
                zip(unrolled, looped, strict=True)
            ):
                np.testing.assert_array_equal(
                    np.asarray(l_w),
                    np.asarray(u_w),
                    err_msg=f"ChaCha{rounds} word {idx} mismatch",
                )

        if jax.default_backend() == "cpu":
            with prix.cfg.temp_override(
                {"mpc.fss_prg": "chacha12", "mpc.prng": "chacha12"}
            ):
                a = jnp.zeros((64,), dtype=jnp.uint64)
                k0 = jnp.zeros((2, 64), dtype=jnp.uint64)
                k1 = jnp.zeros((2, 64), dtype=jnp.uint64)
                compiled = (
                    jax.jit(_dcf_gen_arith_xla_jit.__wrapped__)
                    .lower(a, k0, k1, np.int32(64))
                    .compile()
                )
                opt_hlo = compiled.as_text()
                self.assertLess(
                    opt_hlo.count("shift-left("),
                    200,
                    "XLA:CPU cloned ChaCha rounds across barrier consumers",
                )

    def test_chacha12_online_dealer_modes(self):
        ref = _reference(3.0)
        for mode in (None, "sigma"):
            with prix.cfg.temp_override(
                {"mpc.fss_prg": "chacha12", "mpc.prng": "chacha12"}
            ):
                got = prix.run(
                    _ops, ("0", "0"), 3.0, world_size=2, mode=mode, device="cpu"
                )
            for k, v in got.items():
                err = float(np.abs(v - ref[k]).max())
                self.assertLessEqual(
                    err,
                    _TOL[k] + 1e-9,
                    f"chacha12 mode={mode} op={k}: max err {err}",
                )


if __name__ == "__main__":
    unittest.main()

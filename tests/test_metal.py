#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for Apple Silicon acceleration (Metal/MPS, AMX, pthreads)."""

import os
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix import random as rand
from prix.config import cfg
from prix.fss.comparisons import dpf_eval_lt_jit
from prix.fss.comparisons import dpf_gen_jit
from prix.fss.embedding import dpf_one_hot_eval_jit
from prix.fss.embedding import dpf_one_hot_gen_jit
from prix.fss.fusefss import vdcf_eval_jit as fusefss_vdcf_eval_jit
from prix.fss.fusefss import vdcf_gen_jit
from prix.fss.spline import spline_eval_jit
from prix.fss.spline import spline_wrap_tables
from prix.fss.spline import vdcf_eval_jit as spline_vdcf_eval_jit
from prix.fss.truncation import _sigma_ars_eval_jit
from prix.fss.truncation import _sigma_tr_eval_jit
from prix.fss.truncation import dcf_eval_arith_jit
from prix.fss.truncation import dcf_gen_arith_jit
from prix.fss.wave import grotto_segment_parities_jit
from prix.ring import _eval_ring_op
from prix.ring import _int64_matmul
from prix.runtime import csrc_loader
from prix.runtime import launcher
from prix.runtime import metal_loader

jax.config.update("jax_enable_x64", True)


def _exact_matmul_ref(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bit-exact mod-2^64 matmul reference using Python arbitrary-precision."""
    out_obj = np.matmul(a.astype(object), b.astype(object))
    mask = (1 << 64) - 1
    sign = 1 << 63
    out_u = np.vectorize(lambda x: int(x) & mask, otypes=[object])(out_obj)
    out_i = np.vectorize(
        lambda x: x - (1 << 64) if x >= sign else x, otypes=[object]
    )(out_u)
    return out_i.astype(np.int64)


# -----------------------------------------------------------------------------
# Module-level worker functions for `prix.run` (required under `spawn`)
# -----------------------------------------------------------------------------


def _mpc_basic_ops():
    x = prix.array(np.array([[-1.5, -0.25, 0.5, 2.0]], dtype=np.float32), src=0)
    w = prix.array(
        np.array(
            [
                [0.5, -0.25, 0.75, 0.125],
                [-0.5, 0.5, 0.25, -0.25],
                [0.25, 0.75, -0.5, 0.5],
                [-0.125, 0.25, 0.5, 0.25],
            ],
            dtype=np.float32,
        ),
        src=1,
    )
    y = (x @ w).gelu()
    prof = prix.security_profile()
    c = prix.comm.get()
    return (
        np.asarray(y.reconstruct()),
        prof["prng_effective"],
        prof["fss_prg_effective"],
        c.comm_rounds,
        c.comm_bytes,
    )


def _mpc_transformer_block():
    rng = np.random.default_rng(7)
    x_np = rng.normal(0.0, 0.5, (2, 8, 32)).astype(np.float32)
    w1_np = rng.normal(0.0, 0.2, (32, 64)).astype(np.float32)
    w2_np = rng.normal(0.0, 0.2, (64, 32)).astype(np.float32)
    x = prix.array(x_np, src=0)
    w1 = prix.array(w1_np, src=1)
    w2 = prix.array(w2_np, src=1)
    h = (x @ w1).gelu()
    out = h @ w2
    return np.asarray(out.reconstruct())


def _mpc_mode_smoke():
    x = prix.array(np.array([-1.25, -0.25, 0.5, 1.25], dtype=np.float32), src=0)
    y = x.gelu()
    return np.asarray(y.reconstruct()), prix.security_profile()


# -----------------------------------------------------------------------------
# Cross-platform unit tests (run on every OS including Linux CI)
# -----------------------------------------------------------------------------


class TestMetalPlacementAndConfig(unittest.TestCase):
    def test_plan_devices_metal_when_supported(self):
        with mock.patch.dict(os.environ, {"PRIX_METAL_AVAILABLE": "1"}):
            plan, helper_env = launcher._plan_devices("metal", 2)
            self.assertEqual(
                plan,
                [
                    ("metal", {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": "metal"}),
                    ("metal", {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": "metal"}),
                ],
            )
            self.assertEqual(
                helper_env, {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""}
            )

            plan_mix, _ = launcher._plan_devices(["metal", "cpu"], 2)
            self.assertEqual(
                plan_mix,
                [
                    ("metal", {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": "metal"}),
                    ("cpu", {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""}),
                ],
            )

    def test_plan_devices_metal_helper_opt_in(self):
        with mock.patch.dict(
            os.environ,
            {"PRIX_METAL_AVAILABLE": "1", "PRIX_HELPER_METAL": "1"},
        ):
            _, helper_env = launcher._plan_devices("metal", 2)
            self.assertEqual(
                helper_env, {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": "metal"}
            )

    def test_plan_devices_metal_raises_when_unavailable(self):
        with mock.patch.dict(os.environ, {"PRIX_METAL_AVAILABLE": "0"}):
            with self.assertRaises(RuntimeError):
                launcher._plan_devices("metal", 2)
            with self.assertRaises(RuntimeError):
                launcher._plan_devices(["metal", "cpu"], 2)

    def test_prg_auto_resolution_for_metal_session(self):
        from prix.fss import resolve_fss_prg_tag

        expected = "aes128-ni" if csrc_loader.aes_available() else "chacha12"
        try:
            rand.set_session_device("metal")
            self.assertFalse(rand._backend_is_cpu())
            self.assertTrue(rand._host_aes_preferred())
            self.assertTrue(metal_loader.metal_session_requested())
            self.assertEqual(
                rand.resolve_prng_tag("auto", agreed=False), expected
            )
            self.assertEqual(
                resolve_fss_prg_tag("auto", agreed=False), expected
            )
            self.assertEqual(
                rand.resolve_prng_tag("chacha12", agreed=False), "chacha12"
            )
            self.assertEqual(
                resolve_fss_prg_tag("chacha12", agreed=False), "chacha12"
            )
            if csrc_loader.aes_available():
                self.assertEqual(
                    resolve_fss_prg_tag("aes128-ni", agreed=False), "aes128-ni"
                )
        finally:
            rand.set_session_device(None)
        self.assertFalse(metal_loader.metal_session_requested())

    def test_security_profile_includes_metal_key(self):
        prof = prix.security_profile()
        self.assertIn("metal", prof)
        self.assertIsInstance(prof["metal"], dict)
        self.assertIn("accelerator", prof["runtime"])

    def test_metal_loader_rejects_symlinked_cache(self):
        with tempfile.TemporaryDirectory() as d:
            real_dir = os.path.join(d, "real")
            os.makedirs(real_dir, mode=0o700)
            link_dir = os.path.join(d, "link")
            os.symlink(real_dir, link_dir)
            with self.assertRaises(PermissionError):
                csrc_loader._check_safe_path(link_dir, expect_dir=True)


# -----------------------------------------------------------------------------
# Apple Silicon CPU/AMX + Multi-threaded ARMv8 AES tests (run even in sandbox)
# -----------------------------------------------------------------------------


@unittest.skipUnless(
    metal_loader.is_apple_silicon(),
    "Apple Silicon (macOS arm64) tests require macOS ARM64",
)
class TestAppleSiliconCpuAndAmx(unittest.TestCase):
    def test_aes_pthreads_multithreaded_bit_exact(self):
        info = csrc_loader.aes_info()
        self.assertTrue(info.get("pthreads"))
        if (os.cpu_count() or 1) > 1:
            self.assertGreater(info["threads"], 1)

        rng = np.random.default_rng(123)
        n = 4096
        alpha = rng.integers(0, 1 << 48, size=(n,), dtype=np.uint64)
        k0 = rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
        k1 = rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
        x = rng.integers(0, 1 << 48, size=(n,), dtype=np.uint64)

        lib = csrc_loader._get_aes_lib()
        orig_threads = info["threads"]
        try:
            with cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                lib.prix_aes_set_threads(1)
                cw1 = np.asarray(
                    dpf_gen_jit(
                        jnp.asarray(alpha),
                        jnp.asarray(k0),
                        jnp.asarray(k1),
                        48,
                        early_term=True,
                    )
                )
                ev1 = np.asarray(
                    dpf_eval_lt_jit(
                        jnp.asarray(x),
                        jnp.asarray(k0),
                        jnp.asarray(cw1),
                        0,
                        48,
                        early_term=True,
                    )
                )

                lib.prix_aes_set_threads(max(2, orig_threads))
                cw_mt = np.asarray(
                    dpf_gen_jit(
                        jnp.asarray(alpha),
                        jnp.asarray(k0),
                        jnp.asarray(k1),
                        48,
                        early_term=True,
                    )
                )
                ev_mt = np.asarray(
                    dpf_eval_lt_jit(
                        jnp.asarray(x),
                        jnp.asarray(k0),
                        jnp.asarray(cw_mt),
                        0,
                        48,
                        early_term=True,
                    )
                )
        finally:
            lib.prix_aes_set_threads(orig_threads)

        np.testing.assert_array_equal(cw1, cw_mt)
        np.testing.assert_array_equal(ev1, ev_mt)

        # Also exercise static-range pthreads (prix_pfor_static) and partial
        # VDCF_BLK=128 tails in prix_aes128_vdcf_eval (m_queries == 1).
        n_v = 1029
        nbits_v = 16
        mask_v = (1 << nbits_v) - 1
        alpha_v = rng.integers(0, 1 << nbits_v, size=(n_v,), dtype=np.uint64)
        k0_v = jnp.asarray(
            rng.integers(0, 1 << 63, size=(2, n_v), dtype=np.uint64)
        )
        k1_v = jnp.asarray(
            rng.integers(0, 1 << 63, size=(2, n_v), dtype=np.uint64)
        )
        x_v = rng.integers(0, 1 << nbits_v, size=(n_v,), dtype=np.uint64)
        x_v[0] = alpha_v[0]
        x_v[-1] = np.uint64((int(alpha_v[-1]) - 1) & mask_v)
        try:
            with cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                for p_w in (1, 2, 3):
                    beta_v = rng.integers(
                        -(1 << 50), 1 << 50, size=(n_v, p_w), dtype=np.int64
                    )
                    vcw, vvcw, vgcw = vdcf_gen_jit(
                        jnp.asarray(alpha_v),
                        jnp.asarray(beta_v),
                        k0_v,
                        k1_v,
                        nbits_v,
                    )
                    lib.prix_aes_set_threads(1)
                    y0_1 = np.asarray(
                        fusefss_vdcf_eval_jit(
                            jnp.asarray(x_v), k0_v, vcw, vvcw, vgcw, 0, nbits_v
                        )
                    )
                    y1_1 = np.asarray(
                        fusefss_vdcf_eval_jit(
                            jnp.asarray(x_v), k1_v, vcw, vvcw, vgcw, 1, nbits_v
                        )
                    )
                    lib.prix_aes_set_threads(max(2, orig_threads))
                    y0_mt = np.asarray(
                        fusefss_vdcf_eval_jit(
                            jnp.asarray(x_v), k0_v, vcw, vvcw, vgcw, 0, nbits_v
                        )
                    )
                    y1_mt = np.asarray(
                        fusefss_vdcf_eval_jit(
                            jnp.asarray(x_v), k1_v, vcw, vvcw, vgcw, 1, nbits_v
                        )
                    )
                    np.testing.assert_array_equal(y0_1, y0_mt)
                    np.testing.assert_array_equal(y1_1, y1_mt)
                    got = (
                        y0_mt.astype(np.uint64) + y1_mt.astype(np.uint64)
                    ).view(np.int64)
                    exp = (x_v < alpha_v)[:, None].astype(np.int64) * beta_v
                    np.testing.assert_array_equal(got, exp)
        finally:
            lib.prix_aes_set_threads(orig_threads)

    def test_accelerate_amx_int64_matmul_bit_exact(self):
        self.assertTrue(metal_loader.accelerate_available())
        rng = np.random.default_rng(99)
        shapes = [
            ((4, 7), (7, 5)),
            ((17, 512), (512, 19)),
            ((9, 513), (513, 11)),
            ((3, 5, 64), (64, 13)),
            ((2, 4, 33), (2, 33, 17)),
        ]
        for sa, sb in shapes:
            a = rng.integers(-(1 << 63), (1 << 63) - 1, size=sa, dtype=np.int64)
            b = rng.integers(-(1 << 63), (1 << 63) - 1, size=sb, dtype=np.int64)
            ref = _exact_matmul_ref(a, b)
            with mock.patch.dict(
                os.environ, {"PRIX_MATMUL_IMPL": "accelerate"}
            ):
                got = np.asarray(_int64_matmul(jnp.asarray(a), jnp.asarray(b)))
                got_jit = np.asarray(
                    jax.jit(_int64_matmul)(jnp.asarray(a), jnp.asarray(b))
                )
            np.testing.assert_array_equal(got, ref)
            np.testing.assert_array_equal(got_jit, ref)

    def test_arm64_neon_matmul_lut_dot_and_aes_ctr_bit_exact(self):
        self.assertEqual(csrc_loader.cpu_matmul_isa(), 1)
        rng = np.random.default_rng(2026)

        # 1. NEON mod-2^64 matmul across decode, odd tails, and 3D batches.
        shapes = [
            ((1, 259), (259, 13)),
            ((5, 65), (65, 7)),
            ((3, 5, 33), (3, 33, 9)),
        ]
        for sa, sb in shapes:
            a = rng.integers(-(1 << 63), (1 << 63) - 1, size=sa, dtype=np.int64)
            b = rng.integers(-(1 << 63), (1 << 63) - 1, size=sb, dtype=np.int64)
            ref = _exact_matmul_ref(a, b)
            with mock.patch.dict(os.environ, {"PRIX_MATMUL_IMPL": "simd"}):
                got = np.asarray(_int64_matmul(jnp.asarray(a), jnp.asarray(b)))
                got_jit = np.asarray(
                    jax.jit(_int64_matmul)(jnp.asarray(a), jnp.asarray(b))
                )
            np.testing.assert_array_equal(got, ref)
            np.testing.assert_array_equal(got_jit, ref)

        # 2. NEON Step non-FSS rotated LUT dot across pow2 & non-pow2 tables.
        from prix.protocols import _lut_dot_cpu_ffi

        self.assertTrue(csrc_loader.ensure_step_sum_ffi())
        k_wins = 2
        n_rows = 8
        w_rows = n_rows // k_wins
        for size in (64, 19):
            oh = rng.integers(
                -(1 << 60), 1 << 60, size=(n_rows, size), dtype=np.int64
            )
            z_rev = rng.integers(
                -size, 3 * size, size=(n_rows,), dtype=np.int64
            )
            for m_tables in (1, 2, 4):
                tbls = rng.integers(
                    -(1 << 60),
                    1 << 60,
                    size=(k_wins, m_tables, size),
                    dtype=np.int64,
                )
                ref = np.zeros((m_tables, n_rows), dtype=np.int64)
                for i in range(n_rows):
                    win = i // w_rows
                    sh = int(z_rev[i]) % size
                    for m in range(m_tables):
                        acc = 0
                        for j in range(size):
                            acc += int(oh[i, j]) * int(
                                tbls[win, m, (j + sh) % size]
                            )
                        ref[m, i] = np.uint64(acc & ((1 << 64) - 1)).view(
                            np.int64
                        )
                got = np.asarray(
                    _lut_dot_cpu_ffi(
                        jnp.asarray(oh),
                        jnp.asarray(z_rev),
                        jnp.asarray(tbls),
                        n_rows,
                        k_wins,
                        m_tables,
                        size,
                    )
                )
                np.testing.assert_array_equal(got, ref)

        # 3. Fused 8-way ARMv8 Crypto AES-128-CTR across odd offsets & tails.
        if csrc_loader.aes_available():
            lib = csrc_loader._get_aes_lib()
            orig_threads = csrc_loader.aes_info()["threads"]
            seed = (0x0123456789ABCDEF, 0xFEDCBA9876543210)
            try:
                for off in (0, 1, 3, 17):
                    for n in (1, 5, 16, 17, 33, 1029):
                        lib.prix_aes_set_threads(1)
                        out1 = rand._aes128_ctr_np(seed, off, (n,))
                        lib.prix_aes_set_threads(max(2, orig_threads))
                        out_mt = rand._aes128_ctr_np(seed, off, (n,))
                        np.testing.assert_array_equal(out1, out_mt)
                        if off > 0:
                            base = rand._aes128_ctr_np(seed, 0, (off + n,))
                            np.testing.assert_array_equal(out1, base[off:])
            finally:
                lib.prix_aes_set_threads(orig_threads)


# -----------------------------------------------------------------------------
# Apple Silicon Metal GPU kernel & end-to-end MPC tests
# -----------------------------------------------------------------------------


@unittest.skipUnless(
    metal_loader.metal_available(),
    "Apple Silicon Metal GPU device unavailable in this environment",
)
class TestMetalGpuKernels(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(
            os.environ,
            {"PRIX_METAL_MIN_ELEMS": "0", "PRIX_METAL_MIN_OPS": "0"},
        )
        self._env.start()
        rand.set_session_device("metal")

    def tearDown(self):
        rand.set_session_device(None)
        self._env.stop()

    def test_metal_ring_matmul_bit_exact_both_impls(self):
        rng = np.random.default_rng(2026)
        shapes = [
            ((1, 64), (64, 32)),
            ((7, 511), (511, 13)),
            ((16, 512), (512, 17)),
            ((17, 513), (513, 19)),
            ((32, 1025), (1025, 29)),
            ((3, 19, 128), (128, 24)),
            ((2, 18, 70), (2, 70, 21)),
        ]
        # Include worst-case balanced-digit extreme values (-128 in every byte).
        worst_val = np.int64(-0x7F7F7F7F7F7F7F80)
        for impl in ("mps_f32", "msl_u64"):
            with mock.patch.dict(
                os.environ,
                {"PRIX_MATMUL_IMPL": "metal", "PRIX_METAL_MATMUL_IMPL": impl},
            ):
                for sa, sb in shapes:
                    a = rng.integers(
                        -(1 << 63), (1 << 63) - 1, size=sa, dtype=np.int64
                    )
                    b = rng.integers(
                        -(1 << 63), (1 << 63) - 1, size=sb, dtype=np.int64
                    )
                    a.flat[0] = worst_val
                    b.flat[0] = worst_val
                    ref = _exact_matmul_ref(a, b)
                    got = np.asarray(
                        _int64_matmul(jnp.asarray(a), jnp.asarray(b))
                    )
                    got_jit = np.asarray(
                        jax.jit(_int64_matmul)(jnp.asarray(a), jnp.asarray(b))
                    )
                    np.testing.assert_array_equal(
                        got, ref, err_msg=f"eager {impl} {sa} @ {sb}"
                    )
                    np.testing.assert_array_equal(
                        got_jit, ref, err_msg=f"jit {impl} {sa} @ {sb}"
                    )

    def test_metal_ring_conv_bit_exact(self):
        rng = np.random.default_rng(314)
        # conv1d and conv2d (ungrouped + grouped + strided + padded + dilated)
        x1 = rng.integers(-(1 << 60), 1 << 60, (2, 6, 15), dtype=np.int64)
        w1 = rng.integers(-(1 << 60), 1 << 60, (8, 3, 3), dtype=np.int64)
        with mock.patch.dict(os.environ, {"PRIX_MATMUL_IMPL": "f64"}):
            ref1 = np.asarray(
                _eval_ring_op(
                    "conv1d",
                    jnp.asarray(x1),
                    jnp.asarray(w1),
                    stride=2,
                    padding=1,
                    dilation=1,
                    groups=2,
                )
            )
        with mock.patch.dict(os.environ, {"PRIX_MATMUL_IMPL": "metal"}):
            got1 = np.asarray(
                _eval_ring_op(
                    "conv1d",
                    jnp.asarray(x1),
                    jnp.asarray(w1),
                    stride=2,
                    padding=1,
                    dilation=1,
                    groups=2,
                )
            )
        np.testing.assert_array_equal(got1, ref1)

        x2 = rng.integers(-(1 << 60), 1 << 60, (2, 4, 9, 8), dtype=np.int64)
        w2 = rng.integers(-(1 << 60), 1 << 60, (6, 2, 3, 3), dtype=np.int64)
        with mock.patch.dict(os.environ, {"PRIX_MATMUL_IMPL": "f64"}):
            ref2 = np.asarray(
                _eval_ring_op(
                    "conv2d",
                    jnp.asarray(x2),
                    jnp.asarray(w2),
                    stride=2,
                    padding=1,
                    dilation=2,
                    groups=2,
                )
            )
        with mock.patch.dict(os.environ, {"PRIX_MATMUL_IMPL": "metal"}):
            got2 = np.asarray(
                _eval_ring_op(
                    "conv2d",
                    jnp.asarray(x2),
                    jnp.asarray(w2),
                    stride=2,
                    padding=1,
                    dilation=2,
                    groups=2,
                )
            )
        np.testing.assert_array_equal(got2, ref2)

    def test_metal_chacha12_prng_bit_exact(self):
        seed = (0x0123456789ABCDEF, 0xFEDCBA9876543210)
        for offset in (0, 1, 7, 8, 13, 1029):
            for n in (1, 7, 8, 17, 1024):
                metal_out = rand._chacha12_metal_np(seed, offset, (n,))
                rand.set_session_device("cpu")
                try:
                    cpu_out = rand._chacha12_np(seed, offset, (n,))
                finally:
                    rand.set_session_device("metal")
                np.testing.assert_array_equal(metal_out, cpu_out)

    def test_metal_fss_kernels_bit_exact_against_xla(self):
        rng = np.random.default_rng(777)
        n = 64
        for prg in ("chacha12", "chacha20"):
            with cfg.temp_override({"mpc.fss_prg": prg}):
                alpha = jnp.asarray(
                    rng.integers(0, 1 << 48, size=(n,), dtype=np.uint64)
                )
                k0 = jnp.asarray(
                    rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                )
                k1 = jnp.asarray(
                    rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                )
                x = jnp.asarray(
                    rng.integers(0, 1 << 48, size=(n,), dtype=np.uint64)
                )

                # 1. DPF gen & eval (regular + early termination)
                for et in (False, True):
                    rand.set_session_device("metal")
                    cw_m = np.asarray(dpf_gen_jit(alpha, k0, k1, 48, et))
                    ev_m = np.asarray(
                        dpf_eval_lt_jit(x, k0, jnp.asarray(cw_m), 0, 48, et)
                    )
                    rand.set_session_device("cpu")
                    cw_c = np.asarray(dpf_gen_jit(alpha, k0, k1, 48, et))
                    ev_c = np.asarray(
                        dpf_eval_lt_jit(x, k0, jnp.asarray(cw_c), 0, 48, et)
                    )
                    np.testing.assert_array_equal(cw_m, cw_c)
                    np.testing.assert_array_equal(ev_m, ev_c)

                # 2. Arithmetic DCF gen & eval
                rand.set_session_device("metal")
                dcw_m, dvcw_m, dgcw_m = dcf_gen_arith_jit(alpha, k0, k1, 32)
                dev_m = np.asarray(
                    dcf_eval_arith_jit(x, k1, dcw_m, dvcw_m, dgcw_m, 1, 32)
                )
                rand.set_session_device("cpu")
                dcw_c, dvcw_c, dgcw_c = dcf_gen_arith_jit(alpha, k0, k1, 32)
                dev_c = np.asarray(
                    dcf_eval_arith_jit(x, k1, dcw_c, dvcw_c, dgcw_c, 1, 32)
                )
                np.testing.assert_array_equal(
                    np.asarray(dcw_m), np.asarray(dcw_c)
                )
                np.testing.assert_array_equal(
                    np.asarray(dvcw_m), np.asarray(dvcw_c)
                )
                np.testing.assert_array_equal(
                    np.asarray(dgcw_m), np.asarray(dgcw_c)
                )
                np.testing.assert_array_equal(dev_m, dev_c)

                # 2b. Fused sigma_tr and sigma_ars Metal kernels vs XLA
                rhi_t = jnp.asarray(
                    rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
                )
                msb_t = jnp.asarray(
                    rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
                )
                xh_t = jnp.asarray(
                    rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
                )
                for f_sh in (1, 3, 16, 30):
                    mask_f = np.uint64((1 << f_sh) - 1)
                    rand.set_session_device("cpu")
                    tcw, tvcw, tgcw = dcf_gen_arith_jit(
                        alpha & mask_f, k0, k1, f_sh
                    )
                    for pid in (0, 1):
                        rand.set_session_device("metal")
                        tr_m = np.asarray(
                            _sigma_tr_eval_jit(
                                xh_t, rhi_t, k0, tcw, tvcw, tgcw, pid, f_sh
                            )
                        )
                        ars_m = np.asarray(
                            _sigma_ars_eval_jit(
                                xh_t,
                                rhi_t,
                                msb_t,
                                k0,
                                tcw,
                                tvcw,
                                tgcw,
                                pid,
                                f_sh,
                            )
                        )
                        rand.set_session_device("cpu")
                        tr_c = np.asarray(
                            _sigma_tr_eval_jit(
                                xh_t, rhi_t, k0, tcw, tvcw, tgcw, pid, f_sh
                            )
                        )
                        ars_c = np.asarray(
                            _sigma_ars_eval_jit(
                                xh_t,
                                rhi_t,
                                msb_t,
                                k0,
                                tcw,
                                tvcw,
                                tgcw,
                                pid,
                                f_sh,
                            )
                        )
                        np.testing.assert_array_equal(tr_m, tr_c)
                        np.testing.assert_array_equal(ars_m, ars_c)

                # 3. Vector DCF gen & eval (p = 1, 2, 3; leaf_bits = 2, 4)
                for p_w in (1, 2, 3):
                    beta = jnp.asarray(
                        rng.integers(
                            -(1 << 60), 1 << 60, size=(n, p_w), dtype=np.int64
                        )
                    )
                    xq = jnp.asarray(
                        rng.integers(0, 1 << 24, size=(5, n), dtype=np.uint64)
                    )
                    for lb in (2, 4):
                        rand.set_session_device("metal")
                        vcw_m, vvcw_m, vgcw_m = vdcf_gen_jit(
                            alpha, beta, k0, k1, 24, lb
                        )
                        vev_m = np.asarray(
                            fusefss_vdcf_eval_jit(
                                x, k1, vcw_m, vvcw_m, vgcw_m, 1, 24
                            )
                        )
                        sev_m = np.asarray(
                            spline_vdcf_eval_jit(
                                xq, k0, vcw_m, vvcw_m, vgcw_m, 0, 24
                            )
                        )
                        rand.set_session_device("cpu")
                        vcw_c, vvcw_c, vgcw_c = vdcf_gen_jit(
                            alpha, beta, k0, k1, 24, lb
                        )
                        vev_c = np.asarray(
                            fusefss_vdcf_eval_jit(
                                x, k1, vcw_c, vvcw_c, vgcw_c, 1, 24
                            )
                        )
                        sev_c = np.asarray(
                            spline_vdcf_eval_jit(
                                xq, k0, vcw_c, vvcw_c, vgcw_c, 0, 24
                            )
                        )
                        np.testing.assert_array_equal(
                            np.asarray(vcw_m), np.asarray(vcw_c)
                        )
                        np.testing.assert_array_equal(
                            np.asarray(vvcw_m), np.asarray(vvcw_c)
                        )
                        np.testing.assert_array_equal(
                            np.asarray(vgcw_m), np.asarray(vgcw_c)
                        )
                        np.testing.assert_array_equal(vev_m, vev_c)
                        np.testing.assert_array_equal(sev_m, sev_c)

                # 4. Fused spline_eval_jit (leaf_bits = 2, 4)
                starts = jnp.asarray(
                    np.sort(
                        rng.integers(0, 1 << 16, size=(8,), dtype=np.uint64)
                    )
                )
                offsets = np.asarray(starts, dtype=np.int64)
                coeffs = rng.integers(
                    -(1 << 20), 1 << 20, size=(8, 3), dtype=np.int64
                )
                W, W_lo, W_hi, a_last = spline_wrap_tables(
                    offsets, coeffs, poly_nbits=64
                )
                xh = jnp.asarray(
                    rng.integers(-(1 << 20), 1 << 20, size=(n,), dtype=np.int64)
                )
                rho = jnp.asarray(
                    rng.integers(
                        -(1 << 20), 1 << 20, size=(n, 3), dtype=np.int64
                    )
                )
                for lb in (2, 4):
                    rand.set_session_device("cpu")
                    vcw_s, vvcw_s, vgcw_s = vdcf_gen_jit(
                        alpha & np.uint64((1 << 16) - 1), rho, k0, k1, 16, lb
                    )
                    sp_c = np.asarray(
                        spline_eval_jit(
                            xh,
                            rho,
                            k0,
                            vcw_s,
                            vvcw_s,
                            vgcw_s,
                            starts,
                            jnp.asarray(W),
                            jnp.asarray(a_last),
                            0,
                            16,
                            0,
                            jnp.asarray(W_lo),
                            jnp.asarray(W_hi),
                        )
                    )
                    rand.set_session_device("metal")
                    sp_m = np.asarray(
                        spline_eval_jit(
                            xh,
                            rho,
                            k0,
                            vcw_s,
                            vvcw_s,
                            vgcw_s,
                            starts,
                            jnp.asarray(W),
                            jnp.asarray(a_last),
                            0,
                            16,
                            0,
                            jnp.asarray(W_lo),
                            jnp.asarray(W_hi),
                        )
                    )
                    np.testing.assert_array_equal(sp_m, sp_c)

                # 5. Grotto segment parities (J=4 uint64 and J=6 bool)
                for J, jd in ((4, 6), (6, 4)):
                    x_J = jnp.asarray(
                        rng.integers(0, 1 << J, size=(n,), dtype=np.uint64)
                    )
                    z_lo = jnp.asarray(
                        rng.integers(0, 1 << jd, size=(n,), dtype=np.uint64)
                    )
                    rand.set_session_device("cpu")
                    gcw = dpf_gen_jit(
                        alpha & np.uint64((1 << (J + jd)) - 1),
                        k0,
                        k1,
                        J + jd,
                        False,
                    )
                    gp_c = np.asarray(
                        grotto_segment_parities_jit(
                            x_J, z_lo, k0, gcw, 0, J, jd
                        )
                    )
                    rand.set_session_device("metal")
                    gp_m = np.asarray(
                        grotto_segment_parities_jit(
                            x_J, z_lo, k0, gcw, 0, J, jd
                        )
                    )
                    np.testing.assert_array_equal(gp_m, gp_c)

                # 5b. Grotto window parities (up==0, up>0, j_depth==0, nbits=64)
                from prix.fss.wave_full import grotto_window_parities_jit

                for nb_w, J_w, jd_w, pid_w in (
                    (10, 4, 6, 0),  # up == 0, uint64 output
                    (24, 6, 4, 1),  # up > 0, bool output
                    (16, 4, 0, 0),  # j_depth == 0
                    (64, 7, 12, 1),  # Wave bior-wave full 64-bit domain
                ):
                    e_w = jnp.asarray(
                        rng.integers(
                            0, (1 << 63) - 1, size=(n,), dtype=np.uint64
                        )
                    )
                    mask_w = (
                        np.uint64((1 << nb_w) - 1)
                        if nb_w < 64
                        else ~np.uint64(0)
                    )
                    rand.set_session_device("cpu")
                    wcw = dpf_gen_jit(alpha & mask_w, k0, k1, nb_w, False)
                    k_p = k0 if pid_w == 0 else k1
                    gw_c = np.asarray(
                        grotto_window_parities_jit(
                            e_w, k_p, wcw, pid_w, nb_w, J_w, jd_w
                        )
                    )
                    rand.set_session_device("metal")
                    gw_m = np.asarray(
                        grotto_window_parities_jit(
                            e_w, k_p, wcw, pid_w, nb_w, J_w, jd_w
                        )
                    )
                    np.testing.assert_array_equal(gw_m, gw_c)

                # 6. One-hot DPF gen & eval
                J_oh, vocab = 6, 50
                a_oh = alpha & np.uint64((1 << J_oh) - 1)
                x_oh = jnp.asarray(
                    rng.integers(0, 1 << J_oh, size=(n,), dtype=np.uint64)
                )
                rand.set_session_device("metal")
                ocw_m, og_m = dpf_one_hot_gen_jit(a_oh, k0, k1, J_oh)
                oev_m = np.asarray(
                    dpf_one_hot_eval_jit(x_oh, k1, ocw_m, og_m, 1, J_oh, vocab)
                )
                rand.set_session_device("cpu")
                ocw_c, og_c = dpf_one_hot_gen_jit(a_oh, k0, k1, J_oh)
                oev_c = np.asarray(
                    dpf_one_hot_eval_jit(x_oh, k1, ocw_c, og_c, 1, J_oh, vocab)
                )
                np.testing.assert_array_equal(
                    np.asarray(ocw_m), np.asarray(ocw_c)
                )
                np.testing.assert_array_equal(
                    np.asarray(og_m), np.asarray(og_c)
                )
                np.testing.assert_array_equal(oev_m, oev_c)

        rand.set_session_device("metal")


@unittest.skipUnless(
    metal_loader.metal_available(),
    "Apple Silicon Metal GPU device unavailable in this environment",
)
class TestMetalEndToEndMpc(unittest.TestCase):
    def test_heterogeneous_metal_cpu_interop_and_comm_parity(self):
        with mock.patch.dict(
            os.environ,
            {"PRIX_METAL_MIN_ELEMS": "0", "PRIX_METAL_MIN_OPS": "0"},
        ):
            y_cpu, _, _, r_cpu, b_cpu = prix.run(
                _mpc_basic_ops, world_size=2, mode="spline", device="cpu"
            )
            y_mtl, prng_m, fss_m, r_mtl, b_mtl = prix.run(
                _mpc_basic_ops, world_size=2, mode="spline", device="metal"
            )
            y_mix, prng_x, fss_x, r_mix, b_mix = prix.run(
                _mpc_basic_ops,
                world_size=2,
                mode="spline",
                device=["metal", "cpu"],
            )
            with cfg.temp_override(
                {"mpc.prng": "chacha12", "mpc.fss_prg": "chacha12"}
            ):
                y_cc, prng_c, fss_c, r_cc, b_cc = prix.run(
                    _mpc_basic_ops,
                    world_size=2,
                    device=["metal", "cpu"],
                )
        expected = "aes128-ni" if csrc_loader.aes_available() else "chacha12"
        self.assertEqual(prng_m, expected)
        self.assertEqual(fss_m, expected)
        self.assertEqual(prng_x, expected)
        self.assertEqual(fss_x, expected)
        self.assertEqual(prng_c, "chacha12")
        self.assertEqual(fss_c, "chacha12")
        self.assertEqual((r_mtl, b_mtl), (r_cpu, b_cpu))
        self.assertEqual((r_mix, b_mix), (r_cpu, b_cpu))
        self.assertEqual((r_cc, b_cc), (r_cpu, b_cpu))
        np.testing.assert_allclose(y_mtl, y_cpu, atol=1e-3)
        np.testing.assert_allclose(y_mix, y_cpu, atol=1e-3)
        np.testing.assert_allclose(y_cc, y_cpu, atol=1e-3)

    def test_modes_on_metal_online_and_simulated(self):
        with mock.patch.dict(
            os.environ,
            {"PRIX_METAL_MIN_ELEMS": "0", "PRIX_METAL_MIN_OPS": "0"},
        ):
            for mode in ("spline", "step", "sigma", "wave", "crypten"):
                y, prof = prix.run(
                    _mpc_mode_smoke,
                    world_size=2,
                    mode=mode,
                    device="metal",
                )
                self.assertEqual(y.shape, (4,))
                self.assertTrue(prof["metal"].get("active"))
                self.assertEqual(prof["runtime"]["accelerator"], "metal")

            with cfg.temp_override({"encoder.truncation": "prob"}):
                y_sp, prof_sp = prix.run(
                    _mpc_mode_smoke,
                    world_size=2,
                    mode="step",
                    device="metal",
                )
                self.assertEqual(y_sp.shape, (4,))
                self.assertTrue(prof_sp["metal"].get("active"))
                self.assertEqual(prof_sp["runtime"]["accelerator"], "metal")

            with cfg.temp_override(
                {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}
            ):
                y_sim, prof_sim = prix.run(
                    _mpc_mode_smoke,
                    world_size=2,
                    mode="spline",
                    device="metal",
                )
                self.assertEqual(y_sim.shape, (4,))
                self.assertTrue(prof_sim["simulated_dealer"])

    def test_transformer_mlp_on_metal(self):
        with mock.patch.dict(
            os.environ,
            {"PRIX_METAL_MIN_ELEMS": "0", "PRIX_METAL_MIN_OPS": "0"},
        ):
            out = prix.run(
                _mpc_transformer_block,
                world_size=2,
                mode="spline",
                device="metal",
            )
        self.assertEqual(out.shape, (2, 8, 32))
        self.assertTrue(np.all(np.isfinite(out)))


class TestMetalRuntimeGuards(unittest.TestCase):
    """Regression tests for Metal env/device override, empty shapes, & JIT."""

    def test_session_cpu_overrides_prix_device_metal_env(self):
        from prix.random import set_session_device
        from prix.runtime.launcher import _CPU_ENV
        from prix.runtime.metal_loader import metal_session_requested

        self.assertEqual(_CPU_ENV.get("PRIX_DEVICE"), "")
        with mock.patch.dict(os.environ, {"PRIX_DEVICE": "metal"}):
            try:
                set_session_device(None)
                self.assertTrue(metal_session_requested())
                set_session_device("cpu")
                self.assertFalse(metal_session_requested())
            finally:
                set_session_device(None)

    def test_empty_batch_matmul_and_conv_guards(self):
        import jax.numpy as jnp

        from prix.ring import _metal_ring_conv
        from prix.ring import _native_int64_matmul

        empty_a = jnp.zeros((0, 4, 8), dtype=jnp.int64)
        w = jnp.zeros((8, 5), dtype=jnp.int64)
        out = _native_int64_matmul(empty_a, w, "accelerate")
        self.assertEqual(out.shape, (0, 4, 5))

        # Unsupported conv kwargs / zero-channel inputs must decline Metal.
        x = jnp.zeros((1, 2, 4, 4), dtype=jnp.int64)
        k = jnp.zeros((2, 2, 3, 3), dtype=jnp.int64)
        self.assertIsNone(
            _metal_ring_conv(
                x,
                k,
                {
                    "dimension_numbers": ("NCHW", "OIHW", "NCHW"),
                    "padding": "SAME",
                },
            )
        )
        self.assertIsNone(
            _metal_ring_conv(
                x,
                k,
                {
                    "dimension_numbers": ("NCHW", "OIHW", "NCHW"),
                    "lhs_dilation": (2, 2),
                },
            )
        )
        self.assertIsNone(
            _metal_ring_conv(
                jnp.zeros((1, 0, 4, 4), dtype=jnp.int64),
                jnp.zeros((2, 0, 3, 3), dtype=jnp.int64),
                {"dimension_numbers": ("NCHW", "OIHW", "NCHW")},
            )
        )

    def test_accelerate_matmul_forces_spawn_start_method(self):
        from prix.runtime.launcher import MultiProcessLauncher

        def _noop():
            return None

        with mock.patch.dict(
            os.environ,
            {"PRIX_MATMUL_IMPL": "accelerate", "PRIX_START_METHOD": "auto"},
        ):
            launcher = MultiProcessLauncher(
                2, _noop, device="cpu", transport="shm"
            )
            self.assertEqual(launcher.start_method, "spawn")

    def test_metal_32x32_gemm_and_neon_u64_mac_algorithm_bit_exact(self):
        rng = np.random.default_rng(9001)
        # 1. Exactness of 32x32 output tile, 8x8 threadgroup (4x4 block),
        # TILE_K=16 with a_batch_stride=0 broadcast on non-multiple shapes.
        B_b, M, K, N = 3, 37, 35, 33
        a = rng.integers(
            -(1 << 63), (1 << 63) - 1, size=(1, M, K), dtype=np.int64
        )
        b = rng.integers(
            -(1 << 63), (1 << 63) - 1, size=(B_b, K, N), dtype=np.int64
        )
        ref = _exact_matmul_ref(a, b)

        mask64 = np.uint64((1 << 64) - 1)
        a_u = a.view(np.uint64)
        b_u = b.view(np.uint64)
        out_u = np.zeros((B_b, M, N), dtype=np.uint64)
        TILE_M, TILE_N, TILE_K = 32, 32, 16
        for bi in range(B_b):
            a_mat = a_u[0]  # a_batch_stride == 0 broadcast
            b_mat = b_u[bi]
            for m0 in range(0, M, TILE_M):
                for n0 in range(0, N, TILE_N):
                    acc = np.zeros((TILE_M, TILE_N), dtype=np.uint64)
                    for k0 in range(0, K, TILE_K):
                        As = np.zeros((TILE_M, TILE_K), dtype=np.uint64)
                        Bs = np.zeros((TILE_K, TILE_N), dtype=np.uint64)
                        for flat in range(64):
                            for s in range(8):
                                idx = flat + s * 64
                                ar, ak = idx >> 4, idx & 15
                                if m0 + ar < M and k0 + ak < K:
                                    As[ar, ak] = a_mat[m0 + ar, k0 + ak]
                                bk, bc = idx >> 5, idx & 31
                                if k0 + bk < K and n0 + bc < N:
                                    Bs[bk, bc] = b_mat[k0 + bk, n0 + bc]
                        for ty in range(8):
                            for tx in range(8):
                                r0, c0 = ty * 4, tx * 4
                                for t in range(TILE_K):
                                    with np.errstate(over="ignore"):
                                        acc[r0 : r0 + 4, c0 : c0 + 4] += (
                                            As[r0 : r0 + 4, t : t + 1]
                                            * Bs[t : t + 1, c0 : c0 + 4]
                                        ) & mask64
                    dm = min(TILE_M, M - m0)
                    dn = min(TILE_N, N - n0)
                    out_u[bi, m0 : m0 + dm, n0 : n0 + dn] = acc[:dm, :dn]
        np.testing.assert_array_equal(out_u.view(np.int64), ref)

        # 2. Exactness of NEON vmlal_u32 64-bit split MAC accumulation across
        # arbitrary 2^32 / 2^63 boundary integers.
        vec_len = 97
        va = rng.integers(0, 1 << 64, size=(vec_len,), dtype=np.uint64)
        vb = rng.integers(0, 1 << 64, size=(vec_len,), dtype=np.uint64)
        lo = np.uint64(0)
        hi = np.uint64(0)
        with np.errstate(over="ignore"):
            for x, y in zip(va, vb, strict=True):
                xlo, xhi = x & np.uint64(0xFFFFFFFF), x >> np.uint64(32)
                ylo, yhi = y & np.uint64(0xFFFFFFFF), y >> np.uint64(32)
                lo += xlo * ylo
                hi += xlo * yhi
                hi += xhi * ylo
            got = int(
                (lo + ((hi & np.uint64(0xFFFFFFFF)) << np.uint64(32))) & mask64
            )
        py_ref = sum(int(x) * int(y) for x, y in zip(va, vb, strict=True)) & (
            (1 << 64) - 1
        )
        self.assertEqual(got, py_ref)

    def test_metal_small_and_decode_routing_uses_cpu_simd_and_chacha_ffi(self):
        import prix.protocols as proto
        import prix.ring as ring_mod

        with (
            mock.patch.object(
                ring_mod.jax, "default_backend", return_value="cpu"
            ),
            mock.patch.object(ring_mod, "metal_active", return_value=True),
            mock.patch.object(ring_mod, "cpu_matmul_isa", return_value=1),
            mock.patch.object(
                ring_mod, "metal_matmul_min_ops", return_value=1 << 18
            ),
            mock.patch.object(
                ring_mod, "_native_cpu_simd_matmul", return_value="cpu_simd"
            ) as mock_simd,
            mock.patch.object(
                ring_mod, "_native_int64_matmul", return_value="metal"
            ) as mock_mtl,
        ):
            with mock.patch.dict(os.environ, {"PRIX_MATMUL_IMPL": "auto"}):
                self.assertTrue(ring_mod._use_cpu_simd_matmul())
                res_dec = ring_mod._int64_matmul(
                    jnp.zeros((1, 512), dtype=jnp.int64),
                    jnp.zeros((512, 512), dtype=jnp.int64),
                )
                self.assertEqual(res_dec, "cpu_simd")
                res_small = ring_mod._int64_matmul(
                    jnp.zeros((4, 128), dtype=jnp.int64),
                    jnp.zeros((128, 128), dtype=jnp.int64),
                )
                self.assertEqual(res_small, "cpu_simd")
                self.assertEqual(mock_simd.call_count, 2)
                self.assertEqual(mock_mtl.call_count, 0)

                res_large = ring_mod._int64_matmul(
                    jnp.zeros((16, 128), dtype=jnp.int64),
                    jnp.zeros((128, 128), dtype=jnp.int64),
                )
                self.assertEqual(res_large, "metal")
                mock_mtl.assert_called_once()

        ffi_calls = []

        def _fake_ffi(target, out_struct, vmap_method="sequential"):
            ffi_calls.append(target)
            return lambda *args: jnp.zeros(out_struct.shape, out_struct.dtype)

        with (
            mock.patch.object(rand.jax, "default_backend", return_value="cpu"),
            mock.patch.object(rand, "metal_active", return_value=True),
            mock.patch.object(rand, "metal_min_elems", return_value=4096),
            mock.patch.object(rand, "step_c_enabled", return_value=True),
            mock.patch.object(
                rand, "ensure_chacha12_ctr_ffi", return_value=True
            ),
            mock.patch.object(rand.jax.ffi, "ffi_call", side_effect=_fake_ffi),
        ):
            out = rand._chacha12_raw((1, 2), 0, (4, 16))
            self.assertEqual(out.shape, (4, 16))
            self.assertEqual(ffi_calls, ["prix_chacha12_ctr_u64"])

        enc_tbl = jnp.zeros((3000, 4), dtype=jnp.int64)
        with (
            mock.patch.object(
                ring_mod.jax, "default_backend", return_value="cpu"
            ),
            mock.patch.object(metal_loader, "metal_active", return_value=True),
            mock.patch.object(ring_mod, "_use_int8_matmul", return_value=False),
            mock.patch.object(
                ring_mod, "_use_cpu_simd_matmul", return_value=False
            ),
            mock.patch.object(
                ring_mod, "_int64_matmul_presplit16"
            ) as mock_pre16,
            mock.patch.object(
                proto,
                "_int64_matmul",
                side_effect=lambda x, y: jnp.zeros(
                    (x.shape[0], y.shape[1]), jnp.int64
                ),
            ) as mock_mm,
        ):
            y = proto._public_embed_matmul_chunks(
                n_elems=10,
                chunk_size=4,
                oh_chunk_fn=lambda s, e: jnp.zeros((e - s, 3000), jnp.int64),
                table=None,
                out_prec=None,
                device=None,
                encoded_table=enc_tbl,
            )
            self.assertEqual(y.shape, (10, 4))
            mock_pre16.assert_not_called()
            self.assertEqual(mock_mm.call_count, 3)


if __name__ == "__main__":
    unittest.main()

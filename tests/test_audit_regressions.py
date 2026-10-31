#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for issues found in the pre-release audit."""

import os
import unittest

import numpy as np

import prix


def _chacha_party():
    # Run JAX in a party process: initializing JAX in the test runner breaks fork-based tests.
    import jax.numpy as jnp

    from prix.fss import _chacha_core

    const = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574]  # "expand 32-byte k"
    key = [int.from_bytes(bytes(range(4 * i, 4 * i + 4)), "little") for i in range(8)]
    init = [jnp.uint32(w) for w in const + key + [1, 0x09000000, 0x4A000000, 0x00000000]]
    return [int(w) for w in _chacha_core(init, 20)]


class TestChaChaVector(unittest.TestCase):
    def test_rfc8439_block_function(self):
        """RFC 8439 Sec. 2.3.2: the ChaCha20 block function test vector."""
        out = prix.run(_chacha_party, world_size=1, timeout=300)
        expected = [0xE4E7F110, 0x15593BD1, 0x1FDD0F50, 0xC47120A3, 0xC7F4D1C7, 0x0368C033, 0x9AAA2204, 0x4E6CD4C3,
                    0x466482D2, 0x09AA9F07, 0x05D7C214, 0xA2028BD9, 0xD19C12B5, 0xB94E16DE, 0xE883D0CB, 0x4E3C50A2]
        self.assertEqual(out, expected)


def _three_party_small_divisors():
    x = prix.array(np.array([1.5, -3.25, 7.0], dtype=np.float32), src=0)
    return {d: np.asarray((x / d).reconstruct()) for d in (1, 2, 3, 4)}


class TestThreePartyTruncation(unittest.TestCase):
    def test_divide_by_small_public_ints(self):
        """3-party truncation by y <= 2 overflowed the 2^64 / y correction factor (OverflowError)."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            r = prix.run(_three_party_small_divisors, world_size=3, timeout=300)
        for d, y in r.items():
            np.testing.assert_allclose(y, np.array([1.5, -3.25, 7.0]) / d, atol=1e-3, err_msg=f"/{d}")


def _causal_softmax_crypten():
    import jax.numpy as jnp

    from prix.nn.module import causal_mask_value

    s = np.random.default_rng(0).normal(0, 2, size=(6, 6)).astype(np.float32)
    mask = jnp.where(jnp.tril(jnp.ones((6, 6), bool)), 0.0, causal_mask_value())
    return np.asarray((prix.array(s, src=0) + mask).softmax(dim=-1).reconstruct()), s


class TestCausalMask(unittest.TestCase):
    def test_masked_softmax_in_crypten_mode(self):
        """The causal mask value -1024 made CrypTen's limit exp blow up (outputs ~1e9)."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            y, s = prix.run(_causal_softmax_crypten, world_size=2, timeout=300)
        s = np.where(np.tril(np.ones((6, 6), bool)), s, -np.inf)
        e = np.exp(s - s.max(-1, keepdims=True))
        np.testing.assert_allclose(y, e / e.sum(-1, keepdims=True), atol=0.02)


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------------------------------------------------------------
# Semantic audit (constants / ranges that were wrong in some modes)
# ----------------------------------------------------------------------------------------------


def _ranges_party():
    import math

    import jax.numpy as jnp

    from prix.nn.module import _reciprocal_upto
    from prix.optim import _inv_sqrt_small

    out = {}
    z = prix.array(np.zeros((1, 512), np.float32), src=0)
    out["softmax512"] = float(np.abs(np.asarray(z.softmax(dim=-1).reconstruct()) - 1 / 512).max())
    t = jnp.eye(128, dtype=jnp.float32)[:2]
    ce = prix.array(np.zeros((2, 128), np.float32), src=0).cross_entropy(t)
    out["xent128"] = abs(float(ce.reconstruct()) - math.log(128))
    out["inv_sqrt_small"] = abs(float(_inv_sqrt_small(prix.array(np.array([1e-4], np.float32), src=0)).reconstruct()[0]) - 100) / 100
    out["recip_small"] = abs(float(_reciprocal_upto(prix.array(np.array([0.1], np.float32), src=0), 6.0).reconstruct()[0]) - 10) / 10
    return out


slow = unittest.skipIf(os.environ.get("PRIX_SLOW_TESTS", "1") == "0", "slow test (PRIX_SLOW_TESTS=0)")


@slow
class TestRangeFixes(unittest.TestCase):
    def test_long_softmax_large_xent_small_inv_sqrt(self):
        for mode in ("default", "crypten", "sigma", "wave", "curl"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                r = prix.run(_ranges_party, world_size=2, timeout=600)
            self.assertLess(r["softmax512"], 2e-4, f"{mode}: softmax over 512 tokens")
            self.assertLess(r["xent128"], 0.05, f"{mode}: cross-entropy over 128 classes")
            self.assertLess(r["inv_sqrt_small"], 0.05, f"{mode}: Adam's inv_sqrt(1e-4)")
            # sigma: point-sampled (left-edge) 0th-order tables, SIGMA-faithful since audit 2027 (#4)
            recip_tol = {"curl": 0.20, "sigma": 0.08}.get(mode, 0.05)
            self.assertLess(r["recip_small"], recip_tol, f"{mode}: MoE gate reciprocal(0.1)")


def _masked_softmax_party():
    s = np.random.default_rng(1).normal(0, 1, size=(5, 5)).astype(np.float32)
    keep = np.tril(np.ones((5, 5), bool))
    return np.asarray(prix.array(s, src=0).softmax(dim=-1, mask=keep).reconstruct()), s, keep


@slow
class TestSoftmaxMask(unittest.TestCase):
    def test_mask_in_every_softmax_method(self):
        for mode in ("shaft", "crypten", "default", "fission"):  # ode / limit exp / LUT / evaluator
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                y, s, keep = prix.run(_masked_softmax_party, world_size=2, timeout=300)
            e = np.where(keep, np.exp(s - s.max(-1, keepdims=True)), 0.0)
            ref = e / e.sum(-1, keepdims=True)
            self.assertLess(np.abs(y[~keep]).max(), 1e-3, f"{mode}: masked entries not zero")
            tol = 0.08 if mode == "shaft" else 0.02  # SHAFT's ODE softmax is coarser
            np.testing.assert_allclose(y, ref, atol=tol, err_msg=mode)


def _from_jax_mask_party():
    import jax
    import jax.numpy as jnp

    def attn(p, x):
        s = x @ p
        t = s.shape[-1]
        s = jnp.where(jnp.tril(jnp.ones((t, t), bool)), s, jnp.finfo(jnp.float32).min)
        return jax.nn.softmax(s, axis=-1)

    x = np.random.default_rng(2).uniform(-1, 1, size=(6, 6)).astype(np.float32)
    w = np.random.default_rng(3).uniform(-1, 1, size=(6, 6)).astype(np.float32)
    ref = np.asarray(attn(w, jnp.asarray(x)))
    y = prix.nn.from_jax(attn, w, x).encrypt(src=0)(prix.array(x, src=1))
    flat = lambda p, v: jax.nn.softmax(v)
    z = np.zeros((1, 128), np.float32)
    y2 = prix.nn.from_jax(flat, np.zeros(1, np.float32), z).encrypt(src=0)(prix.array(z, src=1))
    return np.asarray(y.reconstruct()), ref, np.asarray(y2.reconstruct())


class TestImporterMasks(unittest.TestCase):
    def test_from_jax_finfo_min_mask_and_long_softmax(self):
        for mode in ("default", "crypten"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                y, ref, y2 = prix.run(_from_jax_mask_party, world_size=2, timeout=300)
            np.testing.assert_allclose(y, ref, atol=0.02, err_msg=f"{mode}: finfo.min mask")
            np.testing.assert_allclose(y2, 1 / 128, atol=2e-4, err_msg=f"{mode}: softmax pattern over 128")


def _fission_party():
    rng = np.random.default_rng(4)
    x_np, w_np = rng.uniform(-1, 1, size=(3, 4)).astype(np.float32), rng.uniform(-1, 1, size=(4, 5)).astype(np.float32)
    a = prix.array(x_np, src=0) @ prix.array(w_np, src=1)  # precision 2f under fission
    ref = x_np @ w_np
    return (np.asarray(a.square().reconstruct()), ref ** 2,
            np.asarray(a.max(dim=-1)[0].reconstruct()), ref.max(-1))


class TestFissionPrecision(unittest.TestCase):
    def test_square_and_max_of_deferred_products(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fission")
            sq, sq_ref, mx, mx_ref = prix.run(_fission_party, world_size=2, timeout=300)
        np.testing.assert_allclose(sq, sq_ref, atol=1e-2)
        np.testing.assert_allclose(mx, mx_ref, atol=1e-2)


def _randn_party():
    return float(np.asarray(prix.randn(20000).reconstruct()).std())


def _grad_tails_party():
    x = prix.array(np.array([30.0, -30.0, 0.5], np.float32), src=0, requires_grad=True)
    x.gelu().sum().backward()
    return np.asarray(x.grad.reconstruct())


def _lut_override_party():
    x = prix.array(np.array([0.5, 4.0, 300.0], np.float32), src=0)
    a = np.asarray(x.inv_sqrt().reconstruct())
    with prix.cfg.temp_override({"functions.inv_sqrt.bior_size_bits": 9}):
        b = np.asarray(x.inv_sqrt().reconstruct())
    return a, b


class TestMiscFixes(unittest.TestCase):
    def test_randn_is_standard_normal_in_lut_mode(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("default")
            std = prix.run(_randn_party, world_size=2, timeout=300)
        self.assertAlmostEqual(std, 1.0, delta=0.05)

    def test_gelu_gradient_tails_default(self):
        # default's GeLU has exact tails, and its gradient must too (CrypTen's Taylor erf
        # diverges beyond |x| ~ 2, in the forward pass as well, as documented)
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("default")
            g = prix.run(_grad_tails_party, world_size=2, timeout=300)
        np.testing.assert_allclose(g, [1.0, 0.0, 0.8675], atol=0.02)

    def test_windowed_inv_sqrt_tables_follow_overrides(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("default")
            a, b = prix.run(_lut_override_party, world_size=2, timeout=300)
        ref = 1 / np.sqrt(np.array([0.5, 4.0, 300.0]))
        np.testing.assert_allclose(a, ref, rtol=2e-3)
        np.testing.assert_allclose(b, ref, rtol=7e-3)


_EXT_LN = {"functions.inv_sqrt.method": "bior_scaled", "functions.inv_sqrt.lut_max_bits": 16,
           "functions.inv_sqrt.bior_size_bits": 12, "functions.inv_sqrt.range_scales": [24, 16, 8, 0],
           "encoder.lut_indexing": "crypten"}


def _ext_ln_party():
    x = prix.array(np.random.default_rng(0).normal(0, 30, size=(4, 64)).astype(np.float32), src=0)
    with prix.cfg.temp_override(_EXT_LN):
        y = np.asarray(x.layernorm().reconstruct())
    xn = np.asarray(x.reconstruct())
    return float(np.abs(y - (xn - xn.mean(-1, keepdims=True)) / np.sqrt(xn.var(-1, keepdims=True) + 1e-5)).max())


class TestRangeExtendedLayerNormOneHot(unittest.TestCase):
    def test_bior_scaled_inv_sqrt_with_one_hot_luts(self):
        """Range-extended inv_sqrt in non-FSS modes passed a (K, 2, size) table stack to the one-hot
        LUT, which takes one table (TypeError in the real-weight attribution runs)."""
        for mode in ("crypten", "curl"):
            self.assertLess(prix.run(_ext_ln_party, world_size=2, mode=mode, timeout=300), 2e-3, mode)


def _aes128_fss_party():
    rng = np.random.default_rng(7)
    x_np = rng.uniform(-3.0, 3.0, size=(4, 16)).astype(np.float32)
    x = prix.array(x_np, src=0)
    with prix.cfg.temp_override({"mpc.fss_prg": "aes128", "mpc.prng": "aes128"}):
        g = np.asarray(x.gelu().reconstruct())
        sm = np.asarray(x.softmax(axis=-1).reconstruct())
        ln = np.asarray(x.layernorm().reconstruct())
    return g, sm, ln, x_np


def _coalesced_cached_decoder_party():
    from prix.nn.generation import CachedDecoderBlock, KVCache
    from prix.nn.lora import inject_lora

    blk = CachedDecoderBlock(dim=16, n_heads=2, ffn_dim=32)
    blk.encrypt()
    x = prix.array(np.ones((1, 4, 16), dtype=np.float32) * 0.1, src=0)
    y_plain = np.asarray(blk(x, kv_cache=KVCache(1)).reconstruct())
    inject_lora(blk, rank=4, alpha=8.0)
    y_lora = np.asarray(blk(x, kv_cache=KVCache(1)).reconstruct())
    return y_plain, y_lora


class TestAuditOptimizations(unittest.TestCase):
    def test_aes128_fss_prg_default_and_sigma(self):
        from scipy.special import erf

        for mode in ("default", "sigma"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                g, sm, ln, x_np = prix.run(_aes128_fss_party, world_size=2, timeout=300)
            ref_g = 0.5 * x_np * (1.0 + erf(x_np / np.sqrt(2.0)))
            e = np.exp(x_np - x_np.max(axis=-1, keepdims=True))
            ref_sm = e / e.sum(axis=-1, keepdims=True)
            ref_ln = (x_np - x_np.mean(-1, keepdims=True)) / np.sqrt(x_np.var(-1, keepdims=True) + 1e-5)
            np.testing.assert_allclose(g, ref_g, atol=2e-2)
            np.testing.assert_allclose(sm, ref_sm, atol=2e-2)
            np.testing.assert_allclose(ln, ref_ln, atol=3e-2)

    def test_coalesced_cached_decoder_and_lora_fallback(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("default")
            y_plain, y_lora = prix.run(_coalesced_cached_decoder_party, world_size=2, timeout=300)
        np.testing.assert_allclose(y_plain, y_lora, atol=1e-3)

    def test_auto_int8_matmul_gpu_selection(self):
        import unittest.mock as mock
        import prix.provider as provider_mod

        FakeT4 = type("FakeDev", (), {"platform": "gpu", "device_kind": "Tesla T4"})
        FakeA100 = type("FakeDev", (), {"platform": "gpu", "device_kind": "NVIDIA A100-SXM4-40GB"})
        with mock.patch("jax.default_backend", return_value="gpu"):
            with mock.patch("jax.devices", return_value=[FakeT4()]):
                self.assertTrue(provider_mod._use_int8_matmul())
            with mock.patch("jax.devices", return_value=[FakeA100()]):
                self.assertFalse(provider_mod._use_int8_matmul())


#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Tests for PriX's RNS-BFV homomorphic encryption and the hybrid HE-MPC linear
layer.

The security tests cover: client view fully masked, circuit privacy
(re-randomization + flooding), uniform masks, local share conversion, secure
parameters, CSPRNG / no shared seed, real weights, one round trip, and
correctness at realistic magnitudes (d = 768).
"""

import dataclasses
import math
import unittest

import numpy as np

import prix.he as he
from prix.he import bfv

# Small ring for fast functional tests of the arithmetic (explicitly insecure).
TOY = he.BFVParams(
    poly_degree=256, num_primes=6, plain_bits=40, allow_insecure_toy=True
)


def _centered(v, t):
    v = np.asarray(v, dtype=np.int64) & (t - 1)
    return np.where(v >= t // 2, v - t, v)


def _hybrid(params, x, W, weight_bits, x_share_seed=0):
    """Runs client + server directly; returns (x W) centered mod t."""
    t = params.plain_modulus
    rng = np.random.default_rng(x_share_seed)
    x0 = rng.integers(-(2**63), 2**63, size=x.shape, dtype=np.int64)
    x1 = x - x0
    n, d = x.shape
    plan = he.plan_matmul(n, d, W.shape[1], params, weight_bits)
    client = he.BFVLinearClient(params)
    server = he.BFVLinearServer(
        W, params, pk=client.public_key_wire(), weight_bits=weight_bits
    )
    reply, r = server.evaluate(
        client.encrypt_matrix(x0 & (t - 1), plan), x1 & (t - 1), plan
    )
    return _centered(client.decrypt_shares(reply, plan) + r, t), plan


class TestBFVHomomorphicEncryption(unittest.TestCase):
    def test_negacyclic_ntt_roundtrip(self):
        N = 256
        q = he.find_ntt_primes(N, 1)[0]
        ntt = he.NegacyclicNTT(N, q)
        rng = np.random.default_rng(303)
        poly_batch = rng.integers(0, q, size=(16, N), dtype=np.int64)
        np.testing.assert_array_equal(
            ntt.inverse(ntt.forward(poly_batch)), poly_batch
        )

    def test_negacyclic_ntt_poly_mul(self):
        N = 128
        q = he.find_ntt_primes(N, 1)[0]
        ntt = he.NegacyclicNTT(N, q)
        rng = np.random.default_rng(404)
        a = rng.integers(-500, 500, size=N, dtype=np.int64) % q
        b = rng.integers(-500, 500, size=N, dtype=np.int64) % q
        np.testing.assert_array_equal(
            ntt.multiply(a, b), he.poly_mul_mod_ring(a, b, q, N)
        )

    def test_rns_ntt_multi_prime(self):
        N = 64
        primes = he.find_ntt_primes(N, 3)
        ntt = he.RNSNTT(N, primes)
        rng = np.random.default_rng(1)
        a = rng.integers(-1000, 1000, size=N)
        b = rng.integers(-1000, 500, size=N)
        prod = ntt.inverse(
            ntt.mul(ntt.forward(ntt.to_rns(a)), ntt.forward(ntt.to_rns(b)))
        )
        for idx, p in enumerate(primes):
            np.testing.assert_array_equal(
                prod[idx], he.poly_mul_mod_ring(a % p, b % p, p, N)
            )

    def test_rns_ntt_shoup_jax_matches_numpy(self):
        import prix  # noqa: F401 - enables jax_enable_x64

        N = 256
        primes = he.find_ntt_primes(N, 4)
        ntt = he.RNSNTT(N, primes)
        self.assertEqual(ntt.psi_shoup.shape, (4, N))
        self.assertEqual(ntt.psi_inv_shoup.shape, (4, N))
        self.assertEqual(ntt.n_inv_shoup.shape, (4, 1))
        fwd, inv = ntt._jax_fns()
        self.assertIsNotNone(fwd)
        self.assertIsNotNone(inv)
        rng = np.random.default_rng(42)
        for batch in (1, 2, 3, 5):
            rns_batch = np.stack(
                [
                    rng.integers(0, p, size=(batch, N), dtype=np.int64)
                    for p in primes
                ],
                axis=1,
            )
            fwd_np = ntt._forward_np(rns_batch)
            fwd_jax = ntt._run_jax(fwd, rns_batch)
            np.testing.assert_array_equal(fwd_jax, fwd_np)
            inv_np = ntt._inverse_np(fwd_np)
            inv_jax = ntt._run_jax(inv, fwd_jax)
            np.testing.assert_array_equal(inv_jax, inv_np)
            np.testing.assert_array_equal(inv_jax, rns_batch)

    def test_bfv_encryption_decryption(self):
        for params in (TOY, he.BFVParams()):
            ctx = he.BFVContext(params)
            sk, pk = ctx.keygen()
            rng = np.random.default_rng(101)
            m = rng.integers(
                0,
                params.plain_modulus,
                size=(2, params.poly_degree),
                dtype=np.int64,
            )
            c0, seed = ctx.encrypt_symmetric(m, sk)
            c1 = bfv.expand_uniform_rns(seed, c0.shape, ctx.primes)
            np.testing.assert_array_equal(
                ctx.decrypt(he.BFVCiphertext(c0, c1, params), sk), m
            )
            np.testing.assert_array_equal(
                ctx.decrypt(ctx.encrypt_public(m, pk), sk), m
            )

    def test_wire_roundtrip(self):
        ctx = he.BFVContext(TOY)
        sk, pk = ctx.keygen()
        m = np.arange(TOY.poly_degree, dtype=np.int64)[None, :]
        ct = ctx.encrypt_public(m, pk)
        wire = ct.to_wire()
        self.assertEqual(wire[0].dtype, np.uint32)
        np.testing.assert_array_equal(
            ctx.decrypt(he.BFVCiphertext.from_wire(wire, TOY), sk), m
        )

    def test_hybrid_linear_share_conversion(self):
        rng = np.random.default_rng(202)
        W = rng.integers(-25, 25, size=(4, 8), dtype=np.int64)
        x = rng.integers(-100, 100, size=(1, 4), dtype=np.int64)
        y, _ = _hybrid(TOY, x, W, weight_bits=5)
        np.testing.assert_array_equal(y, x @ W)

    def test_cheetah_chunked_packing(self):
        # d = 600 > N = 256 forces several input, row, and column blocks.
        rng = np.random.default_rng(808)
        W = rng.integers(-15, 15, size=(600, 40), dtype=np.int64)
        x = rng.integers(-40, 40, size=(9, 600), dtype=np.int64)
        y, plan = _hybrid(TOY, x, W, weight_bits=4)
        self.assertGreater(plan.n_kc, 1)
        np.testing.assert_array_equal(y, x @ W)

    def test_secure_params_fixed_point(self):
        params = he.BFVParams()
        rng = np.random.default_rng(9)
        f = 16
        xf = rng.uniform(-4, 4, size=(4, 768))
        Wf = rng.uniform(-0.5, 0.5, size=(768, 12))
        x = np.round(xf * 2**f).astype(np.int64)
        W = np.round(Wf * 2**f).astype(np.int64)
        y, _ = _hybrid(params, x, W, weight_bits=f + 4)
        np.testing.assert_array_equal(y, x @ W)
        np.testing.assert_allclose(
            y / 2 ** (2 * f), xf @ Wf, atol=5e-3
        )  # fixed-point rounding

    def test_seal_availability(self):
        self.assertIsInstance(he.is_seal_available(), bool)

    def test_seal_toy_requires_flag(self):
        with self.assertRaises(RuntimeError):
            he.SEALLinearClient(he.SEALParams())

    def test_seal_toy_linear(self):
        if not he.is_seal_available():
            self.skipTest("tenseal not available")
        params = he.SEALParams(
            poly_modulus_degree=4096, plain_modulus=1073750017
        )
        client = he.SEALLinearClient(params, allow_insecure_toy=True)
        server = he.SEALLinearServer(
            np.array([[1, 2], [3, 4], [-1, 0], [2, -1]], dtype=np.int64),
            client.export_public_context(),
            params,
            allow_insecure_toy=True,
        )
        X = np.array([[5, -3, 2, 7], [1, 1, 1, 1]], dtype=np.int64)
        masked, r = server.evaluate_linear(client.encrypt(X))
        t = params.plain_modulus
        rec = (client.decrypt_shares(masked) + r) % t
        rec = np.where(rec > t // 2, rec - t, rec)
        np.testing.assert_array_equal(rec, X @ server.W)

    def test_seal_context_caching(self):
        if not he.is_seal_available():
            self.skipTest("tenseal not available")
        he.clear_seal_cache()
        c1 = he.get_or_create_client(allow_insecure_toy=True)
        c2 = he.get_or_create_client(allow_insecure_toy=True)
        self.assertIs(c1, c2)
        he.clear_seal_cache()
        c3 = he.get_or_create_client(allow_insecure_toy=True)
        self.assertIsNot(c1, c3)
        he.clear_seal_cache()

    def test_he_linear_forward_fallback_and_config(self):
        import prix

        def _worker():
            from prix.config import cfg
            import prix.nn as nn

            cfg.mpc.he_linear = True
            try:
                linear = nn.Linear(4, 8, bias=False)
                linear.make_private()
                x = prix.array(np.ones((2, 4), dtype=np.float32))
                return linear(x).shape
            finally:
                cfg.mpc.he_linear = False

        self.assertEqual(tuple(prix.run(_worker, world_size=1)), (2, 8))

    def test_plain_bits_fit_the_share_lift_comparison(self):
        # `_lift_mod_t` compares values in [-t, t): t must fit the
        # comparison's exact range. FSS caps it at fss_bits - 3; the GMW
        # comparison covers the whole ring.
        from prix.config import cfg

        for mode, overrides, limit in (
            ("crypten", {}, 62),  # GMW comparison
            ("sigma", {"mpc.he_linear": True, "mpc.fss_bits": 48}, 45),
            ("sigma", {"mpc.he_linear": True}, 61),  # fss_bits 64
            ("spline", {"mpc.he_linear": True}, 45),  # fss_bits 48
        ):
            with cfg.temp_override({}):
                cfg.set_mode(mode)
                with cfg.temp_override(overrides):
                    self.assertEqual(
                        bfv._lift_plain_bits_limit()[0],
                        limit,
                        (mode, overrides),
                    )
                    self.assertEqual(
                        bfv.resolve_params().plain_bits, min(52, limit)
                    )

    def test_he_linear_2party_distributed(self):
        import jax.numpy as jnp

        import prix
        from prix.config import cfg
        import prix.nn as nn

        W = (np.arange(24, dtype=np.float32).reshape(6, 4) % 5) - 2
        x_plain = np.array([[1.0, 2.0, -1.0, 0.0]], dtype=np.float32)

        def _worker():
            import prix.communicator as comm

            assert comm.get().get_world_size() == 2
            cfg.mpc.he_linear = True
            cfg.mpc.he_backend = "bfv"
            try:
                linear = nn.Linear(4, 6, bias=False)
                linear.weight = jnp.asarray(W)
                linear.make_private(src=1)
                y = linear(prix.array(x_plain, src=0))
                return np.asarray(y.reconstruct())
            finally:
                cfg.mpc.he_linear = False
                cfg.mpc.he_backend = "auto"

        res = prix.run(_worker, world_size=2)
        np.testing.assert_allclose(res, x_plain @ W.T, atol=1e-3)

    def test_he_linear_beaver_mode_large_outputs(self):
        # |y| ~ 2^16.6, above the 2^13 a 46-bit plaintext allows at f = 16.
        # Needs the 52-bit plaintext and a lift comparison that covers it.
        import jax.numpy as jnp

        import prix
        from prix.config import cfg
        import prix.nn as nn

        rng = np.random.default_rng(3)
        W = rng.choice([-63.0, -40.0, 50.0, 63.0], size=(3, 16))
        W[0] = 63.0
        x_plain = np.full((2, 16), 100.0, dtype=np.float32)
        x_plain[1] = -100.0
        expected = x_plain @ W.T
        self.assertGreater(np.abs(expected).max(), 2**16)

        def _worker():
            from prix.he import bfv as _bfv

            cfg.mpc.he_linear = True
            cfg.mpc.he_backend = "bfv"
            try:
                bits = _bfv.resolve_params().plain_bits
                linear = nn.Linear(16, 3, bias=False)
                linear.weight = jnp.asarray(W.astype(np.float32))
                linear.make_private(src=1)
                y = linear(prix.array(x_plain, src=0))
                return bits, np.asarray(y.reconstruct())
            finally:
                cfg.mpc.he_linear = False
                cfg.mpc.he_backend = "auto"

        bits, res = prix.run(_worker, world_size=2, mode="crypten")
        self.assertEqual(bits, 52)
        np.testing.assert_allclose(res, expected, rtol=0, atol=0.05)

    def test_he_linear_seal_backend_rejected(self):
        import prix

        def _worker():
            from prix.config import cfg
            import prix.nn as nn

            cfg.mpc.he_linear = True
            cfg.mpc.he_backend = "seal"
            try:
                linear = nn.Linear(4, 2, bias=False).make_private(src=1)
                try:
                    linear(prix.array(np.ones((1, 4), dtype=np.float32), src=0))
                except ValueError as e:
                    return "insecure" in str(e)
                return False
            finally:
                cfg.mpc.he_linear = False
                cfg.mpc.he_backend = "auto"

        self.assertTrue(prix.run(_worker, world_size=2))

    def test_he_linear_multilayer_fractional_weights(self):
        import jax.numpy as jnp

        import prix
        from prix.config import cfg
        import prix.nn as nn

        W1 = np.array(
            [[0.5, -0.25, 0.75, -0.5], [-0.5, 0.5, 0.25, 0.75]],
            dtype=np.float32,
        )
        W2 = np.array([[0.75, -0.5], [-0.25, 0.5]], dtype=np.float32)
        b2 = np.array([0.125, -1.5], dtype=np.float32)
        x_plain = np.array([[1.5, -2.0, 0.5, 1.0]], dtype=np.float32)
        expected = np.maximum(0.0, x_plain @ W1.T) @ W2.T + b2

        def _worker():
            import prix.communicator as comm

            assert comm.get().get_world_size() == 2
            cfg.mpc.he_linear = True
            try:
                fc1 = nn.Linear(4, 2, bias=False)
                fc1.weight = jnp.asarray(W1)
                fc1.make_private(src=1)
                fc2 = nn.Linear(2, 2, bias=True)
                fc2.weight = jnp.asarray(W2)
                fc2.bias = jnp.asarray(b2)
                fc2.make_private(
                    src=1
                )  # secret-shared bias: both parties must add their share
                h = fc1(prix.array(x_plain, src=0)).relu()
                return np.asarray(fc2(h).reconstruct())
            finally:
                cfg.mpc.he_linear = False

        res = prix.run(_worker, world_size=2)
        np.testing.assert_allclose(res, expected, atol=1e-3)


F = 16


def _crt(residues, primes):
    """Exact CRT of residues (L,) -> integer in [0, q)."""
    q = math.prod(primes)
    x = 0
    for r, p in zip(residues, primes, strict=True):
        qi = q // p
        x += int(r) * qi * pow(qi, -1, p)
    return x % q


def _setup(n, d, m, seed=0, w_scale=0.05, x_scale=2.0, params=None):
    params = params or he.BFVParams()
    rng = np.random.default_rng(seed)
    x = rng.normal(0, x_scale, size=(n, d))
    W = rng.normal(0, w_scale, size=(d, m))
    xe = np.round(x * 2**F).astype(np.int64)
    We = np.round(W * 2**F).astype(np.int64)
    x0 = rng.integers(-(2**63), 2**63, size=(n, d), dtype=np.int64)
    x1 = xe - x0  # wraps mod 2^64
    t = params.plain_modulus
    plan = he.plan_matmul(n, d, m, params, F + 4)
    client = he.BFVLinearClient(params)
    server = he.BFVLinearServer(
        We, params, pk=client.public_key_wire(), weight_bits=F + 4
    )
    return params, plan, client, server, xe, We, x0 & (t - 1), x1 & (t - 1)


class TestHESecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n, cls.d, cls.m = 3, 768, 24
        (
            cls.params,
            cls.plan,
            cls.client,
            cls.server,
            cls.xe,
            cls.We,
            cls.x0,
            cls.x1,
        ) = _setup(cls.n, cls.d, cls.m)
        cls.query = cls.client.encrypt_matrix(cls.x0, cls.plan)
        cls.reply, cls.r = cls.server.evaluate(cls.query, cls.x1, cls.plan)

    # --- correctness --------------------------------------------------------
    def test_correct_against_plaintext_d768(self):
        t = self.params.plain_modulus
        a = self.client.decrypt_shares(self.reply, self.plan)
        np.testing.assert_array_equal(
            _centered(a + self.r, t), self.xe @ self.We
        )

    def test_correct_large_magnitudes_and_weight_bound(self):
        # |W| <= 16 (f=16) and |x| ~ 8: |y| ~ 2^4 * 2^3 * 768 * 2^32
        params = he.BFVParams(plain_bits=59)
        rng = np.random.default_rng(7)
        d, m, n = 768, 8, 2
        W = rng.uniform(-15.99, 15.99, size=(d, m))
        x = rng.uniform(-8, 8, size=(n, d))
        We = np.round(W * 2**F).astype(np.int64)
        xe = np.round(x * 2**F).astype(np.int64)
        t = params.plain_modulus
        plan = he.plan_matmul(n, d, m, params, F + 4)
        cl = he.BFVLinearClient(params)
        sv = he.BFVLinearServer(
            We, params, pk=cl.public_key_wire(), weight_bits=F + 4
        )
        x0 = rng.integers(-(2**63), 2**63, size=(n, d), dtype=np.int64)
        reply, r = sv.evaluate(
            cl.encrypt_matrix(x0 & (t - 1), plan), (xe - x0) & (t - 1), plan
        )
        a = cl.decrypt_shares(reply, plan)
        np.testing.assert_array_equal(_centered(a + r, t), xe @ We)

    def test_weight_bound_enforced(self):
        with self.assertRaises(ValueError):
            he.BFVLinearServer(
                np.array([[1 << 20]]), self.params, weight_bits=20
            )

    # --- client view --------------------------------------------------------
    def test_client_view_has_no_unmasked_coefficient(self):
        """Every decrypted coefficient differs from the unmasked product."""
        t = self.params.plain_modulus
        p = self.plan
        full = self.client.decrypt_full(
            self.reply
        )  # (n_rb, n_jb, N): the client's whole view
        # Unmasked plaintext: (x0_poly * w_poly) mod (X^N + 1)
        # reduced mod t. |coefficients| < 2^45 * 2^20 * N * n_kc << q, so RNS
        # NTT product + CRT is exact.
        ctx = self.client.ctx
        primes = list(self.params.primes)
        q = self.params.coeff_modulus
        xin = ctx.ntt.forward(ctx.ntt.to_rns(bfv.pack_inputs(self.x0, p)))
        wp = ctx.ntt.forward(ctx.ntt.to_rns(bfv.pack_weights(self.We, p)))
        N = p.N
        unmasked = np.zeros((p.n_rb, p.n_jb, N), dtype=object)
        for rb in range(p.n_rb):
            for jb in range(p.n_jb):
                acc = np.zeros((ctx.L, N), dtype=np.int64)
                for kc in range(p.n_kc):
                    acc = (
                        acc + ctx.ntt.mul(xin[rb, kc], wp[kc, jb])
                    ) % ctx._q_col
                acc = ctx.ntt.inverse(acc)
                for k in range(N):
                    v = _crt(acc[:, k], primes)
                    unmasked[rb, jb, k] = (v - q if v > q // 2 else v) % t
        # sanity: the unmasked target coefficients really are x0 W (mod t)
        np.testing.assert_array_equal(
            np.asarray(bfv.extract_targets(unmasked, p), dtype=np.int64) % t,
            (self.x0.astype(np.uint64) @ self.We.astype(np.uint64)).astype(
                np.int64
            )
            & (t - 1),
        )
        equal = np.asarray(full, dtype=object) == unmasked
        self.assertEqual(
            int(np.sum(equal)), 0, "some returned coefficient is unmasked"
        )
        # View looks uniform over Z_t: each top 4 bits is ~ Bernoulli(1/2).
        for b in range(1, 5):
            frac = np.mean((full >> (self.params.plain_bits - b)) & 1)
            self.assertLess(abs(frac - 0.5), 0.02)

    def test_fresh_masks_per_evaluation(self):
        reply2, r2 = self.server.evaluate(self.query, self.x1, self.plan)
        f1 = self.client.decrypt_full(self.reply)
        f2 = self.client.decrypt_full(reply2)
        self.assertLess(np.mean(f1 == f2), 1e-3)
        self.assertLess(np.mean(self.r == r2), 1e-3)

    def test_c1_rerandomized(self):
        """c1 of the reply is not c1_in * w (which would leak w)."""
        ctx = self.client.ctx
        p = self.plan
        c1_in = bfv.expand_uniform_rns(
            self.query["c1_seed"], self.query["c0"].shape, ctx.primes
        )
        Wn = ctx.ntt.forward(ctx.ntt.to_rns(bfv.pack_weights(self.We, p)))
        X1 = ctx.ntt.forward(c1_in)
        prod = np.zeros((p.n_rb, p.n_jb, ctx.L, ctx.N), dtype=np.int64)
        for kc in range(p.n_kc):
            prod = (
                prod + ctx.ntt.mul(X1[:, kc, None], Wn[None, kc])
            ) % ctx._q_col
        prod = ctx.ntt.inverse(prod)
        self.assertLess(
            np.mean(prod == np.asarray(self.reply["c1"], dtype=np.int64)), 1e-3
        )

    def test_flooding_noise_size(self):
        """Decryption noise is flooded (~2^fb) but stays below q / (2t)."""
        ctx = self.client.ctx
        primes = list(self.params.primes)
        q, t = self.params.coeff_modulus, self.params.plain_modulus
        c0 = np.asarray(self.reply["c0"], dtype=np.int64)
        c1 = np.asarray(self.reply["c1"], dtype=np.int64)
        ph = ctx.phase(c0, c1, self.client.sk)
        dec = ctx.decode_phase(ph)
        noises = []
        for k in range(64):
            res = ph[0, 0, :, k]
            phase = _crt(res, primes)
            m = int(dec[0, 0, k])
            v = (phase - (q * m + t // 2) // t) % q
            if v > q // 2:
                v -= q
            noises.append(abs(v))
        fb = he.flood_log_bound(self.params, self.plan, F + 4)
        self.assertGreater(max(noises), 2 ** (fb - 2))
        self.assertLess(max(noises), q // (2 * t))
        honest = he.honest_noise_bound(self.plan, F + 4)
        self.assertGreaterEqual(fb - math.log2(honest), 80)

    # --- masks and conversion -------------------------------------------------
    def test_server_masks_uniform_over_zt(self):
        t = self.params.plain_modulus
        r = np.concatenate(
            [
                self.server.evaluate(self.query, self.x1, self.plan)[1].ravel()
                for _ in range(4)
            ]
        )
        self.assertTrue(np.all((r >= 0) & (r < t)))
        # A [-t/4, t/4) mask would not produce values in (t/4, 3t/4) mod t.
        self.assertGreater(np.mean((r > t // 4) & (r < 3 * t // 4)), 0.3)
        self.assertLess(abs(np.mean(r / t) - 0.5), 0.1)

    def test_query_carries_only_ciphertext(self):
        """Server receives only the RLWE ciphertext derived from x (no u_0)."""
        q2 = self.client.encrypt_matrix(self.x0, self.plan)
        self.assertEqual(set(q2.keys()), {"c0", "c1_seed", "shape"})
        self.assertLess(
            np.mean(q2["c0"] == self.query["c0"]), 1e-3
        )  # randomized encryption

    # --- parameters and randomness ------------------------------------------
    def test_default_parameters_are_128bit(self):
        p = he.BFVParams()
        self.assertGreaterEqual(p.poly_degree, 8192)
        self.assertTrue(p.is_secure)
        self.assertLessEqual(
            p.log_q, bfv.HE_STANDARD_MAX_LOGQ_128[p.poly_degree]
        )
        self.assertGreaterEqual(p.flood_bits, 40)
        with self.assertRaises(ValueError):
            he.BFVParams(poly_degree=4096)  # log q ~ 186 > 109
        with self.assertRaises(ValueError):
            he.BFVParams(poly_degree=1024, num_primes=1)
        with self.assertRaises(ValueError):
            he.BFVParams(flood_bits=12)
        he.BFVParams(
            poly_degree=256, allow_insecure_toy=True
        )  # explicit toy flag only

    def test_config_poly_degree_is_upgraded(self):
        import warnings

        from prix.config import (
            cfg,  # no prix.init(): a parent-process comm leaks into prix.run
        )

        old = cfg.mpc.get("he_poly_degree", None)
        cfg.mpc.he_poly_degree = 1024
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = he.resolve_params()
        finally:
            cfg.mpc.he_poly_degree = old
        self.assertEqual(p.poly_degree, 8192)
        self.assertTrue(p.is_secure)

    def test_noise_is_cbd_and_secret_ternary(self):
        rs = he.RandomSource()
        e = rs.cbd((200000,))
        self.assertLessEqual(int(np.max(np.abs(e))), bfv.CBD_ETA)
        self.assertAlmostEqual(
            float(np.std(e)), math.sqrt(bfv.CBD_ETA / 2), delta=0.05
        )
        s = rs.ternary((90000,))
        self.assertEqual(set(np.unique(s).tolist()), {-1, 0, 1})

    def test_no_shared_seed(self):
        field_names = {f.name for f in dataclasses.fields(he.BFVParams)}
        self.assertNotIn("seed", field_names)
        self.assertNotIn(
            "seed", {f.name for f in dataclasses.fields(he.SEALParams)}
        )
        a, b = he.BFVLinearClient(self.params), he.BFVLinearClient(self.params)
        self.assertFalse(np.array_equal(a.sk, b.sk))
        # Even with the same explicit test seed, streams are domain-separated.
        c = he.RandomSource(123, "client").bytes(32)
        s = he.RandomSource(123, "server").bytes(32)
        self.assertNotEqual(c, s)
        self.assertEqual(c, he.RandomSource(123, "client").bytes(32))

    def test_seal_toy_is_gated(self):
        with self.assertRaises(RuntimeError):
            he.SEALLinearClient()
        with self.assertRaises(RuntimeError):
            he.SEALLinearServer(np.eye(2, dtype=np.int64), b"")

    # --- packing ------------------------------------------------------------
    def test_packing_targets_unique_and_not_wrapped(self):
        for n, d, m in [
            (1, 768, 3072),
            (128, 768, 768),
            (7, 100, 33),
            (4, 20000, 4),
        ]:
            plan = he.plan_matmul(n, d, m, self.params, F + 4)
            idx = plan.target_index()
            self.assertEqual(len(np.unique(idx)), idx.size)
            self.assertLessEqual(plan.n_r * plan.d_c * plan.m_c, plan.N)
            self.assertTrue(
                np.all(idx >= plan.d_c - 1) and np.all(idx < plan.N)
            )
            self.assertTrue(bfv.plan_is_feasible(self.params, plan, F + 4))


def _worker_he_linear_fss_deferred():
    import jax.numpy as jnp

    import prix
    from prix.config import cfg
    import prix.nn as nn

    rng = np.random.default_rng(13)
    x_np = rng.normal(0, 0.4, size=(2, 8)).astype(np.float32)
    u_np = rng.normal(0, 0.3, size=(8, 8)).astype(np.float32)
    w1_np = rng.normal(0, 0.25, size=(8, 8)).astype(np.float32)
    b1_np = rng.normal(0, 0.05, size=(8,)).astype(np.float32)
    w2_np = rng.normal(0, 0.25, size=(4, 8)).astype(np.float32)
    b2_np = rng.normal(0, 0.05, size=(4,)).astype(np.float32)

    prev_trunc_pr = cfg.encoder.trunc_pr
    prev_matmul_defer = cfg.encoder.matmul_defer_shift
    cfg.mpc.he_linear = True
    cfg.mpc.he_backend = "bfv"
    cfg.encoder.trunc_pr = "egk"
    cfg.encoder.matmul_defer_shift = True
    try:
        fc1 = nn.Linear(8, 8)
        fc1.weight = jnp.asarray(w1_np)
        fc1.bias = jnp.asarray(b1_np)
        fc1.make_private(src=1)

        fc2 = nn.Linear(8, 4)
        fc2.weight = jnp.asarray(w2_np)
        fc2.bias = jnp.asarray(b2_np)
        fc2.make_private(src=1)

        z = prix.array(x_np, src=0) @ prix.array(u_np, src=0)
        assert z.precision == 32
        h1 = fc1(z)
        assert h1.precision == 16
        a1 = h1.gelu()
        assert a1.precision == 24
        y = fc2(a1)
        assert y.precision == 16
        return (
            np.asarray(y.reconstruct()),
            x_np,
            u_np,
            w1_np,
            b1_np,
            w2_np,
            b2_np,
        )
    finally:
        cfg.mpc.he_linear = False
        cfg.mpc.he_backend = "auto"
        cfg.encoder.trunc_pr = prev_trunc_pr
        cfg.encoder.matmul_defer_shift = prev_matmul_defer


class TestHESecurityDistributed(unittest.TestCase):
    def test_linear_uses_real_weights_one_round_trip(self):
        import jax.numpy as jnp

        import prix
        from prix.config import cfg
        import prix.nn as nn

        rng = np.random.default_rng(11)
        D, M = 768, 16
        W = rng.normal(0, 0.05, size=(M, D)).astype(np.float32)
        bvec = rng.normal(0, 0.1, size=(M,)).astype(np.float32)
        X = rng.normal(0, 1.0, size=(2, 3, D)).astype(np.float32)

        def _worker():
            import prix.communicator as comm

            assert comm.get().get_world_size() == 2
            cfg.mpc.he_linear = True
            try:
                lin = nn.Linear(D, M, bias=True)
                assert not hasattr(lin, "_plaintext_weight")
                lin.weight = jnp.asarray(
                    W
                )  # e.g. loaded weights; init weights must NOT be used
                lin.bias = jnp.asarray(bvec)
                lin.make_private(src=1)
                if comm.get().get_rank() == 0:
                    assert (
                        lin.weight._plain_encoded is None
                    )  # the client has no plaintext W
                x = prix.array(X, src=0)
                c = comm.get()
                sends = []
                orig = c.send_obj

                def counting_send(obj, dst, group=None):
                    if dst == 1:
                        # Server; requests to the dealer are not HE traffic.
                        sends.append(dst)
                    return orig(obj, dst, group)

                c.send_obj = counting_send
                y1 = lin(x)
                n_sends_first = len(sends)
                y2 = lin(x)
                n_sends_second = len(sends) - n_sends_first
                c.send_obj = orig
                return (
                    np.asarray(y1.reconstruct()),
                    np.asarray(y2.reconstruct()),
                    n_sends_first,
                    n_sends_second,
                )
            finally:
                cfg.mpc.he_linear = False

        y1, y2, s1, s2 = prix.run(_worker, world_size=2)
        ref = X @ W.T + bvec
        np.testing.assert_allclose(y1, ref, atol=2e-3)
        np.testing.assert_allclose(y2, ref, atol=2e-3)
        self.assertEqual(
            s1, 1
        )  # rank 0 sends exactly one HE message per layer (all rows)
        self.assertEqual(s2, 1)

    def test_client_owned_weights_rejected(self):
        import jax.numpy as jnp

        import prix
        from prix.config import cfg
        import prix.nn as nn

        def _worker():
            import prix.communicator as comm

            assert comm.get().get_world_size() == 2
            cfg.mpc.he_linear = True
            try:
                lin = nn.Linear(8, 4, bias=False)
                lin.weight = jnp.ones((4, 8), dtype=jnp.float32)
                lin.make_private(
                    src=0
                )  # the client would own W: not allowed in HE mode
                x = prix.array(np.ones((1, 8), dtype=np.float32), src=0)
                try:
                    lin(x)
                except RuntimeError as e:
                    return "src=1" in str(e)
                return False
            finally:
                cfg.mpc.he_linear = False

        self.assertTrue(prix.run(_worker, world_size=2))

    def test_lift_mod_t_edges(self):
        import prix

        bits = 45
        t = 1 << bits
        ys = np.array(
            [0, 1, -1, t // 2 - 1, -(t // 2), 12345678901, -98765432101],
            dtype=np.int64,
        )
        rng = np.random.default_rng(5)
        r = rng.integers(0, t, size=ys.shape, dtype=np.int64)
        r[0], r[1] = 0, t - 1
        a = (ys - r) & (t - 1)

        def _worker():
            from prix.array import Array
            import prix.communicator as comm

            assert comm.get().get_world_size() == 2
            rank = comm.get().get_rank()
            x = Array(np.zeros(1, dtype=np.float32), src=0)
            sh = a if rank == 0 else r
            y = bfv._lift_mod_t(sh, rank, bits, x)
            yy = Array.from_shares(y, precision=0)
            return np.asarray(yy.reconstruct()).astype(np.int64)

        out = prix.run(_worker, world_size=2)
        np.testing.assert_array_equal(out, ys)

    def test_he_linear_fss_deferred_inputs(self):
        from scipy.special import erf

        import prix

        got, x_np, u_np, w1_np, b1_np, w2_np, b2_np = prix.run(
            _worker_he_linear_fss_deferred, world_size=2, mode="wave"
        )
        z = x_np @ u_np
        h1 = z @ w1_np.T + b1_np
        a1 = 0.5 * h1 * (1.0 + erf(h1 / np.sqrt(2.0)))
        ref = a1 @ w2_np.T + b2_np
        np.testing.assert_allclose(got, ref, atol=2e-2)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Tests for PriX's RNS-BFV homomorphic encryption and the hybrid HE-MPC linear layer.

Security / leakage regression tests live in tests/test_audit_2027_he.py.
"""

import unittest

import numpy as np

import prix.he as he
from prix.he import bfv

# Small ring for fast functional tests of the arithmetic (explicitly insecure).
TOY = he.BFVParams(poly_degree=256, num_primes=6, plain_bits=40, allow_insecure_toy=True)


def _centered(v, t):
    v = np.asarray(v, dtype=np.int64) & (t - 1)
    return np.where(v >= t // 2, v - t, v)


def _hybrid(params, x, W, weight_bits, x_share_seed=0):
    """Runs client + server directly; returns the reconstructed (x W) centered mod t."""
    t = params.plain_modulus
    rng = np.random.default_rng(x_share_seed)
    x0 = rng.integers(-(2**63), 2**63, size=x.shape, dtype=np.int64)
    x1 = x - x0
    n, d = x.shape
    plan = he.plan_matmul(n, d, W.shape[1], params, weight_bits)
    client = he.BFVLinearClient(params)
    server = he.BFVLinearServer(W, params, pk=client.public_key_wire(), weight_bits=weight_bits)
    reply, r = server.evaluate(client.encrypt_matrix(x0 & (t - 1), plan), x1 & (t - 1), plan)
    return _centered(client.decrypt_shares(reply, plan) + r, t), plan


class TestBFVHomomorphicEncryption(unittest.TestCase):
    def test_negacyclic_ntt_roundtrip(self):
        N = 256
        q = he.find_ntt_primes(N, 1)[0]
        ntt = he.NegacyclicNTT(N, q)
        rng = np.random.default_rng(303)
        poly_batch = rng.integers(0, q, size=(16, N), dtype=np.int64)
        np.testing.assert_array_equal(ntt.inverse(ntt.forward(poly_batch)), poly_batch)

    def test_negacyclic_ntt_poly_mul(self):
        N = 128
        q = he.find_ntt_primes(N, 1)[0]
        ntt = he.NegacyclicNTT(N, q)
        rng = np.random.default_rng(404)
        a = rng.integers(-500, 500, size=N, dtype=np.int64) % q
        b = rng.integers(-500, 500, size=N, dtype=np.int64) % q
        np.testing.assert_array_equal(ntt.multiply(a, b), he.poly_mul_mod_ring(a, b, q, N))

    def test_rns_ntt_multi_prime(self):
        N = 64
        primes = he.find_ntt_primes(N, 3)
        ntt = he.RNSNTT(N, primes)
        rng = np.random.default_rng(1)
        a = rng.integers(-1000, 1000, size=N)
        b = rng.integers(-1000, 1000, size=N)
        prod = ntt.inverse(ntt.mul(ntt.forward(ntt.to_rns(a)), ntt.forward(ntt.to_rns(b))))
        for l, p in enumerate(primes):
            np.testing.assert_array_equal(prod[l], he.poly_mul_mod_ring(a % p, b % p, p, N))

    def test_bfv_encryption_decryption(self):
        for params in (TOY, he.BFVParams()):
            ctx = he.BFVContext(params)
            sk, pk = ctx.keygen()
            rng = np.random.default_rng(101)
            m = rng.integers(0, params.plain_modulus, size=(2, params.poly_degree), dtype=np.int64)
            c0, seed = ctx.encrypt_symmetric(m, sk)
            c1 = bfv.expand_uniform_rns(seed, c0.shape, ctx.primes)
            np.testing.assert_array_equal(ctx.decrypt(he.BFVCiphertext(c0, c1, params), sk), m)
            np.testing.assert_array_equal(ctx.decrypt(ctx.encrypt_public(m, pk), sk), m)

    def test_wire_roundtrip(self):
        ctx = he.BFVContext(TOY)
        sk, pk = ctx.keygen()
        m = np.arange(TOY.poly_degree, dtype=np.int64)[None, :]
        ct = ctx.encrypt_public(m, pk)
        wire = ct.to_wire()
        self.assertEqual(wire[0].dtype, np.uint32)
        np.testing.assert_array_equal(ctx.decrypt(he.BFVCiphertext.from_wire(wire, TOY), sk), m)

    def test_hybrid_linear_share_conversion(self):
        rng = np.random.default_rng(202)
        W = rng.integers(-25, 25, size=(4, 8), dtype=np.int64)
        x = rng.integers(-100, 100, size=(1, 4), dtype=np.int64)
        y, _ = _hybrid(TOY, x, W, weight_bits=5)
        np.testing.assert_array_equal(y, x @ W)

    def test_cheetah_chunked_packing(self):
        # d = 600 > N = 256 forces several input chunks; several row and column blocks too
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
        np.testing.assert_allclose(y / 2 ** (2 * f), xf @ Wf, atol=5e-3)  # fixed-point rounding

    def test_seal_availability(self):
        self.assertIsInstance(he.is_seal_available(), bool)

    def test_seal_toy_requires_flag(self):
        with self.assertRaises(RuntimeError):
            he.SEALLinearClient(he.SEALParams())

    def test_seal_toy_linear(self):
        if not he.is_seal_available():
            self.skipTest("tenseal not available")
        params = he.SEALParams(poly_modulus_degree=4096, plain_modulus=1073750017)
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
            import prix.nn as nn
            from prix.config import cfg

            cfg.mpc.he_linear = True
            try:
                linear = nn.Linear(4, 8, bias=False)
                linear.encrypt()
                x = prix.array(np.ones((2, 4), dtype=np.float32))
                return linear(x).shape
            finally:
                cfg.mpc.he_linear = False

        self.assertEqual(tuple(prix.run(_worker, world_size=1)), (2, 8))

    def test_he_linear_2party_distributed(self):
        import jax.numpy as jnp
        import prix
        import prix.nn as nn
        from prix.config import cfg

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
                linear.encrypt(src=1)
                y = linear(prix.array(x_plain, src=0))
                return np.asarray(y.get_plain_text())
            finally:
                cfg.mpc.he_linear = False
                cfg.mpc.he_backend = "auto"

        res = prix.run(_worker, world_size=2)
        np.testing.assert_allclose(res, x_plain @ W.T, atol=1e-3)

    def test_he_linear_seal_backend_rejected(self):
        import prix

        def _worker():
            import prix.nn as nn
            from prix.config import cfg

            cfg.mpc.he_linear = True
            cfg.mpc.he_backend = "seal"
            try:
                linear = nn.Linear(4, 2, bias=False).encrypt(src=1)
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
        import prix.nn as nn
        from prix.config import cfg

        W1 = np.array([[0.5, -0.25, 0.75, -0.5], [-0.5, 0.5, 0.25, 0.75]], dtype=np.float32)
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
                fc1.encrypt(src=1)
                fc2 = nn.Linear(2, 2, bias=True)
                fc2.weight = jnp.asarray(W2)
                fc2.bias = jnp.asarray(b2)
                fc2.encrypt(src=1)  # secret-shared bias: both parties must add their share
                h = fc1(prix.array(x_plain, src=0)).relu()
                return np.asarray(fc2(h).get_plain_text())
            finally:
                cfg.mpc.he_linear = False

        res = prix.run(_worker, world_size=2)
        np.testing.assert_allclose(res, expected, atol=1e-3)


if __name__ == "__main__":
    unittest.main()

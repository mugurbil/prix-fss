#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Tests for PriX's BFV Homomorphic Encryption and Hybrid HE-MPC linear layer module.
"""

import unittest
import numpy as np
import prix.he as he


class TestBFVHomomorphicEncryption(unittest.TestCase):
    def test_bfv_encryption_decryption(self):
        params = he.BFVParams(poly_degree=256, plain_modulus=65536, seed=42)
        ctx = he.BFVContext(params)
        sk, pk = ctx.keygen()

        rng = np.random.default_rng(101)
        m = rng.integers(-500, 500, size=params.poly_degree, dtype=np.int64)
        m_ring = m % params.plain_modulus

        ct = ctx.encrypt(m_ring, pk)
        dec = ctx.decrypt(ct, sk)

        np.testing.assert_array_equal(dec, m_ring)

    def test_bfv_plaintext_scalar_multiplication(self):
        params = he.BFVParams(poly_degree=256, plain_modulus=65536, seed=43)
        ctx = he.BFVContext(params)
        sk, pk = ctx.keygen()

        m = np.zeros(params.poly_degree, dtype=np.int64)
        m[0] = 42
        ct = ctx.encrypt(m, pk)

        ct_scaled = ct.mul_plain_scalar(13)
        dec = ctx.decrypt(ct_scaled, sk)

        expected = (42 * 13) % params.plain_modulus
        self.assertEqual(dec[0], expected)

    def test_hybrid_linear_share_conversion(self):
        params = he.BFVParams(poly_degree=256, plain_modulus=65536, seed=44)
        client = he.BFVLinearClient(params)

        D_in, D_out = 4, 8
        rng = np.random.default_rng(202)
        W = rng.integers(-25, 25, size=(D_in, D_out), dtype=np.int64)
        server = he.BFVLinearServer(W, params)

        x = rng.integers(-100, 100, size=D_in, dtype=np.int64)
        expected_y = x @ W

        cts = client.encrypt_vector(x)
        masked_cts, server_shares = server.evaluate_linear(cts)
        client_shares = client.decrypt_shares(masked_cts)

        # Reconstruct shares modulo t:
        reconstructed = (client_shares + server_shares) % params.plain_modulus
        half_t = params.plain_modulus // 2
        reconstructed_centered = np.where(
            reconstructed > half_t, reconstructed - params.plain_modulus, reconstructed
        )

        np.testing.assert_array_equal(reconstructed_centered, expected_y)

    def test_negacyclic_ntt_roundtrip(self):
        N = 256
        q = 1099511799809
        ntt = he.NegacyclicNTT(N, q)
        rng = np.random.default_rng(303)
        poly_batch = rng.integers(0, 10000, size=(16, N), dtype=np.int64)
        transformed = ntt.forward(poly_batch)
        recovered = ntt.inverse(transformed)
        np.testing.assert_array_equal(poly_batch, recovered)

    def test_negacyclic_ntt_poly_mul(self):
        N = 128
        q = 1099511799809
        ntt = he.NegacyclicNTT(N, q)
        rng = np.random.default_rng(404)
        a = rng.integers(-500, 500, size=N, dtype=np.int64) % q
        b = rng.integers(-500, 500, size=N, dtype=np.int64) % q
        prod_ntt = ntt.multiply(a, b)

        # Reference negacyclic convolution
        full = np.convolve(a.astype(object), b.astype(object))
        ref = np.zeros(N, dtype=object)
        ref[:N] = full[:N]
        if len(full) > N:
            ref[:len(full) - N] = (ref[:len(full) - N] - full[N:]) % q
        ref_arr = np.asarray(ref % q, dtype=np.int64)
        np.testing.assert_array_equal(prod_ntt, ref_arr)

    def test_cheetah_coefficient_packing(self):
        params = he.BFVParams(poly_degree=256, plain_modulus=65536, packing="coefficient", seed=505)
        client = he.BFVLinearClient(params)

        D_in, D_out = 32, 16
        rng = np.random.default_rng(606)
        W = rng.integers(-20, 20, size=(D_in, D_out), dtype=np.int64)
        server = he.BFVLinearServer(W, params)

        x = rng.integers(-50, 50, size=D_in, dtype=np.int64)
        expected_y = x @ W

        cts = client.encrypt_vector(x, packing="coefficient")
        # For Din=32 <= N//2 = 128, exactly 1 ciphertext is produced (Cheetah vector packing)
        self.assertEqual(len(cts), 1)

        masked_cts, server_shares = server.evaluate_linear(cts, packing="coefficient")
        self.assertEqual(len(masked_cts), D_out)

        client_shares = client.decrypt_shares(masked_cts, packing="coefficient")
        reconstructed = (client_shares + server_shares) % params.plain_modulus
        half_t = params.plain_modulus // 2
        reconstructed_centered = np.where(
            reconstructed > half_t, reconstructed - params.plain_modulus, reconstructed
        )
        np.testing.assert_array_equal(reconstructed_centered, expected_y)

    def test_cheetah_chunked_packing(self):
        params = he.BFVParams(poly_degree=128, plain_modulus=65536, packing="coefficient", seed=707)
        client = he.BFVLinearClient(params)

        # Din = 150 > N//2 = 64 (requires ceil(150 / 64) = 3 chunks)
        D_in, D_out = 150, 8
        rng = np.random.default_rng(808)
        W = rng.integers(-15, 15, size=(D_in, D_out), dtype=np.int64)
        server = he.BFVLinearServer(W, params)

        x = rng.integers(-40, 40, size=D_in, dtype=np.int64)
        expected_y = x @ W

        cts = client.encrypt_vector(x, packing="coefficient")
        self.assertEqual(len(cts), 3)

        masked_cts, server_shares = server.evaluate_linear(cts, packing="coefficient")
        self.assertEqual(len(masked_cts), D_out)

        client_shares = client.decrypt_shares(masked_cts, packing="coefficient")
        reconstructed = (client_shares + server_shares) % params.plain_modulus
        half_t = params.plain_modulus // 2
        reconstructed_centered = np.where(
            reconstructed > half_t, reconstructed - params.plain_modulus, reconstructed
        )
        np.testing.assert_array_equal(reconstructed_centered, expected_y)

    def test_he_linear_forward_fallback_and_config(self):
        import prix
        import prix.nn as nn
        from prix.config import cfg
        if not prix.is_initialized():
            prix.init()
        cfg.mpc.he_linear = True
        linear = nn.Linear(4, 8, bias=False)
        linear.encrypt()
        x = prix.array(np.ones((2, 4), dtype=np.float32))
        y = linear(x)
        self.assertEqual(y.shape, (2, 8))
        cfg.mpc.he_linear = False

    def test_he_linear_2party_distributed(self):
        import jax.numpy as jnp
        import prix
        import prix.nn as nn
        from prix.config import cfg

        def _worker():
            cfg.mpc.he_linear = True
            linear = nn.Linear(4, 6, bias=False)
            W = (np.arange(24, dtype=np.float32).reshape(6, 4) % 5) - 2
            linear._plaintext_weight = jnp.asarray(W)
            linear.weight = jnp.asarray(W)
            linear.encrypt()

            x_plain = np.array([[1.0, 2.0, -1.0, 0.0]], dtype=np.float32)
            x = prix.array(x_plain, src=0)
            y = linear(x)
            rec = y.reconstruct()
            cfg.mpc.he_linear = False
            return np.asarray(rec)

        res = prix.run(_worker, world_size=2)
        expected = np.array([[1.0, 2.0, -1.0, 0.0]]) @ ((np.arange(24, dtype=np.float32).reshape(6, 4) % 5) - 2).T
        np.testing.assert_allclose(res, expected, atol=1e-3)

    def test_he_linear_2party_distributed_coefficient_packing(self):
        import jax.numpy as jnp
        import prix
        import prix.nn as nn
        from prix.config import cfg

        def _worker():
            cfg.mpc.he_linear = True
            cfg.mpc.he_packing = "coefficient"
            linear = nn.Linear(4, 6, bias=False)
            W = (np.arange(24, dtype=np.float32).reshape(6, 4) % 5) - 2
            linear._plaintext_weight = jnp.asarray(W)
            linear.weight = jnp.asarray(W)
            linear.encrypt()

            x_plain = np.array([[1.0, 2.0, -1.0, 0.0]], dtype=np.float32)
            x = prix.array(x_plain, src=0)
            y = linear(x)
            rec = y.reconstruct()
            cfg.mpc.he_linear = False
            return np.asarray(rec)

        res = prix.run(_worker, world_size=2)
        expected = np.array([[1.0, 2.0, -1.0, 0.0]]) @ ((np.arange(24, dtype=np.float32).reshape(6, 4) % 5) - 2).T
        np.testing.assert_allclose(res, expected, atol=1e-3)


if __name__ == "__main__":
    unittest.main()

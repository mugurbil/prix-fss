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


if __name__ == "__main__":
    unittest.main()

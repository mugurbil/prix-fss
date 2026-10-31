#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Regression tests for the 2027 audit of the hybrid HE linear layer (audit_runtime.md #1-#6,
#17, #18): client view fully masked, circuit privacy (re-randomization + flooding), uniform
masks, local share conversion, secure parameters, CSPRNG / no shared seed, real weights, one
round trip, correctness at realistic magnitudes (d = 768).
"""

import dataclasses
import math
import unittest

import numpy as np

import prix.he as he
from prix.he import bfv

F = 16


def _crt(residues, primes):
    """Exact CRT of residues (L,) -> integer in [0, q)."""
    q = math.prod(primes)
    x = 0
    for r, p in zip(residues, primes):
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
    server = he.BFVLinearServer(We, params, pk=client.public_key_wire(), weight_bits=F + 4)
    return params, plan, client, server, xe, We, x0 & (t - 1), x1 & (t - 1)


def _centered(v, t):
    v = np.asarray(v, dtype=np.int64) & (t - 1)
    return np.where(v >= t // 2, v - t, v)


class TestHEAudit2027(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n, cls.d, cls.m = 3, 768, 24
        (cls.params, cls.plan, cls.client, cls.server, cls.xe, cls.We, cls.x0, cls.x1) = _setup(
            cls.n, cls.d, cls.m
        )
        cls.query = cls.client.encrypt_matrix(cls.x0, cls.plan)
        cls.reply, cls.r = cls.server.evaluate(cls.query, cls.x1, cls.plan)

    # --- correctness ------------------------------------------------------------------------
    def test_correct_against_plaintext_d768(self):
        t = self.params.plain_modulus
        a = self.client.decrypt_shares(self.reply, self.plan)
        np.testing.assert_array_equal(_centered(a + self.r, t), self.xe @ self.We)

    def test_correct_large_magnitudes_and_weight_bound(self):
        # |W| up to the public bound (16 at f=16) and |x| ~ 8: |y| ~ 2^4 * 2^3 * 768 at scale 2^32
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
        sv = he.BFVLinearServer(We, params, pk=cl.public_key_wire(), weight_bits=F + 4)
        x0 = rng.integers(-(2**63), 2**63, size=(n, d), dtype=np.int64)
        reply, r = sv.evaluate(cl.encrypt_matrix(x0 & (t - 1), plan), (xe - x0) & (t - 1), plan)
        a = cl.decrypt_shares(reply, plan)
        np.testing.assert_array_equal(_centered(a + r, t), xe @ We)

    def test_weight_bound_enforced(self):
        with self.assertRaises(ValueError):
            he.BFVLinearServer(np.array([[1 << 20]]), self.params, weight_bits=20)

    # --- client view (#1) ------------------------------------------------------------------
    def test_client_view_has_no_unmasked_coefficient(self):
        """Every decrypted coefficient differs from the unmasked product polynomial."""
        t = self.params.plain_modulus
        p = self.plan
        full = self.client.decrypt_full(self.reply)  # (n_rb, n_jb, N): the client's whole view
        # unmasked plaintext of the old protocol: (x0_poly * w_poly) mod (X^N + 1), reduced mod t.
        # |coefficients| < 2^45 * 2^20 * N * n_kc << q, so the RNS NTT product + CRT is exact.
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
                    acc = (acc + ctx.ntt.mul(xin[rb, kc], wp[kc, jb])) % ctx._q_col
                acc = ctx.ntt.inverse(acc)
                for k in range(N):
                    v = _crt(acc[:, k], primes)
                    unmasked[rb, jb, k] = (v - q if v > q // 2 else v) % t
        # sanity: the unmasked target coefficients really are x0 W (mod t)
        np.testing.assert_array_equal(
            np.asarray(bfv.extract_targets(unmasked, p), dtype=np.int64) % t,
            (self.x0.astype(np.uint64) @ self.We.astype(np.uint64)).astype(np.int64) & (t - 1),
        )
        equal = np.asarray(full, dtype=object) == unmasked
        self.assertEqual(int(np.sum(equal)), 0, "some returned coefficient is unmasked")
        # and the view looks uniform over Z_t: each of the top 4 bits is ~ Bernoulli(1/2)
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
        """c1 of the reply is not c1_in * w (which would let the client solve for w)."""
        ctx = self.client.ctx
        p = self.plan
        c1_in = bfv.expand_uniform_rns(self.query["c1_seed"], self.query["c0"].shape, ctx.primes)
        Wn = ctx.ntt.forward(ctx.ntt.to_rns(bfv.pack_weights(self.We, p)))
        X1 = ctx.ntt.forward(c1_in)
        prod = np.zeros((p.n_rb, p.n_jb, ctx.L, ctx.N), dtype=np.int64)
        for kc in range(p.n_kc):
            prod = (prod + ctx.ntt.mul(X1[:, kc, None], Wn[None, kc])) % ctx._q_col
        prod = ctx.ntt.inverse(prod)
        self.assertLess(np.mean(prod == np.asarray(self.reply["c1"], dtype=np.int64)), 1e-3)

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

    # --- masks (#3) and conversion (#4) ------------------------------------------------------
    def test_server_masks_uniform_over_Zt(self):
        t = self.params.plain_modulus
        r = np.concatenate([self.server.evaluate(self.query, self.x1, self.plan)[1].ravel() for _ in range(4)])
        self.assertTrue(np.all((r >= 0) & (r < t)))
        # a [-t/4, t/4) mask would never produce values in (t/4, 3t/4) after mod t
        self.assertGreater(np.mean((r > t // 4) & (r < 3 * t // 4)), 0.3)
        self.assertLess(abs(np.mean(r / t) - 0.5), 0.1)

    def test_query_carries_only_ciphertext(self):
        """The server receives nothing derived from x besides the RLWE ciphertext (no u_0)."""
        q2 = self.client.encrypt_matrix(self.x0, self.plan)
        self.assertEqual(set(q2.keys()), {"c0", "c1_seed", "shape"})
        self.assertLess(np.mean(q2["c0"] == self.query["c0"]), 1e-3)  # randomized encryption

    # --- parameters (#5, #17) and randomness (#18) -------------------------------------------
    def test_default_parameters_are_128bit(self):
        p = he.BFVParams()
        self.assertGreaterEqual(p.poly_degree, 8192)
        self.assertTrue(p.is_secure)
        self.assertLessEqual(p.log_q, bfv.HE_STANDARD_MAX_LOGQ_128[p.poly_degree])
        self.assertGreaterEqual(p.flood_bits, 40)
        with self.assertRaises(ValueError):
            he.BFVParams(poly_degree=4096)  # log q ~ 186 > 109
        with self.assertRaises(ValueError):
            he.BFVParams(poly_degree=1024, num_primes=1)
        with self.assertRaises(ValueError):
            he.BFVParams(flood_bits=12)
        he.BFVParams(poly_degree=256, allow_insecure_toy=True)  # explicit toy flag only

    def test_config_poly_degree_is_upgraded(self):
        import warnings

        from prix.config import cfg  # no prix.init(): a parent-process comm leaks into prix.run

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
        self.assertAlmostEqual(float(np.std(e)), math.sqrt(bfv.CBD_ETA / 2), delta=0.05)
        s = rs.ternary((90000,))
        self.assertEqual(set(np.unique(s).tolist()), {-1, 0, 1})

    def test_no_shared_seed(self):
        field_names = {f.name for f in dataclasses.fields(he.BFVParams)}
        self.assertNotIn("seed", field_names)
        self.assertNotIn("seed", {f.name for f in dataclasses.fields(he.SEALParams)})
        a, b = he.BFVLinearClient(self.params), he.BFVLinearClient(self.params)
        self.assertFalse(np.array_equal(a.sk, b.sk))
        # even with the same explicit test seed, client and server streams are domain-separated
        c = he.RandomSource(123, "client").bytes(32)
        s = he.RandomSource(123, "server").bytes(32)
        self.assertNotEqual(c, s)
        self.assertEqual(c, he.RandomSource(123, "client").bytes(32))

    def test_seal_toy_is_gated(self):
        with self.assertRaises(RuntimeError):
            he.SEALLinearClient()
        with self.assertRaises(RuntimeError):
            he.SEALLinearServer(np.eye(2, dtype=np.int64), b"")

    # --- packing ---------------------------------------------------------------------------
    def test_packing_targets_unique_and_not_wrapped(self):
        for (n, d, m) in [(1, 768, 3072), (128, 768, 768), (7, 100, 33), (4, 20000, 4)]:
            plan = he.plan_matmul(n, d, m, self.params, F + 4)
            idx = plan.target_index()
            self.assertEqual(len(np.unique(idx)), idx.size)
            self.assertLessEqual(plan.n_r * plan.d_c * plan.m_c, plan.N)
            self.assertTrue(np.all(idx >= plan.d_c - 1) and np.all(idx < plan.N))
            self.assertTrue(bfv.plan_is_feasible(self.params, plan, F + 4))


class TestHEAudit2027Distributed(unittest.TestCase):
    def test_linear_uses_real_weights_one_round_trip(self):
        import jax.numpy as jnp

        import prix
        import prix.nn as nn
        from prix.config import cfg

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
                lin.weight = jnp.asarray(W)  # e.g. loaded weights; init weights must NOT be used
                lin.bias = jnp.asarray(bvec)
                lin.encrypt(src=1)
                if comm.get().get_rank() == 0:
                    assert lin.weight._plain_encoded is None  # the client has no plaintext W
                x = prix.array(X, src=0)
                c = comm.get()
                sends = []
                orig = c.send_obj

                def counting_send(obj, dst, group=None):
                    if dst == 1:  # the server; requests to the TTP (the default dealer) are not HE traffic
                        sends.append(dst)
                    return orig(obj, dst, group)

                c.send_obj = counting_send
                y1 = lin(x)
                n_sends_first = len(sends)
                y2 = lin(x)
                n_sends_second = len(sends) - n_sends_first
                c.send_obj = orig
                return (
                    np.asarray(y1.get_plain_text()),
                    np.asarray(y2.get_plain_text()),
                    n_sends_first,
                    n_sends_second,
                )
            finally:
                cfg.mpc.he_linear = False

        y1, y2, s1, s2 = prix.run(_worker, world_size=2)
        ref = X @ W.T + bvec
        np.testing.assert_allclose(y1, ref, atol=2e-3)
        np.testing.assert_allclose(y2, ref, atol=2e-3)
        self.assertEqual(s1, 1)  # rank 0 sends exactly one HE message per layer (all rows)
        self.assertEqual(s2, 1)

    def test_client_owned_weights_rejected(self):
        import jax.numpy as jnp

        import prix
        import prix.nn as nn
        from prix.config import cfg

        def _worker():
            import prix.communicator as comm

            assert comm.get().get_world_size() == 2
            cfg.mpc.he_linear = True
            try:
                lin = nn.Linear(8, 4, bias=False)
                lin.weight = jnp.ones((4, 8), dtype=jnp.float32)
                lin.encrypt(src=0)  # the client would own W: not allowed in HE mode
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
        ys = np.array([0, 1, -1, t // 2 - 1, -(t // 2), 12345678901, -98765432101], dtype=np.int64)
        rng = np.random.default_rng(5)
        r = rng.integers(0, t, size=ys.shape, dtype=np.int64)
        r[0], r[1] = 0, t - 1
        a = (ys - r) & (t - 1)

        def _worker():
            import prix.communicator as comm
            from prix.array import Array

            assert comm.get().get_world_size() == 2
            rank = comm.get().get_rank()
            x = Array(np.zeros(1, dtype=np.float32), src=0)
            sh = a if rank == 0 else r
            y = bfv._lift_mod_t(sh, rank, bits, x)
            yy = Array.from_shares(y, precision=0)
            return np.asarray(yy.get_plain_text()).astype(np.int64)

        out = prix.run(_worker, world_size=2)
        np.testing.assert_array_equal(out, ys)


if __name__ == "__main__":
    unittest.main()

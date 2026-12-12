#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for FSS LUT, DMPF gate, and LayerNorm/Softmax/Attention protocols."""

import math
import os
import sys
import unittest

import numpy as np
from scipy.special import erf

import prix
from prix.dealer import get_preproc_stats
from prix.dealer import reset_preproc_stats


def _fss_fusefss_party():
    """Worker evaluating fusefss DMPF gates."""
    c = prix.comm.get()
    x_np = np.linspace(-3.5, 3.5, 256, dtype=np.float32)
    x_pos_np = np.linspace(0.0, 10.0, 256, dtype=np.float32)
    w_np = (np.ones((256, 128), dtype=np.float32) * 0.01).astype(np.float32)
    s_np = (np.random.RandomState(7).randn(4, 128) * 0.05).astype(np.float32)

    x = prix.array(x_np, src=0)
    x_neg = -prix.array(x_pos_np, src=0)
    s = prix.array(s_np, src=0)

    res = {}
    for name, arg, op_fn in [
        ("gelu", x, lambda a: a.gelu()),
        ("silu", x, lambda a: a.silu()),
        ("sigmoid", x, lambda a: a.sigmoid()),
        ("tanh", x, lambda a: a.tanh()),
        ("erf", x, lambda a: a.erf()),
        ("exp", x_neg, lambda a: a.exp()),
    ]:
        c.set_verbosity(True)
        c.reset_communication_stats()
        y = op_fn(arg)
        rounds = int(c.comm_rounds)
        nbytes = int(c.comm_bytes)
        c.set_verbosity(False)
        prec = int(y.precision)
        res[name] = (rounds, nbytes, prec, np.asarray(y.reconstruct()))

    # (x.gelu() @ w): 2-round gelu + 1-round beaver (deferred 2f matmul) = 3 rds
    x_mat = prix.array(x_np.reshape(2, 128), src=0)
    w = prix.array(w_np[:128, :64], src=1)
    c.set_verbosity(True)
    c.reset_communication_stats()
    prod = x_mat.gelu() @ w
    prod_rounds = int(c.comm_rounds)
    c.set_verbosity(False)
    res["prod"] = (
        prod_rounds,
        int(prod.precision),
        np.asarray(prod.reconstruct()),
    )

    # Softmax on (4, 128)
    c.set_verbosity(True)
    c.reset_communication_stats()
    sm = s.softmax(dim=-1)
    sm_rounds = int(c.comm_rounds)
    c.set_verbosity(False)
    res["softmax"] = (sm_rounds, np.asarray(sm.reconstruct()))

    res["x_np"] = x_np
    res["x_pos_np"] = x_pos_np
    res["s_np"] = s_np
    return res


def _replay_step_party(mode):
    """Worker testing record and replay on mode."""
    import prix.dealer as pp

    x_np = np.linspace(-2.0, 2.0, 32, dtype=np.float32)
    v_np = np.array([0.25, 1.0, 4.0, 16.0], dtype=np.float32)
    s_np = np.zeros((2, 16), dtype=np.float32)
    w_np = np.ones((32, 16), dtype=np.float32) * 0.05

    def step():
        x = prix.array(x_np, src=0)
        v = prix.array(v_np, src=0)
        s = prix.array(s_np, src=0)
        out = {
            "gelu": x.gelu().reconstruct(),
            "inv_sqrt": v.inv_sqrt().reconstruct(),
            "softmax": s.softmax(dim=-1).reconstruct(),
        }
        if mode == "fusefss":
            w = prix.array(w_np, src=1)
            out["prod"] = (x @ w).reconstruct()
        return out

    calls = {"online_gen": 0}
    orig_next = prix.generators.get("global").next_offset

    def spy_next(*a, **k):
        calls["online_gen"] += 1
        return orig_next(*a, **k)

    pre = pp.record(step)
    prix.generators.get("global").next_offset = spy_next
    try:
        with pp.replay(pre):
            replayed_out = step()
    finally:
        prix.generators.get("global").next_offset = orig_next

    return {
        "n_requests": pre.n_requests,
        "left": len(pre),
        "online_gen": calls["online_gen"],
        "out": {k: np.asarray(v) for k, v in replayed_out.items()},
        "rec": {k: np.asarray(v) for k, v in pre.result.items()},
    }


def _trace_step_party():
    """Step function for dealer tracing."""
    x = prix.array(np.linspace(-2.0, 2.0, 32, dtype=np.float32), src=0)
    v = prix.array(np.array([0.25, 1.0, 4.0, 16.0], dtype=np.float32), src=0)
    return {
        "gelu": x.gelu().reconstruct(),
        "inv_sqrt": v.inv_sqrt().reconstruct(),
    }


def _dealer_client_party(n):
    """Worker testing offline dealer serving bundles."""
    import prix.dealer as dealer

    setup = dealer.receive_setup()
    dealer.bind_setup(setup)
    outs = []
    for _ in range(n):
        bundle = dealer.receive()
        pre = dealer.prepare(bundle)
        with dealer.replay(pre):
            outs.append(_trace_step_party())
    return outs


def _baseline_party():
    """Worker checking wave and fusefss baseline rounds and bytes."""
    c = prix.comm.get()
    x_np = np.linspace(-3.0, 3.0, 256, dtype=np.float32)
    x = prix.array(x_np, src=0)
    c.set_verbosity(True)
    c.reset_communication_stats()
    y = x.gelu()
    rounds = int(c.comm_rounds)
    nbytes = int(c.comm_bytes)
    c.set_verbosity(False)
    return rounds, nbytes, np.asarray(y.reconstruct())


def _deferred_overflow_party():
    """Worker testing square, double-deferred mul/div, and layernorm."""
    c = prix.comm.get()
    v_np = np.array([1.0, 4.0], dtype=np.float32)
    a_np = np.array([2.0, 6.0], dtype=np.float32)
    b_np = np.array([2.0, 2.5], dtype=np.float32)
    x_ln_np = np.array(
        [[1.0, 2.0, 3.0, 4.0], [-2.0, 0.5, 1.5, 3.0]], dtype=np.float32
    )

    v = prix.array(v_np, src=0)
    a = prix.array(a_np, src=0)
    b = prix.array(b_np, src=0)
    x_ln = prix.array(x_ln_np, src=0)

    inv_sq = v.inv_sqrt().square()
    gelu_sq = a.gelu().square()
    inv_mul_gelu = v.inv_sqrt() * b.gelu()
    gelu_mul_silu = a.gelu() * b.silu()
    gelu_div_v = a.gelu() / v

    c.set_verbosity(True)
    c.reset_communication_stats()
    ln_out = x_ln.layernorm()
    ln_rounds = int(c.comm_rounds)
    c.set_verbosity(False)

    return {
        "inv_sq": (int(inv_sq.precision), np.asarray(inv_sq.reconstruct())),
        "gelu_sq": (int(gelu_sq.precision), np.asarray(gelu_sq.reconstruct())),
        "inv_mul_gelu": (
            int(inv_mul_gelu.precision),
            np.asarray(inv_mul_gelu.reconstruct()),
        ),
        "gelu_mul_silu": (
            int(gelu_mul_silu.precision),
            np.asarray(gelu_mul_silu.reconstruct()),
        ),
        "gelu_div_v": (
            int(gelu_div_v.precision),
            np.asarray(gelu_div_v.reconstruct()),
        ),
        "ln": (
            ln_rounds,
            int(ln_out.precision),
            np.asarray(ln_out.reconstruct()),
        ),
    }


def _chacha_inv_sqrt_party():
    """Worker evaluating ChaCha12 wave inv_sqrt across 4 range windows."""
    c = prix.comm.get()
    v_np = np.array([0.02, 0.25, 1.0, 16.0, 500.0, 10000.0], dtype=np.float32)
    v = prix.array(v_np, src=0)
    c.set_verbosity(True)
    c.reset_communication_stats()
    reset_preproc_stats()
    y = v.inv_sqrt()
    rounds = int(c.comm_rounds)
    comm_bytes = int(c.comm_bytes)
    c.set_verbosity(False)
    key_bytes_l128 = int(get_preproc_stats()["bytes_l128"])
    return rounds, comm_bytes, key_bytes_l128, np.asarray(y.reconstruct())


def _fusefss_power_party(v_np, s_np):
    """Worker evaluating fusefss's reciprocal, inv_sqrt and softmax."""
    c = prix.comm.get()
    res = {}
    for name, arr, fn in [
        ("reciprocal", v_np, lambda a: a.reciprocal()),
        ("inv_sqrt", v_np, lambda a: a.inv_sqrt()),
        ("softmax", s_np, lambda a: a.softmax(dim=-1)),
    ]:
        a = prix.array(arr, src=0)
        c.set_verbosity(True)
        c.reset_communication_stats()
        y = fn(a)
        rounds, nbytes = int(c.comm_rounds), int(c.comm_bytes)
        c.set_verbosity(False)
        res[name] = (
            rounds,
            nbytes,
            int(y.precision),
            np.asarray(y.reconstruct()),
        )
    return res


def _empty_fusefss_2f_party():
    """Check empty 2f matmul input and wide reciprocal under fusefss."""
    from prix.nn.moe import _reciprocal_upto

    a_empty = prix.array(np.zeros((0, 4), dtype=np.float32), src=0)
    a_one = prix.array(np.ones((1, 4), dtype=np.float32), src=0)
    b = prix.array(np.ones((4, 2), dtype=np.float32), src=1)
    z_empty = a_empty @ b
    z_one = a_one @ b
    x_wide = prix.array(np.array([4.0, 100.0], dtype=np.float32), src=0)
    rec_wide = np.asarray(_reciprocal_upto(x_wide, 128.0).reconstruct())
    return (
        int(z_empty.precision),
        int(z_empty.gelu().precision),
        int(z_one.gelu().precision),
        rec_wide,
    )


def _fss_max_party(a_np, b_np):
    """Worker evaluating fss_max_pairwise."""
    c = prix.comm.get()
    a = prix.array(a_np, src=0)
    b = prix.array(b_np, src=1)
    c.set_verbosity(True)
    c.reset_communication_stats()
    y_max = prix.fss.fss_max_pairwise(a, b)
    max_rounds, max_bytes = int(c.comm_rounds), int(c.comm_bytes)
    c.set_verbosity(False)
    return max_rounds, max_bytes, np.asarray(y_max.reconstruct())


def _sigma_ars_e2e_party():
    """Worker exercising sigma_ars_trunc and batch_trunc under spline."""
    c = prix.comm.get()
    x1_np = np.linspace(-6.0, 6.0, 128, dtype=np.float32)
    x2_np = np.linspace(-3.0, 3.0, 64, dtype=np.float32)
    p1 = prix.array(x1_np * x1_np, src=0, precision=32)
    p2 = prix.array(x2_np * x2_np, src=1, precision=32)

    c.set_verbosity(True)
    c.reset_communication_stats()
    b1 = prix.batch_trunc([(p1, 16)])[0]
    b1_rounds, b1_bytes = int(c.comm_rounds), int(c.comm_bytes)
    c.reset_communication_stats()
    b2_0, b2_1 = prix.batch_trunc([(p1, 16), (p2, 12)])
    b2_rounds, b2_bytes = int(c.comm_rounds), int(c.comm_bytes)
    c.set_verbosity(False)

    y_rn = prix.fss.sigma_ars_trunc(p1, 16, round_nearest=True)
    y_fl = prix.fss.sigma_ars_trunc(p1, 16, round_nearest=False)

    p1_plain = np.asarray(p1.reveal(), dtype=np.int64)
    p2_plain = np.asarray(p2.reveal(), dtype=np.int64)
    return {
        "b1_rounds": b1_rounds,
        "b1_bytes": b1_bytes,
        "b1_prec": int(b1.precision),
        "b1_raw": np.asarray(b1.reveal(), dtype=np.int64),
        "b2_rounds": b2_rounds,
        "b2_bytes": b2_bytes,
        "b2_0_raw": np.asarray(b2_0.reveal(), dtype=np.int64),
        "b2_1_raw": np.asarray(b2_1.reveal(), dtype=np.int64),
        "p1_plain": p1_plain,
        "p2_plain": p2_plain,
        "y_rn_raw": np.asarray(y_rn.reveal(), dtype=np.int64),
        "y_fl_raw": np.asarray(y_fl.reveal(), dtype=np.int64),
    }


class TestDefaultFSSOptimizations(unittest.TestCase):
    """Regression test suite for FSS LUT and DMPF optimizations."""

    def test_fusefss_preset_and_offline_replay(self):
        """Test fusefss DMPF gates and offline preprocessing replay."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fusefss")
            r = prix.run(_fss_fusefss_party, world_size=2, timeout=600)

        # 2 rounds and 4096 bytes (16 B/elem for N=256) at precision 16
        x64 = r["x_np"].astype(np.float64)
        ref_dict = {
            "gelu": 0.5 * x64 * (1.0 + erf(x64 / np.sqrt(2.0))),
            "silu": x64 / (1.0 + np.exp(-x64)),
            "sigmoid": 1.0 / (1.0 + np.exp(-x64)),
            "tanh": np.tanh(x64),
            "erf": erf(x64),
        }
        for name, ref in ref_dict.items():
            rounds, nbytes, prec, got = r[name]
            self.assertEqual(rounds, 2, f"fusefss/{name}_rounds")
            self.assertEqual(nbytes, 4096, f"fusefss/{name}_bytes")
            self.assertEqual(prec, 16, f"fusefss/{name}_prec")
            np.testing.assert_allclose(
                got, ref, atol=8e-3, err_msg=f"fusefss/{name}"
            )

        # exp in 2 rounds, 4096 bytes
        x_pos64 = r["x_pos_np"].astype(np.float64)
        exp_rounds, exp_bytes, exp_prec, exp_got = r["exp"]
        self.assertEqual(exp_rounds, 2, "fusefss/exp_rounds")
        self.assertEqual(exp_bytes, 4096, "fusefss/exp_bytes")
        self.assertEqual(exp_prec, 16, "fusefss/exp_prec")
        np.testing.assert_allclose(
            exp_got, np.exp(-x_pos64), atol=5e-3, err_msg="fusefss/exp"
        )

        # (x.gelu() @ w): gate 2 rds, product 1 rd and its ARS 1 rd
        prod_rounds, prod_prec, _ = r["prod"]
        self.assertEqual(prod_rounds, 4, "fusefss/prod_rounds")
        self.assertEqual(prod_prec, 16, "fusefss/prod_prec")

        # Softmax on (4, 128) executes in 20 rounds
        sm_rounds, sm_got = r["softmax"]
        self.assertEqual(sm_rounds, 20, "fusefss/sm_rounds")
        s64 = r["s_np"].astype(np.float64)
        sm_ref = np.exp(s64 - s64.max(-1, keepdims=True))
        sm_ref = sm_ref / sm_ref.sum(-1, keepdims=True)
        np.testing.assert_allclose(
            sm_got, sm_ref, atol=2e-3, err_msg="fusefss/softmax"
        )

        # Preprocessing record and replay on fusefss and wave
        for m in ("fusefss", "wave"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(m)
                r_rep = prix.run(
                    _replay_step_party,
                    m,
                    world_size=2,
                    timeout=600,
                )
            self.assertEqual(r_rep["left"], 0, f"{m}/left")
            self.assertEqual(r_rep["online_gen"], 0, f"{m}/online_gen")
            self.assertGreater(r_rep["n_requests"], 0, f"{m}/n_requests")
            for k in r_rep["out"]:
                np.testing.assert_allclose(
                    r_rep["out"][k],
                    r_rep["rec"][k],
                    atol=8e-3,
                    err_msg=f"{m}/replay_{k}",
                )

        # Dealer trace and job serving on fusefss mode
        import prix.dealer as dealer

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fusefss")
            tr = dealer.trace(_trace_step_party, world_size=2)
            outs = prix.run(
                _dealer_client_party,
                1,
                world_size=2,
                dealer=dealer.Job(tr, n=1),
                timeout=600,
            )
        self.assertEqual(len(outs), 1)

    def test_fusefss_reciprocal_and_inv_sqrt_dmpf_gates(self):
        """Test fusefss's log-spaced DMPF reciprocal, inv_sqrt and softmax."""
        rng = np.random.default_rng(5)
        v_np = np.concatenate(
            [
                [0.0, 2.0**-10, 2.0**-6, 1.0, 63.9, 64.0, 1e3],
                2.0 ** rng.uniform(-6, 6, 249),
            ]
        )
        n = v_np.size
        vq_rec = np.clip(np.round(v_np * 2.0**16) / 2.0**16, 2.0**-6, 64.0)
        vq_rsq = np.clip(np.round(v_np * 2.0**16) / 2.0**16, 2.0**-10, 2.0**16)
        s_np = rng.standard_normal((4, 128)) * 3
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("fusefss")
                prix.cfg.mpc.dealer = dlr
                prix.cfg.mpc.simulated_dealer = dlr == "simulated"
                r = prix.run(
                    _fusefss_power_party, v_np, s_np, world_size=2, timeout=600
                )
            for name, ref in [
                ("reciprocal", 1.0 / vq_rec),
                ("inv_sqrt", vq_rsq**-0.5),
            ]:
                rounds, nbytes, prec, got = r[name]
                tag = f"{dlr}/{name}"
                # 1 open of x + r and 1 SIGMA ARS: 16 B/elem
                self.assertEqual(rounds, 2, tag)
                self.assertEqual(nbytes, 16 * n, tag)
                self.assertEqual(prec, 16, tag)
                np.testing.assert_allclose(
                    got, ref, rtol=1.5e-2, atol=2e-3, err_msg=tag
                )
            rounds, _, _, got = r["softmax"]
            self.assertEqual(rounds, 20, f"{dlr}/softmax")
            sm = np.exp(s_np - s_np.max(-1, keepdims=True))
            sm = sm / sm.sum(-1, keepdims=True)
            np.testing.assert_allclose(
                got, sm, atol=2e-3, err_msg=f"{dlr}/softmax"
            )

    def test_fss_max_pairwise(self):
        """Test 2-round pairwise max under sigma across online & simulated."""
        rng = np.random.default_rng(17)
        a_np = rng.uniform(-10.0, 10.0, size=(128,)).astype(np.float32)
        b_np = rng.uniform(-10.0, 10.0, size=(128,)).astype(np.float32)
        max_ref = np.maximum(a_np, b_np)

        results = {}
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("sigma")
                prix.cfg.mpc.dealer = dlr
                prix.cfg.mpc.simulated_dealer = dlr == "simulated"
                max_r, max_b, max_got = prix.run(
                    _fss_max_party,
                    a_np,
                    b_np,
                    world_size=2,
                    timeout=600,
                )
            results[dlr] = (max_r, max_b, max_got)
            self.assertEqual(max_r, 2, f"{dlr}/max_rounds")
            self.assertEqual(max_b, 1040, f"{dlr}/max_bytes")
            np.testing.assert_allclose(
                max_got, max_ref, atol=2.0**-15, err_msg=f"{dlr}/max_val"
            )

        self.assertEqual(results["online"][:2], results["simulated"][:2])
        np.testing.assert_allclose(
            results["online"][2], results["simulated"][2], atol=2.0**-15
        )

    def test_empty_fusefss_2f_outputs(self):
        """Empty 2f matmul input and wide reciprocal under folded fusefss."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fusefss")
            prix.cfg.encoder.truncation = "prob"
            prix.cfg.encoder.matmul_defer_shift = True
            in_prec, empty_prec, nonempty_prec, rec_wide = prix.run(
                _empty_fusefss_2f_party, world_size=2, timeout=300
            )
        self.assertEqual(in_prec, 32)
        self.assertEqual(empty_prec, 16)
        self.assertEqual(nonempty_prec, 16)
        np.testing.assert_allclose(rec_wide, [0.25, 0.01], atol=2e-3)

    def test_baseline_presets_untouched(self):
        """Test wave and fusefss baseline presets preserve rounds and bytes."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("wave")
            wave_r, wave_b, _ = prix.run(
                _baseline_party, world_size=2, timeout=600
            )
        self.assertEqual(wave_r, 2, "wave/rounds")
        # 256 x 48 B: Wave Section 6.2 GeLU (40 B + 8 B for its linear tail)
        self.assertEqual(wave_b, 12288, "wave/bytes")

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fusefss")
            fuse_r, fuse_b, _ = prix.run(
                _baseline_party, world_size=2, timeout=600
            )
        self.assertEqual(fuse_r, 2, "fusefss/rounds")
        self.assertEqual(fuse_b, 4096, "fusefss/bytes")  # 256 x 16 B

    def test_deferred_shift_square_and_double_mul_do_not_overflow(self):
        """Test square, double-deferred mul/div, and layernorm."""
        v = np.array([1.0, 4.0], dtype=np.float64)
        a = np.array([2.0, 6.0], dtype=np.float64)
        b = np.array([2.0, 2.5], dtype=np.float64)
        x_ln = np.array(
            [[1.0, 2.0, 3.0, 4.0], [-2.0, 0.5, 1.5, 3.0]], dtype=np.float64
        )
        gelu_a = 0.5 * a * (1.0 + erf(a / np.sqrt(2.0)))
        gelu_b = 0.5 * b * (1.0 + erf(b / np.sqrt(2.0)))
        silu_b = b / (1.0 + np.exp(-b))
        ln_ref = (x_ln - x_ln.mean(-1, keepdims=True)) / np.sqrt(
            x_ln.var(-1, keepdims=True) + 1e-5
        )
        inv_sq_ref = 1.0 / v
        gelu_sq_ref = gelu_a**2
        inv_mul_gelu_ref = (v**-0.5) * gelu_b
        gelu_mul_silu_ref = gelu_a * silu_b
        gelu_div_v_ref = gelu_a / v

        configs = [
            ("fusefss", {}),
            ("wave", {}),
        ]
        for mode, ov in configs:
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                for k, val in ov.items():
                    setattr(prix.cfg, k, val)
                r = prix.run(
                    _deferred_overflow_party, world_size=2, timeout=600
                )

            div_atol = 3e-2 if mode == "wave" else 1e-2
            for key, ref, atol in [
                ("inv_sq", inv_sq_ref, 1e-2),
                ("gelu_sq", gelu_sq_ref, 5e-2),
                ("inv_mul_gelu", inv_mul_gelu_ref, 1e-2),
                ("gelu_mul_silu", gelu_mul_silu_ref, 3e-2),
                ("gelu_div_v", gelu_div_v_ref, div_atol),
            ]:
                prec, got = r[key]
                self.assertEqual(prec, 16, f"{mode}/{key}_prec")
                np.testing.assert_allclose(
                    got, ref, atol=atol, err_msg=f"{mode}/{key}"
                )

            ln_rounds, ln_prec, ln_got = r["ln"]
            self.assertEqual(ln_prec, 16, f"{mode}/ln_prec")
            if mode == "fusefss":
                self.assertEqual(ln_rounds, 7, f"{mode}/ln_rounds")
            np.testing.assert_allclose(
                ln_got, ln_ref, atol=1e-2, err_msg=f"{mode}/ln"
            )

    def test_dynamic_j_depth_reuses_xla_kernels_and_matches_aes(self):
        """Verify padded/dynamic-j_depth XLA kernels compile once and match."""
        import jax
        import jax.numpy as jnp

        import prix.dealer.kernels as dealer_kernels
        import prix.fss as fss
        import prix.fss.comparisons as cmp_mod
        import prix.fss.fusefss as fusefss_mod
        import prix.fss.truncation as trunc
        import prix.fss.wave as wave
        import prix.protocols as protocols

        # 1. XLA compile-count check on ChaCha12 across j_depth, nbits, & party.
        with prix.cfg.temp_override(
            {"mpc.fss_prg": "chacha12", "mpc.prng": "chacha12"}
        ):
            from prix.runtime.metal_loader import metal_active

            def _csz(fn):
                if hasattr(fn, "_cache"):
                    # `_fss_jit` keys its variants by (fss_prg, prng, metal).
                    jf = fn._cache.get(
                        (
                            fss.fss_prg_tag(),
                            prix.random.prng_tag(),
                            metal_active(),
                        )
                    )
                    return 0 if jf is None else jf._cache_size()
                if hasattr(fn, "_prng_jit_cache"):
                    jf = fn._prng_jit_cache.get(
                        (
                            prix.random.prng_tag(),
                            fss.fss_prg_tag(),
                            metal_active(),
                        )
                    )
                    return 0 if jf is None else jf._cache_size()
                return fn._cache_size()

            n_u = 23
            j_top = 6
            two_j = 1 << j_top
            grotto_before = _csz(wave._grotto_segment_parities_xla_jit)
            dcf_before = _csz(trunc._dcf_eval_arith_xla_jit)
            tr_before = _csz(trunc._sigma_tr_eval_xla_jit)
            ars_before = _csz(trunc._sigma_ars_eval_xla_jit)
            r2_before = _csz(wave._wave_bior_r2_jit)
            dpf_gen_before = _csz(cmp_mod._dpf_gen_xla_jit)
            dcf_gen_before = _csz(trunc._dcf_gen_arith_xla_jit)
            from prix.dealer import fss_kernels as dealer_fss

            gw_prep_before = _csz(dealer_fss._sim_gated_wave_prep_jit)
            msb3_before = _csz(cmp_mod.fss_msb_eval_3way_jit)
            dpf_lt_before = _csz(cmp_mod.dpf_eval_lt_jit)
            dmpf_before = _csz(fusefss_mod.dmpf_eval_jit)
            vdcf_before = _csz(fusefss_mod.vdcf_eval_jit)
            sim_fusefss_before = _csz(dealer_kernels._sim_fusefss_key_jit)
            bvr_mm_before = _csz(protocols._beaver_matmul_combine)

            x_open = jnp.arange(n_u, dtype=jnp.int64)
            r_lo_sh = jnp.zeros((n_u,), dtype=jnp.int64)
            x_lsb_sh = jnp.zeros((n_u,), dtype=jnp.int64)
            s_seed = jnp.zeros((2, n_u), dtype=jnp.uint64)
            g_cw = jnp.zeros((8, n_u), dtype=jnp.int64)
            tbl_2d = jnp.zeros((2, two_j), dtype=jnp.int64)
            lut_1d = jnp.zeros((two_j,), dtype=jnp.int64)
            bvr_haar = jnp.zeros((3, n_u), dtype=jnp.int64)
            bvr_bior = jnp.zeros((8, n_u), dtype=jnp.int64)
            hat_4 = jnp.zeros((4, n_u), dtype=jnp.int64)
            msb_sh = jnp.zeros((n_u,), dtype=jnp.int64)

            for jd in (20, 14, 8):
                cw_dpf = jnp.zeros((j_top + jd, 2, n_u), dtype=jnp.uint64)
                dcf_lvls = trunc.dcf_arith_cw_levels(jd)
                cw_dcf = jnp.zeros((dcf_lvls, 2, n_u), dtype=jnp.uint64)
                vcw_dcf = jnp.zeros((dcf_lvls, n_u), dtype=jnp.int64)
                cw_prob = jnp.zeros((j_top, 2, n_u), dtype=jnp.uint64)
                for pid in (0, 1):
                    wave._wave_bior_r1_jit(
                        x_open,
                        r_lo_sh,
                        s_seed,
                        cw_dpf,
                        s_seed,
                        cw_dcf,
                        vcw_dcf,
                        g_cw,
                        tbl_2d,
                        bvr_bior,
                        pid,
                        j_top,
                        jd,
                        12,
                        base_j=20,
                    )
                    wave._wave_bior_tr_r1_jit(
                        x_open,
                        x_lsb_sh,
                        s_seed,
                        cw_prob,
                        tbl_2d,
                        bvr_bior,
                        pid,
                        j_top,
                        jd,
                        12,
                    )
                    wave._wave_bior_r2_jit(hat_4, bvr_bior, is_rank0=(pid == 0))

            for pid in (0, 1):
                wave._wave_haar_r1_jit(
                    x_open,
                    s_seed,
                    jnp.zeros((j_top, 2, n_u), dtype=jnp.uint64),
                    lut_1d,
                    bvr_haar,
                    pid,
                    j_top,
                    0,
                )

            self.assertEqual(
                _csz(wave._grotto_segment_parities_xla_jit) - grotto_before, 1
            )
            self.assertEqual(
                _csz(trunc._dcf_eval_arith_xla_jit) - dcf_before, 1
            )
            self.assertEqual(_csz(wave._wave_bior_r2_jit) - r2_before, 1)

            for jd in (16, 12, 8):
                dcf_lvls = trunc.dcf_arith_cw_levels(jd)
                cw_dcf = jnp.zeros((dcf_lvls, 2, n_u), dtype=jnp.uint64)
                vcw_dcf = jnp.zeros((dcf_lvls, n_u), dtype=jnp.int64)
                for pid in (0, 1):
                    trunc._sigma_tr_eval_jit(
                        x_open, x_open, s_seed, cw_dcf, vcw_dcf, g_cw, pid, jd
                    )
                    trunc._sigma_ars_eval_jit(
                        x_open,
                        x_open,
                        msb_sh,
                        s_seed,
                        cw_dcf,
                        vcw_dcf,
                        g_cw,
                        pid,
                        jd,
                    )

            self.assertEqual(_csz(trunc._sigma_tr_eval_xla_jit) - tr_before, 1)
            self.assertEqual(
                _csz(trunc._sigma_ars_eval_xla_jit) - ars_before, 1
            )

            cw_3way = jnp.zeros(
                (cmp_mod.dpf_cw_levels(12, True), 2, n_u), dtype=jnp.uint64
            )
            msb_r_3way = jnp.zeros((n_u,), dtype=jnp.uint64)
            x_open_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
            for pid in (0, 1):
                cmp_mod.fss_msb_eval_3way_jit(
                    x_open, 16, s_seed, cw_3way, msb_r_3way, pid, 12, True
                )
                cmp_mod.dpf_eval_lt_jit(
                    x_open_u, s_seed, cw_3way, pid, 12, True
                )
            self.assertEqual(
                _csz(cmp_mod.fss_msb_eval_3way_jit) - msb3_before, 1
            )
            self.assertEqual(_csz(cmp_mod.dpf_eval_lt_jit) - dpf_lt_before, 1)

            s_u = np.array([3, 7], dtype=np.uint64)
            s_a = np.array([11, 13], dtype=np.uint64)
            s_b = np.array([17, 19], dtype=np.uint64)
            c0_u = np.uint64(0)
            for is_r0 in (True, False):
                for nb, jt, jds in [
                    (47, 6, (20, 8, 0)),
                    (32, 4, (14, 6, 0)),
                ]:
                    dealer_fss._sim_gated_wave_key_jit(
                        c0_u,
                        c0_u,
                        c0_u,
                        s_u,
                        s_a,
                        s_b,
                        (n_u,),
                        nb,
                        "multi_5",
                        jt,
                        jds,
                        "bior",
                        is_r0,
                        2,
                    )
                for jt, jd in ((6, 20), (4, 12)):
                    dealer_fss._sim_wave_key_jit(
                        c0_u,
                        c0_u,
                        c0_u,
                        s_u,
                        s_a,
                        s_b,
                        (n_u,),
                        jt,
                        jd,
                        "bior",
                        is_r0,
                        2,
                    )
                for jt, jd in ((6, 12), (4, 0)):
                    dealer_fss._sim_wave_key_jit(
                        c0_u,
                        c0_u,
                        c0_u,
                        s_u,
                        s_a,
                        s_b,
                        (n_u,),
                        jt,
                        jd,
                        "haar",
                        is_r0,
                        2,
                    )
                for jd in (20, 14, 8):
                    trunc._sim_sigma_tr_key_jit(
                        c0_u,
                        c0_u,
                        c0_u,
                        s_u,
                        s_a,
                        s_b,
                        (n_u,),
                        jd,
                        is_r0,
                        2,
                        True,
                    )
                for nb in (47, 32):
                    cmp_mod._sim_dcf_key_jit(
                        c0_u,
                        c0_u,
                        c0_u,
                        s_u,
                        s_a,
                        s_b,
                        (n_u,),
                        nb,
                        "ltz",
                        is_r0,
                        2,
                        True,
                    )

            self.assertEqual(_csz(cmp_mod._dpf_gen_xla_jit) - dpf_gen_before, 2)
            self.assertEqual(
                _csz(trunc._dcf_gen_arith_xla_jit) - dcf_gen_before, 1
            )
            self.assertEqual(
                _csz(dealer_fss._sim_gated_wave_prep_jit) - gw_prep_before, 1
            )

            dmpf_p = 3
            dmpf_m = 4
            starts_j = jnp.arange(dmpf_m, dtype=jnp.uint64)
            origins_j = jnp.zeros((dmpf_m,), dtype=jnp.int64)
            coeffs_j = jnp.zeros((dmpf_m, dmpf_p), dtype=jnp.int64)
            z_vdcf = jnp.zeros((n_u,), dtype=jnp.uint64)
            for pid in (0, 1):
                _, base_sh_s, s_sp, cw_sp, vcw_sp, gcw_sp = (
                    dealer_kernels._sim_fusefss_key_jit(
                        c0_u,
                        c0_u,
                        c0_u,
                        s_u,
                        s_a,
                        s_b,
                        starts_j,
                        origins_j,
                        coeffs_j,
                        n_u,
                        dmpf_m,
                        dmpf_p,
                        6,
                        0,
                        pid == 0,
                    )
                )
                fusefss_mod.dmpf_eval_jit(
                    x_open,
                    base_sh_s,
                    s_sp,
                    cw_sp,
                    vcw_sp,
                    gcw_sp,
                    pid,
                    dmpf_m,
                    6,
                    0,
                )
                fusefss_mod.vdcf_eval_jit(
                    z_vdcf,
                    s_sp[:, :n_u],
                    cw_sp[:, :, :n_u],
                    vcw_sp[:, :n_u, :],
                    gcw_sp[:n_u],
                    pid,
                    6,
                )
            self.assertEqual(
                _csz(dealer_kernels._sim_fusefss_key_jit) - sim_fusefss_before,
                1,
            )
            self.assertEqual(_csz(fusefss_mod.dmpf_eval_jit) - dmpf_before, 1)
            self.assertEqual(_csz(fusefss_mod.vdcf_eval_jit) - vdcf_before, 1)

            mat_zeros = jnp.zeros((n_u, n_u), dtype=jnp.int64)
            for is_r0 in (True, False):
                protocols._beaver_matmul_combine(
                    mat_zeros,
                    mat_zeros,
                    mat_zeros,
                    mat_zeros,
                    mat_zeros,
                    is_r0,
                )
            self.assertEqual(
                _csz(protocols._beaver_matmul_combine) - bvr_mm_before, 1
            )

        # 2. Cryptographic reconstruction + K=2 stacked tables across PRGs.
        rng = np.random.RandomState(2026)
        prgs = ["chacha12"] + (
            ["aes128-ni"] if prix.runtime.aes_available() else []
        )
        n_el = 16
        for prg in prgs:
            with prix.cfg.temp_override({"mpc.fss_prg": prg, "mpc.prng": prg}):
                k0_dpf = jnp.asarray(
                    rng.randint(0, 2**31, size=(2, n_el), dtype=np.uint64)
                    << np.uint64(2)
                )
                k1_dpf = jnp.asarray(
                    rng.randint(0, 2**31, size=(2, n_el), dtype=np.uint64)
                    << np.uint64(2)
                )
                k0_dcf = jnp.asarray(
                    rng.randint(0, 2**31, size=(2, n_el), dtype=np.uint64)
                    << np.uint64(2)
                )
                k1_dcf = jnp.asarray(
                    rng.randint(0, 2**31, size=(2, n_el), dtype=np.uint64)
                    << np.uint64(2)
                )
                r_u = rng.randint(0, 2**48, size=(n_el,), dtype=np.uint64)
                a_u = rng.randint(0, 2**48, size=(n_el,), dtype=np.uint64)
                x_open_u = (r_u - a_u).astype(np.uint64)
                x_open_j = jax.lax.bitcast_convert_type(
                    jnp.asarray(x_open_u), jnp.int64
                )

                for j_top in (4, 6):
                    two_J_mask = np.uint64((1 << j_top) - 1)
                    bins = np.arange(1 << j_top, dtype=np.uint64)[:, None]

                    for jd in (20, 8, 0):
                        two_j_mask = np.uint64((1 << jd) - 1 if jd > 0 else 0)
                        r_J = (r_u >> np.uint64(jd)) & two_J_mask
                        r_lo = r_u & two_j_mask
                        alpha_lo = two_j_mask - r_lo
                        alpha_full = (
                            (r_J << np.uint64(jd)) | alpha_lo if jd > 0 else r_J
                        )
                        cw_dpf = fss.dpf_gen_jit(
                            jnp.asarray(alpha_full),
                            k0_dpf,
                            k1_dpf,
                            j_top + jd,
                        )
                        x_J = (x_open_u >> np.uint64(jd)) & two_J_mask
                        x_lo = x_open_u & two_j_mask
                        z_lo = two_j_mask - x_lo
                        p0 = wave.grotto_segment_parities_jit(
                            jnp.asarray(x_J),
                            jnp.asarray(z_lo),
                            k0_dpf,
                            cw_dpf,
                            0,
                            j_top,
                            jd,
                        )
                        p1 = wave.grotto_segment_parities_jit(
                            jnp.asarray(x_J),
                            jnp.asarray(z_lo),
                            k1_dpf,
                            cw_dpf,
                            1,
                            j_top,
                            jd,
                        )
                        p0_u = np.asarray(p0, dtype=np.uint64)
                        p1_u = np.asarray(p1, dtype=np.uint64)
                        got_onehot = p0_u ^ p1_u
                        exp_onehot = (
                            bins
                            == ((a_u >> np.uint64(jd)) & two_J_mask)[None, :]
                        ).astype(np.uint64)
                        np.testing.assert_array_equal(
                            got_onehot,
                            exp_onehot,
                            err_msg=f"{prg}/grotto J={j_top} j={jd}",
                        )

                        if jd == 0:
                            continue

                        cw_dcf, vcw_dcf, gcw_dcf = trunc.dcf_gen_arith_jit(
                            jnp.asarray(alpha_lo), k0_dcf, k1_dcf, jd
                        )
                        d0 = trunc.dcf_eval_arith_jit(
                            jnp.asarray(z_lo),
                            k0_dcf,
                            cw_dcf,
                            vcw_dcf,
                            gcw_dcf,
                            0,
                            jd,
                        )
                        d1 = trunc.dcf_eval_arith_jit(
                            jnp.asarray(z_lo),
                            k1_dcf,
                            cw_dcf,
                            vcw_dcf,
                            gcw_dcf,
                            1,
                            jd,
                        )
                        np.testing.assert_array_equal(
                            np.asarray(d0) + np.asarray(d1),
                            (z_lo < alpha_lo).astype(np.int64),
                            err_msg=f"{prg}/dcf J={j_top} j={jd}",
                        )

                        # End-to-end Wave bior(5,3) R1 + R2 polynomial identity.
                        s_out = 12
                        slope_sh = 1 << max(0, 2 * jd - s_out)
                        t0_np = rng.randint(
                            -10000, 10000, size=(1 << j_top,), dtype=np.int64
                        ) * (1 << max(0, 20 - s_out))
                        t1_np = t0_np + (
                            rng.randint(
                                -20, 20, size=(1 << j_top,), dtype=np.int64
                            )
                            * slope_sh
                        )
                        table_np = np.stack([t0_np, t1_np], axis=0)
                        table_j = jnp.asarray(table_np)

                        U = rng.randint(
                            -1000, 1000, size=(n_el,), dtype=np.int64
                        )
                        A = rng.randint(
                            -1000, 1000, size=(n_el,), dtype=np.int64
                        )
                        B = rng.randint(
                            -1000, 1000, size=(n_el,), dtype=np.int64
                        )
                        X = rng.randint(
                            -1000, 1000, size=(n_el,), dtype=np.int64
                        )
                        bvr_plain = np.stack(
                            [
                                U,
                                A,
                                B,
                                X,
                                A * X - B,
                                U * X,
                                U * A,
                                U * (A * X - B),
                            ],
                            axis=0,
                        )
                        bvr_mask = rng.randint(
                            -10000, 10000, size=(8, n_el), dtype=np.int64
                        )
                        bvr_0 = jnp.asarray(bvr_mask + bvr_plain)
                        bvr_1 = jnp.asarray(-bvr_mask)

                        r_lo_mask = rng.randint(
                            -10000, 10000, size=(n_el,), dtype=np.int64
                        )
                        r_lo_0 = jnp.asarray(r_lo_mask + r_lo.astype(np.int64))
                        r_lo_1 = jnp.asarray(-r_lo_mask)

                        hat0 = wave._wave_bior_r1_jit(
                            x_open_j,
                            r_lo_0,
                            k0_dpf,
                            cw_dpf,
                            k0_dcf,
                            cw_dcf,
                            vcw_dcf,
                            gcw_dcf,
                            table_j,
                            bvr_0,
                            0,
                            j_top,
                            jd,
                            s_out,
                            base_j=20,
                        )
                        hat1 = wave._wave_bior_r1_jit(
                            x_open_j,
                            r_lo_1,
                            k1_dpf,
                            cw_dpf,
                            k1_dcf,
                            cw_dcf,
                            vcw_dcf,
                            gcw_dcf,
                            table_j,
                            bvr_1,
                            1,
                            j_top,
                            jd,
                            s_out,
                            base_j=20,
                        )
                        hat_4 = hat0 + hat1
                        y0 = wave._wave_bior_r2_jit(hat_4, bvr_0, True)
                        y1 = wave._wave_bior_r2_jit(hat_4, bvr_1, False)
                        c0_ref, c1_ref = wave._bior_coeffs(
                            table_j[0], table_j[1], jd, s_out, base_j=20
                        )
                        a_J = (a_u >> np.uint64(jd)) & two_J_mask
                        a_lo = (a_u & two_j_mask).astype(np.int64)
                        expected_y = (
                            np.asarray(c1_ref)[a_J] * a_lo
                            + np.asarray(c0_ref)[a_J]
                        )
                        np.testing.assert_array_equal(
                            np.asarray(y0) + np.asarray(y1),
                            expected_y,
                            err_msg=f"{prg}/bior J={j_top} j={jd}",
                        )

                        if jd == 20:
                            # K=2 stacked 3D table matches separate 2D calls.
                            half = n_el // 2
                            tbl2_np = np.stack(
                                [table_np, table_np * 2 + 7], axis=0
                            )
                            h0_sep_a = wave._wave_bior_r1_jit(
                                x_open_j[:half],
                                r_lo_0[:half],
                                k0_dpf[:, :half],
                                cw_dpf[:, :, :half],
                                k0_dcf[:, :half],
                                cw_dcf[:, :, :half],
                                vcw_dcf[:, :half],
                                gcw_dcf[:, :half],
                                jnp.asarray(tbl2_np[0]),
                                bvr_0[:, :half],
                                0,
                                j_top,
                                jd,
                                s_out,
                                base_j=20,
                            )
                            h0_sep_b = wave._wave_bior_r1_jit(
                                x_open_j[half:],
                                r_lo_0[half:],
                                k0_dpf[:, half:],
                                cw_dpf[:, :, half:],
                                k0_dcf[:, half:],
                                cw_dcf[:, :, half:],
                                vcw_dcf[:, half:],
                                gcw_dcf[:, half:],
                                jnp.asarray(tbl2_np[1]),
                                bvr_0[:, half:],
                                0,
                                j_top,
                                jd,
                                s_out,
                                base_j=20,
                            )
                            h0_stk = wave._wave_bior_r1_jit(
                                x_open_j,
                                r_lo_0,
                                k0_dpf,
                                cw_dpf,
                                k0_dcf,
                                cw_dcf,
                                vcw_dcf,
                                gcw_dcf,
                                jnp.asarray(tbl2_np),
                                bvr_0,
                                0,
                                j_top,
                                jd,
                                s_out,
                                base_j=20,
                            )
                            np.testing.assert_array_equal(
                                np.asarray(h0_stk),
                                np.concatenate(
                                    [
                                        np.asarray(h0_sep_a),
                                        np.asarray(h0_sep_b),
                                    ],
                                    axis=1,
                                ),
                                err_msg=f"{prg}/bior_k2 J={j_top} j={jd}",
                            )

                # _sigma_tr_eval_jit and _sigma_ars_eval_jit across f.
                x_signed = rng.randint(
                    -(1 << 38), 1 << 38, size=(n_el,), dtype=np.int64
                )
                r_tr = rng.randint(0, 2**63, size=(n_el,), dtype=np.uint64) | (
                    rng.randint(0, 2, size=(n_el,), dtype=np.uint64)
                    << np.uint64(63)
                )
                for f_sh in (16, 8):
                    mask_f = np.uint64((1 << f_sh) - 1)
                    r_lo_f = r_tr & mask_f
                    r_hi_f = (r_tr >> np.uint64(f_sh)).astype(np.int64)
                    cw_d, vcw_d, gcw_d = trunc.dcf_gen_arith_jit(
                        jnp.asarray(r_lo_f), k0_dcf, k1_dcf, f_sh
                    )
                    rmask = rng.randint(
                        -10000, 10000, size=(n_el,), dtype=np.int64
                    )
                    r_hi_0 = jnp.asarray(rmask + r_hi_f)
                    r_hi_1 = jnp.asarray(-rmask)
                    x_shifted = (x_signed + (1 << 62)).astype(np.uint64)
                    x_hat_u = (x_shifted + r_tr).astype(np.uint64)
                    x_hat_j = jax.lax.bitcast_convert_type(
                        jnp.asarray(x_hat_u), jnp.int64
                    )
                    tr0 = trunc._sigma_tr_eval_jit(
                        x_hat_j, r_hi_0, k0_dcf, cw_d, vcw_d, gcw_d, 0, f_sh
                    )
                    tr1 = trunc._sigma_tr_eval_jit(
                        x_hat_j, r_hi_1, k1_dcf, cw_d, vcw_d, gcw_d, 1, f_sh
                    )
                    tr_sum = (np.asarray(tr0) + np.asarray(tr1)).view(np.uint64)
                    mod_mask = np.uint64((1 << (64 - f_sh)) - 1)
                    np.testing.assert_array_equal(
                        tr_sum & mod_mask,
                        (x_shifted >> np.uint64(f_sh)) & mod_mask,
                        err_msg=f"{prg}/sigma_tr f={f_sh}",
                    )
                    msb_mask = rng.randint(
                        -10000, 10000, size=(n_el,), dtype=np.int64
                    )
                    msb_r = (r_tr >> np.uint64(63)).astype(np.int64)
                    msb_0 = jnp.asarray(msb_mask + msb_r)
                    msb_1 = jnp.asarray(-msb_mask)
                    ars0 = trunc._sigma_ars_eval_jit(
                        x_hat_j,
                        r_hi_0,
                        msb_0,
                        k0_dcf,
                        cw_d,
                        vcw_d,
                        gcw_d,
                        0,
                        f_sh,
                    )
                    ars1 = trunc._sigma_ars_eval_jit(
                        x_hat_j,
                        r_hi_1,
                        msb_1,
                        k1_dcf,
                        cw_d,
                        vcw_d,
                        gcw_d,
                        1,
                        f_sh,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(ars0) + np.asarray(ars1),
                        x_signed >> f_sh,
                        err_msg=f"{prg}/sigma_ars f={f_sh}",
                    )

                for nb_et in (47, 16, 8):
                    mask_et = np.uint64((1 << nb_et) - 1)
                    a_et = a_u & mask_et
                    x_et = r_u & mask_et
                    cw_et = fss.dpf_gen_jit(
                        jnp.asarray(a_et),
                        k0_dpf,
                        k1_dpf,
                        nb_et,
                        early_term=True,
                    )
                    self.assertEqual(
                        cw_et.shape,
                        (cmp_mod.dpf_cw_levels(nb_et, True), 2, n_el),
                    )
                    e0 = cmp_mod.dpf_eval_lt_jit(
                        jnp.asarray(x_et),
                        k0_dpf,
                        cw_et,
                        0,
                        nb_et,
                        early_term=True,
                    )
                    e1 = cmp_mod.dpf_eval_lt_jit(
                        jnp.asarray(x_et),
                        k1_dpf,
                        cw_et,
                        1,
                        nb_et,
                        early_term=True,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(e0) ^ np.asarray(e1),
                        (x_et < a_et).astype(np.uint64),
                        err_msg=f"{prg}/dpf_et nbits={nb_et}",
                    )

                r_in_u = rng.randint(0, 2**63, size=(n_el,), dtype=np.uint64)
                r_in_u = r_in_u | (
                    rng.randint(0, 2, size=(n_el,), dtype=np.uint64)
                    << np.uint64(63)
                )
                neg_r_u = (-r_in_u.astype(np.int64)).view(np.uint64)
                mask63 = np.uint64((1 << 63) - 1)
                alpha_cmp = neg_r_u & mask63
                cw_3way = fss.dpf_gen_jit(
                    jnp.asarray(alpha_cmp),
                    k0_dpf,
                    k1_dpf,
                    63,
                    early_term=True,
                )
                msb_neg_r = (neg_r_u >> np.uint64(63)) & np.uint64(1)
                msb_r0_m = rng.randint(0, 2, size=(n_el,), dtype=np.uint64)
                msb_r0 = jnp.asarray(msb_r0_m ^ msb_neg_r)
                msb_r1 = jnp.asarray(msb_r0_m)
                x_3w = rng.randint(
                    -(1 << 22), 1 << 22, size=(n_el,), dtype=np.int64
                )
                x_hat_3w = jax.lax.bitcast_convert_type(
                    jnp.asarray(x_3w.view(np.uint64) + r_in_u), jnp.int64
                )
                w_3w = 1 << 20
                m3_0 = cmp_mod.fss_msb_eval_3way_jit(
                    x_hat_3w, w_3w, k0_dpf, cw_3way, msb_r0, 0, 63, True
                )
                m3_1 = cmp_mod.fss_msb_eval_3way_jit(
                    x_hat_3w, w_3w, k1_dpf, cw_3way, msb_r1, 1, 63, True
                )
                m3_got = np.asarray(m3_0) ^ np.asarray(m3_1)
                np.testing.assert_array_equal(
                    m3_got[0],
                    (x_3w < 0).astype(np.int64),
                    err_msg=f"{prg}/msb3_ltz",
                )
                np.testing.assert_array_equal(
                    m3_got[1],
                    (np.abs(x_3w) < w_3w).astype(np.int64),
                    err_msg=f"{prg}/msb3_abs_lt",
                )

                s_gl = np.array([101, 202], dtype=np.uint64)
                s_p0 = np.array([303, 404], dtype=np.uint64)
                s_p1 = np.array([505, 606], dtype=np.uint64)
                c_gl = np.uint64(17)
                c_p0 = np.uint64(31)
                c_p1 = np.uint64(53)
                from prix.dealer import fss_kernels as dealer_fss
                from prix.fss import wave_gated

                gw0 = dealer_fss._sim_gated_wave_key_jit(
                    c_gl,
                    c_p0,
                    c_p1,
                    s_gl,
                    s_p0,
                    s_p1,
                    (n_el,),
                    47,
                    "multi_5",
                    6,
                    (20, 8, 0),
                    "bior",
                    True,
                    2,
                )
                gw1 = dealer_fss._sim_gated_wave_key_jit(
                    c_gl,
                    c_p1,
                    c_p0,
                    s_gl,
                    s_p1,
                    s_p0,
                    (n_el,),
                    47,
                    "multi_5",
                    6,
                    (20, 8, 0),
                    "bior",
                    False,
                    2,
                )
                dcf0, wins0 = wave_gated._unpack_gated_wave_key(
                    gw0, "multi_5", (20, 8, 0), "bior"
                )
                dcf1, wins1 = wave_gated._unpack_gated_wave_key(
                    gw1, "multi_5", (20, 8, 0), "bior"
                )
                self.assertEqual(dcf0[2].shape, (41, 2, n_el))
                np.testing.assert_array_equal(
                    np.asarray(dcf0[2]),
                    np.asarray(dcf1[2]),
                    err_msg=f"{prg}/gw_cmp_cw",
                )
                r_in_rec = np.asarray(dcf0[0]) + np.asarray(dcf1[0])
                r_wave_u = (-r_in_rec).view(np.uint64)
                for wk, jd_w in ((0, 20), (1, 8)):
                    r_lo_rec = np.asarray(wins0[wk][0]) + np.asarray(
                        wins1[wk][0]
                    )
                    mask_w = np.uint64((1 << jd_w) - 1)
                    np.testing.assert_array_equal(
                        r_lo_rec.view(np.uint64),
                        r_wave_u & mask_w,
                        err_msg=f"{prg}/gw_mask_share w={wk}",
                    )
                    self.assertEqual(wins0[wk][2].shape, (6 + jd_w, 2, n_el))
                    self.assertEqual(
                        wins0[wk][4].shape,
                        (trunc.dcf_arith_cw_levels(jd_w), 2, n_el),
                    )
                    np.testing.assert_array_equal(
                        np.asarray(wins0[wk][2]),
                        np.asarray(wins1[wk][2]),
                        err_msg=f"{prg}/gw_dpf_cw w={wk}",
                    )
                    np.testing.assert_array_equal(
                        np.asarray(wins0[wk][4]),
                        np.asarray(wins1[wk][4]),
                        err_msg=f"{prg}/gw_dcf_cw w={wk}",
                    )
                self.assertEqual(len(wins0[2]), 3)
                self.assertEqual(wins0[2][1].shape, (6, 2, n_el))
                np.testing.assert_array_equal(
                    np.asarray(wins0[2][1]),
                    np.asarray(wins1[2][1]),
                    err_msg=f"{prg}/gw_dpf_cw w=2",
                )

                for n_v, nb_v in ((16, 14), (8, 47)):
                    alpha_v = rng.randint(
                        0, 1 << nb_v, size=n_v, dtype=np.uint64
                    )
                    beta_v = rng.randint(
                        -(1 << 40), 1 << 40, size=(n_v, 3), dtype=np.int64
                    )
                    k0_v = jnp.asarray(
                        (
                            rng.randint(
                                0, 2**31, size=(2, n_v), dtype=np.uint64
                            )
                            << np.uint64(32)
                        )
                        | rng.randint(0, 2**32, size=(2, n_v), dtype=np.uint64)
                    )
                    k1_v = jnp.asarray(
                        (
                            rng.randint(
                                0, 2**31, size=(2, n_v), dtype=np.uint64
                            )
                            << np.uint64(32)
                        )
                        | rng.randint(0, 2**32, size=(2, n_v), dtype=np.uint64)
                    )
                    x_v = rng.randint(
                        0, 1 << nb_v, size=(n_v,), dtype=np.uint64
                    )
                    x_v[0] = alpha_v[0]
                    x_v[1] = (alpha_v[1] - np.uint64(1)) & np.uint64(
                        (1 << nb_v) - 1
                    )
                    cw_v, vcw_v, gcw_v = fusefss_mod.vdcf_gen_jit(
                        jnp.asarray(alpha_v),
                        jnp.asarray(beta_v),
                        k0_v,
                        k1_v,
                        nb_v,
                    )
                    d0_v = fusefss_mod.vdcf_eval_jit(
                        jnp.asarray(x_v), k0_v, cw_v, vcw_v, gcw_v, 0, nb_v
                    )
                    d1_v = fusefss_mod.vdcf_eval_jit(
                        jnp.asarray(x_v), k1_v, cw_v, vcw_v, gcw_v, 1, nb_v
                    )
                    got_v = np.asarray(d0_v, dtype=np.uint64) + np.asarray(
                        d1_v, dtype=np.uint64
                    )
                    exp_v = (x_v < alpha_v)[..., None].astype(
                        np.uint64
                    ) * beta_v.astype(np.uint64)
                    np.testing.assert_array_equal(
                        got_v,
                        exp_v,
                        err_msg=f"{prg}/vdcf N={n_v} nbits={nb_v}",
                    )

        # 3. 2-party end-to-end inv_sqrt under ChaCha12 (online & simulated).
        v_np = np.array(
            [0.02, 0.25, 1.0, 16.0, 500.0, 10000.0], dtype=np.float64
        )
        e2e = {}
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("wave")
                prix.cfg.mpc.fss_prg = "chacha12"
                prix.cfg.mpc.prng = "chacha12"
                prix.cfg.mpc.dealer = dlr
                prix.cfg.mpc.simulated_dealer = dlr == "simulated"
                e2e[dlr] = prix.run(
                    _chacha_inv_sqrt_party, world_size=2, timeout=600
                )
            rounds, _, _, got = e2e[dlr]
            self.assertEqual(rounds, 3, f"chacha12/{dlr}/rounds")
            np.testing.assert_allclose(
                got,
                v_np**-0.5,
                rtol=5e-3,
                atol=2e-3,
                err_msg=f"chacha12/{dlr}/inv_sqrt",
            )
        self.assertEqual(e2e["online"][1], e2e["simulated"][1])
        self.assertEqual(e2e["online"][2], e2e["simulated"][2])
        np.testing.assert_allclose(
            e2e["online"][3],
            e2e["simulated"][3],
            rtol=0,
            atol=5e-4,
            err_msg="chacha12 online vs simulated",
        )
        if prix.runtime.aes_available():
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("wave")
                prix.cfg.mpc.dealer = "simulated"
                prix.cfg.mpc.simulated_dealer = True
                _, _, _, aes_got = prix.run(
                    _chacha_inv_sqrt_party, world_size=2, timeout=600
                )
            np.testing.assert_allclose(
                e2e["online"][3],
                aes_got,
                rtol=0,
                atol=5e-4,
                err_msg="chacha12 vs aes128-ni",
            )

    def test_cold_compile_lock_deduplicates_persistent_cache(self):
        """Verify concurrent party processes share one cache entry safely."""
        import subprocess
        import tempfile

        script = """
import sys
import jax
import jax.numpy as jnp
import prix
import prix.fss.comparisons as cmp_mod
import prix.fss.truncation as trunc
import prix.fss.wave as wave
import prix.protocols as protocols

pid = int(sys.argv[1])
pids = (pid,) if pid in (0, 1) else (0, 1)
n_u = 8
with prix.cfg.temp_override(
    {"mpc.fss_prg": "chacha12", "mpc.prng": "chacha12"}
):
    x = jnp.arange(n_u, dtype=jnp.int64)
    r0 = jnp.zeros((n_u,), dtype=jnp.uint64)
    s = jnp.zeros((2, n_u), dtype=jnp.uint64)
    cw_dpf = jnp.zeros(
        (cmp_mod.dpf_cw_levels(12, True), 2, n_u), dtype=jnp.uint64
    )
    dcf_lvls = trunc.dcf_arith_cw_levels(8)
    cw_dcf = jnp.zeros((dcf_lvls, 2, n_u), dtype=jnp.uint64)
    vcw_dcf = jnp.zeros((dcf_lvls, n_u), dtype=jnp.int64)
    gcw = jnp.zeros((8, n_u), dtype=jnp.int64)
    bvr = jnp.zeros((8, n_u), dtype=jnp.int64)
    hat = jnp.zeros((4, n_u), dtype=jnp.int64)
    m0 = jnp.zeros((n_u, n_u), dtype=jnp.int64)
    for p in pids:
        y1 = cmp_mod.fss_msb_eval_3way_jit(
            x, 16, s, cw_dpf, r0, p, nbits=12, early_term=True
        )
        y2 = trunc._sigma_tr_eval_jit(x, x, s, cw_dcf, vcw_dcf, gcw, p, 8)
        y3 = wave._wave_bior_r2_jit(hat, bvr, is_rank0=(p == 0))
        y4 = protocols._beaver_matmul_combine(
            m0, m0, m0, m0, m0, is_rank0=(p == 0)
        )
        jax.block_until_ready((y1, y2, y3, y4))
"""

        def _snap(root_dir):
            out = {}
            for r, _, files in os.walk(root_dir):
                for name in files:
                    p = os.path.join(r, name)
                    out[os.path.relpath(p, root_dir)] = os.path.getsize(p)
            return out

        def _chmod_tree(root_dir, mode):
            dirs = []
            for r, _, _ in os.walk(root_dir):
                dirs.append(r)
            for d in reversed(dirs):
                os.chmod(d, mode)

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            tempfile.TemporaryDirectory() as lock_dir,
        ):
            env = os.environ.copy()
            env.update(
                {
                    "JAX_PLATFORMS": "cpu",
                    "JAX_COMPILATION_CACHE_DIR": cache_dir,
                    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
                    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
                    "PRIX_COMPILATION_CACHE": "1",
                    "PRIX_COMPILE_LOCK": "1",
                    "XDG_RUNTIME_DIR": lock_dir,
                }
            )
            p0 = subprocess.Popen(
                [sys.executable, "-c", script, "0"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            p1 = subprocess.Popen(
                [sys.executable, "-c", script, "1"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            out0, err0 = p0.communicate(timeout=180)
            out1, err1 = p1.communicate(timeout=180)
            self.assertEqual(p0.returncode, 0, f"p0 failed:\n{out0}\n{err0}")
            self.assertEqual(p1.returncode, 0, f"p1 failed:\n{out1}\n{err1}")
            self.assertTrue(
                os.path.exists(os.path.join(lock_dir, "prix", "compile.lock"))
            )
            snap_before = _snap(cache_dir)
            self.assertGreater(len(snap_before), 0)
            self.assertTrue(all(sz > 0 for sz in snap_before.values()))

            try:
                _chmod_tree(cache_dir, 0o555)
                p2 = subprocess.run(
                    [sys.executable, "-c", script, "2"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                self.assertEqual(
                    p2.returncode,
                    0,
                    f"ro cache failed:\n{p2.stdout}\n{p2.stderr}",
                )
                self.assertEqual(_snap(cache_dir), snap_before)
            finally:
                _chmod_tree(cache_dir, 0o700)


def _ln_sm_bert_rounds_party(use_radix4: bool, run_bert: bool = True):
    """Worker checking LayerNorm, RMSNorm, Softmax, and BERT block rounds."""
    from prix.models.bert import BertLayer
    import prix.nn as nn

    c = prix.comm.get()
    rng = np.random.default_rng(123)
    x_ln_np = rng.standard_normal((1, 8, 768)).astype(np.float32)
    x_sm_np = rng.standard_normal((1, 2, 128)).astype(np.float32)

    ln = nn.LayerNorm(768)
    ln_w, ln_b = np.asarray(ln.weight), np.asarray(ln.bias)
    ln.make_private(src=0)

    rms = nn.RMSNorm(768)
    rms_w = np.asarray(rms.weight)
    rms.make_private(src=0)

    x_ln = prix.array(x_ln_np, src=0)
    # Warmup once so OnlineDealer static weight masks are opened in setup.
    _ = ln(x_ln)
    _ = rms(x_ln)

    c.set_verbosity(True)
    c.reset_communication_stats()
    ln_out = ln(x_ln)
    ln_rounds = int(c.comm_rounds)

    c.reset_communication_stats()
    rms_out = rms(x_ln)
    rms_rounds = int(c.comm_rounds)

    x_sm = prix.array(x_sm_np, src=0)
    ov = {"functions.max.method": "radix4_tree"} if use_radix4 else {}
    with prix.cfg.temp_override(ov):
        c.reset_communication_stats()
        sm_out = x_sm.softmax(dim=-1)
        sm_rounds = int(c.comm_rounds)
    c.set_verbosity(False)

    out = {
        "ln_rounds": ln_rounds,
        "ln_got": np.asarray(ln_out.reconstruct()),
        "ln_w": ln_w,
        "ln_b": ln_b,
        "x_ln": x_ln_np,
        "rms_rounds": rms_rounds,
        "rms_got": np.asarray(rms_out.reconstruct()),
        "rms_w": rms_w,
        "sm_rounds": sm_rounds,
        "sm_got": np.asarray(sm_out.reconstruct()),
        "x_sm": x_sm_np,
    }

    if run_bert:
        mha = nn.MultiheadAttention(768, 12)
        ln1 = nn.LayerNorm(768)
        fc1 = nn.Linear(768, 3072)
        act = nn.GELU()
        fc2 = nn.Linear(3072, 768)
        ln2 = nn.LayerNorm(768)

        def block_fn(z):
            h = ln1(z + mha(z))
            ff = fc2(act(fc1(h)))
            return ln2(h + ff)

        x_bert_np = rng.standard_normal((1, 128, 768)).astype(np.float32)
        ref_block = np.asarray(block_fn(x_bert_np))
        for m in (mha, ln1, fc1, fc2, ln2):
            m.make_private(src=0)

        layer = BertLayer(768, 12)
        layer.eval()
        ref_bert = np.asarray(layer(x_bert_np))
        layer.make_private(src=0)

        x_bert = prix.array(x_bert_np, src=0)
        with prix.cfg.temp_override(ov):
            _ = block_fn(x_bert)
            _ = layer(x_bert)
            c.set_verbosity(True)
            c.reset_communication_stats()
            y_block = block_fn(x_bert)
            block_rounds = int(c.comm_rounds)
            c.reset_communication_stats()
            y_bert = layer(x_bert)
            bert_layer_rounds = int(c.comm_rounds)
            c.set_verbosity(False)
        out["bert_rounds"] = block_rounds
        out["bert_layer_rounds"] = bert_layer_rounds
        out["bert_mae"] = float(
            np.mean(np.abs(np.asarray(y_block.reconstruct()) - ref_block))
        )
        out["bert_layer_mae"] = float(
            np.mean(np.abs(np.asarray(y_bert.reconstruct()) - ref_bert))
        )
    return out


def _scaled_matmul_and_ln_variants_party():
    """Worker testing scaled matmul, LayerNorm variants, and autograd."""
    import prix.nn as nn

    c = prix.comm.get()
    rng = np.random.default_rng(42)
    a_np = rng.uniform(-1.5, 1.5, size=(2, 5, 8)).astype(np.float32)
    b_np = rng.uniform(-1.5, 1.5, size=(2, 8, 6)).astype(np.float32)
    w_a = rng.uniform(-0.5, 0.5, size=(8, 8)).astype(np.float32)
    w_b = rng.uniform(-0.5, 0.5, size=(6, 6)).astype(np.float32)

    a = prix.array(a_np, src=0)
    b = prix.array(b_np, src=1 if c.get_world_size() > 1 else 0)
    wa = prix.array(w_a, src=0)
    wb = prix.array(w_b, src=0)

    scales = [0.125, -0.25, 128**-0.5, -(80**-0.5), 0.0]
    base_res = {}
    defer_res = {}
    for s in scales:
        c.set_verbosity(True)
        c.reset_communication_stats()
        y_fold = a.matmul(b, scale=s)
        rds_fold = int(c.comm_rounds)
        c.reset_communication_stats()
        _ = a.matmul(b) * s
        rds_unfold = int(c.comm_rounds)
        c.set_verbosity(False)
        base_res[s] = (
            rds_fold,
            rds_unfold,
            int(y_fold.precision),
            np.asarray(y_fold.reconstruct()),
        )

        # Deferred operands (precision 2f in fusefss)
        ad = a.matmul(wa)
        bd = b.matmul(wb)
        c.set_verbosity(True)
        c.reset_communication_stats()
        yd = ad.matmul(bd, scale=s)
        rds_d = int(c.comm_rounds)
        c.reset_communication_stats()
        _ = ad.matmul(bd) * s
        rds_d_unfold = int(c.comm_rounds)
        c.set_verbosity(False)
        defer_res[s] = (
            rds_d,
            rds_d_unfold,
            int(yd.precision),
            np.asarray(yd.reconstruct()),
        )

    # Autograd check on scaled matmul and layernorm
    ag_x = prix.array(a_np[0], src=0, requires_grad=True)
    ag_y = prix.array(b_np[0], src=0, requires_grad=True)
    loss_fold = ag_x.matmul(ag_y, scale=0.125).sum()
    loss_fold.backward()
    gx_fold = np.asarray(ag_x.grad.reconstruct())
    gy_fold = np.asarray(ag_y.grad.reconstruct())

    ag_x2 = prix.array(a_np[0], src=0, requires_grad=True)
    ag_y2 = prix.array(b_np[0], src=0, requires_grad=True)
    loss_ref = (ag_x2.matmul(ag_y2) * 0.125).sum()
    loss_ref.backward()
    gx_ref = np.asarray(ag_x2.grad.reconstruct())
    gy_ref = np.asarray(ag_y2.grad.reconstruct())

    x_ln_np = rng.uniform(-1.0, 1.0, size=(3, 12)).astype(np.float32)
    w_pub = rng.uniform(0.5, 1.5, size=(12,)).astype(np.float32)
    b_pub = rng.uniform(-0.3, 0.3, size=(12,)).astype(np.float32)
    x_ln = prix.array(x_ln_np, src=0)
    w_priv_nonparam = prix.array(w_pub, src=0)

    out_none = np.asarray(x_ln.layernorm().reconstruct())
    out_pub = np.asarray(x_ln.layernorm(weight=w_pub, bias=b_pub).reconstruct())
    out_priv = np.asarray(
        x_ln.layernorm(weight=w_priv_nonparam, bias=b_pub).reconstruct()
    )

    ag_ln_x = prix.array(x_ln_np, src=0, requires_grad=True)
    ag_ln_w = prix.array(w_pub, src=0, requires_grad=True)
    ag_ln_x.layernorm(weight=ag_ln_w).sum().backward()
    ag_ln_gx = np.asarray(ag_ln_x.grad.reconstruct())
    ag_ln_gw = np.asarray(ag_ln_w.grad.reconstruct())

    # Large activation times a large private weight on a non-power-of-two
    # row: `diff * weight` must keep a plain product's headroom.
    x_big_np = rng.standard_normal((2, 768)).astype(np.float32)
    x_big_np[:, 5] = 3000.0
    w_big_np = np.ones((768,), dtype=np.float32)
    w_big_np[5] = 64.0
    out_big = np.asarray(
        prix.array(x_big_np, src=0)
        .layernorm(weight=prix.array(w_big_np, src=0))
        .reconstruct()
    )

    ln_mod = nn.LayerNorm(12)
    ln_mod_ref_w = np.asarray(ln_mod.weight)
    ln_mod_ref_b = np.asarray(ln_mod.bias)
    ln_mod.make_private(src=0)
    c.set_verbosity(True)
    c.reset_communication_stats()
    out_mod = ln_mod(x_ln)
    mod_rounds = int(c.comm_rounds)
    c.set_verbosity(False)

    return {
        "a": a_np,
        "b": b_np,
        "wa": w_a,
        "wb": w_b,
        "base": base_res,
        "defer": defer_res,
        "gx_fold": gx_fold,
        "gy_fold": gy_fold,
        "gx_ref": gx_ref,
        "gy_ref": gy_ref,
        "x_ln": x_ln_np,
        "w_pub": w_pub,
        "b_pub": b_pub,
        "out_none": out_none,
        "out_pub": out_pub,
        "out_priv": out_priv,
        "x_big": x_big_np,
        "w_big": w_big_np,
        "out_big": out_big,
        "ag_ln_gx": ag_ln_gx,
        "ag_ln_gw": ag_ln_gw,
        "mod_rounds": mod_rounds,
        "out_mod": np.asarray(out_mod.reconstruct()),
        "ln_mod_w": ln_mod_ref_w,
        "ln_mod_b": ln_mod_ref_b,
    }


def _norm_rounds_party():
    """Worker counting private-weight LayerNorm and RMSNorm rounds."""
    import prix.nn as nn

    c = prix.comm.get()
    rng = np.random.default_rng(5)
    out = {}
    for d in (12, 16):
        x = prix.array(rng.uniform(-1, 1, (3, d)).astype(np.float32), src=0)
        for name, mod in (("ln", nn.LayerNorm(d)), ("rms", nn.RMSNorm(d))):
            mod.make_private(src=0)
            # Warmup once so OnlineDealer static weight masks are opened.
            _ = mod(x)
            c.set_verbosity(True)
            c.reset_communication_stats()
            _ = mod(x)
            out[(name, d)] = int(c.comm_rounds)
            c.set_verbosity(False)
    return out


def _radix4_lengths_party():
    """Worker testing radix4_tree max and argmax across lengths and PRGs."""
    c = prix.comm.get()
    rng = np.random.default_rng(99)
    lengths = [1, 2, 3, 4, 5, 6, 7, 14, 16, 17, 128]
    results = {}
    with prix.cfg.temp_override({"functions.max.method": "radix4_tree"}):
        for n in lengths:
            arr_np = rng.uniform(-5.0, 5.0, size=(3, n)).astype(np.float32)
            x = prix.array(arr_np, src=0)
            c.set_verbosity(True)
            c.reset_communication_stats()
            y = x.max(dim=-1, keepdim=False, return_argmax=False)
            rds = int(c.comm_rounds)
            c.set_verbosity(False)
            results[n] = (rds, arr_np, np.asarray(y.reconstruct()))

        arr_ag = np.array(
            [[-3.0, 1.5, 4.2, -0.5, 2.1], [5.0, -1.0, 0.2, 3.3, 4.9]],
            dtype=np.float32,
        )
        x_ag = prix.array(arr_ag, src=0)
        idx_got = np.asarray(x_ag.argmax(dim=-1, one_hot=False).reconstruct())
        all_max_got = float(x_ag.max().reconstruct())
    return results, arr_ag, idx_got, all_max_got


def _parity_build_model():
    import prix.nn as nn
    import prix.nn.base as mod

    mod._PARAM_KEY = None
    return nn.Sequential(
        nn.LayerNorm(16),
        nn.MultiheadAttention(16, 4),
    )


def _parity_forward(model, x):
    ln, mha = model[0], model[1]
    h = ln(x)
    with prix.cfg.temp_override({"functions.max.method": "radix4_tree"}):
        return mha(h)


def _parity_trace_step():
    model = _parity_build_model()
    model.make_private(src=0)
    x = prix.array(np.zeros((1, 16, 16), dtype=np.float32), src=1)
    _parity_forward(model, x)


def _parity_gen_dir_party(trace_json, out_dir):
    import prix.dealer as dealer

    return dealer.generate_to_dir(trace_json, out_dir, n=1, compress=False)


def _parity_live_party():
    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats

    c = prix.comm.get()
    rng = np.random.default_rng(77)
    xa = rng.normal(size=(1, 16, 16)).astype(np.float32)
    model = _parity_build_model()
    ref = np.asarray(_parity_forward(model, xa))
    model.make_private(src=0)
    x = prix.array(xa, src=1)
    # Warmup once so OnlineDealer static weight masks are opened before timing.
    _ = _parity_forward(model, x)

    reset_preproc_stats()
    c.set_verbosity(True)
    c.reset_communication_stats()
    y = _parity_forward(model, x)
    rounds = int(c.comm_rounds)
    nbytes = int(c.comm_bytes)
    c.set_verbosity(False)
    ks = get_preproc_stats()
    return {
        "rounds": rounds,
        "bytes": nbytes,
        "key_bytes_l128": int(ks["bytes_l128"]),
        "got": np.asarray(y.reconstruct()),
        "ref": ref,
    }


def _parity_replay_party(source, files_dir=None):
    import prix.dealer as dealer

    c = prix.comm.get()
    rank = c.get_rank()
    rng = np.random.default_rng(77)
    xa = rng.normal(size=(1, 16, 16)).astype(np.float32)
    model = _parity_build_model()
    ref = np.asarray(_parity_forward(model, xa))
    model.make_private(src=0)

    if source == "offline":
        setup = dealer.receive_setup()
        pre = dealer.receive()
    else:
        setup = dealer.load(f"{files_dir}/setup_party{rank}.prixpre")
        pre = dealer.load(f"{files_dir}/party{rank}_00000.prixpre")
    dealer.bind_setup(setup)
    dealer.prepare(pre)

    executed = []

    class _Innermost:
        def call(self, dealer_obj, name, call, *a, **k):
            executed.append(name)
            return call(*a, **k)

    x = prix.array(xa, src=1)
    with dealer.replay(pre):
        icpt = _Innermost()
        dealer.push_interceptor(icpt)
        try:
            c.set_verbosity(True)
            c.reset_communication_stats()
            y = _parity_forward(model, x)
            rounds = int(c.comm_rounds)
            nbytes = int(c.comm_bytes)
            c.set_verbosity(False)
        finally:
            dealer.pop_interceptor(icpt)
    return {
        "rounds": rounds,
        "bytes": nbytes,
        "key_bytes_l128": int(pre.meta["key_bytes_1p_l128"]),
        "executed": executed,
        "got": np.asarray(y.reconstruct()),
        "ref": ref,
    }


class TestLayerNormSoftmaxAttentionOpts(unittest.TestCase):
    """Tests for LayerNorm, Softmax, radix4_tree max, and scaled QK^T."""

    def test_layernorm_rmsnorm_softmax_and_bert_rounds(self):
        """Pin LayerNorm, RMSNorm, Softmax, and BERT rounds (fusefss/sigma)."""
        r_ff = prix.run(
            _ln_sm_bert_rounds_party, False, world_size=2, mode="fusefss"
        )
        self.assertEqual(r_ff["ln_rounds"], 7)
        self.assertEqual(r_ff["rms_rounds"], 6)
        self.assertEqual(r_ff["sm_rounds"], 20)
        self.assertLess(r_ff["bert_mae"], 5e-3)
        self.assertLess(r_ff["bert_layer_mae"], 5e-3)

        # Reference checks
        x_ln = r_ff["x_ln"]
        mu = x_ln.mean(axis=-1, keepdims=True)
        var = x_ln.var(axis=-1, keepdims=True)
        ln_ref = (x_ln - mu) / np.sqrt(var + 1e-5) * r_ff["ln_w"] + r_ff["ln_b"]
        np.testing.assert_allclose(r_ff["ln_got"], ln_ref, atol=1e-2)

        rms_ref = (
            x_ln
            / np.sqrt(np.mean(x_ln * x_ln, axis=-1, keepdims=True) + 1e-5)
            * r_ff["rms_w"]
        )
        np.testing.assert_allclose(r_ff["rms_got"], rms_ref, atol=1e-2)

        ex = np.exp(r_ff["x_sm"] - r_ff["x_sm"].max(axis=-1, keepdims=True))
        sm_ref = ex / ex.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(r_ff["sm_got"], sm_ref, atol=5e-3)

        # radix4_tree max: saves 6 rounds on L=128 Softmax (20 -> 14)
        r_r4 = prix.run(
            _ln_sm_bert_rounds_party, True, False, world_size=2, mode="fusefss"
        )
        self.assertEqual(r_r4["sm_rounds"], 14)
        np.testing.assert_allclose(r_r4["sm_got"], sm_ref, atol=5e-3)

        # sigma keeps 11-round LN, 10-round RMSNorm, 28-round Softmax
        r_sig = prix.run(
            _ln_sm_bert_rounds_party, False, False, world_size=2, mode="sigma"
        )
        self.assertEqual(r_sig["ln_rounds"], 11)
        self.assertEqual(r_sig["rms_rounds"], 10)
        self.assertEqual(r_sig["sm_rounds"], 28)
        np.testing.assert_allclose(r_sig["ln_got"], ln_ref, atol=2e-2)

    def test_scaled_matmul_and_layernorm_variants_across_modes(self):
        """Scaled matmul and fused LayerNorm work across presets & 3PC."""
        for mode, ws, atol in [
            ("fusefss", 2, 1e-2),
            ("sigma", 2, 2e-2),
            ("wave", 2, 2e-2),
            ("curl", 2, 5e-2),
            ("curl", 3, 5e-2),
            ("poly", 2, 2e-2),
        ]:
            r = prix.run(
                _scaled_matmul_and_ln_variants_party,
                world_size=ws,
                mode=mode,
                timeout=600,
            )
            ab_ref = r["a"] @ r["b"]
            abd_ref = (r["a"] @ r["wa"]) @ (r["b"] @ r["wb"])
            for s, (rds_fold, rds_unfold, prec, got) in r["base"].items():
                self.assertEqual(prec, 16, f"{mode}/ws={ws}/s={s}")
                if s != 0.0:
                    # A non-power-of-two scale folds only where the product
                    # already carries the mantissa's bits (deferred GEMM).
                    pow2 = math.frexp(abs(s))[0] == 0.5
                    if pow2 and mode != "fusefss":
                        self.assertLess(
                            rds_fold, rds_unfold, f"{mode}/ws={ws}/s={s}"
                        )
                    else:
                        self.assertLessEqual(
                            rds_fold, rds_unfold, f"{mode}/ws={ws}/s={s}"
                        )
                np.testing.assert_allclose(
                    got, ab_ref * s, atol=3e-3, err_msg=f"{mode}/base/s={s}"
                )
            for s, (rds_d, rds_d_unfold, prec_d, got_d) in r["defer"].items():
                self.assertEqual(prec_d, 16, f"{mode}/defer/s={s}")
                if s != 0.0:
                    if math.frexp(abs(s))[0] == 0.5:
                        self.assertLess(
                            rds_d, rds_d_unfold, f"{mode}/defer/ws={ws}/s={s}"
                        )
                    else:
                        self.assertLessEqual(
                            rds_d, rds_d_unfold, f"{mode}/defer/ws={ws}/s={s}"
                        )
                np.testing.assert_allclose(
                    got_d, abd_ref * s, atol=5e-3, err_msg=f"{mode}/defer/s={s}"
                )

            np.testing.assert_allclose(r["gx_fold"], r["gx_ref"], atol=1e-3)
            np.testing.assert_allclose(r["gy_fold"], r["gy_ref"], atol=1e-3)

            x = r["x_ln"]
            ln0 = (x - x.mean(-1, keepdims=True)) / np.sqrt(
                x.var(-1, keepdims=True) + 1e-5
            )
            np.testing.assert_allclose(
                r["out_none"], ln0, atol=atol, err_msg=f"{mode}/ln_none"
            )
            np.testing.assert_allclose(
                r["out_pub"],
                ln0 * r["w_pub"] + r["b_pub"],
                atol=atol,
                err_msg=f"{mode}/ln_pub",
            )
            np.testing.assert_allclose(
                r["out_priv"],
                ln0 * r["w_pub"] + r["b_pub"],
                atol=atol,
                err_msg=f"{mode}/ln_priv",
            )
            if mode == "fusefss":
                xb = r["x_big"]
                big_ref = (
                    (xb - xb.mean(-1, keepdims=True))
                    / np.sqrt(xb.var(-1, keepdims=True) + 1e-5)
                    * r["w_big"]
                )
                np.testing.assert_allclose(
                    r["out_big"],
                    big_ref,
                    rtol=1.5e-2,
                    atol=5e-2,
                    err_msg=f"{mode}/ln_big",
                )
            np.testing.assert_allclose(
                r["out_mod"],
                ln0 * r["ln_mod_w"] + r["ln_mod_b"],
                atol=atol,
                err_msg=f"{mode}/ln_mod",
            )
            self.assertTrue(np.all(np.isfinite(r["ag_ln_gx"])))
            self.assertTrue(np.all(np.isfinite(r["ag_ln_gw"])))

    def test_norm_rounds_across_modes(self):
        """Pin private-weight LayerNorm / RMSNorm rounds per preset.

        Row width 12 folds `_out_scale` directly into `inv_sqrt` tables for
        `spline`, `bior_scaled`, and `spline_lut_scaled`, matching width 16 on
        `wave` too. RMSNorm skips LayerNorm's mean, saving one truncation:
        1 round under SIGMA's ARS or TruncPr, 2 under Step-ARS (non-FSS).
        """
        prob = {"encoder.truncation": "prob", "encoder.lut_indexing": "prob"}
        for mode, ov, ln16, ln12, saved in [
            ("fusefss", {}, 7, 7, 1),
            ("sigma", {}, 11, 11, 1),
            ("wave", {}, 8, 8, 1),
            ("curl", {}, 12, 12, 2),
            ("curl", prob, 9, 9, 1),
            ("poly", {}, 65, 65, 2),
            ("poly", prob, 42, 42, 1),
        ]:
            tag = f"{mode}{'_prob' if ov else ''}"
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                with prix.cfg.temp_override(ov):
                    r = prix.run(_norm_rounds_party, world_size=2)
            self.assertEqual(r[("ln", 16)], ln16, f"{tag}/ln16")
            self.assertEqual(r[("ln", 12)], ln12, f"{tag}/ln12")
            self.assertEqual(r[("rms", 16)], ln16 - saved, f"{tag}/rms16")
            self.assertEqual(r[("rms", 12)], ln12 - saved, f"{tag}/rms12")

    def test_radix4_tree_lengths_and_prgs(self):
        """radix4_tree hits 2*ceil(log_4(n)) rounds under auto & chacha12."""

        for fss_prg in ("auto", "chacha12"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("sigma")
                with prix.cfg.temp_override(
                    {
                        "mpc.fss_prg": fss_prg,
                        "mpc.prng": (
                            "chacha12" if fss_prg == "chacha12" else "auto"
                        ),
                    }
                ):
                    res, arr_ag, idx_got, all_max_got = prix.run(
                        _radix4_lengths_party, world_size=2
                    )
            for n, (rds, arr_np, got) in res.items():
                exp_rds = 0 if n <= 1 else 2 * int(math.ceil(math.log(n, 4)))
                self.assertEqual(rds, exp_rds, f"{fss_prg}/n={n}")
                np.testing.assert_allclose(
                    got,
                    arr_np.max(axis=-1),
                    atol=2e-4,
                    err_msg=f"{fss_prg}/n={n}",
                )
            np.testing.assert_array_equal(
                np.round(idx_got).astype(int), np.argmax(arr_ag, axis=-1)
            )
            self.assertAlmostEqual(all_max_got, float(arr_ag.max()), places=3)

    def test_four_dealer_parity_with_radix4_and_fused_norm_attn(self):
        """All 4 dealers match rounds, online bytes, and preprocessing keys."""
        import tempfile

        import prix.dealer as dealer

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fusefss")
            r_online = prix.run(_parity_live_party, world_size=2, timeout=600)

            with prix.cfg.temp_override(
                {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}
            ):
                r_sim = prix.run(_parity_live_party, world_size=2, timeout=600)

            tr = dealer.trace(_parity_trace_step, world_size=2)
            r3_items = [
                it for it in tr.items if it[0] == "generate_radix4_max_key"
            ]
            self.assertGreater(len(r3_items), 0)

            with prix.cfg.temp_override({"mpc.dealer": "offline"}):
                r_offline = prix.run(
                    _parity_replay_party,
                    "offline",
                    world_size=2,
                    dealer=dealer.Job(tr, n=1),
                    timeout=600,
                )

            with tempfile.TemporaryDirectory() as d:
                prix.run(_parity_gen_dir_party, tr.to_json(), d, world_size=1)
                with prix.cfg.temp_override({"mpc.dealer": "files"}):
                    r_files = prix.run(
                        _parity_replay_party,
                        "files",
                        d,
                        world_size=2,
                        timeout=600,
                    )

        self.assertEqual(r_offline["executed"], [])
        self.assertEqual(r_files["executed"], [])
        for tag, r in [
            ("simulated", r_sim),
            ("offline", r_offline),
            ("files", r_files),
        ]:
            self.assertEqual(r["rounds"], r_online["rounds"], f"{tag}/rounds")
            self.assertEqual(r["bytes"], r_online["bytes"], f"{tag}/bytes")
            self.assertEqual(
                r["key_bytes_l128"],
                r_online["key_bytes_l128"],
                f"{tag}/key_bytes_l128",
            )
            np.testing.assert_allclose(
                r["got"], r["ref"], atol=2e-2, err_msg=f"{tag}/acc"
            )
        np.testing.assert_allclose(r_online["got"], r_online["ref"], atol=2e-2)

    def test_sigma_trunc_multi_hardware_parity_and_ffi(self):
        """Pin AES FFI, ChaCha12 uint32/tiled parity, buckets, and e2e runs."""
        import jax
        import jax.numpy as jnp

        from prix.fss import truncation as trunc
        from prix.runtime import csrc_loader

        # 1. Bucket boundaries for ChaCha XLA CW padding.
        for lvls, exp_b in [
            (0, 17),
            (1, 17),
            (13, 17),
            (17, 17),
            (18, 32),
            (27, 32),
            (32, 32),
            (33, 61),
            (61, 61),
        ]:
            self.assertEqual(trunc._dcf_pad_bucket(lvls), exp_b)

        # 2. Bit-exact parity across f=1..62/64, shapes, and party IDs.
        rng = np.random.default_rng(2026)
        prgs = ["chacha12"]
        if jax.default_backend() == "cpu" and csrc_loader.aes_available():
            prgs.append("aes128-ni")

        cases = [
            ((137,), nb)
            for nb in (1, 2, 3, 4, 8, 14, 16, 19, 20, 30, 34, 42, 62)
        ] + [(sh, 16) for sh in ((0,), (1,), (13,), (128,), (3, 5))]
        for prg in prgs:
            with prix.cfg.temp_override({"mpc.fss_prg": prg, "mpc.prng": prg}):
                for shape, nb in cases:
                    k0 = jnp.asarray(
                        rng.integers(
                            0, 1 << 63, size=(2,) + shape, dtype=np.uint64
                        )
                    )
                    k1 = jnp.asarray(
                        rng.integers(
                            0, 1 << 63, size=(2,) + shape, dtype=np.uint64
                        )
                    )
                    r_hi0 = rng.integers(
                        -(1 << 60), 1 << 60, size=shape, dtype=np.int64
                    )
                    msb0 = rng.integers(
                        -(1 << 60), 1 << 60, size=shape, dtype=np.int64
                    )
                    r0 = rng.integers(
                        -(1 << 62), 1 << 62, size=shape, dtype=np.int64
                    )
                    r1 = rng.integers(
                        -(1 << 62), 1 << 62, size=shape, dtype=np.int64
                    )
                    r_u = np.asarray(r0 + r1, dtype=np.uint64)
                    mask_u = np.uint64((1 << nb) - 1)
                    r_lo = jnp.asarray(r_u & mask_u)
                    r_hi = (r_u >> np.uint64(nb)).astype(np.int64)
                    r_hi1 = r_hi - r_hi0
                    msb_r = (r_u >> np.uint64(63)).astype(np.int64)
                    msb1 = msb_r - msb0

                    x0 = rng.integers(
                        -(1 << 60), 1 << 60, size=shape, dtype=np.int64
                    )
                    x1 = rng.integers(
                        -(1 << 60), 1 << 60, size=shape, dtype=np.int64
                    )
                    x_sum = x0 + x1
                    x_hat = x_sum + (1 << 62) + (1 << (nb - 1)) + r0 + r1
                    xh = jnp.asarray(x_hat)

                    cw, vcw, gcw = trunc.dcf_gen_arith_jit(r_lo, k0, k1, nb)
                    d0 = np.asarray(
                        trunc.dcf_eval_arith_jit(
                            jnp.asarray(x_hat, dtype=np.uint64),
                            k0,
                            cw,
                            vcw,
                            gcw,
                            0,
                            nb,
                        )
                    )
                    d1 = np.asarray(
                        trunc.dcf_eval_arith_jit(
                            jnp.asarray(x_hat, dtype=np.uint64),
                            k1,
                            cw,
                            vcw,
                            gcw,
                            1,
                            nb,
                        )
                    )
                    x_u = np.asarray(x_hat, dtype=np.uint64)
                    exp_dcf = ((x_u & mask_u) < (r_u & mask_u)).astype(np.int64)
                    np.testing.assert_array_equal(
                        d0 + d1,
                        exp_dcf,
                        err_msg=f"{prg}/dcf shape={shape} nb={nb}",
                    )

                    tr0 = np.asarray(
                        trunc._sigma_tr_eval_jit(
                            xh, jnp.asarray(r_hi0), k0, cw, vcw, gcw, 0, nb
                        )
                    )
                    tr1 = np.asarray(
                        trunc._sigma_tr_eval_jit(
                            xh, jnp.asarray(r_hi1), k1, cw, vcw, gcw, 1, nb
                        )
                    )
                    mod_mask = np.uint64((1 << (64 - nb)) - 1)
                    x_sh_u = np.asarray(
                        x_sum + (1 << 62) + (1 << (nb - 1)), dtype=np.uint64
                    )
                    exp_tr = (x_sh_u >> np.uint64(nb)) & mod_mask
                    np.testing.assert_array_equal(
                        (tr0 + tr1).astype(np.uint64) & mod_mask,
                        exp_tr,
                        err_msg=f"{prg}/tr shape={shape} nb={nb}",
                    )

                    a0 = np.asarray(
                        trunc._sigma_ars_eval_jit(
                            xh,
                            jnp.asarray(r_hi0),
                            jnp.asarray(msb0),
                            k0,
                            cw,
                            vcw,
                            gcw,
                            0,
                            nb,
                        )
                    )
                    a1 = np.asarray(
                        trunc._sigma_ars_eval_jit(
                            xh,
                            jnp.asarray(r_hi1),
                            jnp.asarray(msb1),
                            k1,
                            cw,
                            vcw,
                            gcw,
                            1,
                            nb,
                        )
                    )
                    np.testing.assert_array_equal(
                        a0 + a1,
                        (x_sum + (1 << (nb - 1))) >> nb,
                        err_msg=f"{prg}/ars shape={shape} nb={nb}",
                    )

        # 3. Verify ChaCha XLA VMEM/L2 tiling matches untiled (multiple + tail).
        orig_lanes = trunc._fss_eval_lanes
        with prix.cfg.temp_override(
            {"mpc.fss_prg": "chacha12", "mpc.prng": "chacha12"}
        ):
            for n in (32, 64, 77):
                f = 16
                r_lo = jnp.asarray(
                    rng.integers(0, 1 << f, size=(n,), dtype=np.uint64)
                )
                k0 = jnp.asarray(
                    rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                )
                k1 = jnp.asarray(
                    rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                )
                xh = jnp.asarray(
                    rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
                )
                rhi = jnp.asarray(
                    rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
                )
                msb = jnp.asarray(
                    rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
                )
                cw_u, vcw_u, gcw_u = trunc.dcf_gen_arith_jit(r_lo, k0, k1, f)
                y_u = np.asarray(
                    trunc._sigma_ars_eval_jit(
                        xh, rhi, msb, k0, cw_u, vcw_u, gcw_u, 1, f
                    )
                )
                trunc._fss_eval_lanes = lambda: 32
                trunc._dcf_gen_arith_xla_jit._cache.clear()
                trunc._sigma_ars_eval_xla_jit._cache.clear()
                try:
                    cw_t, vcw_t, gcw_t = trunc.dcf_gen_arith_jit(
                        r_lo, k0, k1, f
                    )
                    y_t = np.asarray(
                        trunc._sigma_ars_eval_jit(
                            xh, rhi, msb, k0, cw_t, vcw_t, gcw_t, 1, f
                        )
                    )
                finally:
                    trunc._fss_eval_lanes = orig_lanes
                    trunc._dcf_gen_arith_xla_jit._cache.clear()
                    trunc._sigma_ars_eval_xla_jit._cache.clear()
                np.testing.assert_array_equal(
                    np.asarray(cw_t), np.asarray(cw_u)
                )
                np.testing.assert_array_equal(
                    np.asarray(vcw_t), np.asarray(vcw_u)
                )
                np.testing.assert_array_equal(
                    np.asarray(gcw_t), np.asarray(gcw_u)
                )
                np.testing.assert_array_equal(y_t, y_u)

        # 4. On CPU with AES-NI, check zero-copy XLA FFI & P0/P1 sharing.
        if jax.default_backend() == "cpu" and csrc_loader.aes_available():
            self.assertTrue(csrc_loader.ensure_aes_fss_ffi())
            with prix.cfg.temp_override(
                {"mpc.fss_prg": "aes128-ni", "mpc.prng": "aes128-ni"}
            ):
                n = 16
                f = 16
                x0 = jnp.zeros((n,), dtype=jnp.int64)
                s0 = jnp.zeros((2, n), dtype=jnp.uint64)
                cw0 = jnp.zeros((f - 3, 2, n), dtype=jnp.uint64)
                vcw0 = jnp.zeros((f - 3, n), dtype=jnp.int64)
                gcw0 = jnp.zeros((8, n), dtype=jnp.int64)
                jax.block_until_ready(
                    trunc._sigma_ars_eval_jit(
                        x0, x0, x0, s0, cw0, vcw0, gcw0, 0, f
                    )
                )
                jf = trunc._sigma_ars_eval_aes_jit._cache[
                    ("aes128-ni", "aes128-ni", False)
                ]
                csz_after_p0 = jf._cache_size()
                jax.block_until_ready(
                    trunc._sigma_ars_eval_jit(
                        x0, x0, x0, s0, cw0, vcw0, gcw0, 1, f
                    )
                )
                self.assertEqual(jf._cache_size(), csz_after_p0)
                hlo = jf.lower(
                    x0, x0, x0, s0, cw0, vcw0, gcw0, 0, f=f
                ).as_text()
                self.assertIn("prix_aes128_sigma_ars_eval", hlo)
                self.assertNotIn("pure_callback", hlo)

        # 5. End-to-end spline `sigma_ars_trunc` and `batch_trunc` parity.
        for tag, ov in [
            ("online_auto", {}),
            (
                "sim_auto",
                {"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
            ),
            (
                "online_chacha12",
                {"mpc.fss_prg": "chacha12", "mpc.prng": "chacha12"},
            ),
        ]:
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("spline")
                with prix.cfg.temp_override(ov):
                    r = prix.run(
                        _sigma_ars_e2e_party, world_size=2, timeout=180
                    )
            self.assertEqual(r["b1_rounds"], 1, f"{tag}/b1_rounds")
            self.assertEqual(r["b1_bytes"], 128 * 8, f"{tag}/b1_bytes")
            self.assertEqual(r["b1_prec"], 32, f"{tag}/b1_prec")
            self.assertEqual(r["b2_rounds"], 1, f"{tag}/b2_rounds")
            self.assertEqual(r["b2_bytes"], (128 + 64) * 8, f"{tag}/b2_bytes")
            exp_p1_rn = (r["p1_plain"] + (1 << 15)) >> 16
            exp_p2_rn = (r["p2_plain"] + (1 << 11)) >> 12
            np.testing.assert_array_equal(
                r["b1_raw"], exp_p1_rn, err_msg=f"{tag}/b1"
            )
            np.testing.assert_array_equal(
                r["b2_0_raw"], exp_p1_rn, err_msg=f"{tag}/b2_0"
            )
            np.testing.assert_array_equal(
                r["b2_1_raw"], exp_p2_rn, err_msg=f"{tag}/b2_1"
            )
            np.testing.assert_array_equal(
                r["y_rn_raw"], exp_p1_rn, err_msg=f"{tag}/y_rn"
            )
            np.testing.assert_array_equal(
                r["y_fl_raw"], r["p1_plain"] >> 16, err_msg=f"{tag}/y_fl"
            )

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for default, fss, and fss_lut optimizations."""

import os
import sys
import unittest

import numpy as np
from scipy.special import erf

import prix
from prix.dealer import get_preproc_stats
from prix.dealer import reset_preproc_stats

_BENCH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)
from variants_ablation import ABLATION_VARIANTS  # noqa: E402


def _load(mode):
    """Loads preset `mode` or the `fss_lut` variant (fss, default's tables)."""
    if mode == "fss_lut":
        base, overrides, _ = ABLATION_VARIANTS["fss_lut"]
        prix.cfg.load_config(base)
        for k, v in overrides.items():
            setattr(prix.cfg, k, v)
    else:
        prix.cfg.load_config(mode)


def _fss_ops_party():
    """Worker evaluating fss_lut operations."""
    c = prix.comm.get()
    x_np = np.linspace(-6.0, 6.0, 256, dtype=np.float32)
    x_pos_np = np.linspace(0.0, 10.0, 256, dtype=np.float32)
    s_np = (np.random.RandomState(42).randn(4, 128) * 0.05).astype(np.float32)
    knots = [
        2.0**-16,
        2.0**-14,
        2.0**-10,
        2.0**-5,
        0.25,
        1.0,
        16.0,
        500.0,
        42175.0,
    ]
    v_np = np.array(knots * 8)[:64].astype(np.float32)

    x = prix.array(x_np, src=0)
    x_neg = -prix.array(x_pos_np, src=0)
    s = prix.array(s_np, src=0)
    v = prix.array(v_np, src=0)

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
        res[name] = (rounds, nbytes, np.asarray(y.reconstruct()))

    # Softmax on (4, 128)
    c.set_verbosity(True)
    c.reset_communication_stats()
    sm = s.softmax(dim=-1)
    sm_rounds = int(c.comm_rounds)
    c.set_verbosity(False)
    res["softmax"] = (sm_rounds, np.asarray(sm.reconstruct()))

    # inv_sqrt on N = 64
    c.set_verbosity(True)
    c.reset_communication_stats()
    reset_preproc_stats()
    inv = v.inv_sqrt()
    inv_rounds = int(c.comm_rounds)
    inv_bytes = int(c.comm_bytes)
    c.set_verbosity(False)
    key_bytes = get_preproc_stats()["bytes_l128"]
    res["inv_sqrt"] = (
        inv_rounds,
        inv_bytes,
        key_bytes,
        np.asarray(inv.reconstruct()),
    )
    res["x_np"] = x_np
    res["x_pos_np"] = x_pos_np
    res["s_np"] = s_np
    res["v_np"] = v_np
    return res


def _default_coalesced_party(defer_shift):
    """Worker evaluating default mode with and without deferred shift."""
    c = prix.comm.get()
    x_np = np.linspace(-4.0, 4.0, 64, dtype=np.float32)
    v_np = np.array([0.01, 0.25, 1.0, 16.0, 500.0, 10000.0], dtype=np.float32)
    w_np = np.ones((64, 32), dtype=np.float32) * 0.05

    res = {}
    for name, arr, fn in [
        ("gelu", prix.array(x_np, src=0), lambda a: a.gelu()),
        ("silu", prix.array(x_np, src=0), lambda a: a.silu()),
        ("inv_sqrt", prix.array(v_np, src=0), lambda a: a.inv_sqrt()),
    ]:
        c.set_verbosity(True)
        c.reset_communication_stats()
        out = fn(arr)
        r = int(c.comm_rounds)
        c.set_verbosity(False)
        prec = int(out.precision)
        res[name] = (r, prec, np.asarray(out.reconstruct()))

    if defer_shift:
        x = prix.array(x_np.reshape(2, 32), src=0)
        w = prix.array(w_np[:32, :16], src=1)
        c.set_verbosity(True)
        c.reset_communication_stats()
        prod = x.gelu() @ w
        r_prod = int(c.comm_rounds)
        c.set_verbosity(False)
        res["matmul"] = (
            r_prod,
            int(prod.precision),
            np.asarray(prod.reconstruct()),
        )
    res["x_np"] = x_np
    res["v_np"] = v_np
    return res


def _fss_spline_party():
    """Worker evaluating fss mode spline gates."""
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

    # (x.gelu() @ w): 1-round gelu + 1-round beaver + 1-round truncpr = 3 rounds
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
        if mode == "fss":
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


class TestDefaultFSSOptimizations(unittest.TestCase):
    """Regression test suite for default, fss, and fss_lut optimizations."""

    def test_fss_lut_shared_mask_gates_and_inv_sqrt_online_and_simulated(self):
        """Test fss_lut 3-round shared mask gates and unshifted inv_sqrt."""
        results = {}
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                _load("fss_lut")
                prix.cfg.mpc.dealer = dlr
                prix.cfg.mpc.simulated_dealer = dlr == "simulated"
                r = prix.run(_fss_ops_party, world_size=2, timeout=600)
                results[dlr] = r

            # (1) Gates take 3 rounds and 14400 bytes (56.25 B/elem for N=256)
            x64 = r["x_np"].astype(np.float64)
            ref_dict = {
                "gelu": 0.5 * x64 * (1.0 + erf(x64 / np.sqrt(2.0))),
                "silu": x64 / (1.0 + np.exp(-x64)),
                "sigmoid": 1.0 / (1.0 + np.exp(-x64)),
                "tanh": np.tanh(x64),
                "erf": erf(x64),
            }
            for name, ref in ref_dict.items():
                rounds, nbytes, got = r[name]
                self.assertEqual(rounds, 3, f"{dlr}/{name}")
                self.assertEqual(nbytes, 14400, f"{dlr}/{name}")
                np.testing.assert_allclose(
                    got, ref, atol=5e-3, err_msg=f"{dlr}/{name}"
                )

            # (2) exp(-x): 3 rounds and 14368 bytes (56.125 B/elem for N=256)
            x_pos64 = r["x_pos_np"].astype(np.float64)
            exp_rounds, exp_bytes, exp_got = r["exp"]
            self.assertEqual(exp_rounds, 3, f"{dlr}/exp")
            self.assertEqual(exp_bytes, 14368, f"{dlr}/exp")
            np.testing.assert_allclose(
                exp_got,
                np.exp(-x_pos64),
                atol=5e-3,
                err_msg=f"{dlr}/exp",
            )

            # (3) Softmax takes 22 rounds and rows sum to 1.0
            sm_rounds, sm_got = r["softmax"]
            self.assertEqual(sm_rounds, 22, f"{dlr}/softmax")
            s64 = r["s_np"].astype(np.float64)
            sm_ref = np.exp(s64 - s64.max(-1, keepdims=True))
            sm_ref = sm_ref / sm_ref.sum(-1, keepdims=True)
            np.testing.assert_allclose(
                sm_got, sm_ref, atol=2e-3, err_msg=f"{dlr}/softmax"
            )
            np.testing.assert_allclose(
                sm_got.sum(-1), 1.0, atol=5e-3, err_msg=f"{dlr}/softmax_sum"
            )

            # (4) inv_sqrt takes 3 rounds, 12840 bytes (200.625 B/elem for N=64)
            inv_rounds, inv_bytes, key_bytes, inv_got = r["inv_sqrt"]
            self.assertEqual(inv_rounds, 3, f"{dlr}/inv_sqrt")
            self.assertEqual(inv_bytes, 12840, f"{dlr}/inv_sqrt")
            v64 = r["v_np"].astype(np.float64)
            np.testing.assert_allclose(
                inv_got,
                v64**-0.5,
                rtol=2e-3,
                atol=2.0**-15,
                err_msg=f"{dlr}/inv_sqrt",
            )
            if dlr == "simulated":
                # Key size drops below 4500 B/elem due to per-window j_k
                self.assertLess(key_bytes / 64.0, 4500.0)

        # (5) simulated and online dealers keep identical rounds/online bytes
        for k in ("gelu", "silu", "sigmoid", "tanh", "erf", "exp"):
            self.assertEqual(
                results["simulated"][k][:2], results["online"][k][:2], k
            )
        self.assertEqual(
            results["simulated"]["softmax"][0], results["online"]["softmax"][0]
        )
        self.assertEqual(
            results["simulated"]["inv_sqrt"][:2],
            results["online"]["inv_sqrt"][:2],
        )

    def test_default_coalesced_and_deferred_shift_2pc_and_3pc(self):
        """Test default coalesced exact truncmod and bior_defer_shift."""
        for ws in (2, 3):
            # Default preset: 7 rounds for gelu, silu, and inv_sqrt
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("default")
                r = prix.run(
                    _default_coalesced_party,
                    False,
                    world_size=ws,
                    timeout=600,
                )
            for k in ("gelu", "silu", "inv_sqrt"):
                self.assertEqual(r[k][0], 7, f"{ws}p/default/{k}")
                self.assertEqual(r[k][1], 16, f"{ws}p/default/{k}_prec")

            x64 = r["x_np"].astype(np.float64)
            np.testing.assert_allclose(
                r["gelu"][2],
                0.5 * x64 * (1.0 + erf(x64 / np.sqrt(2.0))),
                atol=5e-3,
                err_msg=f"{ws}p/default/gelu",
            )
            v64 = r["v_np"].astype(np.float64)
            np.testing.assert_allclose(
                r["inv_sqrt"][2],
                v64**-0.5,
                rtol=2e-3,
                atol=2.0**-15,
                err_msg=f"{ws}p/default/inv_sqrt",
            )

            # bior_defer_shift: True -> 6 rounds standalone, folds in matmul
            ov = {
                "encoder.bior_defer_shift": True,
                "encoder.bior_scale_bits": 12,
            }
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("default")
                for k, val in ov.items():
                    setattr(prix.cfg, k, val)
                r_def = prix.run(
                    _default_coalesced_party,
                    True,
                    world_size=ws,
                    timeout=600,
                )
            for k in ("gelu", "silu", "inv_sqrt"):
                self.assertEqual(r_def[k][0], 6, f"{ws}p/defer/{k}")
            for k in ("gelu", "silu"):
                self.assertEqual(r_def[k][1], 28, f"{ws}p/defer/{k}_prec")
            self.assertEqual(
                r_def["inv_sqrt"][1], 36, f"{ws}p/defer/inv_sqrt_prec"
            )

            # matmul folds >> 12 back to precision 16
            prod_rounds, prod_prec, prod_val = r_def["matmul"]
            self.assertEqual(prod_prec, 16, f"{ws}p/matmul_prec")
            # x_mat (2, 32), w_mat (32, 16)
            x_mat = r_def["x_np"].reshape(2, 32).astype(np.float64)
            w_mat = (np.ones((32, 16), dtype=np.float32) * 0.05).astype(
                np.float64
            )
            ref_gelu = 0.5 * x_mat * (1.0 + erf(x_mat / np.sqrt(2.0)))
            ref_matmul = ref_gelu @ w_mat
            np.testing.assert_allclose(
                prod_val, ref_matmul, atol=1e-2, err_msg=f"{ws}p/matmul"
            )

    def test_fss_preset_and_offline_replay(self):
        """Test fss preset spline gates and offline preprocessing replay."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fss")
            r = prix.run(_fss_spline_party, world_size=2, timeout=600)

        # 1 round and 2048 bytes (8 B/elem for N=256) at precision 30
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
            self.assertEqual(rounds, 1, f"fss/{name}_rounds")
            self.assertEqual(nbytes, 2048, f"fss/{name}_bytes")
            self.assertEqual(prec, 30, f"fss/{name}_prec")
            np.testing.assert_allclose(
                got, ref, atol=5e-3, err_msg=f"fss/{name}"
            )

        # exp in 1 round, 2048 bytes
        x_pos64 = r["x_pos_np"].astype(np.float64)
        exp_rounds, exp_bytes, exp_prec, exp_got = r["exp"]
        self.assertEqual(exp_rounds, 1, "fss/exp_rounds")
        self.assertEqual(exp_bytes, 2048, "fss/exp_bytes")
        self.assertEqual(exp_prec, 30, "fss/exp_prec")
        np.testing.assert_allclose(
            exp_got, np.exp(-x_pos64), atol=5e-3, err_msg="fss/exp"
        )

        # (x.gelu() @ w) executes in 3 rounds total: 1 gate + 1 open + 1 TruncPr
        prod_rounds, prod_prec, prod_val = r["prod"]
        self.assertEqual(prod_rounds, 3, "fss/prod_rounds")
        self.assertEqual(prod_prec, 16, "fss/prod_prec")

        # Softmax on (4, 128) executes in 20 rounds
        sm_rounds, sm_got = r["softmax"]
        self.assertEqual(sm_rounds, 20, "fss/sm_rounds")
        s64 = r["s_np"].astype(np.float64)
        sm_ref = np.exp(s64 - s64.max(-1, keepdims=True))
        sm_ref = sm_ref / sm_ref.sum(-1, keepdims=True)
        np.testing.assert_allclose(
            sm_got, sm_ref, atol=2e-3, err_msg="fss/softmax"
        )

        # Preprocessing record and replay on fss and fss_lut
        for m in ("fss", "fss_lut"):
            with prix.cfg.temp_override({}):
                _load(m)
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
                    atol=2e-3,
                    err_msg=f"{m}/replay_{k}",
                )

        # Dealer trace and job serving on fss mode
        import prix.dealer as dealer

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fss")
            tr = dealer.trace(_trace_step_party, world_size=2)
            outs = prix.run(
                _dealer_client_party,
                1,
                world_size=2,
                dealer=dealer.Job(tr, n=1),
                timeout=600,
            )
        self.assertEqual(len(outs), 1)

    def test_baseline_presets_untouched(self):
        """Test wave and fusefss baseline presets preserve rounds and bytes."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("wave")
            wave_r, wave_b, wave_val = prix.run(
                _baseline_party, world_size=2, timeout=600
            )
        self.assertEqual(wave_r, 2, "wave/rounds")
        self.assertEqual(wave_b, 10240, "wave/bytes")  # 256 x 40 B

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fusefss")
            fuse_r, fuse_b, fuse_val = prix.run(
                _baseline_party, world_size=2, timeout=600
            )
        self.assertEqual(fuse_r, 2, "fusefss/rounds")
        self.assertEqual(fuse_b, 4096, "fusefss/bytes")  # 256 x 16 B

    def test_deferred_shift_square_and_double_mul_do_not_overflow(self):
        """Test square, double-deferred mul/div, and 9-round layernorm."""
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
            ("fss", {}),
            ("wave", {}),
            (
                "default",
                {
                    "encoder.bior_defer_shift": True,
                    "encoder.bior_scale_bits": 12,
                },
            ),
        ]
        for mode, ov in configs:
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                for k, val in ov.items():
                    setattr(prix.cfg, k, val)
                r = prix.run(
                    _deferred_overflow_party, world_size=2, timeout=600
                )

            div_atol = 3e-2 if mode == "wave" else 5e-3
            for key, ref, atol in [
                ("inv_sq", inv_sq_ref, 5e-3),
                ("gelu_sq", gelu_sq_ref, 5e-2),
                ("inv_mul_gelu", inv_mul_gelu_ref, 5e-3),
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
            if mode == "fss":
                self.assertEqual(ln_rounds, 9, f"{mode}/ln_rounds")
            np.testing.assert_allclose(
                ln_got, ln_ref, atol=1e-2, err_msg=f"{mode}/ln"
            )

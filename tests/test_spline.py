#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the `spline` preset: single-DCF spline gates and `spline_lut`."""

import functools
import math
import os
import sys
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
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
    """Loads preset `mode` or the `table` variant (spline with FSS LUTs)."""
    if mode == "table":
        base, overrides, _ = ABLATION_VARIANTS["table"]
        prix.cfg.load_config(base)
        for k, v in overrides.items():
            setattr(prix.cfg, k, v)
    else:
        prix.cfg.load_config(mode)


def _fss_ops_party():
    """Worker evaluating table operations."""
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


def _fss_spline_party():
    """Worker evaluating spline mode spline gates."""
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
        if mode == "spline":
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


_INV_SQRT_SPECIAL = [
    0.0,
    -1.0,
    2.0**-16,
    3 * 2.0**-16,
    15 * 2.0**-16,
    16 * 2.0**-16,
    2.0**-4,
    1.0 - 2.0**-16,
    1.0,
    15.99,
    16.0,
    1023.9,
    1024.0,
    65535.0,
    65536.0,
    1e5,
    2.0**29,
]


def _inv_sqrt_party(v_np):
    """Worker evaluating `inv_sqrt` with its rounds, bytes and precision."""
    c = prix.comm.get()
    v = prix.array(v_np, src=0)
    c.set_verbosity(True)
    c.reset_communication_stats()
    y = v.inv_sqrt()
    rounds = int(c.comm_rounds)
    nbytes = int(c.comm_bytes)
    c.set_verbosity(False)
    return rounds, nbytes, int(y.precision), np.asarray(y.reconstruct())


def _empty_spline_party():
    """Worker checking empty-tensor precision, shift guard, and clamping."""
    from unittest import mock

    import prix.fss.spline as spline_mod

    empty = prix.array(np.zeros((0, 4), dtype=np.float32), src=0)
    non_empty = prix.array(np.ones((1, 4), dtype=np.float32), src=0)
    with prix.cfg.temp_override({"encoder.power_defer_shift": True}):
        defer_empty = int(empty.inv_sqrt().precision)
        defer_nonempty = int(non_empty.inv_sqrt().precision)
    p0 = prix.array(np.array([4, 16], dtype=np.int64), src=0, precision=0)
    with prix.cfg.temp_override({"encoder.power_defer_shift": False}):
        nodefer_empty = int(empty.inv_sqrt().precision)
        nodefer_nonempty = int(non_empty.inv_sqrt().precision)
        p0_inv_sqrt = np.asarray(p0.inv_sqrt().reconstruct())

    neg_shift_raised = False
    params_gelu = spline_mod.params_from_cfg(prix.cfg.functions.gelu)
    try:
        spline_mod.spline_gate(empty, "gelu", params_gelu, out_bits=19)
    except ValueError:
        neg_shift_raised = True

    seen_out_bits = {}

    def _record_gate(x, fn, params, out_bits=None):
        seen_out_bits["out_bits"] = out_bits

    with (
        prix.cfg.temp_override(
            {
                "encoder.precision_bits": 24,
                "functions.reciprocal.lut_max_bits": 6,
                "functions.reciprocal.spline_input_bits": 30,
            }
        ),
        mock.patch("prix.fss.spline.spline_gate", side_effect=_record_gate),
    ):
        spline_mod.power_gate(
            empty, "reciprocal", prix.cfg.functions.reciprocal
        )

    return {
        "defer": (defer_empty, defer_nonempty),
        "nodefer": (nodefer_empty, nodefer_nonempty),
        "neg_shift_raised": neg_shift_raised,
        "clamped_out_bits": seen_out_bits.get("out_bits"),
        "p0_inv_sqrt": p0_inv_sqrt,
    }


def _fss_reciprocal_and_max_party(x_np, s_np, a_np, b_np):
    """Worker evaluating spline's reciprocal, softmax and fss_max_pairwise."""
    c = prix.comm.get()
    x = prix.array(x_np, src=0)
    c.set_verbosity(True)
    c.reset_communication_stats()
    y_rec = x.reciprocal()
    rec_rounds, rec_bytes = int(c.comm_rounds), int(c.comm_bytes)
    c.set_verbosity(False)

    s = prix.array(s_np, src=0)
    c.set_verbosity(True)
    c.reset_communication_stats()
    y_sm = s.softmax(dim=-1)
    sm_rounds = int(c.comm_rounds)
    c.set_verbosity(False)

    a = prix.array(a_np, src=0)
    b = prix.array(b_np, src=1)
    c.set_verbosity(True)
    c.reset_communication_stats()
    y_max = prix.fss.fss_max_pairwise(a, b)
    max_rounds, max_bytes = int(c.comm_rounds), int(c.comm_bytes)
    c.set_verbosity(False)

    return {
        "rec": (
            rec_rounds,
            rec_bytes,
            int(y_rec.precision),
            np.asarray(y_rec.reconstruct()),
        ),
        "sm": (sm_rounds, np.asarray(y_sm.reconstruct())),
        "max": (max_rounds, max_bytes, np.asarray(y_max.reconstruct())),
    }


def _spline_boundary_party(xs):
    """Worker evaluating spline's GeLU and SiLU gates on `xs[fn]`."""
    return {
        fn: np.asarray(getattr(prix.array(x, src=0), fn)().reconstruct())
        for fn, x in xs.items()
    }


def _gate_guard_party(x, cases):
    """GeLU under each override set: the error, or rounds, bytes and output."""
    c = prix.comm.get()
    c.set_verbosity(True)
    a = prix.array(x, src=0)
    out = {}
    for name, ov in cases.items():
        with prix.cfg.temp_override(ov):
            c.reset_communication_stats()
            try:
                y = a.gelu()
            except ValueError as e:
                out[name] = ("raised", str(e))
                continue
            out[name] = (
                "ok",
                int(c.comm_rounds),
                int(c.comm_bytes),
                int(y.precision),
                np.asarray(y.reconstruct()),
            )
    return out


def _deg1_party(xs):
    """Evaluates each gate on `xs[fn]`: output, rounds, online and key bytes."""
    c = prix.comm.get()
    c.set_verbosity(True)
    out = {}
    for fn, x in xs.items():
        a = prix.array(x, src=0)
        reset_preproc_stats()
        c.reset_communication_stats()
        y = getattr(a, fn)()
        rounds, nbytes = int(c.comm_rounds), int(c.comm_bytes)
        key = get_preproc_stats()["bytes_l128"]
        out[fn] = (np.asarray(y.reconstruct()), rounds, nbytes, key)
    return out


def _run_preset(fn, mode, overrides, timeout=300, **run_kwargs):
    """Runs `fn` on 2 parties with preset `mode` plus `overrides`.

    `prix.run(..., mode=...)` reloads preset and discards `cfg.temp_override`
    settings, so the preset is loaded first and the overrides applied on top.
    """
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in overrides.items():
            setattr(prix.cfg, k, v)
        if str(prix.cfg.mpc.dealer).lower() == "simulated":
            prix.cfg.mpc.simulated_dealer = (
                True  # the simulated dealer is an explicit opt-in
            )
        return prix.run(fn, world_size=2, timeout=timeout, **run_kwargs)


def _spline_fold_checks():
    """Deferred GEMM shift: costs of each consumer of a 2f matmul output."""
    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats

    c = prix.comm.get()
    c.set_verbosity(True)
    rng = np.random.default_rng(11)
    x_np = rng.normal(0, 1, (16, 32)).astype(np.float32)
    w_np = rng.uniform(-0.4, 0.4, (32, 24)).astype(np.float32)
    b_np = rng.uniform(-0.5, 0.5, (24,)).astype(np.float32)
    v_np = rng.uniform(-0.4, 0.4, (24, 8)).astype(np.float32)
    x = prix.array(x_np, src=0)
    w = prix.array(w_np, src=1)
    v = prix.array(v_np, src=1)
    out = {"x": x_np, "w": w_np, "b": b_np, "v": v_np}

    def cost(fn):
        reset_preproc_stats()
        c.reset_communication_stats()
        y = fn()
        return (
            c.comm_rounds,
            c.comm_bytes,
            get_preproc_stats()["bytes"],
            y.precision,
            np.asarray(y.reconstruct()),
        )

    out["h"] = cost(lambda: x @ w + b_np)
    h = x @ w + b_np
    h_pub = x @ w_np
    for name, fn in (
        ("gelu", lambda: (x @ w + b_np).gelu()),
        ("silu_pub", lambda: (x @ w_np).silu()),
        ("h_gelu", lambda: h.gelu()),
        ("h_relu", lambda: h.relu()),
        ("h_matmul", lambda: h @ v),
        ("h_hT", lambda: h @ h.t()),
        ("h_add", lambda: h + h_pub),
        ("h_softmax", lambda: h.softmax(dim=-1)),
    ):
        out[name] = cost(fn)
    return out


def _deferred_spline_none_params_worker():
    a_np = np.array([[0.5, -0.25, 0.75, 0.1]], dtype=np.float32)
    b_np = np.array([[0.5], [1.0], [-0.5], [0.25]], dtype=np.float32)
    z = prix.array(a_np, src=0) @ prix.array(b_np, src=1)
    assert z.precision == 32
    cases = [
        (
            16,
            {
                "encoder.spline_defer_shift": False,
                "functions.gelu.spline_frac_bits": None,
                "functions.gelu.spline_poly_bits": None,
            },
        ),
        (
            16,
            {
                "encoder.spline_defer_shift": False,
                "functions.gelu.spline_frac_bits": None,
            },
        ),
        (
            16,
            {
                "encoder.spline_defer_shift": False,
                "functions.gelu.spline_poly_bits": None,
            },
        ),
        (30, {"functions.gelu.spline_poly_bits": None}),
    ]
    outs = []
    for expected_prec, ov in cases:
        with prix.cfg.temp_override(ov):
            y = z.gelu()
            outs.append(
                (expected_prec, y.precision, np.asarray(y.reconstruct()))
            )
    return a_np @ b_np, outs


def _sigma_ars_deferred_input_worker():
    """Verify `sigma_ars` refuses local gate input shifts on >f operands."""
    from prix.fss import spline as fss_spline

    c = prix.comm.get()
    c.set_verbosity(True)
    rng = np.random.default_rng(19)
    x_np = rng.normal(0.0, 0.5, size=(2, 8)).astype(np.float32)
    w_np = rng.normal(0.0, 0.5, size=(8, 4)).astype(np.float32)
    pos_np = np.linspace(0.5, 4.0, 8, dtype=np.float32)

    with prix.cfg.temp_override({"encoder.matmul_defer_shift": True}):
        z = prix.array(x_np, src=0) @ prix.array(w_np, src=1)
        gemm_prec = int(z.precision)

    pos_x = prix.array(pos_np, src=0)
    y = pos_x.log()
    y_prec = int(y.precision)
    accepted = fss_spline.accepts_input_precision(
        fss_spline.params_from_cfg(prix.cfg.functions.gelu),
        y_prec,
        int(prix.cfg.encoder.precision_bits),
    )
    c.reset_communication_stats()
    g = y.gelu()
    gelu_rounds = int(c.comm_rounds)
    c.set_verbosity(False)
    return (
        gemm_prec,
        y_prec,
        accepted,
        gelu_rounds,
        int(g.precision),
        np.asarray(g.reconstruct()),
        pos_np,
    )


_S = np.random.default_rng(1).normal(0, 2.0, size=(4, 32)).astype(np.float32)
_LN = np.random.default_rng(2).normal(0.5, 2.0, size=(4, 64)).astype(np.float32)


def _party_fss_lut_vs_bior():
    import prix
    import prix.communicator as comm

    c = comm.get()
    xg = np.linspace(-3.95, 3.95, 129, dtype=np.float32)
    xl = np.linspace(0.5, 4.0, 65, dtype=np.float32)
    xi = np.linspace(0.25, 4.0, 129, dtype=np.float32)
    out = {}
    for name in ("table", "table_bior"):
        mode, ov, _ = ABLATION_VARIANTS[name]
        prix.set_mode(mode, overrides=dict(ov))
        xg_sh = prix.array(xg)
        s_sh = prix.array(_S)
        ln_sh = prix.array(_LN)
        xl_sh = prix.array(xl)
        xi_sh = prix.array(xi)

        c.reset_communication_stats()
        yg_sh = xg_sh.gelu()
        g_cost = (int(c.comm_rounds), int(c.comm_bytes))

        c.reset_communication_stats()
        ysm_sh = s_sh.softmax(dim=-1)
        sm_cost = (int(c.comm_rounds), int(c.comm_bytes))

        c.reset_communication_stats()
        yln_sh = ln_sh.layernorm()
        ln_cost = (int(c.comm_rounds), int(c.comm_bytes))

        c.reset_communication_stats()
        yi_sh = xi_sh.inv_sqrt()
        i_cost = (int(c.comm_rounds), int(c.comm_bytes))

        yl_sh = xl_sh.log()
        out[name] = {
            "costs": (g_cost, sm_cost, ln_cost, i_cost),
            "gelu": np.asarray(yg_sh.reconstruct(), np.float64),
            "softmax": np.asarray(ysm_sh.reconstruct(), np.float64),
            "layernorm": np.asarray(yln_sh.reconstruct(), np.float64),
            "inv_sqrt": np.asarray(yi_sh.reconstruct(), np.float64),
            "log": np.asarray(yl_sh.reconstruct(), np.float64),
        }
    return out


class TestSplinePreset(unittest.TestCase):
    """Costs, accuracy and replay of the spline preset and its table variant."""

    def test_fss_lut_shared_mask_gates_and_inv_sqrt_online_and_simulated(self):
        """Test table 3-round shared mask gates and unshifted inv_sqrt."""
        results = {}
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                _load("table")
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

    def test_fss_preset_and_offline_replay(self):
        """Test spline preset spline gates and offline preprocessing replay."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            r = prix.run(_fss_spline_party, world_size=2, timeout=600)

        # 1 round and 2048 bytes (open, 8 B/elem for N=256) at f + 14: the
        # next product's ARS removes the deferred bits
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
            self.assertEqual(rounds, 1, f"spline/{name}_rounds")
            self.assertEqual(nbytes, 2048, f"spline/{name}_bytes")
            self.assertEqual(prec, 30, f"spline/{name}_prec")
            np.testing.assert_allclose(
                got, ref, atol=5e-3, err_msg=f"spline/{name}"
            )

        # exp in 1 round, 2048 bytes, at f + 14
        x_pos64 = r["x_pos_np"].astype(np.float64)
        exp_rounds, exp_bytes, exp_prec, exp_got = r["exp"]
        self.assertEqual(exp_rounds, 1, "spline/exp_rounds")
        self.assertEqual(exp_bytes, 2048, "spline/exp_bytes")
        self.assertEqual(exp_prec, 30, "spline/exp_prec")
        np.testing.assert_allclose(
            exp_got, np.exp(-x_pos64), atol=5e-3, err_msg="spline/exp"
        )

        # (x.gelu() @ w) executes in 3 rounds total: 1 gate + 1 open + 1 ARS
        # (the product's ARS also removes the gate's 14 deferred bits)
        prod_rounds, prod_prec, prod_val = r["prod"]
        self.assertEqual(prod_rounds, 3, "spline/prod_rounds")
        self.assertEqual(prod_prec, 16, "spline/prod_prec")

        # Softmax on (4, 128) executes in 20 rounds
        sm_rounds, sm_got = r["softmax"]
        self.assertEqual(sm_rounds, 20, "spline/sm_rounds")
        s64 = r["s_np"].astype(np.float64)
        sm_ref = np.exp(s64 - s64.max(-1, keepdims=True))
        sm_ref = sm_ref / sm_ref.sum(-1, keepdims=True)
        np.testing.assert_allclose(
            sm_got, sm_ref, atol=2e-3, err_msg="spline/softmax"
        )

        # Preprocessing record and replay on spline and table
        for m in ("spline", "table"):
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

        # Dealer trace and job serving on spline mode
        import prix.dealer as dealer

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            tr = dealer.trace(_trace_step_party, world_size=2)
            outs = prix.run(
                _dealer_client_party,
                1,
                world_size=2,
                dealer=dealer.Job(tr, n=1),
                timeout=600,
            )
        self.assertEqual(len(outs), 1)

    def test_fss_spline_gate_near_piece_boundaries(self):
        """Inputs within one index step of a boundary are as accurate as any.

        The index of a coarse gate is taken from the opened x + r, so a carry
        out of the dropped bits can select the next piece; every piece is
        fitted one index step below its start, which keeps the error bound.
        """
        from scipy.special import erf
        from scipy.special import expit

        from prix.fss import spline

        refs = {
            "gelu": (lambda v: 0.5 * v * (1 + erf(v / np.sqrt(2))), 4.0, 1e-3),
            "silu": (lambda v: v * expit(v), 8.0, 4e-3),
        }
        step = 2.0**-6  # spline_frac_bits: 6
        off = np.arange(-1024, 1025, 8) * 2.0**-16  # one index step each way
        xs = {}
        for fn, (_, bound, _) in refs.items():
            edges = spline._edges(
                fn, {"intervals": 16, "bound": bound, "degree": 2}, 6
            )
            self.assertTrue(np.all(np.abs(off) <= step))
            near = (edges[:, None] + off[None, :]).ravel()
            far = np.linspace(-1.2 * bound, 1.2 * bound, near.size)
            # four copies: independent masks, so both carry values occur
            xs[fn] = np.tile(np.concatenate([near, far]), 4)
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            prix.cfg.mpc.dealer = "simulated"
            prix.cfg.mpc.simulated_dealer = True
            got = prix.run(
                _spline_boundary_party, xs, world_size=2, timeout=600
            )
        for fn, (ref, _, tol) in refs.items():
            x = np.round(xs[fn] * 2.0**16) / 2.0**16
            err = np.abs(got[fn] - ref(x)).reshape(4, 2, -1)
            near, far = err[:, 0].max(), err[:, 1].max()
            self.assertLess(near, tol, fn)
            self.assertLess(near, 1.5 * far, fn)

    def test_standard_gates_refuse_local_shifts(self):
        """Under sigma_ars no gate shifts the opened input, deferred or not.

        A coarse index (with its reduced Horner bits) is Curl-only and
        raises; `spline_poly_bits` alone is clamped to the full-precision
        index; a deferred degree-2 gate would need reduced Horner bits to fit
        2^(f+14) and raises instead of reducing them (spline_deg2 turns
        deferral off); spline's deferred degree-1 gate fits at full precision
        and stays a 1-round standard gate.
        """
        x = np.linspace(-3.5, 3.5, 64).astype(np.float32)
        deg2 = {
            "functions.gelu.spline_degree": 2,
            "functions.gelu.spline_intervals": 16,
        }
        cases = {
            "coarse": {"functions.gelu.spline_frac_bits": 6},
            "poly": {"functions.gelu.spline_poly_bits": 11},
            "deg2_defer": deg2,
            "deg2": {**deg2, "encoder.spline_defer_shift": False},
            "spline": {},
        }
        for dealer in ("online", "simulated"):
            with self.subTest(dealer=dealer):
                got = _run_preset(
                    functools.partial(_gate_guard_party, x, cases),
                    "spline",
                    {"mpc.dealer": dealer},
                    timeout=600,
                )
                for name, pattern in (
                    ("coarse", "cutoff-revealing"),
                    ("deg2_defer", "too small for degree 2"),
                ):
                    self.assertEqual(got[name][0], "raised", name)
                    self.assertRegex(got[name][1], pattern)
                xq = np.round(x.astype(np.float64) * 2.0**16) / 2.0**16
                ref = 0.5 * xq * (1 + erf(xq / np.sqrt(2)))
                # spline and clamped poly bits: 1 round at f + 14; degree 2
                # without deferral: 2 rounds (its own ARS) at f.
                for name, cost in (
                    ("spline", (1, 8 * x.size, 16 + 14)),
                    ("poly", (1, 8 * x.size, 16 + 14)),
                    ("deg2", (2, 16 * x.size, 16)),
                ):
                    status, rounds, nbytes, prec, y = got[name]
                    self.assertEqual(status, "ok", name)
                    self.assertEqual((rounds, nbytes, prec), cost, name)
                    self.assertLess(np.abs(y - ref).max(), 2e-3, name)
                np.testing.assert_array_equal(got["poly"][4], got["spline"][4])

    def test_fss_activation_gates_beyond_narrow_domain(self):
        """spline's GeLU gate covers real activations; 7-bit gates wrap."""
        from scipy.special import erf

        rng = np.random.default_rng(5)
        x = np.concatenate(
            [rng.normal(0, 2, 256), rng.uniform(-500, 500, 256), [138.1, 277.1]]
        )
        xq = np.round(x * 2.0**16) / 2.0**16
        ref = 0.5 * xq * (1 + erf(xq / np.sqrt(2)))
        errs = {}
        for name in ("spline", "spline_narrow"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("spline")
                if name != "spline":
                    for k, v in ABLATION_VARIANTS[name][1].items():
                        setattr(prix.cfg, k, v)
                    prix.cfg.mpc.dealer = "simulated"
                    prix.cfg.mpc.simulated_dealer = True
                got = prix.run(
                    _spline_boundary_party,
                    {"gelu": x},
                    world_size=2,
                    timeout=600,
                )
            errs[name] = np.abs(got["gelu"] - ref)
        self.assertLess(errs["spline"].max(), 1e-3)
        small = np.abs(xq) < 127
        self.assertLess(errs["spline_narrow"][small].max(), 1e-3)
        self.assertGreater(errs["spline_narrow"][~small].max(), 100.0)

    def test_spline_gates_beat_sigma_key_and_rounds(self):
        """spline's degree-1 gates: 1 round, smaller keys than sigma."""
        from scipy.special import expit

        # Degree 1, 29 bits with 4-bit / 16-way leaf: (25*16 + 41*16 + 24) B
        # vector DCF, output at 2^(f+14) for the next product's ARS, so no ARS
        # of its own.
        act_key = exp_key = 1080
        # fn: (reference, core range, MAE bound, key B/elem). Activation MAE
        # bounds sit below sigma's core MAE (gelu 7.0e-4, silu 6.3e-4, erf
        # 1.8e-2, tanh 1.4e-2, sigmoid 8.5e-3) and keys below its 1392-1512 B;
        # exp trades accuracy (sigma 1.1e-5) for a key below sigma's 2048 B.
        refs = {
            "gelu": (
                lambda v: 0.5 * v * (1 + erf(v / np.sqrt(2))),
                (-3.8, 3.8),
                6.5e-4,
                act_key,
            ),
            "silu": (lambda v: v * expit(v), (-7.5, 7.5), 6e-4, act_key),
            "erf": (erf, (-3.5, 3.5), 1e-3, act_key),
            "tanh": (np.tanh, (-4.5, 4.5), 1e-3, act_key),
            "sigmoid": (expit, (-7.5, 7.5), 1e-3, act_key),
            "exp": (np.exp, (-15.0, -0.01), 1e-4, exp_key),
        }
        rng = np.random.default_rng(11)
        xs = {}
        for fn, (_, (lo, hi), _, _) in refs.items():
            # Core range for accuracy; real activations reach |x| = 277.
            wide = (-500.0, -0.01) if fn == "exp" else (-500.0, 500.0)
            xs[fn] = np.concatenate(
                [
                    np.linspace(lo, hi, 512),
                    rng.uniform(*wide, 256),
                    [-277.1] if fn == "exp" else [138.1, -277.1, 277.1],
                ]
            ).astype(np.float32)
        for dealer in ("online", "simulated"):
            with self.subTest(dealer=dealer):
                got = _run_preset(
                    functools.partial(_deg1_party, xs),
                    "spline",
                    {"mpc.dealer": dealer},
                    timeout=600,
                )
                for fn, (ref, _, mae_max, key_b) in refs.items():
                    y, rounds, nbytes, key = got[fn]
                    n = xs[fn].size
                    xq = np.round(xs[fn].astype(np.float64) * 2.0**16) / 2**16
                    err = np.abs(y - ref(xq))
                    # Every input up to |x| = 500 inside the gate's domain.
                    self.assertLess(err[:512].mean(), mae_max, (dealer, fn))
                    self.assertLess(err.max(), 3e-3, (dealer, fn))
                    self.assertEqual(rounds, 1, (dealer, fn))
                    self.assertEqual(nbytes, 8 * n, (dealer, fn))
                    self.assertEqual(key, key_b * n, (dealer, fn))

    def test_fss_inv_sqrt_spline_gate(self):
        """Test spline's 2-round exact-grid inv_sqrt gate under both dealers."""
        rng = np.random.default_rng(3)
        v_np = np.concatenate(
            [_INV_SQRT_SPECIAL, 2.0 ** rng.uniform(-16, 16, 495)]
        )
        n = v_np.size
        vq = np.round(v_np * 2.0**16) / 2.0**16
        ref = np.where(vq >= 2.0**16, 2.0**-8, np.maximum(vq, 2.0**-16) ** -0.5)
        for dlr in ("online", "simulated"):
            for defer in (True, False):
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config("spline")
                    prix.cfg.encoder.power_defer_shift = defer
                    prix.cfg.mpc.dealer = dlr
                    prix.cfg.mpc.simulated_dealer = dlr == "simulated"
                    rounds, nbytes, prec, got = prix.run(
                        _inv_sqrt_party, v_np, world_size=2, timeout=600
                    )
                tag = f"{dlr}/defer={defer}"
                # 1 open of x + r and 1 TruncPr: 16 B/elem
                self.assertEqual(rounds, 2, tag)
                self.assertEqual(nbytes, 16 * n, tag)
                self.assertEqual(prec, 30 if defer else 16, tag)
                # Every input from 16 ULPs on within 1/16 ULP or 1e-5 relative,
                # plus the TruncPr's rounding.
                ulp = 2.0 ** -(30 if defer else 16)
                tol = np.maximum(2.0**-16 * 0.0625 + ulp, 1e-5 * ref)
                tiny = vq < 16 * 2.0**-16
                np.testing.assert_array_less(
                    np.abs(got - ref)[~tiny], tol[~tiny] + ulp, err_msg=tag
                )
                # x < 16 ULPs: exact constants (2^(f/2) for x < 1 ULP)
                np.testing.assert_allclose(
                    got[tiny], ref[tiny], atol=2 * ulp, rtol=0, err_msg=tag
                )

    def test_fss_reciprocal_and_max_pairwise(self):
        """Test spline's reciprocal, softmax, and 2-round pairwise max."""
        rng = np.random.default_rng(17)
        x_np = np.array(
            [0.1, 0.25, 0.5, 1.0, 2.5, 10.0, 50.0, 100.0], dtype=np.float32
        )
        xq = np.round(x_np.astype(np.float64) * 2.0**16) / 2.0**16
        rec_ref = 1.0 / np.minimum(xq, 64.0)
        s_np = (rng.standard_normal((4, 128)) * 3.0).astype(np.float32)
        sm_exp = np.exp(s_np.astype(np.float64) - s_np.max(-1, keepdims=True))
        sm_ref = sm_exp / sm_exp.sum(-1, keepdims=True)
        a_np = rng.uniform(-10.0, 10.0, size=(128,)).astype(np.float32)
        b_np = rng.uniform(-10.0, 10.0, size=(128,)).astype(np.float32)
        max_ref = np.maximum(a_np, b_np)

        results = {}
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("spline")
                prix.cfg.mpc.dealer = dlr
                prix.cfg.mpc.simulated_dealer = dlr == "simulated"
                r = prix.run(
                    _fss_reciprocal_and_max_party,
                    x_np,
                    s_np,
                    a_np,
                    b_np,
                    world_size=2,
                    timeout=600,
                )
            results[dlr] = r
            rec_r, rec_b, rec_prec, rec_got = r["rec"]
            self.assertEqual(rec_r, 2, f"{dlr}/rec_rounds")
            self.assertEqual(rec_b, 128, f"{dlr}/rec_bytes")
            self.assertEqual(rec_prec, 16, f"{dlr}/rec_prec")
            np.testing.assert_allclose(
                rec_got,
                rec_ref,
                rtol=2e-4,
                atol=2e-4,
                err_msg=f"{dlr}/rec_val",
            )

            sm_r, sm_got = r["sm"]
            self.assertEqual(sm_r, 20, f"{dlr}/sm_rounds")
            np.testing.assert_allclose(
                sm_got, sm_ref, atol=1e-2, err_msg=f"{dlr}/sm_val"
            )
            np.testing.assert_allclose(
                sm_got.sum(-1), 1.0, atol=5e-3, err_msg=f"{dlr}/sm_sum"
            )

            max_r, max_b, max_got = r["max"]
            self.assertEqual(max_r, 2, f"{dlr}/max_rounds")
            self.assertEqual(max_b, 1040, f"{dlr}/max_bytes")
            np.testing.assert_allclose(
                max_got, max_ref, atol=2.0**-15, err_msg=f"{dlr}/max_val"
            )

        self.assertEqual(
            results["online"]["rec"][:3], results["simulated"]["rec"][:3]
        )
        self.assertEqual(
            results["online"]["max"][:2], results["simulated"]["max"][:2]
        )
        np.testing.assert_allclose(
            results["online"]["max"][2],
            results["simulated"]["max"][2],
            atol=2.0**-15,
        )

    def test_empty_spline_outputs_match_nonempty_precision(self):
        """Empty spline gates match non-empty precision & clamp out_bits."""
        mode, overrides, _ = ABLATION_VARIANTS["spline_prob"]
        with prix.cfg.temp_override({}):
            prix.cfg.load_config(mode)
            for k, v in overrides.items():
                setattr(prix.cfg, k, v)
            r_fss = prix.run(_empty_spline_party, world_size=2, timeout=300)
        self.assertEqual(r_fss["defer"], (30, 30))
        self.assertEqual(r_fss["nodefer"], (16, 16))
        self.assertTrue(r_fss["neg_shift_raised"])
        self.assertEqual(r_fss["clamped_out_bits"], 10)
        np.testing.assert_allclose(r_fss["p0_inv_sqrt"], [0.5, 0.25], atol=2e-4)

    def test_fss_folds_gemm_shift(self):
        # spline with truncation="prob" (spline_prob): the spline gates read the
        # 2f matmul output directly, so linear + GeLU drops the matmul's
        # truncation.
        from scipy.special import erf

        results = {}
        for dlr in ("simulated", "online"):
            for fold in (True, False):
                results[dlr, fold] = _run_preset(
                    _spline_fold_checks,
                    "spline",
                    {
                        "mpc.dealer": dlr,
                        "encoder.truncation": "prob",
                        "encoder.matmul_defer_shift": fold,
                    },
                    timeout=600,
                )
        n = 16 * 24
        for dlr in ("simulated", "online"):
            on, off = results[dlr, True], results[dlr, False]
            x, w, b = (on[k].astype(np.float64) for k in "xwb")
            h = x @ w + b
            ref = 0.5 * h * (1 + erf(h / np.sqrt(2)))
            for res in (on, off):
                np.testing.assert_allclose(
                    res["gelu"][4], ref, atol=0.01, err_msg=dlr
                )
            self.assertEqual(on["gelu"][0], off["gelu"][0] - 1, dlr)
            self.assertEqual(on["gelu"][1], off["gelu"][1] - n * 8, dlr)
        for name, val in results["simulated", True].items():
            if isinstance(val, tuple):
                self.assertEqual(
                    val[:2], results["online", True][name][:2], name
                )

    def test_spline_gate_none_bits_with_deferred_2f_input(self):
        from scipy.special import erf

        ref_in, outs = _run_preset(
            _deferred_spline_none_params_worker,
            *ABLATION_VARIANTS["spline_prob"][:2],
        )
        ref = 0.5 * ref_in * (1.0 + erf(ref_in / np.sqrt(2.0)))
        for expected_prec, got_prec, got in outs:
            self.assertEqual(got_prec, expected_prec)
            np.testing.assert_allclose(got, ref, atol=5e-3)

    def test_sigma_ars_never_shifts_deferred_input_in_gate(self):
        """Under `sigma_ars`, gates never absorb >f inputs by shifting `x+r`."""
        (
            gemm_prec,
            y_prec,
            accepted,
            gelu_rounds,
            out_prec,
            got,
            pos_np,
        ) = _run_preset(
            _sigma_ars_deferred_input_worker,
            "spline",
            {},
            timeout=600,
        )
        ref_log = np.log(pos_np.astype(np.float64))
        ref = 0.5 * ref_log * (1.0 + erf(ref_log / np.sqrt(2.0)))
        self.assertEqual(gemm_prec, 16)
        self.assertEqual(y_prec, 28)
        self.assertFalse(accepted)
        # 1 ARS of the deferred log output to f, then the 1-round gate
        self.assertEqual(gelu_rounds, 2)
        self.assertEqual(out_prec, 30)
        np.testing.assert_allclose(got, ref, atol=1e-2)

    def test_fss_lut_vs_bior_cost_and_accuracy(self):
        """table and table_bior match online cost; minimax beats pywt."""
        xg = np.linspace(-3.95, 3.95, 129, dtype=np.float32).astype(np.float64)
        xl = np.linspace(0.5, 4.0, 65, dtype=np.float32).astype(np.float64)
        xi = np.linspace(0.25, 4.0, 129, dtype=np.float32).astype(np.float64)
        ref_gelu = 0.5 * xg * (1.0 + erf(xg / np.sqrt(2.0)))
        ref_log = np.log(xl)
        ref_inv_sqrt = xi**-0.5

        for dlr_ov in (
            {},
            {"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        ):
            with prix.cfg.temp_override(dlr_ov):
                res = prix.run(
                    _party_fss_lut_vs_bior,
                    world_size=2,
                    mode="spline",
                    timeout=900,
                )
            lut_r, bior_r = res["table"], res["table_bior"]
            # Identical online rounds and bytes across GeLU, Softmax, LN, rsqrt.
            self.assertEqual(lut_r["costs"], bior_r["costs"])
            self.assertLess(
                np.abs(lut_r["gelu"] - ref_gelu).max(),
                np.abs(bior_r["gelu"] - ref_gelu).max(),
            )
            self.assertLess(
                np.abs(lut_r["log"] - ref_log).max(),
                np.abs(bior_r["log"] - ref_log).max(),
            )
            self.assertLess(
                np.abs(lut_r["inv_sqrt"] - ref_inv_sqrt).max(),
                np.abs(bior_r["inv_sqrt"] - ref_inv_sqrt).max(),
            )


class TestSplineKeyMasking(unittest.TestCase):
    """Spline gate keys hide the mask.

    The FuseFSS artifact stores `payload[i] - payload[i+1]`, a function of the
    mask `r`, unshared in both keys, so one party recovers `r`
    (`baselines/fusefss/`). PriX's key is one vector DCF for
    `rho 1{z < r mod 2^k}`, `rho = (1, -r, r^2)`, plus additive shares of `r`
    and `rho`: every correction word a party receives is masked by PRG output
    under the OTHER party's root seed, so it changes when only that seed does.
    """

    def test_correction_words_depend_on_other_partys_seed(self):
        import jax.numpy as jnp

        from prix.fss import spline as fss_spline

        f = 16
        params = {
            "degree": 2,
            "intervals": 16,
            "bound": 4.0,
            "input_bits": 7,
            "coeff_bits": 16,
        }
        starts, offsets, coeffs, nbits, scale = fss_spline.spline_spec(
            "gelu", params, f
        )
        W, a_last = fss_spline.spline_tables(offsets, coeffs)
        n, p = 64, int(coeffs.shape[1])
        rng = np.random.default_rng(0)

        def seeds():
            return jnp.asarray(
                rng.integers(0, 2**63, size=(2, n), dtype=np.int64)
            ).astype(jnp.uint64)

        r = jnp.asarray(rng.integers(-(2**62), 2**62, size=n, dtype=np.int64))
        k0, k1, k1_alt = seeds(), seeds(), seeds()
        rho, cw, v_cw, g_cw = fss_spline.spline_gen_jit(r, k0, k1, nbits, p)
        rho2, cw2, v_cw2, g_cw2 = fss_spline.spline_gen_jit(
            r, k0, k1_alt, nbits, p
        )
        # One DCF per element, whatever the interval count.
        cw_lvls = fss_spline.spline_cw_levels(nbits)
        n_leaves = fss_spline.spline_n_leaves(nbits)
        self.assertEqual(cw.shape, (cw_lvls, 2, n))
        self.assertEqual(v_cw.shape, (cw_lvls, n, p))
        self.assertEqual(g_cw.shape, (n, n_leaves, p))

        # Every 64-bit word of party 0's view other than its own seed changes
        # with party 1's seed (an accidental match has probability 2^-64).
        np.testing.assert_array_equal(np.asarray(rho), np.asarray(rho2))
        for a, b in ((v_cw, v_cw2), (g_cw, g_cw2), (cw[:, 1], cw2[:, 1])):
            self.assertFalse(np.any(np.asarray(a) == np.asarray(b)))

        # The key is still correct: both parties' shares sum to GeLU(x).
        x = rng.uniform(-6, 6, size=n)
        x_hat = jnp.asarray(np.round(x * 2**f).astype(np.int64)) + r
        z = jnp.asarray(rng.integers(-(2**62), 2**62, size=rho.shape))
        tables = (jnp.asarray(starts), jnp.asarray(W), jnp.asarray(a_last))
        ys = [
            fss_spline.spline_eval_jit(
                x_hat, rho_sh, k, cw, v_cw, g_cw, *tables, party, nbits
            )
            for party, k, rho_sh in ((0, k0, rho - z), (1, k1, z))
        ]
        y = np.asarray(ys[0] + ys[1]).astype(np.float64) / 2.0**scale
        gelu = 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
        np.testing.assert_allclose(y, gelu, atol=5e-3)

    def test_single_key_selects_exact_piece(self):
        """The one-DCF key returns `P_{i*}(x)` exactly (mod 2^64).

        Covers every interval start, both domain edges and the wrap piece,
        for each spline function and a fresh 64-bit mask per element.
        """
        import jax.numpy as jnp

        from prix.fss import spline as fss_spline

        f = 16
        rng = np.random.default_rng(1)
        for fn, bound, in_bits in (
            ("gelu", 4.0, 7),
            ("silu", 8.0, 7),
            ("tanh", 6.0, 7),
            ("exp", 16.0, 12),
        ):
            params = {
                "degree": 2,
                "intervals": 16,
                "bound": bound,
                "input_bits": in_bits,
                "coeff_bits": 16,
            }
            starts, offsets, coeffs, nbits, _ = fss_spline.spline_spec(
                fn, params, f
            )
            W, a_last = fss_spline.spline_tables(offsets, coeffs)
            half = 1 << (nbits - 1)
            st = starts.astype(np.int64)
            st = np.where(st >= half, st - (1 << nbits), st)
            xi = np.concatenate(
                [
                    st,
                    st - 1,
                    [-half, half - 1, 0],
                    rng.integers(-half, half, size=256),
                ]
            ).astype(np.int64)
            xi = np.clip(xi, -half, half - 1)
            n = xi.size
            r = jnp.asarray(
                rng.integers(-(2**63), 2**63 - 1, size=n, dtype=np.int64)
            )
            k0, k1 = (
                jnp.asarray(
                    rng.integers(0, 2**63, size=(2, n), dtype=np.int64)
                ).astype(jnp.uint64)
                for _ in range(2)
            )
            rho, cw, v_cw, g_cw = fss_spline.spline_gen_jit(
                r, k0, k1, nbits, int(coeffs.shape[1])
            )
            z = jnp.asarray(
                rng.integers(
                    -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
                )
            )
            x_hat = jnp.asarray(xi) + r
            tables = (jnp.asarray(starts), jnp.asarray(W), jnp.asarray(a_last))
            y = sum(
                fss_spline.spline_eval_jit(
                    x_hat, rho_sh, k, cw, v_cw, g_cw, *tables, party, nbits
                )
                for party, k, rho_sh in ((0, k0, rho - z), (1, k1, z))
            )
            u = (xi % (1 << nbits)).astype(np.uint64)
            i_star = np.searchsorted(starts, u, side="right") - 1
            expected = []
            for xv, i in zip(xi.tolist(), i_star.tolist(), strict=True):
                d = xv - int(offsets[i])
                v = sum(int(c) * d**k for k, c in enumerate(coeffs[i].tolist()))
                expected.append(fss_spline._wrap64(v))
            np.testing.assert_array_equal(
                np.asarray(y), np.array(expected, dtype=np.int64), err_msg=fn
            )
            # Grouped evaluation (5 starts per pass, last group padded) on a
            # new shape, so the kernel is retraced with the small budget.
            k = n - 1
            from prix.fss import primitives as fss_prim

            with mock.patch.object(fss_prim, "_EVAL_LANES", 5 * k):
                y5 = sum(
                    fss_spline.spline_eval_jit(
                        x_hat[:k],
                        rho_sh[:k],
                        kk[:, :k],
                        cw[:, :, :k],
                        v_cw[:, :k],
                        g_cw[:k],
                        *tables,
                        party,
                        nbits,
                    )
                    for party, kk, rho_sh in ((0, k0, rho - z), (1, k1, z))
                )
            np.testing.assert_array_equal(
                np.asarray(y5),
                np.array(expected[:k], dtype=np.int64),
                err_msg=fn + " grouped",
            )

    def test_coarse_indexing_and_c_xla_parity(self):
        """Coarse indexing, carry boundaries, and C vs XLA parity."""
        import jax.numpy as jnp
        from scipy.special import erf

        from prix.fss import spline as fss_spline

        # 1. Frontier vs single-query VDCF bit-for-bit parity (aes128-ni)
        if prix.runtime.csrc_loader._get_aes_lib():
            with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                rng = np.random.default_rng(123)
                n = 37
                for p, nbits, mq in (
                    (1, 2, 5),
                    (2, 3, 9),
                    (3, 14, 10),
                    (3, 19, 68),
                ):
                    alpha = jnp.asarray(
                        rng.integers(0, 1 << nbits, size=n, dtype=np.uint64)
                    )
                    beta = jnp.asarray(
                        rng.integers(
                            -(2**63), 2**63 - 1, size=(n, p), dtype=np.int64
                        )
                    )
                    k0 = jnp.asarray(
                        rng.integers(0, 2**63, size=(2, n), dtype=np.int64)
                    ).astype(jnp.uint64)
                    k1 = jnp.asarray(
                        rng.integers(0, 2**63, size=(2, n), dtype=np.int64)
                    ).astype(jnp.uint64)
                    z_np = rng.integers(
                        0, 1 << nbits, size=(mq, n), dtype=np.uint64
                    )
                    z_np[1] = z_np[0]
                    z = jnp.asarray(z_np)

                    cw_all, v_cw_all, g_cw = fss_spline.vdcf_gen_jit(
                        alpha, beta, k0, k1, nbits
                    )
                    d0 = fss_spline.vdcf_eval_jit(
                        z, k0, cw_all, v_cw_all, g_cw, 0, nbits
                    )
                    d1 = fss_spline.vdcf_eval_jit(
                        z, k1, cw_all, v_cw_all, g_cw, 1, nbits
                    )
                    # Check against 1D single-query evaluations
                    d0_1d = jnp.stack(
                        [
                            fss_spline.vdcf_eval_jit(
                                z[q], k0, cw_all, v_cw_all, g_cw, 0, nbits
                            )
                            for q in range(mq)
                        ],
                        axis=0,
                    )
                    d1_1d = jnp.stack(
                        [
                            fss_spline.vdcf_eval_jit(
                                z[q], k1, cw_all, v_cw_all, g_cw, 1, nbits
                            )
                            for q in range(mq)
                        ],
                        axis=0,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(d0), np.asarray(d0_1d)
                    )
                    np.testing.assert_array_equal(
                        np.asarray(d1), np.asarray(d1_1d)
                    )
                    # Check sum reconstructs beta * 1{z < alpha} mod 2^64
                    recon = np.asarray(d0 + d1)
                    target = (z_np < np.asarray(alpha)[None, :])[
                        ..., None
                    ] * np.asarray(beta)[None, :, :]
                    np.testing.assert_array_equal(recon, target)

        # 2. Fused C spline_eval_jit vs vdcf_eval_jit + suffix-sum + Horner
        if prix.runtime.csrc_loader._get_aes_lib():
            with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                rng = np.random.default_rng(456)
                n = 45
                f = 16
                for fn, bound, in_bits, cb, interv in (
                    ("gelu", 4.0, 7, 12, 8),
                    ("exp", 12.0, 12, 18, 12),
                ):
                    params = {
                        "degree": 2,
                        "intervals": interv,
                        "bound": bound,
                        "input_bits": in_bits,
                        "coeff_bits": cb,
                        "frac_bits": 6,
                    }
                    starts, offsets, coeffs, nbits, scale = (
                        fss_spline.spline_spec(fn, params, f)
                    )
                    W, a_last = fss_spline.spline_tables(offsets, coeffs)
                    shift = fss_spline.index_shift_from_args(
                        fn, 2, interv, bound, in_bits, cb, 6, f
                    )
                    r = rng.integers(
                        -(2**63), 2**63 - 1, size=n, dtype=np.int64
                    )
                    k0 = rng.integers(
                        0, 2**63, size=(2, n), dtype=np.int64
                    ).astype(np.uint64)
                    k1 = rng.integers(
                        0, 2**63, size=(2, n), dtype=np.int64
                    ).astype(np.uint64)
                    rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
                        jnp.asarray(r),
                        jnp.asarray(k0),
                        jnp.asarray(k1),
                        nbits,
                        3,
                        shift,
                    )
                    z = rng.integers(
                        -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
                    )
                    rho0 = jnp.asarray(rho) - jnp.asarray(z)
                    rho1 = jnp.asarray(z)
                    x_val = rng.uniform(
                        -bound, 0.0 if fn == "exp" else bound, size=n
                    )
                    xi = np.round(x_val * (1 << f)).astype(np.int64)
                    xh = jnp.asarray(xi) + jnp.asarray(r)

                    mask = (
                        jnp.uint64((1 << nbits) - 1)
                        if nbits < 64
                        else ~jnp.uint64(0)
                    )
                    xh_idx = (xh >> jnp.int64(shift)) if shift > 0 else xh
                    xk = jax.lax.bitcast_convert_type(xh_idx, jnp.uint64) & mask
                    suffix = jnp.cumsum(W[::-1], axis=0)[::-1]
                    b_tab = a_last[None] + jnp.concatenate(
                        [
                            suffix,
                            jnp.zeros((1, *a_last.shape), dtype=np.int64),
                        ],
                        axis=0,
                    )
                    cnt = jnp.sum(xk[:, None] >= starts[None, :], axis=-1)

                    tables = (
                        jnp.asarray(starts),
                        jnp.asarray(W),
                        jnp.asarray(a_last),
                    )
                    for party, s_init, rho_sh in (
                        (0, k0, rho0),
                        (1, k1, rho1),
                    ):
                        y_fused = fss_spline.spline_eval_jit(
                            xh,
                            rho_sh,
                            s_init,
                            cw_all,
                            v_cw_all,
                            g_cw,
                            *tables,
                            party,
                            nbits,
                            shift,
                        )
                        e0 = jnp.einsum("njs,ns->nj", b_tab[cnt], rho_sh)
                        z_q = (xk[None, :] - starts[:, None]) & mask
                        d = fss_spline.vdcf_eval_jit(
                            z_q, s_init, cw_all, v_cw_all, g_cw, party, nbits
                        )
                        e = e0 + jnp.einsum("mns,mjs->nj", d, W)
                        y_ref = e[:, -1]
                        for j in range(e.shape[-1] - 2, -1, -1):
                            y_ref = y_ref * xh + e[:, j]
                        np.testing.assert_array_equal(
                            np.asarray(y_fused),
                            np.asarray(y_ref),
                            err_msg=f"{fn}:party{party}",
                        )

        # 3. Coarse-indexing carry/boundary accuracy across all 6 functions
        funcs = (
            ("gelu", 8, 4.0, 7, 12),
            ("silu", 8, 8.0, 7, 10),
            ("sigmoid", 12, 6.0, 7, 10),
            ("tanh", 12, 6.0, 7, 10),
            ("erf", 12, 4.0, 7, 10),
            ("exp", 12, 12.0, 12, 18),
        )
        f = 16
        for fn, interv, bound, in_bits, cb in funcs:
            params = {
                "degree": 2,
                "intervals": interv,
                "bound": bound,
                "input_bits": in_bits,
                "coeff_bits": cb,
                "frac_bits": 6,
            }
            starts, offsets, coeffs, nbits, scale = fss_spline.spline_spec(
                fn, params, f
            )
            W, a_last = fss_spline.spline_tables(offsets, coeffs)
            shift = fss_spline.index_shift_from_args(
                fn, 2, interv, bound, in_bits, cb, 6, f
            )
            edges = fss_spline._edges(fn, params, 6)
            ulp_f = 1.0 / (1 << f)
            ulp_c = 1.0 / (1 << 6)
            probe_x = [0.0, -ulp_f, ulp_f, -ulp_c, ulp_c]
            for ed in edges:
                probe_x.extend(
                    [
                        ed - ulp_c,
                        ed - ulp_f,
                        ed,
                        ed + ulp_f,
                        ed + ulp_c,
                    ]
                )
            rng = np.random.default_rng(789)
            probe_x.extend(rng.uniform(-bound, bound, size=128).tolist())
            x_arr = np.array(probe_x, dtype=np.float64)
            if fn == "exp":
                x_arr = np.clip(x_arr, -bound, 0.0)
            else:
                x_arr = np.clip(x_arr, -bound, bound)
            x_arr = np.unique(np.round(x_arr * (1 << f)) / (1 << f))

            n_pts = len(x_arr)
            xi = np.round(x_arr * (1 << f)).astype(np.int64)

            for mask_lo in (0, 1023):
                r_base = rng.integers(
                    -(2**62), 2**62, size=n_pts, dtype=np.int64
                )
                r = (r_base & ~1023) | mask_lo
                k0 = rng.integers(
                    0, 2**63, size=(2, n_pts), dtype=np.int64
                ).astype(np.uint64)
                k1 = rng.integers(
                    0, 2**63, size=(2, n_pts), dtype=np.int64
                ).astype(np.uint64)
                rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
                    jnp.asarray(r),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    nbits,
                    3,
                    shift,
                )
                z = rng.integers(
                    -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
                )
                rho0 = jnp.asarray(rho) - jnp.asarray(z)
                rho1 = jnp.asarray(z)
                xh = jnp.asarray(xi) + jnp.asarray(r)
                tables = (
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                )
                y0 = fss_spline.spline_eval_jit(
                    xh,
                    rho0,
                    k0,
                    cw_all,
                    v_cw_all,
                    g_cw,
                    *tables,
                    0,
                    nbits,
                    shift,
                )
                y1 = fss_spline.spline_eval_jit(
                    xh,
                    rho1,
                    k1,
                    cw_all,
                    v_cw_all,
                    g_cw,
                    *tables,
                    1,
                    nbits,
                    shift,
                )
                y = np.asarray(y0) + np.asarray(y1)
                y_float = y / float(2**scale)

                if fn == "gelu":
                    ref = 0.5 * x_arr * (1.0 + erf(x_arr / np.sqrt(2.0)))
                elif fn == "silu":
                    ref = x_arr / (1.0 + np.exp(-x_arr))
                elif fn == "sigmoid":
                    ref = 1.0 / (1.0 + np.exp(-x_arr))
                elif fn == "tanh":
                    ref = np.tanh(x_arr)
                elif fn == "erf":
                    ref = erf(x_arr)
                else:
                    ref = np.exp(x_arr)
                if fn == "exp":
                    tol = 3e-4
                elif fn in ("silu", "sigmoid"):
                    tol = 4e-3
                else:
                    tol = 2e-3
                max_err = np.max(np.abs(y_float - ref))
                self.assertLess(
                    max_err,
                    tol,
                    f"{fn} boundary accuracy failed (mask_lo={mask_lo}): "
                    f"{max_err}",
                )

        # 4. chacha12 single-block PRG + grouped scan parity
        with prix.cfg.temp_override({"mpc.fss_prg": "chacha12"}):
            rng = np.random.default_rng(999)
            n = 29
            f = 16
            params = {
                "degree": 2,
                "intervals": 12,
                "bound": 12.0,
                "input_bits": 12,
                "coeff_bits": 18,
                "frac_bits": 6,
            }
            starts, offsets, coeffs, nbits, scale = fss_spline.spline_spec(
                "exp", params, f
            )
            W, a_last = fss_spline.spline_tables(offsets, coeffs)
            shift = fss_spline.index_shift_from_args(
                "exp", 2, 12, 12.0, 12, 18, 6, f
            )
            r = rng.integers(-(2**63), 2**63 - 1, size=n, dtype=np.int64)
            k0 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
                np.uint64
            )
            k1 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
                np.uint64
            )
            rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
                jnp.asarray(r),
                jnp.asarray(k0),
                jnp.asarray(k1),
                nbits,
                3,
                shift,
            )
            z = rng.integers(
                -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
            )
            rho0 = jnp.asarray(rho) - jnp.asarray(z)
            rho1 = jnp.asarray(z)
            x_val = rng.uniform(-12.0, 0.0, size=n)
            xi = np.round(x_val * (1 << f)).astype(np.int64)
            xh = jnp.asarray(xi) + jnp.asarray(r)
            tables = (jnp.asarray(starts), jnp.asarray(W), jnp.asarray(a_last))

            # Ungrouped
            y0_ungrouped = fss_spline.spline_eval_jit(
                xh, rho0, k0, cw_all, v_cw_all, g_cw, *tables, 0, nbits, shift
            )
            y1_ungrouped = fss_spline.spline_eval_jit(
                xh, rho1, k1, cw_all, v_cw_all, g_cw, *tables, 1, nbits, shift
            )
            k_sub = n - 1
            from prix.fss import primitives as fss_prim

            with mock.patch.object(fss_prim, "_EVAL_LANES", 5 * k_sub):
                y0_grouped = fss_spline.spline_eval_jit(
                    xh[:k_sub],
                    rho0[:k_sub],
                    k0[:, :k_sub],
                    cw_all[:, :, :k_sub],
                    v_cw_all[:, :k_sub],
                    g_cw[:k_sub],
                    *tables,
                    0,
                    nbits,
                    shift,
                )
                y1_grouped = fss_spline.spline_eval_jit(
                    xh[:k_sub],
                    rho1[:k_sub],
                    k1[:, :k_sub],
                    cw_all[:, :, :k_sub],
                    v_cw_all[:, :k_sub],
                    g_cw[:k_sub],
                    *tables,
                    1,
                    nbits,
                    shift,
                )
            np.testing.assert_array_equal(
                np.asarray(y0_ungrouped[:k_sub]), np.asarray(y0_grouped)
            )
            np.testing.assert_array_equal(
                np.asarray(y1_ungrouped[:k_sub]), np.asarray(y1_grouped)
            )
            y_recon = (
                np.asarray(y0_ungrouped) + np.asarray(y1_ungrouped)
            ) / float(2**scale)
            max_err = np.max(np.abs(y_recon - np.exp(x_val)))
            self.assertLess(max_err, 3e-4)

    def test_vdcf_nbits_one(self):
        """Boundary test: 1-level vector DCF (0 internal tree levels)."""
        from prix.fss import spline as fss_spline

        n = 16
        p = 2
        rng = np.random.default_rng(1234)
        alpha_np = (rng.integers(0, 2, size=n)).astype(np.uint64)
        beta_np = rng.integers(-(2**30), 2**30, size=(n, p), dtype=np.int64)
        k0 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
            np.uint64
        )
        k1 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
            np.uint64
        )

        alpha = jnp.asarray(alpha_np)
        beta = jnp.asarray(beta_np)
        k0_j = jnp.asarray(k0)
        k1_j = jnp.asarray(k1)

        x_1d = (rng.integers(0, 2, size=n)).astype(np.uint64)
        x_2d = (rng.integers(0, 2, size=(4, n))).astype(np.uint64)

        for prg in ("aes128-ni", "chacha12"):
            with prix.cfg.temp_override({"mpc.fss_prg": prg}):
                cw_all, v_cw_all, g_cw = fss_spline.vdcf_gen_jit(
                    alpha, beta, k0_j, k1_j, 1
                )
                self.assertEqual(cw_all.shape, (0, 2, n))
                self.assertEqual(v_cw_all.shape, (0, n, p))
                self.assertEqual(g_cw.shape, (n, 2, p))

                # 1D evaluation
                y0_1d = fss_spline.vdcf_eval_jit(
                    jnp.asarray(x_1d), k0_j, cw_all, v_cw_all, g_cw, 0, 1
                )
                y1_1d = fss_spline.vdcf_eval_jit(
                    jnp.asarray(x_1d), k1_j, cw_all, v_cw_all, g_cw, 1, 1
                )
                y_1d = (np.asarray(y0_1d) + np.asarray(y1_1d)).astype(np.int64)
                expected_1d = (
                    (x_1d < alpha_np)[:, None].astype(np.int64) * beta_np
                ).astype(np.int64)
                np.testing.assert_array_equal(y_1d, expected_1d)

                # 2D evaluation
                y0_2d = fss_spline.vdcf_eval_jit(
                    jnp.asarray(x_2d), k0_j, cw_all, v_cw_all, g_cw, 0, 1
                )
                y1_2d = fss_spline.vdcf_eval_jit(
                    jnp.asarray(x_2d), k1_j, cw_all, v_cw_all, g_cw, 1, 1
                )
                y_2d = (np.asarray(y0_2d) + np.asarray(y1_2d)).astype(np.int64)
                expected_2d = (
                    (x_2d < alpha_np[None, :])[..., None].astype(np.int64)
                    * beta_np[None, ...]
                ).astype(np.int64)
                np.testing.assert_array_equal(y_2d, expected_2d)

    def test_reduced_poly_bits_wrap_and_aes_chacha_parity(self):
        """Horner evaluation with poly_bits < f under wrap-correction tables."""
        from scipy.special import erf

        from prix.fss import spline as fss_spline

        cases = [
            (
                "gelu",
                {
                    "degree": 2,
                    "intervals": 8,
                    "bound": 4.0,
                    "input_bits": 7,
                    "coeff_bits": 12,
                    "frac_bits": 6,
                    "poly_bits": 11,
                },
                0,
                np.linspace(-127.0, 127.0, 64),
                lambda v: 0.5 * v * (1.0 + erf(v / np.sqrt(2.0))),
                2e-3,
            ),
            (
                "exp",
                {
                    "degree": 2,
                    "intervals": 12,
                    "bound": 12.0,
                    "input_bits": 12,
                    "coeff_bits": 16,
                    "frac_bits": 6,
                    "poly_bits": 12,
                },
                0,
                np.linspace(-2500.0, 0.0, 64),
                np.exp,
                3e-4,
            ),
            (
                "gelu",
                {
                    "degree": 2,
                    "intervals": 8,
                    "bound": 4.0,
                    "input_bits": 7,
                    "coeff_bits": 12,
                    "frac_bits": 6,
                    "poly_bits": 11,
                },
                30,
                np.linspace(-127.0, 127.0, 64),
                lambda v: 0.5 * v * (1.0 + erf(v / np.sqrt(2.0))),
                2e-3,
            ),
        ]

        f = 16
        for fn_name, params, target_scale, x_vals, ref_fn, tol in cases:
            n = len(x_vals)
            p = params["degree"] + 1
            starts, offsets, coeffs, nbits, scale = fss_spline.spline_spec(
                fn_name, params, f, target_scale
            )
            shift, poly_shift, poly_nbits = fss_spline.poly_params_from_args(
                fn_name,
                params["degree"],
                params["intervals"],
                params["bound"],
                params["input_bits"],
                params["coeff_bits"],
                params["frac_bits"],
                f,
                params["poly_bits"],
                target_scale,
            )
            W, W_lo, W_hi, a_last = fss_spline.spline_wrap_tables(
                offsets, coeffs, poly_nbits
            )

            rng = np.random.default_rng(2026)
            r = rng.integers(-(2**63), 2**63 - 1, size=n, dtype=np.int64)
            # Inject masks whose poly_nbits window forces wraps zh_p < r_p
            # and non-wraps zh_p >= r_p
            r[:8] = (r[:8] & ~((1 << poly_nbits) - 1)) | (1 << (poly_nbits - 1))
            r[8:16] = (r[8:16] & ~((1 << poly_nbits) - 1)) | (
                (1 << poly_nbits) - 5
            )
            r[16:24] = (r[16:24] & ~((1 << poly_nbits) - 1)) | 3

            k0 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
                np.uint64
            )
            k1 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
                np.uint64
            )

            xi = np.round(x_vals * (1 << f)).astype(np.int64)
            xh = jnp.asarray(xi) + jnp.asarray(r)

            # Evaluate under AES-NI
            with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
                    jnp.asarray(r),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    nbits,
                    p,
                    shift,
                    poly_shift,
                    poly_nbits,
                )
                z = rng.integers(
                    -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
                )
                rho0 = jnp.asarray(rho) - jnp.asarray(z)
                rho1 = jnp.asarray(z)

                y0_aes = fss_spline.spline_eval_jit(
                    xh,
                    rho0,
                    jnp.asarray(k0),
                    cw_all,
                    v_cw_all,
                    g_cw,
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    0,
                    nbits,
                    shift,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    poly_shift,
                    poly_nbits,
                )
                y1_aes = fss_spline.spline_eval_jit(
                    xh,
                    rho1,
                    jnp.asarray(k1),
                    cw_all,
                    v_cw_all,
                    g_cw,
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    1,
                    nbits,
                    shift,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    poly_shift,
                    poly_nbits,
                )

            # Evaluate under ChaCha12
            with prix.cfg.temp_override({"mpc.fss_prg": "chacha12"}):
                rho_c, cw_all_c, v_cw_all_c, g_cw_c = fss_spline.spline_gen_jit(
                    jnp.asarray(r),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    nbits,
                    p,
                    shift,
                    poly_shift,
                    poly_nbits,
                )
                y0_cha = fss_spline.spline_eval_jit(
                    xh,
                    rho0,
                    jnp.asarray(k0),
                    cw_all_c,
                    v_cw_all_c,
                    g_cw_c,
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    0,
                    nbits,
                    shift,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    poly_shift,
                    poly_nbits,
                )
                y1_cha = fss_spline.spline_eval_jit(
                    xh,
                    rho1,
                    jnp.asarray(k1),
                    cw_all_c,
                    v_cw_all_c,
                    g_cw_c,
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    1,
                    nbits,
                    shift,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    poly_shift,
                    poly_nbits,
                )

            sum_aes = np.asarray(y0_aes) + np.asarray(y1_aes)
            sum_cha = np.asarray(y0_cha) + np.asarray(y1_cha)
            err_msg = (
                f"{fn_name} (target_scale={target_scale}) "
                "AES vs ChaCha mismatch"
            )
            np.testing.assert_array_equal(sum_aes, sum_cha, err_msg=err_msg)

            y_recon = sum_aes / float(2**scale)
            max_err = np.max(np.abs(y_recon - ref_fn(x_vals)))
            err_tol_msg = (
                f"{fn_name} (target_scale={target_scale}) "
                f"error {max_err} exceeds {tol}"
            )
            self.assertLess(max_err, tol, err_tol_msg)


def _offline_gelu_client(x_np):
    """Replays one dealer bundle for `_wide_gelu_party`."""
    import prix.dealer as dealer

    dealer.bind_setup(dealer.receive_setup())
    pre = dealer.prepare(dealer.receive())
    with dealer.replay(pre):
        return [_wide_gelu_party(x_np)]


def _wide_gelu_party(x_np):
    """GeLU at the preset's activation bound, with its online cost."""
    c = prix.comm.get()
    c.set_verbosity(True)
    c.reset_communication_stats()
    y = prix.array(x_np, src=0).gelu()
    return int(c.comm_rounds), int(c.comm_bytes), np.asarray(y.reconstruct())


class TestActivationRange(unittest.TestCase):
    """The default preset's activation domain and its plaintext check."""

    def test_default_gates_cover_4096_under_every_dealer(self):
        import prix.dealer as dealer

        rng = np.random.default_rng(9)
        x = np.concatenate(
            [
                rng.normal(0, 2, 128),
                rng.uniform(-4000, 4000, 126),
                [277.1, -4095.9],
            ]
        ).astype(np.float64)
        xq = (
            np.round(x.astype(np.float32).astype(np.float64) * 2.0**16)
            / 2.0**16
        )
        ref = 0.5 * xq * (1 + erf(xq / np.sqrt(2)))
        x32 = x.astype(np.float32)
        costs = {}
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("spline")
                self.assertEqual(prix.cfg.functions.gelu.spline_input_bits, 12)
                self.assertEqual(prix.cfg.encoder.truncation, "sigma_ars")
                prix.cfg.mpc.dealer = dlr
                prix.cfg.mpc.simulated_dealer = dlr == "simulated"
                rounds, nbytes, got = prix.run(
                    _wide_gelu_party, x32, world_size=2, timeout=600
                )
            costs[dlr] = (rounds, nbytes)
            self.assertLess(np.abs(got - ref).max(), 1e-3, dlr)
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            tr = dealer.trace(lambda: _wide_gelu_party(x32), world_size=2)
            (off,) = prix.run(
                _offline_gelu_client,
                x32,
                world_size=2,
                dealer=dealer.Job(tr, n=1),
                timeout=600,
            )
        costs["offline"] = off[:2]
        self.assertLess(np.abs(off[2] - ref).max(), 1e-3, "offline")
        # one opening of x + r, whatever the dealer
        self.assertEqual(set(costs.values()), {(1, 8 * x.size)}, costs)

    def test_out_of_domain_input_wraps(self):
        x = np.array([1.0, 5000.0], dtype=np.float32)
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            _, _, got = prix.run(_wide_gelu_party, x, world_size=2, timeout=600)
        self.assertLess(abs(got[0] - 0.8413), 1e-3)
        self.assertGreater(abs(got[1] - 5000.0), 100.0)

    def test_calibrate_activation_range(self):
        import prix.nn as nn

        model = nn.Sequential(nn.Linear(4, 4), nn.GELU(), nn.Tanh())
        x = np.ones((2, 4), dtype=np.float32)
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            rep = nn.calibrate_activation_range(model, x)
            self.assertEqual(set(rep), {"gelu", "tanh"})
            for mx, bound, ok in rep.values():
                self.assertTrue(ok)
                self.assertGreater(bound, 4095.0)
                self.assertLess(mx, bound)
            big = nn.Sequential(nn.GELU())
            xb = np.full((1, 4), 3000.0, dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "gelu: max"):
                nn.calibrate_activation_range(big, xb)  # 1 margin bit
            rep = nn.calibrate_activation_range(big, xb, margin_bits=0)
            self.assertTrue(rep["gelu"][2])
            rep = nn.calibrate_activation_range(big, xb, strict=False)
            self.assertFalse(rep["gelu"][2])
            # a method without a bounded masked-input domain always passes
            prix.cfg.load_config("crypten")
            rep = nn.calibrate_activation_range(big, xb)
            self.assertEqual(rep["gelu"][1:], (None, True))


def _default_mode_party():
    """Worker invoked with no `mode=` to verify default spline dispatch."""
    x = prix.array(np.array([-1.5, 0.0, 1.5, 4.0], dtype=np.float32), src=0)
    v = prix.array(np.array([0.25, 1.0, 4.0, 16.0], dtype=np.float32), src=0)
    return (
        prix.cfg.functions.gelu.method,
        np.asarray(x.gelu().reconstruct()),
        np.asarray(v.inv_sqrt().reconstruct()),
    )


def _make_norm_modules(w576):
    """Build non-pow2 and pow2 RMSNorm modules in a deterministic order."""
    import prix.nn as nn

    rms576 = nn.RMSNorm(576)
    rms576._parameters["weight"] = jnp.asarray(w576)
    rms576.make_private(src=1)
    rms1024 = nn.RMSNorm(1024)
    rms1024.make_private(src=1)
    return rms576, rms1024


def _eval_non_pow2_norms(
    rms576, rms1024, x768, w768, b768, x576, x1024, w1024, b1024
):
    """Measure rounds, bytes, and outputs of LayerNorm and RMSNorm."""
    c = prix.comm.get()
    x768_s = prix.array(x768, src=0)
    w768_s = prix.array(w768, src=1)
    b768_s = prix.array(b768, src=1)
    x576_s = prix.array(x576, src=0)
    x1024_s = prix.array(x1024, src=0)
    w1024_s = prix.array(w1024, src=1)
    b1024_s = prix.array(b1024, src=1)

    # Warm up static masked weights so first-call mask opening is excluded
    # from steady-state per-forward round and byte counts.
    rms576(x576_s)
    rms1024(x1024_s)

    c.set_verbosity(True)

    def _measure(fn):
        c.reset_communication_stats()
        y = fn()
        rds, nb = int(c.comm_rounds), int(c.comm_bytes)
        return rds, nb, np.asarray(y.reconstruct())

    return {
        "ln768": _measure(lambda: x768_s.layernorm(w768_s, b768_s)),
        "ln1024": _measure(lambda: x1024_s.layernorm(w1024_s, b1024_s)),
        "rms576": _measure(lambda: rms576(x576_s)),
        "rms1024": _measure(lambda: rms1024(x1024_s)),
    }


def _non_pow2_norm_party(x768, w768, b768, x576, w576, x1024, w1024, b1024):
    """Worker measuring rounds, bytes, and outputs of norm layers."""
    rms576, rms1024 = _make_norm_modules(w576)
    return _eval_non_pow2_norms(
        rms576, rms1024, x768, w768, b768, x576, x1024, w1024, b1024
    )


def _offline_non_pow2_norm_client(
    x768, w768, b768, x576, w576, x1024, w1024, b1024
):
    """Replays one dealer bundle for `_non_pow2_norm_party`."""
    import prix.dealer as dealer

    rms576, rms1024 = _make_norm_modules(w576)
    dealer.bind_setup(dealer.receive_setup())
    pre = dealer.prepare(dealer.receive())
    with dealer.replay(pre):
        return [
            _eval_non_pow2_norms(
                rms576, rms1024, x768, w768, b768, x576, x1024, w1024, b1024
            )
        ]


class TestSplineNormRatio(unittest.TestCase):
    """Non-power-of-two LayerNorm/RMSNorm folds alpha into spline inv_sqrt."""

    def test_out_scale_validation(self):
        from prix.fss import spline

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            f = int(prix.cfg.encoder.precision_bits)
            p_inv = spline.power_params(
                "inv_sqrt", prix.cfg.functions.inv_sqrt, f
            )
            with self.assertRaisesRegex(ValueError, "out_scale must be"):
                spline.spline_spec("inv_sqrt", p_inv, f, out_scale=0.0)
            with self.assertRaisesRegex(ValueError, "out_scale must be"):
                spline.spline_spec("inv_sqrt", p_inv, f, out_scale=1.01)
            p_gelu = spline.params_from_cfg(prix.cfg.functions.gelu)
            with self.assertRaisesRegex(ValueError, "power gates"):
                spline.spline_spec("gelu", p_gelu, f, out_scale=0.5)

    def test_non_pow2_norm_folds_scale_across_dealers(self):
        import prix.dealer as dealer

        rng = np.random.default_rng(7)
        x768 = rng.normal(0.0, 2.0, size=(2, 768)).astype(np.float32)
        w768 = rng.uniform(0.5, 1.5, size=(768,)).astype(np.float32)
        b768 = rng.uniform(-0.2, 0.2, size=(768,)).astype(np.float32)
        x576 = rng.normal(0.0, 2.0, size=(2, 576)).astype(np.float32)
        w576 = rng.uniform(0.5, 1.5, size=(576,)).astype(np.float32)
        x1024 = rng.normal(0.0, 2.0, size=(2, 1024)).astype(np.float32)
        w1024 = rng.uniform(0.5, 1.5, size=(1024,)).astype(np.float32)
        b1024 = rng.uniform(-0.2, 0.2, size=(1024,)).astype(np.float32)
        args = (x768, w768, b768, x576, w576, x1024, w1024, b1024)

        def _ln_ref(x, w, b, eps=1e-5):
            x64 = x.astype(np.float64)
            mean = x64.mean(axis=-1, keepdims=True)
            var = ((x64 - mean) ** 2).mean(axis=-1, keepdims=True)
            return ((x64 - mean) / np.sqrt(var + eps)) * w + b

        def _rms_ref(x, w, eps=1e-5):
            x64 = x.astype(np.float64)
            ms = (x64 * x64).mean(axis=-1, keepdims=True)
            return (x64 / np.sqrt(ms + eps)) * w

        ref_ln768 = _ln_ref(x768, w768, b768)
        ref_rms576 = _rms_ref(x576, w576)

        with prix.cfg.temp_override({}):
            res_online = prix.run(
                _non_pow2_norm_party,
                *args,
                world_size=2,
                mode="spline",
                timeout=600,
            )

        prev_env = os.environ.get("PRIX_SIMULATED_DEALER")
        os.environ["PRIX_SIMULATED_DEALER"] = "1"
        try:
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("spline")
                prix.cfg.mpc.dealer = "simulated"
                prix.cfg.mpc.simulated_dealer = True
                res_sim = prix.run(
                    _non_pow2_norm_party,
                    *args,
                    world_size=2,
                    timeout=600,
                )
        finally:
            if prev_env is None:
                os.environ.pop("PRIX_SIMULATED_DEALER", None)
            else:
                os.environ["PRIX_SIMULATED_DEALER"] = prev_env

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            tr = dealer.trace(lambda: _non_pow2_norm_party(*args), world_size=2)
            (res_off,) = prix.run(
                _offline_non_pow2_norm_client,
                *args,
                world_size=2,
                dealer=dealer.Job(tr, n=1),
                timeout=600,
            )

        for label, res in (
            ("online", res_online),
            ("simulated", res_sim),
            ("offline", res_off),
        ):
            self.assertEqual(res["ln768"][0], 7, label)
            self.assertEqual(res["ln1024"][0], 7, label)
            self.assertEqual(res["rms576"][0], 6, label)
            self.assertEqual(res["rms1024"][0], 6, label)
            mae_ln = float(np.mean(np.abs(res["ln768"][2] - ref_ln768)))
            mae_rms = float(np.mean(np.abs(res["rms576"][2] - ref_rms576)))
            self.assertLess(mae_ln, 3e-5, f"{label} ln768 MAE={mae_ln}")
            self.assertLess(mae_rms, 3e-5, f"{label} rms576 MAE={mae_rms}")

        for key in ("ln768", "ln1024", "rms576", "rms1024"):
            self.assertEqual(res_online[key][:2], res_sim[key][:2], key)
            self.assertEqual(res_online[key][:2], res_off[key][:2], key)


class TestSplineWorldSize(unittest.TestCase):
    def test_default_mode_runs_spline_not_dmpf(self):
        import prix.dealer as dealer

        with prix.cfg.temp_override({}):
            prix.cfg.load_config()
            tr = dealer.trace(_default_mode_party, world_size=2)
            methods = {it[0] for it in tr.items}
            self.assertIn("generate_spline_key", methods)
            self.assertNotIn("generate_fusefss_key", methods)
            method, g_out, r_out = prix.run(
                _default_mode_party, world_size=2, timeout=600
            )
        self.assertEqual(method, "spline")
        xs = np.array([-1.5, 0.0, 1.5, 4.0], dtype=np.float64)
        np.testing.assert_allclose(
            g_out, 0.5 * xs * (1.0 + erf(xs / np.sqrt(2.0))), atol=1e-3
        )
        np.testing.assert_allclose(
            r_out, np.array([2.0, 1.0, 0.5, 0.25]), atol=1e-3
        )

    def test_single_party_spline_gate_raises(self):
        with prix.cfg.temp_override({}):
            prix.init(mode="spline")
            try:
                x = prix.array(np.array([1.0, 4.0], dtype=np.float32))
                with self.assertRaisesRegex(ValueError, "2-party only"):
                    x.inv_sqrt()
                with self.assertRaisesRegex(ValueError, "2-party only"):
                    x.gelu()
            finally:
                prix.uninit()


def _chacha_prefix_party():
    """Worker exercising spline_gate under ChaCha12 with static prefix walk."""
    x_act = np.array([-3.0, -0.5, 0.0, 0.5, 3.0], dtype=np.float32)
    x_neg = np.array([-8.0, -2.0, -0.5, 0.0], dtype=np.float32)
    x_pos = np.array([0.05, 0.5, 1.0, 4.0, 32.0], dtype=np.float32)
    return (
        np.asarray(prix.array(x_act, src=0).gelu().reconstruct()),
        np.asarray(prix.array(x_neg, src=0).exp().reconstruct()),
        np.asarray(prix.array(x_pos, src=0).reciprocal().reconstruct()),
        np.asarray(prix.array(x_pos, src=0).inv_sqrt().reconstruct()),
    )


class TestSplinePrefixPlan(unittest.TestCase):
    def test_prefix_plan_bit_exact_parity_and_edges(self):
        from prix.fss import spline as fss_spline

        rng = np.random.default_rng(2026)
        with prix.cfg.temp_override({"mpc.fss_prg": "chacha12"}):
            prix.cfg.load_config("spline")
            prix.cfg.mpc.fss_prg = "chacha12"
            f = int(prix.cfg.encoder.precision_bits)

            for fn_name in (
                "gelu",
                "exp",
                "reciprocal",
                "reciprocal_ge1",
                "inv_sqrt",
            ):
                cfg_key = (
                    "reciprocal" if fn_name == "reciprocal_ge1" else fn_name
                )
                fcfg = getattr(prix.cfg.functions, cfg_key)
                if fn_name in fss_spline.POWER_GATES:
                    params = fss_spline.power_params(fn_name, fcfg, f)
                    target_scale = 0
                else:
                    params = fss_spline.params_from_cfg(fcfg)
                    target_scale = f + int(prix.cfg.encoder.spline_scale_bits)
                starts, offsets, coeffs, nbits, _ = fss_spline.spline_spec(
                    fn_name, params, f, target_scale
                )
                W, W_lo, W_hi, a_last = fss_spline.spline_wrap_tables(
                    offsets, coeffs, 64
                )
                m = len(starts)
                p = coeffs.shape[1]
                spec, vals_np = fss_spline.spline_prefix_plan(starts, nbits)
                self.assertIsNotNone(
                    spec, f"expected prefix plan for {fn_name}"
                )
                levels = spec[0]
                vals = jax.tree.map(jnp.asarray, vals_np)

                # Confirm prefix plan strictly reduces ChaCha evaluations.
                v0_lo, rest_v_lo, _ = vals_np
                widths = [len(v0_lo)] + [len(v) for v in rest_v_lo]
                cw_lvls = fss_spline.spline_cw_levels(nbits)
                prev = 0
                pref_work = 0
                for lvl, w in zip(levels, widths, strict=True):
                    pref_work += (lvl - prev) * w
                    prev = lvl
                pref_work += (cw_lvls + 1 - prev) * m
                self.assertLess(pref_work, m * (cw_lvls + 1), fn_name)

                mask = (1 << nbits) - 1
                adv = np.concatenate(
                    [
                        np.array(
                            [
                                0,
                                1,
                                mask,
                                (1 << (nbits - 1)) - 1,
                                1 << (nbits - 1),
                            ],
                            dtype=np.uint64,
                        ),
                        starts[: min(m, 16)],
                        (starts[: min(m, 16)] - np.uint64(1)) & np.uint64(mask),
                        (starts[: min(m, 16)] + np.uint64(1)) & np.uint64(mask),
                        rng.integers(0, 1 << nbits, size=32, dtype=np.uint64),
                    ]
                )
                n = len(adv)
                xh = jnp.asarray(adv.view(np.int64))
                r = rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
                k0 = rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                k1 = rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                rho, cw, vcw, gcw = fss_spline.spline_gen_jit(
                    jnp.asarray(r), jnp.asarray(k0), jnp.asarray(k1), nbits, p
                )
                z_sh = rng.integers(
                    -(1 << 62), 1 << 62, size=rho.shape, dtype=np.int64
                )
                rho0 = jnp.asarray(rho) - jnp.asarray(z_sh)
                rho1 = jnp.asarray(z_sh)

                for pid, (rho_p, k_p) in enumerate(((rho0, k0), (rho1, k1))):
                    y_naive = fss_spline.spline_eval_jit(
                        xh,
                        rho_p,
                        jnp.asarray(k_p),
                        cw,
                        vcw,
                        gcw,
                        jnp.asarray(starts),
                        jnp.asarray(W),
                        jnp.asarray(a_last),
                        pid,
                        nbits,
                        0,
                        jnp.asarray(W_lo),
                        jnp.asarray(W_hi),
                        0,
                        64,
                    )
                    y_pref = fss_spline.spline_eval_jit(
                        xh,
                        rho_p,
                        jnp.asarray(k_p),
                        cw,
                        vcw,
                        gcw,
                        jnp.asarray(starts),
                        jnp.asarray(W),
                        jnp.asarray(a_last),
                        pid,
                        nbits,
                        0,
                        jnp.asarray(W_lo),
                        jnp.asarray(W_hi),
                        0,
                        64,
                        spec,
                        vals,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(y_naive),
                        np.asarray(y_pref),
                        err_msg=f"{fn_name} party {pid} mismatch",
                    )

                # Verify zero gathers for small-m gates (GeLU, exp, reciprocal).
                from prix.fss import primitives as fss_prim

                if m <= fss_prim._STATIC_EXPAND_MAX:
                    hlo = (
                        jax.jit(
                            fss_spline.spline_eval_jit.__wrapped__,
                            static_argnames=(
                                "nbits",
                                "index_shift",
                                "poly_shift",
                                "poly_nbits",
                                "prefix_spec",
                            ),
                        )
                        .lower(
                            xh,
                            rho0,
                            jnp.asarray(k0),
                            cw,
                            vcw,
                            gcw,
                            jnp.asarray(starts),
                            jnp.asarray(W),
                            jnp.asarray(a_last),
                            0,
                            nbits,
                            0,
                            jnp.asarray(W_lo),
                            jnp.asarray(W_hi),
                            0,
                            64,
                            spec,
                            vals,
                        )
                        .as_text()
                    )
                    self.assertEqual(
                        hlo.count("stablehlo.gather"),
                        0,
                        f"expected 0 stablehlo.gather for {fn_name}",
                    )

            # Tiled execution (m * k_sub > _EVAL_LANES) with prefix plan on a
            # new shape so the kernel is retraced with the smaller lane budget.
            k_sub = n - 1
            self.assertGreater(m * k_sub, 512)
            from prix.fss import primitives as fss_prim

            with mock.patch.object(fss_prim, "_EVAL_LANES", 512):
                y_tiled = fss_spline.spline_eval_jit(
                    xh[:k_sub],
                    rho1[:k_sub],
                    jnp.asarray(k1)[:, :k_sub],
                    cw[:, :, :k_sub],
                    vcw[:, :k_sub],
                    gcw[:k_sub],
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    1,
                    nbits,
                    0,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    0,
                    64,
                    spec,
                    vals,
                )
                np.testing.assert_array_equal(
                    np.asarray(y_naive[:k_sub]), np.asarray(y_tiled)
                )

            # Edge bit-widths: 64-bit ring (d_bits > 32) and L_last == cw_lvls
            for nbits, starts_arr, gcost in (
                (
                    64,
                    np.array([0, 1, 2, 5, 11, 15, 1 << 63], dtype=np.uint64),
                    1.5,
                ),
                (12, np.arange(8, dtype=np.uint64), 0.0),
            ):
                mask = (1 << nbits) - 1 if nbits < 64 else (1 << 64) - 1
                spec, vals_np = fss_spline.spline_prefix_plan(
                    starts_arr, nbits, gather_cost=gcost
                )
                self.assertIsNotNone(spec)
                levels = spec[0]
                if nbits == 12:
                    self.assertEqual(
                        levels[-1], fss_spline.spline_cw_levels(nbits)
                    )
                vals = jax.tree.map(jnp.asarray, vals_np)
                n = 32
                xk = np.concatenate(
                    [
                        np.array(
                            [0, 1, mask, 1 << (nbits - 1)], dtype=np.uint64
                        ),
                        starts_arr,
                        rng.integers(
                            0,
                            1 << min(nbits, 63),
                            size=n - 4 - len(starts_arr),
                            dtype=np.uint64,
                        ),
                    ]
                )
                if nbits == 64:
                    xk[-8:] |= np.uint64(1 << 63)
                r = rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
                k0 = rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                k1 = rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                _, cw, vcw, gcw = fss_spline.spline_gen_jit(
                    jnp.asarray(r), jnp.asarray(k0), jnp.asarray(k1), nbits, 3
                )
                z = (
                    jnp.asarray(xk)[None, :] - jnp.asarray(starts_arr)[:, None]
                ) & jnp.uint64(mask)
                cw_lo_all = cw[:, 0, :]
                cw_hi_all = cw[:, 1, :]
                v_cw_p = tuple(vcw[:, :, c] for c in range(3))
                lb = fss_spline.spline_leaf_bits(nbits)
                n_lv = 1 << lb
                g_cw_lp = tuple(
                    tuple(gcw[:, li, c] for c in range(3)) for li in range(n_lv)
                )
                for pid, k_p in enumerate((k0, k1)):
                    d_naive = fss_spline.vdcf_eval_jit(
                        z, jnp.asarray(k_p), cw, vcw, gcw, pid, nbits
                    )
                    kp_j = jnp.asarray(k_p)
                    d_pref_p = fss_spline._vdcf_eval_prefix_soa(
                        jnp.asarray(xk),
                        jnp.asarray(starts_arr),
                        kp_j[0],
                        kp_j[1],
                        cw_lo_all,
                        cw_hi_all,
                        v_cw_p,
                        g_cw_lp,
                        pid,
                        nbits,
                        3,
                        lb,
                        spec,
                        vals,
                    )
                    d_pref = jnp.stack(d_pref_p, axis=-1)
                    np.testing.assert_array_equal(
                        np.asarray(d_naive),
                        np.asarray(d_pref),
                        err_msg=f"nbits={nbits} party {pid} mismatch",
                    )

    def test_chacha_online_dealer_spline_gates(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            prix.cfg.mpc.fss_prg = "chacha12"
            g_out, e_out, r_out, is_out = prix.run(
                _chacha_prefix_party, world_size=2, timeout=600
            )
        x_act = np.array([-3.0, -0.5, 0.0, 0.5, 3.0], dtype=np.float64)
        x_neg = np.array([-8.0, -2.0, -0.5, 0.0], dtype=np.float64)
        x_pos = np.array([0.05, 0.5, 1.0, 4.0, 32.0], dtype=np.float64)
        np.testing.assert_allclose(
            g_out, 0.5 * x_act * (1.0 + erf(x_act / np.sqrt(2.0))), atol=2e-3
        )
        np.testing.assert_allclose(e_out, np.exp(x_neg), atol=1e-3)
        np.testing.assert_allclose(r_out, 1.0 / x_pos, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(
            is_out, 1.0 / np.sqrt(x_pos), rtol=1e-4, atol=1e-3
        )


class TestEarlyTermAndVaesParity(unittest.TestCase):
    """Regression tests for early-terminated DCF/vDCF leaves and VAES parity."""

    def test_dcf_arith_early_term_all_nbits_and_vaes_parity(self):
        from prix.fss import truncation as trunc
        from prix.runtime import csrc_loader

        rng = np.random.default_rng(77)
        lib = csrc_loader._get_aes_lib()
        has_vaes = bool(lib is not None and lib.prix_aes_vaes())
        for nbits in (1, 2, 3, 4, 8, 16, 30, 48, 64):
            mask = (1 << nbits) - 1 if nbits < 64 else (1 << 64) - 1
            for n in (1, 7, 16, 17, 65):
                alpha_np = rng.integers(
                    0, 1 << 63, size=n, dtype=np.uint64
                ) & np.uint64(mask)
                x_np = rng.integers(
                    0, 1 << 63, size=n, dtype=np.uint64
                ) & np.uint64(mask)
                if nbits == 64 and n >= 4:
                    alpha_np[0] = np.uint64(0)
                    x_np[0] = np.uint64(0)
                    alpha_np[1] |= np.uint64(1 << 63)
                    x_np[2] |= np.uint64(1 << 63)
                elif n >= 3:
                    x_np[0] = alpha_np[0]
                    x_np[1] = np.uint64((int(alpha_np[1]) - 1) & mask)
                    x_np[2] = np.uint64((int(alpha_np[2]) + 1) & mask)
                expected = (x_np < alpha_np).astype(np.int64)
                k0 = jnp.asarray(
                    rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                )
                k1 = jnp.asarray(
                    rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                )
                alpha_j = jnp.asarray(alpha_np)
                x_j = jnp.asarray(x_np)
                cw_lvls = trunc.dcf_arith_cw_levels(nbits)

                for prg in ("aes128-ni", "chacha12"):
                    with prix.cfg.temp_override({"mpc.fss_prg": prg}):
                        cw, vcw, gcw = trunc.dcf_gen_arith_jit(
                            alpha_j, k0, k1, nbits
                        )
                        self.assertEqual(cw.shape, (cw_lvls, 2, n))
                        self.assertEqual(vcw.shape, (cw_lvls, n))
                        self.assertEqual(gcw.shape, (8, n))
                        y0 = trunc.dcf_eval_arith_jit(
                            x_j, k0, cw, vcw, gcw, 0, nbits
                        )
                        y1 = trunc.dcf_eval_arith_jit(
                            x_j, k1, cw, vcw, gcw, 1, nbits
                        )
                        got = (np.asarray(y0) + np.asarray(y1)).astype(np.int64)
                        np.testing.assert_array_equal(
                            got,
                            expected,
                            err_msg=f"{prg} dcf_arith nbits={nbits} n={n}",
                        )
                        if prg == "aes128-ni" and has_vaes:
                            try:
                                lib.prix_aes_set_vaes(0)
                                y0_nv = trunc.dcf_eval_arith_jit(
                                    x_j, k0, cw, vcw, gcw, 0, nbits
                                )
                                y1_nv = trunc.dcf_eval_arith_jit(
                                    x_j, k1, cw, vcw, gcw, 1, nbits
                                )
                            finally:
                                lib.prix_aes_set_vaes(-1)
                            np.testing.assert_array_equal(
                                np.asarray(y0),
                                np.asarray(y0_nv),
                                err_msg=f"VAES/AES-NI p0 nbits={nbits} n={n}",
                            )
                            np.testing.assert_array_equal(
                                np.asarray(y1),
                                np.asarray(y1_nv),
                                err_msg=f"VAES/AES-NI p1 nbits={nbits} n={n}",
                            )

    def test_vdcf_early_term_and_spline_vaes_parity(self):
        from prix.fss import fusefss
        from prix.fss import spline as fss_spline
        from prix.runtime import csrc_loader

        rng = np.random.default_rng(88)
        lib = csrc_loader._get_aes_lib()
        has_vaes = bool(lib is not None and lib.prix_aes_vaes())

        for nbits in (1, 2, 3, 4, 12, 29):
            mask = (1 << nbits) - 1
            leaf_opts = sorted({fusefss.vdcf_leaf_bits(nbits), min(4, nbits)})
            for leaf_bits in leaf_opts:
                cw_lvls = fusefss.vdcf_cw_levels(nbits, leaf_bits)
                n_leaves = fusefss.vdcf_n_leaves(nbits, leaf_bits)
                for p in (1, 2, 3):
                    n = 19
                    alpha_np = rng.integers(
                        0, 1 << 63, size=n, dtype=np.uint64
                    ) & np.uint64(mask)
                    beta_np = rng.integers(
                        -(1 << 50), 1 << 50, size=(n, p), dtype=np.int64
                    )
                    x_np = rng.integers(
                        0, 1 << 63, size=(3, n), dtype=np.uint64
                    ) & np.uint64(mask)
                    x_np[0] = alpha_np
                    x_np[1] = ((alpha_np.astype(object) - 1) & mask).astype(
                        np.uint64
                    )
                    expected = (x_np < alpha_np[None, :])[:, :, None].astype(
                        np.int64
                    ) * beta_np[None, :, :]
                    k0 = jnp.asarray(
                        rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                    )
                    k1 = jnp.asarray(
                        rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                    )
                    for prg in ("aes128-ni", "chacha12"):
                        with prix.cfg.temp_override({"mpc.fss_prg": prg}):
                            cw, vcw, gcw = fusefss.vdcf_gen_jit(
                                jnp.asarray(alpha_np),
                                jnp.asarray(beta_np),
                                k0,
                                k1,
                                nbits,
                                leaf_bits,
                            )
                            self.assertEqual(cw.shape, (cw_lvls, 2, n))
                            self.assertEqual(vcw.shape, (cw_lvls, n, p))
                            self.assertEqual(gcw.shape, (n, n_leaves, p))
                            # 2D queries via spline.vdcf_eval_jit
                            y0 = fss_spline.vdcf_eval_jit(
                                jnp.asarray(x_np), k0, cw, vcw, gcw, 0, nbits
                            )
                            y1 = fss_spline.vdcf_eval_jit(
                                jnp.asarray(x_np), k1, cw, vcw, gcw, 1, nbits
                            )
                            got = (np.asarray(y0) + np.asarray(y1)).astype(
                                np.int64
                            )
                            np.testing.assert_array_equal(
                                got,
                                expected,
                                err_msg=(
                                    f"{prg} vdcf 2d nbits={nbits} "
                                    f"lb={leaf_bits} p={p}"
                                ),
                            )
                            # 1D queries via fusefss.vdcf_eval_jit
                            y0_1d = fusefss.vdcf_eval_jit(
                                jnp.asarray(x_np[2]),
                                k0,
                                cw,
                                vcw,
                                gcw,
                                0,
                                nbits,
                            )
                            y1_1d = fusefss.vdcf_eval_jit(
                                jnp.asarray(x_np[2]),
                                k1,
                                cw,
                                vcw,
                                gcw,
                                1,
                                nbits,
                            )
                            got_1d = (
                                np.asarray(y0_1d) + np.asarray(y1_1d)
                            ).astype(np.int64)
                            np.testing.assert_array_equal(
                                got_1d,
                                expected[2],
                                err_msg=(
                                    f"{prg} vdcf 1d nbits={nbits} "
                                    f"lb={leaf_bits} p={p}"
                                ),
                            )

        # Multi-block + partial-tail 1D vDCF (n > 4 * VDCF_BLK, n % 4 != 0)
        # exercises PRIX_PARALLEL_STATIC_RANGE_BEGIN and batched leaves across
        # all payload widths p in {1, 2, 3} on both OpenMP and pthreads hosts.
        with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
            n_big = 515
            nbits = 16
            mask = (1 << nbits) - 1
            alpha_big = rng.integers(0, 1 << nbits, size=n_big, dtype=np.uint64)
            x_big = rng.integers(0, 1 << nbits, size=n_big, dtype=np.uint64)
            x_big[0] = alpha_big[0]
            x_big[-1] = np.uint64((int(alpha_big[-1]) - 1) & mask)
            k0_big = jnp.asarray(
                rng.integers(0, 1 << 63, size=(2, n_big), dtype=np.uint64)
            )
            k1_big = jnp.asarray(
                rng.integers(0, 1 << 63, size=(2, n_big), dtype=np.uint64)
            )
            for p in (1, 2, 3):
                beta_big = rng.integers(
                    -(1 << 50), 1 << 50, size=(n_big, p), dtype=np.int64
                )
                cw, vcw, gcw = fusefss.vdcf_gen_jit(
                    jnp.asarray(alpha_big),
                    jnp.asarray(beta_big),
                    k0_big,
                    k1_big,
                    nbits,
                )
                y0 = fusefss.vdcf_eval_jit(
                    jnp.asarray(x_big), k0_big, cw, vcw, gcw, 0, nbits
                )
                y1 = fusefss.vdcf_eval_jit(
                    jnp.asarray(x_big), k1_big, cw, vcw, gcw, 1, nbits
                )
                got = (
                    np.asarray(y0, dtype=np.uint64)
                    + np.asarray(y1, dtype=np.uint64)
                ).view(np.int64)
                exp = (x_big < alpha_big)[:, None].astype(np.int64) * beta_big
                np.testing.assert_array_equal(
                    got, exp, err_msg=f"vdcf 1d multi-block n={n_big} p={p}"
                )
                if has_vaes:
                    for pid, k_p, y_v in ((0, k0_big, y0), (1, k1_big, y1)):
                        try:
                            lib.prix_aes_set_vaes(0)
                            y_nv = fusefss.vdcf_eval_jit(
                                jnp.asarray(x_big),
                                k_p,
                                cw,
                                vcw,
                                gcw,
                                pid,
                                nbits,
                            )
                        finally:
                            lib.prix_aes_set_vaes(-1)
                        np.testing.assert_array_equal(
                            np.asarray(y_v),
                            np.asarray(y_nv),
                            err_msg=(
                                f"vdcf 1d VAES/AES-NI n={n_big} p={p} pid={pid}"
                            ),
                        )

        if has_vaes:
            # Verify specialized p==2 spline_eval_jit + dpf_eval_lt_et
            # produce bit-identical shares under VAES vs AES-NI.
            from prix.fss import comparisons as cmp_mod

            with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                # Cover both well-separated starts (ne == m_starts, hitting
                # spline_p2_bottom_vaes across 16/12/4 SIMD tails) and
                # duplicate/close starts (ne < m_starts fallback).
                spline_cases = (
                    (0, 29, 26, False),
                    (0, 29, 26, True),
                    (12, 16, 12, False),
                    (12, 16, 12, True),
                    (0, 12, 1, False),
                    (0, 12, 5, False),
                    (0, 12, 9, False),
                    (0, 12, 13, False),
                    (0, 12, 61, False),
                    (0, 64, 64, False),
                )
                for poly_shift, nbits, m, dup_starts in spline_cases:
                    mask = (1 << nbits) - 1 if nbits < 64 else (1 << 64) - 1
                    if dup_starts:
                        starts = np.sort(
                            rng.integers(0, 1 << nbits, size=m, dtype=np.uint64)
                        )
                        starts[1] = starts[0]
                        starts[2] = (starts[0] + np.uint64(1)) & np.uint64(mask)
                    else:
                        step = max(4, (1 << min(nbits, 20)) // max(m + 1, 2))
                        starts = np.arange(m, dtype=np.uint64) * np.uint64(step)
                    p = 2
                    W = rng.integers(
                        -(1 << 30), 1 << 30, size=(m, p, p), dtype=np.int64
                    )
                    W_lo = rng.integers(
                        -(1 << 30), 1 << 30, size=(m, p, p), dtype=np.int64
                    )
                    W_hi = rng.integers(
                        -(1 << 30), 1 << 30, size=(m, p, p), dtype=np.int64
                    )
                    a_last = rng.integers(
                        -(1 << 30), 1 << 30, size=(p, p), dtype=np.int64
                    )
                    n_list = (1, 7, 8, 9, 65) if m == 26 else (1, 9, 17)
                    for n in n_list:
                        r = jnp.asarray(
                            rng.integers(
                                -(1 << 62), 1 << 62, size=n, dtype=np.int64
                            )
                        )
                        xh = jnp.asarray(
                            rng.integers(
                                -(1 << 62), 1 << 62, size=n, dtype=np.int64
                            )
                        )
                        k0 = jnp.asarray(
                            rng.integers(
                                0, 1 << 63, size=(2, n), dtype=np.uint64
                            )
                        )
                        k1 = jnp.asarray(
                            rng.integers(
                                0, 1 << 63, size=(2, n), dtype=np.uint64
                            )
                        )
                        rho, cw, vcw, gcw = fss_spline.spline_gen_jit(
                            r, k0, k1, nbits, p
                        )
                        z = jnp.asarray(
                            rng.integers(
                                -(1 << 62),
                                1 << 62,
                                size=rho.shape,
                                dtype=np.int64,
                            )
                        )
                        poly_nbits = 20 if poly_shift > 0 else 64
                        for pid, rho_p, k_p in (
                            (0, rho - z, k0),
                            (1, z, k1),
                        ):
                            y_v = fss_spline.spline_eval_jit(
                                xh,
                                rho_p,
                                k_p,
                                cw,
                                vcw,
                                gcw,
                                jnp.asarray(starts),
                                jnp.asarray(W),
                                jnp.asarray(a_last),
                                pid,
                                nbits,
                                0,
                                jnp.asarray(W_lo),
                                jnp.asarray(W_hi),
                                poly_shift,
                                poly_nbits,
                            )
                            try:
                                lib.prix_aes_set_vaes(0)
                                y_nv = fss_spline.spline_eval_jit(
                                    xh,
                                    rho_p,
                                    k_p,
                                    cw,
                                    vcw,
                                    gcw,
                                    jnp.asarray(starts),
                                    jnp.asarray(W),
                                    jnp.asarray(a_last),
                                    pid,
                                    nbits,
                                    0,
                                    jnp.asarray(W_lo),
                                    jnp.asarray(W_hi),
                                    poly_shift,
                                    poly_nbits,
                                )
                            finally:
                                lib.prix_aes_set_vaes(-1)
                            np.testing.assert_array_equal(
                                np.asarray(y_v),
                                np.asarray(y_nv),
                                err_msg=(
                                    f"spline VAES/AES-NI nbits={nbits} m={m} "
                                    f"dup={dup_starts} ps={poly_shift} "
                                    f"n={n} pid={pid}"
                                ),
                            )

                for nbits in (8, 12, 29, 48, 63, 64):
                    mask = (1 << nbits) - 1 if nbits < 64 else (1 << 64) - 1
                    for n in (1, 15, 16, 17, 65):
                        a_np = rng.integers(
                            0, 1 << 63, size=n, dtype=np.uint64
                        ) & np.uint64(mask)
                        x_np = rng.integers(
                            0, 1 << 63, size=(2, n), dtype=np.uint64
                        ) & np.uint64(mask)
                        if nbits == 64:
                            a_np[::2] |= np.uint64(1 << 63)
                            x_np[:, 1::2] |= np.uint64(1 << 63)
                        k0 = jnp.asarray(
                            rng.integers(
                                0, 1 << 63, size=(2, n), dtype=np.uint64
                            )
                        )
                        k1 = jnp.asarray(
                            rng.integers(
                                0, 1 << 63, size=(2, n), dtype=np.uint64
                            )
                        )
                        cw_dpf = cmp_mod.dpf_gen_jit(
                            jnp.asarray(a_np), k0, k1, nbits, early_term=True
                        )
                        for pid, k_p in ((0, k0), (1, k1)):
                            y_v = cmp_mod.dpf_eval_lt_jit(
                                jnp.asarray(x_np),
                                k_p[:, None, :],
                                cw_dpf[:, :, None, :],
                                pid,
                                nbits,
                                early_term=True,
                            )
                            try:
                                lib.prix_aes_set_vaes(0)
                                y_nv = cmp_mod.dpf_eval_lt_jit(
                                    jnp.asarray(x_np),
                                    k_p[:, None, :],
                                    cw_dpf[:, :, None, :],
                                    pid,
                                    nbits,
                                    early_term=True,
                                )
                            finally:
                                lib.prix_aes_set_vaes(-1)
                            np.testing.assert_array_equal(
                                np.asarray(y_v),
                                np.asarray(y_nv),
                                err_msg=(
                                    f"dpf_et VAES/AES-NI nbits={nbits} "
                                    f"n={n} pid={pid}"
                                ),
                            )


if __name__ == "__main__":
    unittest.main()

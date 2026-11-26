#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for PriX's research workbench features.

Covers:
  1. Pluggable comparisons (`register_comparison`), truncations
     (`register_truncation`), differentiable custom approximations
     (`backward=` & `autograd.register_rule`), and mixed-protocol scopes
     (`override_mode` & `Module.set_mode`).
  2. Round-coalescing batching primitives (`open_all`, `batch_open`,
     `batch_trunc`, `batch_ltz`, `batch_relu`).
  3. Numerical range auditor & auto-calibration (`audit_ranges`,
     `audit_model_ranges`, `calibrate`).
  4. Automated protocol verification & leakage smoke-test harness
     (`prix.testing.verify_*`).
  5. Compute + communication roofline in `estimate_cost(..., hardware=...)`
     and `calibrate_hardware()`.
  6. Library-level Pareto sweep runner (`prix.diagnostics.sweep`).
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest

import prix
import prix.communicator as comm
from prix.diagnostics import HardwareProfile
from prix.diagnostics import audit_model_ranges
from prix.diagnostics import audit_ranges
from prix.diagnostics import breakdown
from prix.diagnostics import calibrate
from prix.diagnostics import calibrate_hardware
from prix.diagnostics import estimate_cost
from prix.diagnostics import meta_array
from prix.diagnostics import sweep
from prix.nn import GELU
from prix.nn import LayerNorm
from prix.nn import Linear
from prix.nn import Sequential

# ---------------------------------------------------------------------------
# 1. Pluggable comparisons, truncations, autograd rules, mixed-protocol scopes
# ---------------------------------------------------------------------------


def test_custom_comparison_plugin_and_synthesized_ops():
    """Registering only `ltz` synthesizes relu/eqz/lt_multi/max_pairwise."""
    from prix import step

    name = "test_step2r_cmp"
    try:

        @prix.register_comparison(name)
        def _custom_ltz(x, nbits=None, widen=False):
            return step.step_cmp(
                x, "ltz", nbits=nbits, widen=widen, f2_monos=False
            )

        assert name in prix.list_comparisons()
        rep = prix.testing.verify_comparison(
            name,
            base_mode="curl",
            check_dealers=("online", "simulated"),
            check_symbolic=True,
            check_leakage=True,
            leakage_trials=4,
            seed=7,
        )
        rep.assert_passed()
        assert rep["accuracy"].passed
        assert rep["dealer_parity"].passed
        assert rep["symbolic_parity"].passed
        assert rep["view_independence"].passed
    finally:
        assert prix.unregister_comparison(name)
        assert name not in prix.list_comparisons()


def test_custom_comparison_two_party_only_guard():
    name = "test_2pc_cmp"
    try:

        @prix.register_comparison(name, two_party_only=True)
        def _ltz_2pc(x, nbits=None, widen=False):
            from prix import step

            return step.step_cmp(
                x, "ltz", nbits=nbits, widen=widen, f2_monos=True
            )

        with pytest.raises(ValueError, match="2-party only"):
            estimate_cost(
                lambda x: x.relu(),
                meta_array((4,)),
                world_size=3,
                mode="curl",
                overrides={"mpc.cmp": name},
            )
    finally:
        prix.unregister_comparison(name)


def test_custom_truncation_plugin_and_security_guards():
    """Custom truncation works end-to-end; forbidden names stay rejected."""
    for bad in ("crypten", "local"):
        with pytest.raises(ValueError, match="forbidden"):
            prix.register_truncation(bad, lambda x, rb, m: x)

    name = "test_step_ars_trunc"
    try:

        @prix.register_truncation(name)
        def _custom_trunc(x, ring_bits, m):
            from prix import step

            return step.step_ars(x, int(m), round_nearest=True, f2_monos=False)

        assert name in prix.list_truncations()
        rep = prix.testing.verify_truncation(
            name,
            shift_bits=12,
            max_ulp_err=1,
            base_mode="curl",
            check_dealers=("online", "simulated"),
            check_symbolic=True,
            check_leakage=True,
            leakage_trials=4,
            seed=11,
        )
        rep.assert_passed()
    finally:
        assert prix.unregister_truncation(name)
        assert name not in prix.list_truncations()


def test_differentiable_custom_approximation_and_register_rule():
    """Custom approximation `backward=` and `autograd.register_rule` work."""
    method = "test_quad_gelu_bwd"
    try:
        # Define a simple smooth test function y = 0.5 * x^2 + x with exact
        # derivative dy/dx = x + 1, supplied via `backward=`.
        @prix.register_approximation(
            "gelu",
            method,
            params={"slope": 1.0},
            backward=lambda x, y, g: (
                g * (x + float(prix.cfg.functions.gelu.slope))
            ),
        )
        def _quad_fn(x):
            slope = float(prix.cfg.functions.gelu.slope)
            return x.square() * 0.5 + x * slope

        def _worker():
            x = prix.array([1.0, -2.0, 3.0], src=0, requires_grad=True)
            loss = x.gelu().sum()
            loss.backward()
            return np.asarray(x.grad.reconstruct(), dtype=np.float64)

        got = prix.simulate(
            _worker,
            world_size=2,
            mode="curl",
            overrides={
                "functions.gelu.method": method,
                "functions.gelu.slope": 1.0,
            },
            seed=3,
        )
        np.testing.assert_allclose(got, [2.0, -1.0, 4.0], atol=1e-2)
    finally:
        prix.unregister_approximation("gelu", method)

    # Also test standalone register_rule + unregister_rule on Array.neg.
    try:
        prix.autograd.register_rule(
            "neg",
            lambda ctx, g: [(ctx.args[0], g * (-2.0))],
            overwrite=True,
        )

        def _worker_rule():
            x = prix.array([1.0, 2.0], src=0, requires_grad=True)
            (-x).sum().backward()
            return np.asarray(x.grad.reconstruct(), dtype=np.float64)

        got_r = prix.simulate(_worker_rule, world_size=2, mode="curl", seed=3)
        np.testing.assert_allclose(got_r, [-2.0, -2.0], atol=1e-3)
    finally:
        assert prix.autograd.unregister_rule("neg")


def test_mixed_protocol_scopes_and_symbolic_parity():
    """Per-module `set_mode()` matches `estimate_cost()` with 0-byte diff."""
    model = Sequential(
        Linear(6, 8),
        GELU(),
        Linear(8, 6),
        GELU(),
        Linear(6, 4),
    )
    model.eval()
    # First GELU uses spline, second GELU uses poly.
    model[1].set_mode("spline")
    model[3].set_mode("poly")

    x_np = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(2, 6)
    est = estimate_cost(model, x_np.shape, mode="spline", world_size=2)
    est_pure_spline = estimate_cost(
        Sequential(Linear(6, 8), GELU(), Linear(8, 6), GELU(), Linear(6, 4)),
        x_np.shape,
        mode="spline",
        world_size=2,
    )
    # Mixed model has different cost than pure spline because layer 3 uses poly.
    assert est.rounds != est_pure_spline.rounds

    def _worker():
        priv = model
        import copy

        m = copy.deepcopy(priv).make_private(src=0)
        x = prix.array(x_np, src=0)
        m(x)  # warmup static masked weights
        c = comm.get()
        c.reset_communication_stats()
        with breakdown(root=m) as bd:
            y = m(x)
        out = np.asarray(y.reconstruct(), dtype=np.float64)
        if c.get_rank() == 0:
            return out, bd.result.total.rounds, bd.result.total.online_bytes
        return None

    out, real_r, real_b = prix.simulate(
        _worker, world_size=2, mode="spline", seed=5
    )
    plain_out = np.asarray(model(jnp.asarray(x_np)), dtype=np.float64)
    np.testing.assert_allclose(out, plain_out, atol=5e-2)
    assert est.rounds == real_r
    assert est.online_bytes == real_b

    # Test inline override_mode restores config cleanly.
    prev_method = prix.cfg.functions.gelu.method
    with prix.override_mode("poly"):
        assert prix.cfg.functions.gelu.method == "poly"
    assert prix.cfg.functions.gelu.method == prev_method


# ---------------------------------------------------------------------------
# 2. Round-coalescing batching primitives
# ---------------------------------------------------------------------------


def test_open_all_and_batch_open_single_round_and_symbolic_parity():
    """Opening 3 heterogeneous arrays packs into 1 round in real & symbolic."""
    a_np = np.array([1.25, -2.5], dtype=np.float64)
    b_np = np.array([[3.0, -4.0], [0.5, 1.5]], dtype=np.float64)
    c_np = np.array([7.0, 8.0, -9.0], dtype=np.float64)

    def _worker():
        a = prix.array(a_np, src=0)
        b = prix.array(b_np, src=0)
        c_arr = prix.array(c_np, src=0)
        cm = comm.get()
        cm.set_verbosity(True)

        cm.reset_communication_stats()
        va, vb, vc = prix.open_all((a, b, c_arr))
        r_open = int(cm.comm_rounds)
        b_open = int(cm.comm_bytes)

        cm.reset_communication_stats()
        with prix.batch_open() as batch:
            ha = batch.add(a)
            hb = batch.add(b)
            hc = batch.add(c_arr)
        r_ctx = int(cm.comm_rounds)
        b_ctx = int(cm.comm_bytes)

        d_out = prix.open_all({"a": a, "b": b})
        if cm.get_rank() == 0:
            return (
                np.asarray(va),
                np.asarray(vb),
                np.asarray(vc),
                r_open,
                b_open,
                np.asarray(ha.value),
                np.asarray(hb.value),
                np.asarray(hc.value),
                r_ctx,
                b_ctx,
                {k: np.asarray(v) for k, v in d_out.items()},
            )
        return None

    (
        va,
        vb,
        vc,
        r_open,
        b_open,
        ha,
        hb,
        hc,
        r_ctx,
        b_ctx,
        d_out,
    ) = prix.simulate(_worker, world_size=2, mode="spline", seed=1)

    assert r_open == 1
    assert r_ctx == 1
    assert b_open == b_ctx == (a_np.size + b_np.size + c_np.size) * 8
    np.testing.assert_allclose(va, a_np, atol=1e-3)
    np.testing.assert_allclose(vb, b_np, atol=1e-3)
    np.testing.assert_allclose(vc, c_np, atol=1e-3)
    np.testing.assert_allclose(ha, a_np, atol=1e-3)
    np.testing.assert_allclose(hb, b_np, atol=1e-3)
    np.testing.assert_allclose(hc, c_np, atol=1e-3)
    np.testing.assert_allclose(d_out["a"], a_np, atol=1e-3)
    np.testing.assert_allclose(d_out["b"], b_np, atol=1e-3)

    est = estimate_cost(
        lambda x, y, z: prix.open_all([x, y, z]),
        meta_array(a_np.shape),
        meta_array(b_np.shape),
        meta_array(c_np.shape),
        mode="spline",
    )
    assert est.rounds == 1
    assert est.online_bytes == b_open


def test_batch_ltz_relu_and_trunc_coalesce_rounds():
    """`batch_ltz`, `batch_relu`, and `batch_trunc` coalesce rounds."""
    x1 = np.array([-3.0, 0.0, 2.5], dtype=np.float64)
    x2 = np.array([[1.5, -0.5], [-4.0, 5.0]], dtype=np.float64)

    def _worker():
        a = prix.array(x1, src=0)
        b = prix.array(x2, src=0)
        cm = comm.get()
        cm.set_verbosity(True)

        cm.reset_communication_stats()
        s_lt1 = a.lt(0)
        s_lt2 = b.lt(0)
        r_serial = int(cm.comm_rounds)

        cm.reset_communication_stats()
        b_lt1, b_lt2 = prix.batch_ltz((a, b))
        r_batched = int(cm.comm_rounds)

        cm.reset_communication_stats()
        b_rel1, b_rel2 = prix.batch_relu((a, b))
        r_relu = int(cm.comm_rounds)

        cm.reset_communication_stats()
        t1, t2 = prix.batch_trunc([(a, 4), (b, 4)])
        r_trunc = int(cm.comm_rounds)

        if cm.get_rank() == 0:
            return (
                r_serial,
                r_batched,
                r_relu,
                r_trunc,
                np.asarray(b_lt1.reconstruct()),
                np.asarray(b_lt2.reconstruct()),
                np.asarray(b_rel1.reconstruct()),
                np.asarray(b_rel2.reconstruct()),
                np.asarray(s_lt1.reconstruct()),
                np.asarray(s_lt2.reconstruct()),
                np.asarray(t1.reconstruct()),
                np.asarray(t2.reconstruct()),
            )
        # Non-zero ranks still participate in reconstruct().
        b_lt1.reconstruct()
        b_lt2.reconstruct()
        b_rel1.reconstruct()
        b_rel2.reconstruct()
        s_lt1.reconstruct()
        s_lt2.reconstruct()
        t1.reconstruct()
        t2.reconstruct()
        return None

    (
        r_serial,
        r_batched,
        r_relu,
        r_trunc,
        bl1,
        bl2,
        br1,
        br2,
        sl1,
        sl2,
        bt1,
        bt2,
    ) = prix.simulate(_worker, world_size=2, mode="spline", seed=2)

    assert r_batched < r_serial
    assert r_trunc == 1
    np.testing.assert_array_equal(bl1, sl1)
    np.testing.assert_array_equal(bl2, sl2)
    np.testing.assert_allclose(br1, np.maximum(x1, 0.0), atol=1e-3)
    np.testing.assert_allclose(br2, np.maximum(x2, 0.0), atol=1e-3)
    np.testing.assert_allclose(bt1, x1 / 16.0, atol=1e-3)
    np.testing.assert_allclose(bt2, x2 / 16.0, atol=1e-3)


# ---------------------------------------------------------------------------
# 3. Range auditor & auto-calibration
# ---------------------------------------------------------------------------


def test_range_audit_detects_in_domain_and_out_of_domain():
    """`audit_model_ranges` passes safe inputs and flags domain violations."""
    model = Sequential(Linear(6, 8), LayerNorm(8), GELU(), Linear(8, 4))
    model.eval()
    x_safe = np.linspace(-0.5, 0.5, 12, dtype=np.float32).reshape(2, 6)
    rep_ok = audit_model_ranges(model, x_safe, mode="spline", seed=0)
    assert rep_ok.ok
    assert rep_ok.total_domain_violations == 0
    assert rep_ok.total_trunc_failures == 0
    assert rep_ok.survives_ring(64)
    assert "PASS" in rep_ok.summary()
    parsed = json.loads(rep_ok.to_json())
    assert parsed["ok"] is True

    # Out-of-domain input to spline GELU (bound is 2^12 = 4096) triggers audit.
    def _oob_worker():
        prof_inside = None
        x = prix.array([0.5, 5000.0, -5000.0], src=0)
        with audit_ranges(on_violation="record") as audit:
            prof_inside = prix.security_profile()
            x.gelu()
        prof_after = prix.security_profile()
        if comm.get().get_rank() == 0:
            return audit.report, prof_inside, prof_after
        return None

    rep_bad, prof_in, prof_out = prix.simulate(
        _oob_worker, world_size=2, mode="spline", seed=0
    )
    assert not rep_bad.ok
    assert rep_bad.total_domain_violations >= 2
    assert prof_in["ring_probe"] is True
    assert prof_in["range_probe"] is True
    assert prof_in["secure"] is False
    assert prof_out["ring_probe"] is False
    assert prof_out["range_probe"] is False

    # `on_violation="raise"` raises ValueError on domain violation.
    def _oob_raise():
        x = prix.array([5000.0], src=0)
        with audit_ranges(on_violation="raise"):
            x.gelu()

    with pytest.raises(ValueError, match="Domain violation"):
        prix.simulate(_oob_raise, world_size=2, mode="spline", seed=0)


def test_auto_calibrate_norms_and_precision():
    """`calibrate()` sets norm prescales and picks precision for err budget."""
    model = Sequential(Linear(6, 8), LayerNorm(8), GELU(), Linear(8, 4))
    model.eval()
    x_big = np.linspace(-2.0, 2.0, 12, dtype=np.float32).reshape(2, 6)
    cal = calibrate(
        model,
        x_big,
        mode="spline",
        target_max_err=0.05,
        precision_candidates=(12, 14, 16),
        apply=True,
        seed=0,
    )
    assert "1" in cal.norm_prescales
    assert model[1].prescale_bits == cal.norm_prescales["1"][1]
    assert cal.precision_bits in (12, 14, 16)
    assert len(cal.precision_sweep) >= 1
    assert "Calibration Report" in cal.summary()
    assert cal.to_dict()["applied"] is True


# ---------------------------------------------------------------------------
# 4. Protocol verification & statistical view-independence smoke test
# ---------------------------------------------------------------------------


def test_verify_approximation_passes_clean_and_catches_leaky_protocol():
    """`verify_approximation` passes valid plugins and catches leaks."""
    good_name = "test_good_silu"
    leaky_name = "test_leaky_silu"
    try:

        @prix.register_approximation("silu", good_name, params={})
        def _good_silu(x):
            return x * x.sigmoid()

        rep_good = prix.testing.verify_approximation(
            "silu",
            good_name,
            domain=(-4.0, 4.0),
            max_abs_err=0.05,
            base_mode="curl",
            check_dealers=("online", "offline", "simulated"),
            check_symbolic=True,
            check_leakage=True,
            check_autograd=True,
            check_3pc=True,
            leakage_trials=4,
            seed=9,
        )
        rep_good.assert_passed()
        assert "PASS" in rep_good.summary()
        assert rep_good["autograd"].passed
        assert rep_good["multi_party_3pc"].passed

        # Register an intentionally leaky protocol that opens `x` unmasked!
        @prix.register_approximation("silu", leaky_name, params={})
        def _leaky_silu(x):
            _ = x.reconstruct()  # BUG: reveals secret input on the wire!
            return x * x.sigmoid()

        rep_bad = prix.testing.verify_approximation(
            "silu",
            leaky_name,
            domain=(-4.0, 4.0),
            max_abs_err=0.05,
            base_mode="curl",
            check_dealers=("simulated",),
            check_symbolic=False,
            check_leakage=True,
            leakage_trials=4,
            seed=9,
        )
        assert not rep_bad["view_independence"].passed
        assert rep_bad["view_independence"].details["wire_leaks"] > 0
        with pytest.raises(AssertionError):
            rep_bad.assert_passed()
    finally:
        prix.unregister_approximation("silu", good_name)
        prix.unregister_approximation("silu", leaky_name)


def test_verify_preset_end_to_end():
    rep = prix.testing.verify_preset(
        "spline",
        max_abs_err=0.1,
        check_dealers=("online", "simulated"),
        check_symbolic=True,
        check_ranges=True,
        seed=5,
    )
    rep.assert_passed()
    assert rep["range_audit"].passed


# ---------------------------------------------------------------------------
# 5. Compute + communication roofline in estimate_cost()
# ---------------------------------------------------------------------------


def test_roofline_compute_model_and_calibrate_hardware():
    """`estimate_cost(..., hardware=...)` adds compute + total roofline."""
    hw = calibrate_hardware(
        matmul_dim=64, prg_elems=4096, elem_size=16384, repeats=2
    )
    assert isinstance(hw, HardwareProfile)
    assert hw.calibrated is True
    assert hw.matmul_gops > 0
    assert hw.prg_mblocks_s > 0
    assert hw.elem_gops > 0

    model = Sequential(Linear(32, 64), GELU(), Linear(64, 32))
    rep = estimate_cost(
        model,
        (1, 16, 32),
        modes=["spline", "sigma", "curl"],
        network="wan",
        hardware="cpu",
    )
    for m in ("spline", "sigma", "curl"):
        e = rep[m]
        assert e.matmul_flops > 0
        assert e.est_comm_ms is not None and e.est_comm_ms > 0
        assert e.est_compute_ms is not None and e.est_compute_ms > 0
        assert e.est_total_ms == pytest.approx(e.est_comm_ms + e.est_compute_ms)
        assert e.bottleneck in ("latency", "bandwidth", "compute")
    assert rep["spline"].fss_prg_blocks > 0
    assert rep["curl"].fss_prg_blocks == 0
    assert "Est. Compute" in rep.summary()
    assert "Est. Total" in rep.to_latex()
    d = json.loads(rep.to_json())
    assert d["modes"]["spline"]["est_total_ms"] > 0


# ---------------------------------------------------------------------------
# 6. Library-level Pareto sweep runner
# ---------------------------------------------------------------------------


def test_pareto_sweep_and_artifact_exports():
    """`sweep()` computes costs, accuracy, Pareto frontier, and CSV/LaTeX."""
    model = Sequential(Linear(6, 10), GELU(), Linear(10, 4))
    model.eval()
    x_np = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(2, 6)

    rep = sweep(
        model,
        x_np,
        [
            "spline",
            "sigma",
            {
                "label": "spline-f12",
                "mode": "spline",
                "overrides": {"encoder.precision_bits": 12},
            },
        ],
        network="wan",
        hardware="cpu",
        measure_accuracy=True,
        audit_ranges=True,
        seed=0,
    )
    assert len(rep.points) == 3
    frontier = rep.pareto_frontier()
    assert len(frontier) >= 1
    assert all(p.pareto_optimal for p in frontier)
    best = rep.best("est_total_ms", max_abs_err=0.1)
    assert best is not None
    assert all(p.range_violations == 0 for p in rep.points)
    assert "Pareto" in rep.summary()
    assert r"\toprule" in rep.to_latex(pareto_only=True)
    csv_text = rep.to_csv()
    assert "pareto_optimal" in csv_text
    assert "spline-f12" in csv_text
    parsed = json.loads(rep.to_json())
    assert len(parsed["points"]) == 3

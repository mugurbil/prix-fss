#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for research diagnostics: breakdown, estimate_cost, meta_init, diff."""

import json
import time

import jax
import jax.numpy as jnp
import pytest

import prix
import prix.communicator as comm
from prix.dealer import get_preproc_stats
from prix.dealer import reset_preproc_stats
from prix.diagnostics import MultiModeCostReport
from prix.diagnostics import breakdown
from prix.diagnostics import compare_plaintext
from prix.diagnostics import cost_scope
from prix.diagnostics import diff_plaintext
from prix.diagnostics import estimate_cost
from prix.diagnostics import meta_init
import prix.nn as nn


class _TinyBlock(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 2)
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, x):
        h = self.ln(x)
        h = self.attn(h, h, h)
        y = self.fc2(self.fc1(h).gelu())
        return x + y


def _make_mlp():
    k1, k2 = jax.random.split(jax.random.PRNGKey(11))
    m = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 4))
    m[0].weight = jax.random.normal(k1, (16, 8)) * 0.25
    m[0].bias = jnp.zeros((16,))
    m[2].weight = jax.random.normal(k2, (4, 16)) * 0.25
    m[2].bias = jnp.zeros((4,))
    return m


# ---------------------------------------------------------------------------
# Pillar 2A: Hierarchical Cost Breakdown
# ---------------------------------------------------------------------------


def test_breakdown_exact_totals_and_exports():
    x_plain = jax.random.normal(jax.random.PRNGKey(0), (1, 4, 16))

    def _worker():
        pm = _TinyBlock(16)
        pm.make_private(src=0)
        x = prix.array(x_plain, src=0)
        pm(x)  # warmup static masked weights
        comm.get().reset_communication_stats()
        reset_preproc_stats()
        with breakdown(root=pm) as bd:
            with cost_scope("custom_block"):
                pm(x)
        cstats = comm.get().get_communication_stats()
        pstats = get_preproc_stats()
        return bd.result, cstats, pstats

    res, cstats, pstats = prix.simulate(
        _worker, world_size=2, mode="spline", seed=0
    )

    assert res.total.rounds == cstats["rounds"]
    assert res.total.online_bytes == cstats["bytes"]
    assert abs(res.total.preproc_bytes_l128 - pstats["bytes_l128"]) < 1e-6

    # Check all grouping modes and export formats
    op_txt = res.summary(by="op")
    mod_md = res.summary(by="module", fmt="markdown")
    tree_txt = res.summary(by="tree")
    tex = res.to_latex(by="op", caption="TinyBlock", label="tab:tiny")
    parsed = json.loads(res.to_json())

    assert "matmul" in op_txt and "trunc" in op_txt and "gelu" in op_txt
    assert "| Module |" in mod_md and "ln" in mod_md and "attn" in mod_md
    assert "custom_block" in tree_txt
    assert r"\toprule" in tex and r"\bottomrule" in tex
    assert parsed["total"]["rounds"] == cstats["rounds"]


# ---------------------------------------------------------------------------
# Pillar 2B: Zero-Compute Symbolic Cost Estimator + meta_init
# ---------------------------------------------------------------------------


_PROB = {"encoder.truncation": "prob", "encoder.lut_indexing": "prob"}


@pytest.mark.parametrize(
    "mode,world_size,overrides",
    [
        ("spline", 2, {}),
        ("sigma", 2, {}),
        ("fusefss", 2, {}),
        ("wave", 2, {}),
        ("grotto", 2, {}),
        ("curl", 2, {}),
        ("poly", 2, {}),
        ("shaft", 2, {}),
        ("crypten", 2, {}),
        ("curl", 2, {"mpc.cmp": "step_2r"}),
        ("curl", 2, {"mpc.cmp": "gmw"}),
        ("curl", 3, {}),
        ("crypten", 3, {}),
        # TruncPr (the non-FSS <preset>_prob variants)
        ("crypten", 2, _PROB),
        ("curl", 3, _PROB),
        ("spline", 2, {"mpc.he_linear": True}),
    ],
)
def test_estimate_cost_exact_parity(mode, world_size, overrides):
    model = _TinyBlock(16)
    x_plain = jax.random.normal(jax.random.PRNGKey(0), (1, 4, 16))
    est = estimate_cost(
        model,
        x_plain.shape,
        world_size=world_size,
        mode=mode,
        overrides=overrides,
    )

    def _worker():
        pm = _TinyBlock(16)
        w_src = 1 if overrides.get("mpc.he_linear") else 0
        pm.make_private(src=w_src)
        x = prix.array(x_plain, src=0)
        pm(x)  # steady-state warmup (masked weights / HE pk cached)
        comm.get().reset_communication_stats()
        reset_preproc_stats()
        with breakdown(root=pm) as bd:
            pm(x)
        return (
            bd.result.total.rounds,
            bd.result.total.online_bytes,
            bd.result.total.preproc_bytes_l128,
        )

    r_real, b_real, p_real = prix.simulate(
        _worker,
        world_size=world_size,
        mode=mode,
        overrides=overrides,
        seed=0,
    )
    assert est.rounds == r_real
    assert est.online_bytes == b_real
    assert abs(est.preproc_bytes_l128 - p_real) < 1e-6


def test_estimate_cost_multi_mode_and_meta_init():
    t0 = time.perf_counter()
    with meta_init():
        big = nn.Sequential(*[_TinyBlock(512) for _ in range(12)])
    t_init = time.perf_counter() - t0
    assert t_init < 1.0

    t1 = time.perf_counter()
    report = estimate_cost(
        big,
        (1, 64, 512),
        modes=["spline", "sigma", "curl"],
        network="wan",
    )
    t_est = time.perf_counter() - t1
    assert t_est < 5.0
    assert isinstance(report, MultiModeCostReport)
    assert set(report.estimates.keys()) == {"spline", "sigma", "curl"}
    assert report["spline"].rounds < report["sigma"].rounds
    assert report["spline"].est_comm_ms > 0.0

    txt = report.summary()
    md = report.summary(fmt="markdown")
    tex = report.to_latex(caption="12-layer", label="tab:big")
    parsed = json.loads(report.to_json())
    assert "spline" in txt and "sigma" in txt and "curl" in txt
    assert "| Mode |" in md
    assert r"\toprule" in tex
    assert parsed["modes"]["spline"]["rounds"] == report["spline"].rounds


# ---------------------------------------------------------------------------
# Pillar 2C: Layer-by-Layer Plaintext Divergence Debugger
# ---------------------------------------------------------------------------


def test_diff_plaintext_float64_float32_and_first_divergence():
    x_ok = jax.random.normal(jax.random.PRNGKey(1), (2, 8))

    r64 = diff_plaintext(_make_mlp, lambda: x_ok, mode="spline")
    assert r64.reference_dtype == "float64"
    assert len(r64) == 4
    assert r64.first_divergence(max_abs=0.05) is None
    assert all(layer.cos_sim > 0.9999 for layer in r64.layers)

    r32 = diff_plaintext(
        _make_mlp, lambda: x_ok, mode="spline", reference_dtype="float32"
    )
    assert r32.reference_dtype == "float32"
    assert r32.first_divergence(max_abs=0.05) is None

    with pytest.raises(ValueError, match="reference_dtype"):
        diff_plaintext(_make_mlp, lambda: x_ok, reference_dtype="bfloat16")

    # Export formats
    assert "Plaintext Diff" in r64.summary()
    assert "| Layer |" in r64.summary(fmt="markdown")
    parsed = json.loads(r64.to_json())
    assert len(parsed["layers"]) == 4

    # Huge input triggers spline GELU domain wrap (|x| >= 2^12) at layer 1
    r_bad = diff_plaintext(
        _make_mlp, lambda: jnp.full((2, 8), 5000.0), mode="spline"
    )
    first = r_bad.first_divergence(max_abs=1.0)
    assert first is not None
    assert first.path == "1"
    assert first.module_type == "GELU"


def test_compare_plaintext_marks_security_profile_insecure():
    x_ok = jax.random.normal(jax.random.PRNGKey(2), (2, 8))

    def _worker():
        plain = _make_mlp()
        priv = _make_mlp()
        priv.make_private(src=0)
        x_priv = prix.array(x_ok, src=0)
        before = prix.security_profile()["plaintext_diff"]
        with compare_plaintext(priv, plain) as dbg:
            during = prix.security_profile()
            plain(x_ok)
            priv(x_priv)
        after = prix.security_profile()["plaintext_diff"]
        return before, during, after, len(dbg.report)

    before, during, after, n_layers = prix.simulate(
        _worker, world_size=2, mode="spline", seed=0
    )
    assert before is False
    assert during["plaintext_diff"] is True
    assert during["secure"] is False
    assert after is False
    assert n_layers == 4

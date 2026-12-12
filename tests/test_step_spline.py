#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for N-party Step Spline Gates (exact 3r F2 and prob 2r Ring)."""

import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import prix
from prix import dealer
from prix import nn
from prix.approximations.activations import gated_act_and_trunc_up
import prix.communicator as comm
from prix.dealer.base import get_preproc_stats
from prix.dealer.base import reset_preproc_stats
from prix.diagnostics import estimate_cost
from prix.step import spline as step_spline

ALL_FNS = ("gelu", "silu", "sigmoid", "tanh", "erf", "exp")

_TOLERANCES = {
    "gelu": {"mae": 1.5e-3, "max_err": 1.2e-2},
    "silu": {"mae": 2.5e-3, "max_err": 1.5e-2},
    "sigmoid": {"mae": 1.2e-3, "max_err": 8.0e-3},
    "tanh": {"mae": 2.0e-3, "max_err": 1.2e-2},
    "erf": {"mae": 1.8e-3, "max_err": 1.2e-2},
    "exp": {"mae": 1.0e-3, "max_err": 1.0e-2},
}


def _run_mode(fn, *args, mode="step", overrides=None, world_size=2, **kw):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in (overrides or {}).items():
            setattr(prix.cfg, k, v)
        return prix.run(fn, *args, world_size=world_size, timeout=300, **kw)


def _ref_eval(fn_name: str, x_np: np.ndarray) -> np.ndarray:
    x_j = jnp.asarray(x_np, dtype=jnp.float64)
    if fn_name == "gelu":
        y = 0.5 * x_j * (1.0 + jax.lax.erf(x_j / math.sqrt(2.0)))
    elif fn_name == "silu":
        y = x_j * jax.nn.sigmoid(x_j)
    elif fn_name == "sigmoid":
        y = jax.nn.sigmoid(x_j)
    elif fn_name == "tanh":
        y = jnp.tanh(x_j)
    elif fn_name == "erf":
        y = jax.lax.erf(x_j)
    elif fn_name == "exp":
        y = jnp.exp(x_j)
    else:
        raise ValueError(fn_name)
    return np.asarray(y, dtype=np.float64)


def _test_inputs(fn_name: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if fn_name == "exp":
        interior = rng.uniform(-14.0, 0.0, size=200)
        tails = np.array(
            [-3000.0, -1000.0, -300.0, -50.0, -12.0, -1e-4, 0.0],
            dtype=np.float64,
        )
        return np.concatenate([interior, tails])
    interior = rng.uniform(-9.0, 9.0, size=200)
    tails = np.array(
        [-3000.0, -500.0, -277.0, -12.0, -0.5, 0.0, 0.5, 12.0, 277.0, 3000.0],
        dtype=np.float64,
    )
    return np.concatenate([interior, tails])


def _fn_node(fn_name: str) -> str:
    return "sigmoid_tanh" if fn_name in ("sigmoid", "tanh") else fn_name


def _step_spline_overrides(
    fn_names=ALL_FNS,
    *,
    prob: bool = False,
    chunk_bits: int | None = None,
    method: str = "step_spline",
) -> dict:
    ov = {}
    for fn_name in fn_names:
        ov[f"functions.{_fn_node(fn_name)}.method"] = method
    if prob:
        ov["encoder.truncation"] = "prob"
        ov["encoder.matmul_defer_shift"] = True
    if chunk_bits is not None:
        ov["mpc.cmp_chunk_bits"] = int(chunk_bits)
    return ov


class _ActModule(nn.Module):
    def __init__(self, fn_name: str):
        super().__init__()
        self.fn_name = fn_name

    def forward(self, x):
        return getattr(x, self.fn_name)()


class _LinearActModule(nn.Module):
    def __init__(self, fn_name: str, dim: int = 16):
        super().__init__()
        self.fn_name = fn_name
        self.fc = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        h = self.fc(x)
        return getattr(h, self.fn_name)()


class _SwigluActModule(nn.Module):
    def __init__(self, act_name: str = "silu", dim: int = 16):
        super().__init__()
        self.act_name = act_name
        self.gate = nn.Linear(dim, dim, bias=False)
        self.up = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        g, u = nn.coalesced_linear(x, (self.gate, self.up))
        act_out, u_trunc = gated_act_and_trunc_up(g, u, self.act_name)
        return act_out * u_trunc


def _worker_eval_fn(fn_name: str, x_np: np.ndarray, *, no_defer: bool = False):
    x_s = prix.array(x_np, src=0)
    comm.get().set_verbosity(True)
    comm.get().reset_communication_stats()
    reset_preproc_stats()
    y_s = getattr(x_s, fn_name)()
    if no_defer:
        assert int(y_s.precision) == int(prix.cfg.encoder.precision_bits)
    rounds = comm.get().comm_rounds
    online_bytes = comm.get().comm_bytes
    preproc = get_preproc_stats()["bytes_l128"]
    y_plain = np.asarray(y_s.reconstruct(), dtype=np.float64)
    return y_plain, rounds, online_bytes, preproc


def _worker_eval_all_f32(x_dict: dict):
    out = {}
    comm.get().set_verbosity(True)
    for fn_name, x_np in x_dict.items():
        x_s = prix.array(x_np, src=0)
        comm.get().reset_communication_stats()
        reset_preproc_stats()
        y_s = getattr(x_s, fn_name)()
        rounds = comm.get().comm_rounds
        online_bytes = comm.get().comm_bytes
        preproc = get_preproc_stats()["bytes_l128"]
        y_plain = np.asarray(y_s.reconstruct(), dtype=np.float64)
        out[fn_name] = (y_plain, rounds, online_bytes, preproc)
    return out


def _worker_linear_act(fn_name: str, x_np: np.ndarray, w_np: np.ndarray):
    lin = nn.Linear(w_np.shape[1], w_np.shape[0], bias=False)
    lin.weight = jnp.asarray(w_np, dtype=jnp.float64)
    lin.make_private(src=0)
    x_s = prix.array(x_np, src=0)
    # Warm up static masked weight offline step before counting online cost.
    _ = lin(x_s)
    comm.get().set_verbosity(True)
    comm.get().reset_communication_stats()
    reset_preproc_stats()
    h = lin(x_s)
    y_s = getattr(h, fn_name)()
    rounds = comm.get().comm_rounds
    online_bytes = comm.get().comm_bytes
    y_plain = np.asarray(y_s.reconstruct(), dtype=np.float64)
    return y_plain, rounds, online_bytes


def _worker_replay(fn_name: str, x_np: np.ndarray):
    x_s = prix.array(x_np, src=0)
    # Compile XLA kernels prior to record/replay interception.
    _ = getattr(x_s, fn_name)().reconstruct()

    def _run_op(inp):
        return getattr(inp, fn_name)()

    pre = dealer.record(_run_op, x_s)
    assert pre.n_requests >= 1
    assert pre.nbytes > 0

    comm.get().set_verbosity(True)
    comm.get().reset_communication_stats()
    y_online = _run_op(x_s)
    on_r = comm.get().comm_rounds
    on_b = comm.get().comm_bytes

    comm.get().reset_communication_stats()
    with dealer.replay(pre):
        y_replay = _run_op(x_s)
    rep_r = comm.get().comm_rounds
    rep_b = comm.get().comm_bytes

    y_on_plain = np.asarray(y_online.reconstruct(), dtype=np.float64)
    y_rep_plain = np.asarray(y_replay.reconstruct(), dtype=np.float64)
    return y_on_plain, y_rep_plain, on_r, rep_r, on_b, rep_b


def _worker_exact_mask_invariance(fn_name: str, x_np: np.ndarray):
    x_s = prix.array(x_np, src=0)
    y_s = getattr(x_s, fn_name)()
    return np.asarray(y_s.share, dtype=np.int64), np.asarray(
        y_s.reconstruct(), dtype=np.float64
    )


def _worker_deriv(fn_name: str, x_np: np.ndarray):
    x_s = prix.array(x_np, src=0)
    comm.get().set_verbosity(True)
    comm.get().reset_communication_stats()
    _ = getattr(x_s, fn_name)()
    base_bytes = comm.get().comm_bytes
    comm.get().reset_communication_stats()
    y_s, dy_s = step_spline.step_spline_f2_gate(x_s, fn_name, return_deriv=True)
    rounds = comm.get().comm_rounds
    online_bytes = comm.get().comm_bytes
    assert online_bytes == base_bytes
    y_p = np.asarray(y_s.reconstruct(), dtype=np.float64)
    dy_p = np.asarray(dy_s.reconstruct(), dtype=np.float64)
    return y_p, dy_p, rounds, online_bytes


def _worker_illegal_2r(x_np: np.ndarray):
    x_s = prix.array(x_np, src=0)
    return step_spline.step_spline_2r_gate(x_s, "gelu")


def _worker_illegal_2r_params(x_np: np.ndarray, *, high_prec: bool = False):
    from prix.array import Array

    x_s = prix.array(x_np, src=0)
    f = int(prix.cfg.encoder.precision_bits)
    if high_prec:
        params = step_spline.default_step_spline_params(
            "gelu", prix.cfg.functions.gelu, prob=False
        )
        x_hi = Array.from_shares(
            x_s.share,
            precision=f + 8,
            device=x_s.device,
            ptype=x_s.ptype,
        )
        return step_spline.step_spline_2r_gate(
            x_hi, "gelu", params=params, exact=False
        )
    params = step_spline.default_step_spline_params(
        "gelu", prix.cfg.functions.gelu, prob=True
    )
    params["frac_bits"] = 6
    return step_spline.step_spline_2r_gate(
        x_s, "gelu", params=params, exact=False
    )


def _worker_exact_2r_gate(x_np: np.ndarray, *, extra_prec: int = 0):
    from prix.array import Array

    x_s = prix.array(x_np, src=0)
    if extra_prec > 0:
        x_s = Array.from_shares(
            x_s.share << jnp.int64(extra_prec),
            precision=int(x_s.precision) + extra_prec,
            device=x_s.device,
            ptype=x_s.ptype,
        )
    comm.get().set_verbosity(True)
    comm.get().reset_communication_stats()
    y_s = step_spline.step_spline_2r_gate(x_s, "gelu", exact=True)
    rounds = comm.get().comm_rounds
    online_bytes = comm.get().comm_bytes
    return (
        np.asarray(y_s.reconstruct(), dtype=np.float64),
        rounds,
        online_bytes,
    )


def _worker_illegal_exp_all_neg(x_np: np.ndarray):
    x_s = prix.array(x_np, src=0)
    return x_s.exp()


def test_symbolic_costs_exact_and_prob():
    """Verify exact 3r and prob 2r/3r symbolic round/byte estimates."""
    shape = (1, 4096)
    n = 4096
    for fn_name in ALL_FNS:
        mod = _ActModule(fn_name)
        base = estimate_cost(mod, shape, world_size=2, mode="step")
        est6 = estimate_cost(
            mod,
            shape,
            world_size=2,
            mode="step",
            overrides=_step_spline_overrides([fn_name], chunk_bits=6),
        )
        est8 = estimate_cost(
            mod,
            shape,
            world_size=2,
            mode="step",
            overrides=_step_spline_overrides([fn_name], chunk_bits=8),
        )
        assert est6.rounds == 3
        assert est8.rounds == 3
        assert est8.online_bytes < est6.online_bytes < base.online_bytes
        assert est8.preproc_bytes_l128 < base.preproc_bytes_l128
        assert est6.preproc_bytes_l128 < base.preproc_bytes_l128

        est_2r = estimate_cost(
            mod,
            shape,
            world_size=2,
            mode="step",
            overrides=_step_spline_overrides([fn_name], prob=True),
        )
        assert est_2r.rounds == 2
        assert est_2r.online_bytes / n <= 17.5

    lin_act = _LinearActModule("gelu", dim=16)
    est_lin = estimate_cost(
        lin_act,
        (1, 32, 16),
        world_size=3,
        mode="step",
        overrides=_step_spline_overrides(["gelu"], prob=True),
    )
    assert est_lin.rounds == 3

    swiglu = _SwigluActModule("silu", dim=16)
    est_swiglu = estimate_cost(
        swiglu,
        (1, 32, 16),
        world_size=3,
        mode="step",
        overrides=_step_spline_overrides(["silu"], prob=True),
    )
    # 1 (linear) + 2 (lockstep silu & up) + 2 (mul + trunc) = 5 rounds.
    assert est_swiglu.rounds == 5


@pytest.mark.parametrize("chunk_bits", [6, 8])
def test_exact_f2_all_fns_online_and_simulated_2pc(chunk_bits: int):
    """Verify exact 3r F2-Step Spline across all 6 functions (N=2)."""
    x_dict = {fn: _test_inputs(fn, seed=10 + chunk_bits) for fn in ALL_FNS}
    ov_on = _step_spline_overrides(chunk_bits=chunk_bits)
    ov_sim = {**ov_on, "mpc.dealer": "simulated", "mpc.simulated_dealer": True}

    res_on = _run_mode(
        _worker_eval_all_f32, x_dict, world_size=2, mode="step", overrides=ov_on
    )
    res_sim = _run_mode(
        _worker_eval_all_f32,
        x_dict,
        world_size=2,
        mode="step",
        overrides=ov_sim,
    )

    for fn_name in ALL_FNS:
        y_on, r_on, b_on, p_on = res_on[fn_name]
        y_sim, r_sim, b_sim, p_sim = res_sim[fn_name]
        assert r_on == r_sim == 3
        assert b_on == b_sim
        assert abs(p_on - p_sim) < 1e-6

        ref = _ref_eval(fn_name, x_dict[fn_name])
        err_on = np.abs(y_on - ref)
        err_sim = np.abs(y_sim - ref)
        tol = _TOLERANCES[fn_name]
        assert float(np.mean(err_on)) < tol["mae"], fn_name
        assert float(np.max(err_on)) < tol["max_err"], fn_name
        assert float(np.mean(err_sim)) < tol["mae"], fn_name
        assert float(np.max(err_sim)) < tol["max_err"], fn_name


def test_prob_2r_all_fns_online_and_simulated_2pc():
    """Verify 2r prob Ring Step Spline across all 6 functions (N=2)."""
    x_dict = {fn: _test_inputs(fn, seed=42) for fn in ALL_FNS}
    ov_on = _step_spline_overrides(prob=True)
    ov_sim = {**ov_on, "mpc.dealer": "simulated", "mpc.simulated_dealer": True}

    res_on = _run_mode(
        _worker_eval_all_f32, x_dict, world_size=2, mode="step", overrides=ov_on
    )
    res_sim = _run_mode(
        _worker_eval_all_f32,
        x_dict,
        world_size=2,
        mode="step",
        overrides=ov_sim,
    )

    for fn_name in ALL_FNS:
        y_on, r_on, b_on, p_on = res_on[fn_name]
        y_sim, r_sim, b_sim, p_sim = res_sim[fn_name]
        assert r_on == r_sim == 2
        assert b_on == b_sim
        assert abs(p_on - p_sim) < 1e-6

        ref = _ref_eval(fn_name, x_dict[fn_name])
        err_on = np.abs(y_on - ref)
        err_sim = np.abs(y_sim - ref)
        tol = _TOLERANCES[fn_name]
        # Coarse 6-bit indexing adds ~2^-6 step uncertainty on non-linear curve.
        assert float(np.mean(err_on)) < max(tol["mae"] * 2.5, 4.0e-3), fn_name
        assert float(np.max(err_on)) < max(tol["max_err"] * 2.5, 3.0e-2), (
            fn_name
        )
        assert float(np.mean(err_sim)) < max(tol["mae"] * 2.5, 4.0e-3), fn_name


@pytest.mark.parametrize("prob", [False, True])
def test_three_party_online_dealer(prob: bool):
    """Verify true N=3 execution under default online dealer."""
    x_dict = {fn: _test_inputs(fn, seed=99) for fn in ALL_FNS}
    ov = _step_spline_overrides(prob=prob)
    res = _run_mode(
        _worker_eval_all_f32, x_dict, world_size=3, mode="step", overrides=ov
    )
    exp_rounds = 2 if prob else 3
    for fn_name in ALL_FNS:
        y, r, _b, _p = res[fn_name]
        assert r == exp_rounds
        ref = _ref_eval(fn_name, x_dict[fn_name])
        tol = _TOLERANCES[fn_name]
        scale = 2.5 if prob else 1.0
        assert float(np.mean(np.abs(y - ref))) < max(
            tol["mae"] * scale, 4.0e-3 if prob else 0.0
        )
        assert float(np.max(np.abs(y - ref))) < max(
            tol["max_err"] * scale, 3.0e-2 if prob else 0.0
        )


def test_prob_2r_fused_deferred_matmul_3pc():
    """Verify Linear(x) -> gelu/silu executes in 3 total rounds for N=3."""
    rng = np.random.default_rng(7)
    x_np = rng.uniform(-1.5, 1.5, size=(12, 16))
    w_np = rng.normal(0.0, 0.25, size=(16, 16))
    h_ref = x_np @ w_np.T
    ov = _step_spline_overrides(["gelu", "silu"], prob=True)

    for fn_name in ("gelu", "silu"):
        y_p, rounds, _b = _run_mode(
            _worker_linear_act,
            fn_name,
            x_np,
            w_np,
            world_size=3,
            mode="step",
            overrides=ov,
        )
        assert rounds == 3
        ref = _ref_eval(fn_name, h_ref)
        err = np.abs(y_p - ref)
        assert float(np.mean(err)) < 5.0e-3, fn_name
        assert float(np.max(err)) < 4.0e-2, fn_name


@pytest.mark.parametrize("prob", [False, True])
def test_record_replay_offline_parity(prob: bool):
    """Verify dealer.record / dealer.replay offline parity for f2 and 2r."""
    x_np = _test_inputs("silu", seed=17)
    ov = _step_spline_overrides(["silu"], prob=prob)
    y_on, y_rep, on_r, rep_r, on_b, rep_b = _run_mode(
        _worker_replay,
        "silu",
        x_np,
        world_size=2,
        mode="step",
        overrides=ov,
    )
    assert on_r == rep_r == (2 if prob else 3)
    assert on_b == rep_b
    ref = _ref_eval("silu", x_np)
    assert float(np.max(np.abs(y_on - ref))) < 0.04
    assert float(np.max(np.abs(y_rep - ref))) < 0.04


@pytest.mark.parametrize("prob", [False, True])
def test_no_defer_shift_precision(prob: bool):
    """Verify lut_defer_shift=False returns precision == f accurately."""
    x_np = _test_inputs("gelu", seed=23)
    ov = {
        **_step_spline_overrides(["gelu"], prob=prob),
        "encoder.lut_defer_shift": False,
    }
    y, _r, _b, _p = _run_mode(
        _worker_eval_fn,
        "gelu",
        x_np,
        no_defer=True,
        world_size=2,
        mode="step",
        overrides=ov,
    )
    ref = _ref_eval("gelu", x_np)
    assert float(np.mean(np.abs(y - ref))) < 5.0e-3
    assert float(np.max(np.abs(y - ref))) < 4.0e-2


def test_exact_mask_invariance_and_free_derivative():
    """Verify F2 exact zero-mask dependence across seeds and free dy share."""
    x_np = _test_inputs("silu", seed=31)
    ov = _step_spline_overrides(["silu"])
    _sh0, y0 = _run_mode(
        _worker_exact_mask_invariance,
        "silu",
        x_np,
        world_size=2,
        mode="step",
        overrides=ov,
    )
    _sh1, y1 = _run_mode(
        _worker_exact_mask_invariance,
        "silu",
        x_np,
        world_size=2,
        mode="step",
        overrides=ov,
    )
    np.testing.assert_array_equal(y0, y1)

    for fn_name in ("gelu", "silu"):
        x_in = _test_inputs(fn_name, seed=55)
        y_p, dy_p, rounds, _b = _run_mode(
            _worker_deriv,
            fn_name,
            x_in,
            world_size=2,
            mode="step",
            overrides=_step_spline_overrides([fn_name]),
        )
        assert rounds == 3
        ref = _ref_eval(fn_name, x_in)
        assert (
            float(np.max(np.abs(y_p - ref))) < _TOLERANCES[fn_name]["max_err"]
        )

        eps = 1e-6
        dref = (
            _ref_eval(fn_name, x_in + eps) - _ref_eval(fn_name, x_in - eps)
        ) / (2.0 * eps)
        assert float(np.mean(np.abs(dy_p - dref))) < 0.015


def test_security_guards():
    """Verify 2r guard under standard truncation and exp all_neg guard."""
    x_np = np.array([-1.0, 0.5, 2.0], dtype=np.float64)
    with pytest.raises(ValueError, match="cutoff-revealing"):
        _run_mode(
            _worker_illegal_2r,
            x_np,
            world_size=2,
            mode="step",
            overrides=_step_spline_overrides(["gelu"], prob=False),
        )
    with pytest.raises(ValueError, match="all_neg"):
        _run_mode(
            _worker_illegal_exp_all_neg,
            x_np,
            world_size=2,
            mode="step",
            overrides={
                "functions.exp.method": "step_spline",
                "functions.exp.all_neg": False,
            },
        )


def test_c_eval_ffi_matches_jax_exact():
    """Verify bit-exact C FFI vs pure JAX JIT for online eval kernels."""
    from prix.step import sum_kernels

    assert sum_kernels.ensure_step_sum_ffi()

    rng = np.random.default_rng(77)
    for n in (275, 2048):
        for w_cap in (6, 8):
            lay = step_spline.resolve_step_spline_f2_layout(30, w_cap)
            k_t = 17
            f2_b, f2_w1, per_w, n_f2w = step_spline.f2_spline_lut_packing(
                lay, k_t
            )
            c_arr = jnp.asarray(
                rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
            )
            tau_arr = jnp.asarray(
                np.sort(rng.integers(-500000, 500000, size=(k_t,))),
                dtype=np.int64,
            )
            s_max = max(1 << lk for lk in lay.l_ks)
            s_dtype = jnp.uint32 if sum(lay.l_ks) <= 32 else jnp.int64
            s_arr = jnp.asarray(
                rng.integers(
                    0, s_max, size=(k_t, len(lay.l_ks), n), dtype=np.int64
                ),
                dtype=s_dtype,
            )
            f2_packed = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(n_f2w, n)),
                dtype=np.int64,
            )
            for is_rank0 in (False, True):
                got = step_spline._spline_f2_r2_wire_ffi(
                    c_arr,
                    tau_arr,
                    s_arr,
                    f2_packed,
                    lay,
                    f2_b,
                    f2_w1,
                    per_w,
                    k_t,
                    is_rank0,
                )
                ref = step_spline._spline_f2_r2_wire_jit(
                    c_arr,
                    tau_arr,
                    s_arr,
                    f2_packed,
                    lay,
                    f2_b,
                    f2_w1,
                    per_w,
                    k_t,
                    is_rank0,
                )
                np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

        k_t = 17
        nw_z = (k_t * n + 63) // 64
        x_flat = jnp.asarray(
            rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
        )
        r_sh = jnp.asarray(
            rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
        )
        m_sh = jnp.asarray(
            rng.integers(-(1 << 60), 1 << 60, size=(k_t, n), dtype=np.int64)
        )
        rm_sh = jnp.asarray(
            rng.integers(-(1 << 60), 1 << 60, size=(k_t, n), dtype=np.int64)
        )
        z_packed = jnp.asarray(
            rng.integers(-(1 << 62), 1 << 62, size=(nw_z,), dtype=np.int64)
        )
        tau_d = jnp.asarray(
            np.sort(rng.integers(-500000, 500000, size=(k_t,))), dtype=np.int64
        )
        da0_d = jnp.asarray(
            rng.integers(-(1 << 40), 1 << 40, size=(k_t,), dtype=np.int64)
        )
        da1_d = jnp.asarray(
            rng.integers(-(1 << 20), 1 << 20, size=(k_t,), dtype=np.int64)
        )
        for is_rank0 in (False, True):
            for ret_d in (False, True):
                y_g, dy_g = step_spline._spline_f2_assemble_ffi(
                    x_flat,
                    c_arr,
                    r_sh,
                    m_sh,
                    rm_sh,
                    z_packed,
                    da0_d,
                    da1_d,
                    123456,
                    -789,
                    is_rank0,
                    ret_d,
                )
                y_r, dy_r = step_spline._spline_f2_assemble_jit(
                    x_flat,
                    c_arr,
                    r_sh,
                    m_sh,
                    rm_sh,
                    z_packed,
                    tau_d,
                    da0_d,
                    da1_d,
                    123456,
                    -789,
                    k_t,
                    is_rank0,
                    ret_d,
                )
                np.testing.assert_array_equal(np.asarray(y_g), np.asarray(y_r))
                if ret_d:
                    np.testing.assert_array_equal(
                        np.asarray(dy_g), np.asarray(dy_r)
                    )
                else:
                    assert dy_g is None and dy_r is None

        for k_scales in (2, 3):
            lay2 = step_spline.resolve_step_spline_2r_layout(20, k_t, k_scales)
            width_c = (
                lay2.cdf_words + k_scales + k_t * k_scales * lay2.lut_words
            )
            s_max2 = max(1 << lk for lk in lay2.l_ks)
            s_dt2 = jnp.uint32 if sum(lay2.l_ks) <= 32 else jnp.int64
            c_eff = jnp.asarray(
                rng.integers(-(1 << 50), 1 << 50, size=(n,), dtype=np.int64)
            )
            c_idx = jnp.asarray(
                rng.integers(-(1 << 19), 1 << 19, size=(n,), dtype=np.int64)
            )
            c_pl = jnp.asarray(rng.integers(0, 2, size=(n,), dtype=np.int64))
            x_f = jnp.asarray(
                rng.integers(-(1 << 50), 1 << 50, size=(n,), dtype=np.int64)
            )
            neg_r = jnp.asarray(
                rng.integers(-(1 << 50), 1 << 50, size=(n,), dtype=np.int64)
            )
            bw_s = (
                jnp.asarray(
                    rng.integers(-(1 << 50), 1 << 50, size=(n,), dtype=np.int64)
                )
                if k_scales == 3
                else None
            )
            s_cmp = jnp.asarray(
                rng.integers(
                    0, s_max2, size=(k_t, len(lay2.l_ks), n), dtype=np.int64
                ),
                dtype=s_dt2,
            )
            blk_sh = jnp.asarray(
                rng.integers(
                    -(1 << 50), 1 << 50, size=(width_c, n), dtype=np.int64
                )
            )
            tau_2 = jnp.asarray(
                np.sort(rng.integers(-500, 500, size=(k_t,))), dtype=np.int64
            )
            for is_rank0 in (False, True):
                got2 = step_spline._spline_2r_assemble_ffi(
                    c_eff,
                    c_idx,
                    c_pl,
                    x_f,
                    neg_r,
                    bw_s,
                    s_cmp,
                    blk_sh,
                    tau_2,
                    da0_d,
                    da1_d,
                    lay2,
                    k_scales,
                    12345,
                    -678,
                    is_rank0,
                )
                ref2 = step_spline._spline_2r_assemble_jit(
                    c_eff,
                    c_idx,
                    c_pl,
                    x_f,
                    neg_r,
                    bw_s,
                    s_cmp,
                    blk_sh,
                    tau_2,
                    da0_d,
                    da1_d,
                    lay2,
                    k_t,
                    k_scales,
                    12345,
                    -678,
                    is_rank0,
                    sum_kernels._step_eval_chunk(),
                )
                np.testing.assert_array_equal(
                    np.asarray(got2), np.asarray(ref2)
                )


def test_c_dealer_matches_portable_exact(monkeypatch):
    """Verify bit-exact C dealer vs portable JAX/NumPy across F2 and 2R."""
    from prix.dealer import kernels
    from prix.dealer.online_server import OnlineDealerServer
    from prix.random import PRNGGenerator
    from prix.random import seed_to_key
    from prix.runtime import csrc_loader

    assert csrc_loader.ensure_step_sum_ffi()
    assert csrc_loader.ensure_step_sum_prg_ffi()

    s_loc = seed_to_key(101)
    s0 = seed_to_key(202)
    s1 = seed_to_key(303)
    s2 = seed_to_key(404)

    for n in (275, 2048):
        for is_rank0 in (False, True):
            for w_cap in (6, 8):
                outs_c = kernels._sim_step_spline_f2_ffi_jit(
                    10,
                    20,
                    30,
                    s_loc,
                    s0,
                    s1,
                    n,
                    30,
                    17,
                    w_cap,
                    is_rank0,
                    prg_id=0,
                )
                outs_j = kernels._sim_step_spline_f2_jit(
                    10, 20, 30, s_loc, s0, s1, n, 30, 17, w_cap, is_rank0
                )
                for a, b in zip(outs_c, outs_j, strict=True):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

            for s_in in (0, 16):
                outs_c = kernels._sim_step_spline_2r_ffi_jit(
                    10,
                    20,
                    30,
                    s_loc,
                    s0,
                    s1,
                    n,
                    20,
                    10,
                    17,
                    s_in,
                    0,
                    is_rank0,
                    0,
                )
                outs_j = kernels._sim_step_spline_2r_jit(
                    10, 20, 30, s_loc, s0, s1, n, 20, 10, 17, s_in, 0, is_rank0
                )
                for a, b in zip(outs_c, outs_j, strict=True):
                    if a is None:
                        assert b is None
                    else:
                        np.testing.assert_array_equal(
                            np.asarray(a), np.asarray(b)
                        )

        def _make_srv(ws: int):
            srv = OnlineDealerServer.__new__(OnlineDealerServer)
            srv._local_gen = PRNGGenerator(seed=s_loc)
            srv.generators = [PRNGGenerator(seed=s) for s in (s0, s1, s2)[:ws]]
            return srv

        for ws in (2, 3):
            for w_cap in (6, 8):
                monkeypatch.delenv("PRIX_DISABLE_STEP_C", raising=False)
                res_c = _make_srv(ws).step_spline_f2(n, 30, 17, w_cap)
                monkeypatch.setenv("PRIX_DISABLE_STEP_C", "1")
                res_p = _make_srv(ws).step_spline_f2(n, 30, 17, w_cap)
                for a, b in zip(res_c, res_p, strict=True):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

            for s_in in (0, 16):
                monkeypatch.delenv("PRIX_DISABLE_STEP_C", raising=False)
                res_c = _make_srv(ws).step_spline_2r(n, 20, 10, 17, s_in=s_in)
                monkeypatch.setenv("PRIX_DISABLE_STEP_C", "1")
                res_p = _make_srv(ws).step_spline_2r(n, 20, 10, 17, s_in=s_in)
                if s_in == 0:
                    np.testing.assert_array_equal(
                        np.asarray(res_c), np.asarray(res_p)
                    )
                else:
                    for a, b in zip(res_c, res_p, strict=True):
                        np.testing.assert_array_equal(
                            np.asarray(a), np.asarray(b)
                        )


def test_exact_2r_spline_all_fns_dealers_and_security(monkeypatch):
    """Verify exact 2-round `step_spline_2r` across fns, dealers, C FFI."""
    from prix.models.bert import BertLayer
    from prix.step import sum_kernels

    assert sum_kernels.ensure_step_sum_ffi()

    # 1. Symbolic parity across all 6 functions (`rounds == 2`).
    shape = (1, 1024)
    sym_bytes = {}
    for fn_name in ALL_FNS:
        est = estimate_cost(
            _ActModule(fn_name),
            shape,
            world_size=2,
            mode="step",
            overrides=_step_spline_overrides(
                [fn_name], method="step_spline_2r"
            ),
        )
        assert est.rounds == 2, fn_name
        assert est.online_bytes > 0
        sym_bytes[fn_name] = est.online_bytes

    # 2. Live 2PC online dealer across all 6 functions (same rounds/bytes).
    ov_exact = _step_spline_overrides(ALL_FNS, method="step_spline_2r")
    x_dict = {fn: _test_inputs(fn, seed=2026) for fn in ALL_FNS}
    res_on = _run_mode(
        _worker_eval_all_f32,
        x_dict,
        world_size=2,
        mode="step",
        overrides=ov_exact,
    )
    for fn_name in ALL_FNS:
        y_on, r_on, b_on, _p_on = res_on[fn_name]
        assert r_on == 2, fn_name
        ratio = b_on / float(sym_bytes[fn_name])
        expected_ratio = float(len(x_dict[fn_name])) / 1024.0
        assert abs(ratio - expected_ratio) < 0.02, fn_name
        ref = _ref_eval(fn_name, x_dict[fn_name])
        tol = _TOLERANCES[fn_name]
        assert float(np.mean(np.abs(y_on - ref))) < tol["mae"], fn_name
        assert float(np.max(np.abs(y_on - ref))) < tol["max_err"], fn_name

    # 3. Record/replay offline parity and simulated/offline dealer modes.
    x_gelu = _test_inputs("gelu", seed=123)
    ref_gelu = _ref_eval("gelu", x_gelu)
    ov_gelu = _step_spline_overrides(["gelu"], method="step_spline_2r")
    y_on, y_rep, on_r, rep_r, on_b, rep_b = _run_mode(
        _worker_replay,
        "gelu",
        x_gelu,
        world_size=2,
        mode="step",
        overrides=ov_gelu,
    )
    assert on_r == rep_r == 2
    assert on_b == rep_b
    tol_g = _TOLERANCES["gelu"]["max_err"]
    assert float(np.max(np.abs(y_on - ref_gelu))) < tol_g
    assert float(np.max(np.abs(y_rep - ref_gelu))) < tol_g

    for dealer_mode, ws in (("simulated", 2), ("simulated", 3)):
        ov_d = {
            **ov_gelu,
            "mpc.dealer": dealer_mode,
            "mpc.simulated_dealer": True,
        }
        y_d, r_d, b_d, _p_d = _run_mode(
            _worker_eval_fn,
            "gelu",
            x_gelu,
            world_size=ws,
            mode="step",
            overrides=ov_d,
        )
        assert r_d == 2
        if ws == 2:
            assert b_d == on_b
        assert (
            float(np.max(np.abs(y_d - ref_gelu)))
            < _TOLERANCES["gelu"]["max_err"]
        )

    # 4. Cache-tiled C FFI `prix_step_sum_r1` bit-exact parity (`n % 64 == 0`
    # and `n % 64 != 0`).
    rng = np.random.default_rng(314)
    k_t = 17
    for n in (275, 2048):
        for w_cap in (6, 8):
            lay = step_spline.resolve_step_spline_2r_layout(30, k_t, 2, w_cap)
            c_idx = jnp.asarray(
                rng.integers(-(1 << 29), 1 << 29, size=(n,), dtype=np.int64)
            )
            tau_d = jnp.asarray(
                np.sort(rng.integers(-500000, 500000, size=(k_t,))),
                dtype=np.int64,
            )
            cdf_sh = jnp.asarray(
                rng.integers(
                    -(1 << 62), 1 << 62, size=(lay.cdf_words, n), dtype=np.int64
                )
            )
            rho_cols = (n + lay.rho_lanes - 1) // lay.rho_lanes
            rho_sh = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(k_t, lay.rho_words, rho_cols),
                    dtype=np.int64,
                )
            )
            for is_rank0 in (False, True):
                monkeypatch.delenv("PRIX_DISABLE_STEP_C", raising=False)
                got = sum_kernels._sum_r1_wire_ffi(
                    c_idx, tau_d, cdf_sh, rho_sh, lay, is_rank0, k_t, False
                )
                ref = sum_kernels._sum_multi_masked_sums_wire_jit(
                    c_idx,
                    tau_d,
                    cdf_sh,
                    rho_sh,
                    lay,
                    is_rank0,
                    sum_kernels._step_eval_chunk(),
                )
                np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    # 5. Tightened security guards + exact=True override.
    x_guard = np.array([-2.0, -0.25, 0.5, 2.0], dtype=np.float64)
    for high_prec in (False, True):
        with pytest.raises(ValueError, match="cutoff-revealing"):
            _run_mode(
                _worker_illegal_2r_params,
                x_guard,
                high_prec=high_prec,
                world_size=2,
                mode="step",
            )
    y_ex0, r_ex0, _b_ex0 = _run_mode(
        _worker_exact_2r_gate, x_guard, extra_prec=0, world_size=2, mode="step"
    )
    assert r_ex0 == 2
    assert float(np.max(np.abs(y_ex0 - _ref_eval("gelu", x_guard)))) < 1e-2

    y_ex, r_ex, _b_ex = _run_mode(
        _worker_exact_2r_gate, x_guard, extra_prec=8, world_size=2, mode="step"
    )
    assert r_ex == 4
    assert float(np.max(np.abs(y_ex - _ref_eval("gelu", x_guard)))) < 1e-2

    # 6. BERT-base single transformer layer drops 42 -> 40 rounds.
    layer = BertLayer(768, 12)
    ov_42 = {
        "encoder.truncation": "step_tele_bits",
        "functions.exp.method": "step_spline",
        "functions.gelu.method": "step_spline",
    }
    ov_40 = {
        "encoder.truncation": "step_tele_bits",
        "functions.exp.method": "step_spline_2r",
        "functions.gelu.method": "step_spline_2r",
    }
    est42 = estimate_cost(
        layer, (1, 128, 768), world_size=2, mode="step", overrides=ov_42
    )
    est40 = estimate_cost(
        layer, (1, 128, 768), world_size=2, mode="step", overrides=ov_40
    )
    assert est42.rounds == 42
    assert est40.rounds == 40


def _worker_power_and_norms():
    rng = np.random.default_rng(77)
    x_rec_np = rng.uniform(1.0, 48.0, size=(128,))
    x_pos_np = rng.uniform(0.15, 24.0, size=(128,))
    x_norm_np = rng.normal(0.5, 1.5, size=(4, 64))

    ln_w = np.ones((64,), dtype=np.float64)
    ln_b = np.zeros((64,), dtype=np.float64)
    ln = nn.LayerNorm(64, eps=1e-5)
    ln.weight = jnp.asarray(ln_w)
    ln.bias = jnp.asarray(ln_b)
    ln.make_private(src=0)

    rms = nn.RMSNorm(64, 1e-5)
    rms.weight = jnp.asarray(ln_w)
    rms.make_private(src=0)

    x_rec = prix.array(x_rec_np, src=0)
    x_pos = prix.array(x_pos_np, src=0)
    x_n = prix.array(x_norm_np, src=0)
    q = prix.array(rng.normal(0.0, 0.5, size=(1, 2, 16, 16)), src=0)
    k = prix.array(rng.normal(0.0, 0.5, size=(1, 2, 16, 16)), src=0)
    v = prix.array(rng.normal(0.0, 0.5, size=(1, 2, 16, 16)), src=0)

    # Compile prior to stats measurement.
    _ = x_rec.reciprocal(at_least_one=True).reconstruct()
    _ = x_pos.reciprocal(at_least_one=False).reconstruct()
    _ = x_pos.inv_sqrt().reconstruct()
    _ = ln(x_n).reconstruct()
    _ = rms(x_n).reconstruct()
    _ = prix.approximations.softmax_matmul(
        (q @ k.transpose(-1, -2)) * 0.25, v
    ).reconstruct()

    c = comm.get()
    c.set_verbosity(True)

    c.reset_communication_stats()
    y_rec1 = x_rec.reciprocal(at_least_one=True)
    r_rec1, b_rec1 = c.comm_rounds, c.comm_bytes

    c.reset_communication_stats()
    y_rec0 = x_pos.reciprocal(at_least_one=False)
    r_rec0, b_rec0 = c.comm_rounds, c.comm_bytes

    c.reset_communication_stats()
    y_inv = x_pos.inv_sqrt()
    r_inv, b_inv = c.comm_rounds, c.comm_bytes

    c.reset_communication_stats()
    y_ln = ln(x_n)
    r_ln, b_ln = c.comm_rounds, c.comm_bytes

    c.reset_communication_stats()
    y_rms = rms(x_n)
    r_rms, b_rms = c.comm_rounds, c.comm_bytes

    return {
        "x_rec": x_rec_np,
        "y_rec1": np.asarray(y_rec1.reconstruct(), dtype=np.float64),
        "r_rec1": r_rec1,
        "b_rec1": b_rec1,
        "x_pos": x_pos_np,
        "y_rec0": np.asarray(y_rec0.reconstruct(), dtype=np.float64),
        "r_rec0": r_rec0,
        "b_rec0": b_rec0,
        "y_inv": np.asarray(y_inv.reconstruct(), dtype=np.float64),
        "r_inv": r_inv,
        "b_inv": b_inv,
        "x_norm": x_norm_np,
        "y_ln": np.asarray(y_ln.reconstruct(), dtype=np.float64),
        "r_ln": r_ln,
        "b_ln": b_ln,
        "y_rms": np.asarray(y_rms.reconstruct(), dtype=np.float64),
        "r_rms": r_rms,
        "b_rms": b_rms,
    }


def test_power_2r_and_c_optimizations_and_ablations(monkeypatch):
    """Verify exact 2r power gates, C kernel opts parity, and ablations."""
    from benchmarks.variants_ablation import ABLATION_VARIANTS
    from prix.models.bert import BertLayer
    from prix.step import sum_kernels
    from prix.step import tele_kernels

    assert sum_kernels.ensure_step_sum_ffi()

    ov_pow = {
        "encoder.truncation": "step_tele_bits",
        "functions.reciprocal.method": "step_spline_2r",
        "functions.inv_sqrt.method": "step_spline_2r",
    }
    res_on = _run_mode(_worker_power_and_norms, world_size=2, overrides=ov_pow)
    assert res_on["r_rec1"] == 2
    assert res_on["r_rec0"] == 2
    assert res_on["r_inv"] == 2
    assert res_on["r_ln"] == 6
    assert res_on["r_rms"] == 5

    ref_rec1 = 1.0 / res_on["x_rec"]
    assert float(np.max(np.abs(res_on["y_rec1"] - ref_rec1) / ref_rec1)) < 0.01
    ref_rec0 = 1.0 / res_on["x_pos"]
    assert float(np.max(np.abs(res_on["y_rec0"] - ref_rec0) / ref_rec0)) < 0.01
    ref_inv = res_on["x_pos"] ** -0.5
    assert float(np.max(np.abs(res_on["y_inv"] - ref_inv) / ref_inv)) < 0.015

    xn = res_on["x_norm"]
    mu = xn.mean(axis=-1, keepdims=True)
    var = np.var(xn, axis=-1, keepdims=True)
    ref_ln = (xn - mu) / np.sqrt(var + 1e-5)
    assert float(np.mean(np.abs(res_on["y_ln"] - ref_ln))) < 0.01
    ref_rms = xn / np.sqrt(np.mean(xn * xn, axis=-1, keepdims=True) + 1e-5)
    assert float(np.mean(np.abs(res_on["y_rms"] - ref_rms))) < 0.01

    ov_sim = {**ov_pow, "mpc.dealer": "simulated", "mpc.simulated_dealer": True}
    for ws in (2, 3):
        res_sim = _run_mode(
            _worker_power_and_norms, world_size=ws, overrides=ov_sim
        )
        assert res_sim["r_rec1"] == 2
        assert res_sim["r_ln"] == 6
        assert res_sim["r_rms"] == 5
        if ws == 2:
            assert res_sim["b_rec1"] == res_on["b_rec1"]
            assert res_sim["b_ln"] == res_on["b_ln"]
            assert res_sim["b_rms"] == res_on["b_rms"]

    # Registered ablation variants symbolic round parity on BERT-base Layer 6.
    layer = BertLayer(768, 12)
    expected_rds = {
        "step_tele": 42,
        "step_tele_pow2r": 39,
        "step_tele_fast": 37,
        "step_tele_hq": 37,
    }
    for name, exp_r in expected_rds.items():
        base_m, ov_m, _desc = ABLATION_VARIANTS[name]
        est = estimate_cost(
            layer, (1, 128, 768), world_size=2, mode=base_m, overrides=ov_m
        )
        assert est.rounds == exp_r, name

    # Bit-exact C FFI vs pure JAX for optimized kernels.
    rng = np.random.default_rng(2027)
    for n in (275, 2048):
        # 1. Tiled prix_step_tele_eval (all_1bit and chunked).
        for max_chunks in (16, 4):
            lay_t = tele_kernels.resolve_tele_layout(16, max_chunks=max_chunks)
            c_arr = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(n,), dtype=np.int64)
            )
            blk_t = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(2 + lay_t.table_words, n),
                    dtype=np.int64,
                )
            )
            for is_rank0 in (False, True):
                monkeypatch.delenv("PRIX_DISABLE_STEP_C", raising=False)
                got_t = tele_kernels._tele_output_ffi(
                    c_arr, blk_t, lay_t, is_rank0
                )
                ref_t = tele_kernels._tele_output_chunked(
                    c_arr,
                    blk_t,
                    lay_t,
                    is_rank0,
                    tele_kernels._step_eval_chunk(),
                )
                np.testing.assert_array_equal(
                    np.asarray(got_t), np.asarray(ref_t)
                )

        # 2. Cached top-chunk prix_step_sum_r1 (k_thresh <= 64 and > 64 heap).
        for k_t in (17, 240):
            lay_r = step_spline.resolve_step_spline_2r_layout(
                30, k_t, 2, 8 if k_t == 17 else 10
            )
            c_idx = jnp.asarray(
                rng.integers(-(1 << 29), 1 << 29, size=(n,), dtype=np.int64)
            )
            tau_d = jnp.asarray(
                np.sort(rng.integers(-500000, 500000, size=(k_t,))),
                dtype=np.int64,
            )
            cdf_sh = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(lay_r.cdf_words, n),
                    dtype=np.int64,
                )
            )
            rho_cols = (n + lay_r.rho_lanes - 1) // lay_r.rho_lanes
            rho_sh = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(k_t, lay_r.rho_words, rho_cols),
                    dtype=np.int64,
                )
            )
            monkeypatch.delenv("PRIX_DISABLE_STEP_C", raising=False)
            got_r = sum_kernels._sum_r1_wire_ffi(
                c_idx, tau_d, cdf_sh, rho_sh, lay_r, True, k_t, False
            )
            ref_r = sum_kernels._sum_multi_masked_sums_wire_jit(
                c_idx,
                tau_d,
                cdf_sh,
                rho_sh,
                lay_r,
                True,
                sum_kernels._step_eval_chunk(),
            )
            np.testing.assert_array_equal(np.asarray(got_r), np.asarray(ref_r))

        # 3. Fused k_scales=2/3 step_spline_2r_assemble (width_k=3 and >3).
        k_t = 9
        for k_scales in (2, 3):
            for w_cap in (10, 6):
                lay2 = step_spline.resolve_step_spline_2r_layout(
                    30, k_t, k_scales, w_cap
                )
                width_c = (
                    lay2.cdf_words + k_scales + k_t * k_scales * lay2.lut_words
                )
                s_max2 = max(1 << lk for lk in lay2.l_ks)
                s_dt2 = jnp.uint32 if sum(lay2.l_ks) <= 32 else jnp.int64
                c_eff = jnp.asarray(
                    rng.integers(-(1 << 50), 1 << 50, size=(n,), dtype=np.int64)
                )
                c_i = jnp.asarray(
                    rng.integers(-(1 << 28), 1 << 28, size=(n,), dtype=np.int64)
                )
                c_pl = jnp.asarray(
                    rng.integers(0, 2, size=(n,), dtype=np.int64)
                )
                x_f = jnp.asarray(
                    rng.integers(-(1 << 50), 1 << 50, size=(n,), dtype=np.int64)
                )
                neg_r = jnp.asarray(
                    rng.integers(-(1 << 50), 1 << 50, size=(n,), dtype=np.int64)
                )
                bw_s = (
                    jnp.asarray(
                        rng.integers(
                            -(1 << 50), 1 << 50, size=(n,), dtype=np.int64
                        )
                    )
                    if k_scales == 3
                    else None
                )
                s_cmp = jnp.asarray(
                    rng.integers(
                        0, s_max2, size=(k_t, len(lay2.l_ks), n), dtype=np.int64
                    ),
                    dtype=s_dt2,
                )
                blk_sh = jnp.asarray(
                    rng.integers(
                        -(1 << 50), 1 << 50, size=(width_c, n), dtype=np.int64
                    )
                )
                tau_2 = jnp.asarray(
                    np.sort(rng.integers(-500, 500, size=(k_t,))),
                    dtype=np.int64,
                )
                da0_2 = jnp.asarray(
                    rng.integers(-(1 << 30), 1 << 30, size=(k_t,)),
                    dtype=np.int64,
                )
                da1_2 = jnp.asarray(
                    rng.integers(-(1 << 15), 1 << 15, size=(k_t,)),
                    dtype=np.int64,
                )
                monkeypatch.delenv("PRIX_DISABLE_STEP_C", raising=False)
                got2 = step_spline._spline_2r_assemble_ffi(
                    c_eff,
                    c_i,
                    c_pl,
                    x_f,
                    neg_r,
                    bw_s,
                    s_cmp,
                    blk_sh,
                    tau_2,
                    da0_2,
                    da1_2,
                    lay2,
                    k_scales,
                    12345,
                    -678,
                    True,
                )
                ref2 = step_spline._spline_2r_assemble_jit(
                    c_eff,
                    c_i,
                    c_pl,
                    x_f,
                    neg_r,
                    bw_s,
                    s_cmp,
                    blk_sh,
                    tau_2,
                    da0_2,
                    da1_2,
                    lay2,
                    k_t,
                    k_scales,
                    12345,
                    -678,
                    True,
                    sum_kernels._step_eval_chunk(),
                )
                np.testing.assert_array_equal(
                    np.asarray(got2), np.asarray(ref2)
                )


def _trace_step_spline_2r_bundle():
    x = prix.array(np.zeros((2, 8), dtype=np.float32), src=0)
    return x.gelu()


def _party_step_spline_2r_live(x_np):
    x = prix.array(x_np, src=0)
    if prix.cfg.mpc.dealer == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            y = x.gelu()
    else:
        y = x.gelu()
    return np.asarray(y.reconstruct(), dtype=np.float32)


def _party_step_spline_2r_files(bdir, x_np):
    from prix.dealer import bundle_gen
    from prix.dealer import bundle_replay

    x = prix.array(x_np, src=0)
    r = comm.get().get_rank()
    pre = bundle_gen.prepare(bundle_gen.load(f"{bdir}/party{r}_00000.prixpre"))
    with bundle_replay.replay(pre):
        y = x.gelu()
    return np.asarray(y.reconstruct(), dtype=np.float32)


def _party_spline2r_regressions():
    # 1. Softmax with T=128 (sum(exp) can exceed 64) under step_spline_2r
    logits = np.zeros((2, 128), dtype=np.float32)
    sm = prix.array(logits, src=0).softmax(dim=-1)
    sm_plain = np.asarray(sm.reconstruct(), dtype=np.float32)

    # 2. Low-precision input (precision=8 < f=16) in step_spline_2r_gate
    x_np = np.array([-3.0, -0.5, 0.0, 0.5, 2.5], dtype=np.float32)
    x_lo = prix.array(x_np, src=0, precision=8)
    y_lo = step_spline.step_spline_2r_gate(x_lo, "gelu", exact=True)
    y_lo_plain = np.asarray(y_lo.reconstruct(), dtype=np.float32)

    # 3. gated_act_and_trunc_up must NOT silently downgrade step_spline_2r
    #    when truncation=="prob" and gate.precision == 2*f.
    with prix.cfg.temp_override(
        {
            "encoder.truncation": "prob",
            "encoder.matmul_defer_shift": True,
        }
    ):
        g_2f = prix.array(x_np, src=0, precision=32)
        u_2f = prix.array(x_np, src=0, precision=32)
        g_out, u_out = gated_act_and_trunc_up(g_2f, u_2f, "silu")
        g_out_plain = np.asarray(g_out.reconstruct(), dtype=np.float32)
        u_out_plain = np.asarray(u_out.reconstruct(), dtype=np.float32)

    return sm_plain, y_lo_plain, g_out_plain, u_out_plain


class TestStepSplineRegressions:
    def test_softmax_t128_low_prec_and_gated_exact(self):
        # Validate METHOD_KEYS allows range_scales for power step_spline_2r
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("step")
            prix.cfg.validate_overrides(
                {
                    "functions.reciprocal.method": "step_spline_2r",
                    "functions.reciprocal.range_scales": [12, 8, 4, 0],
                    "functions.inv_sqrt.method": "step_spline_2r",
                    "functions.inv_sqrt.range_scales": [12, 8, 4, 0],
                },
                strict=True,
            )

        sm_plain, y_lo_plain, g_out_plain, u_out_plain = _run_mode(
            _party_spline2r_regressions,
            world_size=2,
            mode="step",
            overrides={
                "functions.exp.method": "step_spline_2r",
                "functions.gelu.method": "step_spline_2r",
                "functions.silu.method": "step_spline_2r",
                "functions.reciprocal.method": "step_spline_2r",
                "mpc.dealer": "simulated",
                "mpc.simulated_dealer": True,
            },
        )
        # Uniform 128 logits -> each prob = 1/128, row sum = 1.0 (not 2.0!)
        np.testing.assert_allclose(sm_plain.sum(axis=-1), 1.0, atol=2e-2)
        np.testing.assert_allclose(sm_plain, 1.0 / 128.0, atol=1e-3)

        x_np = np.array([-3.0, -0.5, 0.0, 0.5, 2.5], dtype=np.float32)
        gelu_ref = _ref_eval("gelu", x_np)
        silu_ref = _ref_eval("silu", x_np)
        np.testing.assert_allclose(y_lo_plain, gelu_ref, atol=5e-2)
        np.testing.assert_allclose(g_out_plain, silu_ref, atol=5e-2)
        np.testing.assert_allclose(u_out_plain, x_np, atol=5e-3)

    def test_step_spline_2r_offline_and_files_dealer(self, tmp_path):
        from prix.dealer import bundle_gen

        x_np = np.linspace(-3.0, 3.0, 16, dtype=np.float32).reshape(2, 8)
        gelu_ref = _ref_eval("gelu", x_np)
        ov = {"functions.gelu.method": "step_spline_2r"}

        # OfflineDealerServer (mpc.dealer="offline")
        ledger_path = str(tmp_path / "ledger.db")
        old_ledger = os.environ.get("PRIX_BUNDLE_LEDGER")
        os.environ["PRIX_BUNDLE_LEDGER"] = ledger_path
        try:
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("step")
                for k, v in ov.items():
                    setattr(prix.cfg, k, v)
                tr = dealer.trace(_trace_step_spline_2r_bundle, world_size=2)
            y_off = _run_mode(
                _party_step_spline_2r_live,
                x_np,
                world_size=2,
                mode="step",
                overrides={**ov, "mpc.dealer": "offline"},
                dealer=dealer.Job(tr, n=1),
            )
        finally:
            if old_ledger is None:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)
            else:
                os.environ["PRIX_BUNDLE_LEDGER"] = old_ledger
        np.testing.assert_allclose(y_off, gelu_ref, atol=3e-2)

        # File-based bundles (mpc.dealer="files")
        bdir = str(tmp_path / "bundles")
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("step")
            for k, v in ov.items():
                setattr(prix.cfg, k, v)
            tr_f = bundle_gen.trace(_trace_step_spline_2r_bundle, world_size=2)
            setup, bundles = bundle_gen.generate(tr_f, n=1)
            bundle_gen.write_bundles(setup, bundles, bdir)
        y_files = _run_mode(
            _party_step_spline_2r_files,
            bdir,
            x_np,
            world_size=2,
            mode="step",
            overrides={**ov, "mpc.dealer": "files"},
        )
        np.testing.assert_allclose(y_files, gelu_ref, atol=3e-2)

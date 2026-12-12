#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared dispatch, LUT, Fourier/Chebyshev, and normalization helpers."""

import builtins
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

try:
    from scipy.special import erf as _scipy_erf
except ImportError:
    _scipy_erf = None

import prix
import prix.communicator as comm
from prix.config import cfg
from prix.config.config import STEP_ARS_MODES
from prix.config.config import STEP_TELE_MODES
from prix.encoder import DATATYPE
from prix.encoder import to_jax


@functools.lru_cache(maxsize=16)
def fourier_series(func, width, terms, step=1e-4):
    """Computes Fourier coefficients `(alpha, beta_cos, beta_sin)`."""
    n_range = np.arange(1, int(terms) + 1, dtype=np.float64)
    x = np.arange(-float(width), float(width), float(step), dtype=np.float64)
    npx = np.pi * np.outer(n_range, x) / float(width)
    y = np.asarray(func(x), dtype=np.float64)
    cos_npx = np.cos(npx)
    sin_npx = np.sin(npx)
    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    alpha = float(trapz(y, x) / (2.0 * float(width)))
    beta_cos = jnp.asarray(
        trapz(y[None, :] * cos_npx, x, axis=-1) / float(width),
        dtype=jnp.float32,
    )
    beta_sin = jnp.asarray(
        trapz(y[None, :] * sin_npx, x, axis=-1) / float(width),
        dtype=jnp.float32,
    )
    return alpha, beta_cos, beta_sin


_LUT_METHODS = ("haar", "bior", "spline_lut")
_FIRST_ORDER_LUT_METHODS = ("bior", "spline_lut")


def _lut_size_bits(fcfg, method: str) -> int:
    """Return the table size-in-bits parameter read by `method`."""
    if method.startswith("spline_lut"):
        return int(fcfg.lut_size_bits)
    if method.startswith("bior"):
        return int(fcfg.bior_size_bits)
    return int(fcfg.haar_size_bits)


def _eval_haar_lut(x, lut_table, truncation):
    """Evaluate a Haar Wavelet LUT via Wave, SIGMA, or Curl protocol."""
    if comm.fss_active(cfg.encoder.lut_indexing == "wave"):
        from prix import fss

        return fss.wave_haar_lut(x, lut_table, truncation=truncation)
    if comm.fss_active(cfg.encoder.lut_indexing == "sigma"):
        from prix import fss

        msb = fss.sigma_tr_trunc(x, truncation) if truncation > 0 else x
        return fss.wave_haar_lut(msb, lut_table, truncation=0)
    if cfg.encoder.lut_indexing == "exact":
        msb, _ = _exact_truncmod(x, truncation)
    elif cfg.encoder.lut_indexing == "prob":
        tele_kw = STEP_TELE_MODES.get(cfg.encoder.truncation)
        if tele_kw is not None and tele_kw["max_chunks"] != 2:
            raise ValueError(
                f"lut_indexing='prob' is incompatible with "
                f"{cfg.encoder.truncation!r}; use 'exact' or 'step_tele_2'."
            )
        msb = x.trunc_pr(62, truncation)
    else:
        raise ValueError(
            f"Unsupported lut_indexing {cfg.encoder.lut_indexing!r}"
        )
    return msb.evaluate_lut(lut_table)


def _eval_bior_lut(x, lut_table, truncation, s_out_cap: int | None = None):
    """Evaluate a Bior(5,3) Wavelet LUT via Wave, SIGMA, Step-2r, or Curl."""
    if comm.fss_active(cfg.encoder.lut_indexing in ("wave", "sigma")):
        from prix import fss

        return fss.wave_bior_lut(x, lut_table, truncation=truncation)
    if cfg.encoder.lut_indexing == "exact":
        from prix.step import lut2r

        if lut2r.step_bior2r_active(x, lut_table, truncation):
            return lut2r.step_bior2r(
                x, lut_table, truncation, s_out_cap=s_out_cap
            )
        msb, lsb = _exact_truncmod(x, truncation)
    elif cfg.encoder.lut_indexing == "prob":
        tele_kw = STEP_TELE_MODES.get(cfg.encoder.truncation)
        if tele_kw is not None and tele_kw["max_chunks"] != 2:
            raise ValueError(
                f"lut_indexing='prob' is incompatible with "
                f"{cfg.encoder.truncation!r}; use 'exact' or 'step_tele_2'."
            )
        msb, lsb = x.truncmod_pr(62, truncation)
    else:
        raise ValueError(
            f"Unsupported lut_indexing {cfg.encoder.lut_indexing!r}"
        )
    return msb.evaluate_bior_lut(
        lut_table, lsb, truncation, s_out_cap=s_out_cap
    )


_STEP_ARS_FLOOR_MODES = tuple(
    k for k, v in STEP_ARS_MODES.items() if not v["round_nearest"]
)


def _exact_step_ars_flags():
    r"""Return `(use_f2, use_sum)` for exact LUT index Step-ARS.

    Follows `encoder.truncation` whenever it selects a Step-ARS mode, and
    otherwise (e.g., `truncation="prob"` with `lut_indexing="exact"`) follows
    `mpc.cmp == "step_sum"` so `step_prob` (and `curl_prob`, etc.) use
    $\Pi^{\mathsf{sum}}$ for both comparisons and exact LUT indices.
    """
    ars_mode = STEP_ARS_MODES.get(cfg.encoder.truncation)
    if ars_mode is not None:
        return bool(ars_mode["f2_monos"]), bool(ars_mode["sum_mode"])
    from prix import comparisons

    return False, comparisons.cmp_method() == "step_sum"


def _exact_truncmod(x, m):
    """Returns `(floor(x / 2^m), x mod 2^m)` without FSS (`lut_indexing=exact`).

    With N >= 2 parties and either Step comparisons or an
    `encoder.truncation` Step-ARS mode active (whatever `mpc.cmp` is), uses
    fused $N$-party Step-ARS (exact floor) directly on the single Round-1
    opening `c` (2 rounds and `8 + (2C-1)/8` B/elem online, or 3 rounds under
    `step_ars_3r*`), then derives the exact remainder `x - 2^m * q` locally.
    Otherwise falls back to the configured TruncPr corrected by `[rem < 0]`.
    """
    m_i = int(m)
    if m_i <= 0:
        from prix.diagnostics.cost_model import _MetaShare

        q = x.clone()
        rem = x.clone()
        rem.share = (
            _MetaShare(x.shape, np.int64)
            if isinstance(x.share, _MetaShare)
            else jnp.zeros_like(x.share)
        )
        return q, rem
    from prix import comparisons

    trunc_mode = cfg.encoder.truncation
    ars_mode = STEP_ARS_MODES.get(trunc_mode)
    tele_mode = STEP_TELE_MODES.get(trunc_mode)
    if comparisons.step_active() or (
        (ars_mode is not None or tele_mode is not None)
        and comm.get().get_world_size() >= 2
    ):
        from prix import step

        use_f2, use_sum = _exact_step_ars_flags()
        q = step.step_ars(
            x, m_i, round_nearest=False, f2_monos=use_f2, sum_mode=use_sum
        )
        rem = x.clone()
        rem.share = x.share - q.share * jnp.int64(1 << m_i)
        return q, rem
    if comm.get().get_world_size() == 1 and tele_mode is not None:
        from prix import step

        q = step.step_tele(x, m_i, **tele_mode)
        rem = x.clone()
        rem.share = x.share - q.share * jnp.int64(1 << m_i)
        return q, rem
    q, rem = x.truncmod_pr(62, m_i)
    neg = comparisons.ltz(rem, nbits=m_i + 1, widen=True)
    q, rem = q.clone(), rem.clone()
    q.share = q.share - neg.share
    rem.share = rem.share + neg.share * jnp.int64(1 << m_i)
    return q, rem


def _step_exact_index_active() -> bool:
    """True when `_exact_truncmod` takes its Step-ARS branch."""
    from prix import comparisons

    trunc_mode = cfg.encoder.truncation
    ars_mode = STEP_ARS_MODES.get(trunc_mode)
    return comparisons.step_active() or (
        (ars_mode is not None or trunc_mode in STEP_TELE_MODES)
        and comm.get().get_world_size() >= 2
    )


def _exact_truncmod_gen(x, m):
    """Round generator for the Step-ARS branch of `_exact_truncmod`."""
    m_i = int(m)
    if m_i <= 0:
        return _exact_truncmod(x, m_i)
    from prix.step import truncation as step_truncation

    use_f2, use_sum = _exact_step_ars_flags()
    (q,) = yield from step_truncation.step_ars_batch_gen(
        [(x, m_i)], round_nearest=False, f2_monos=use_f2, sum_mode=use_sum
    )
    rem = x.clone()
    rem.share = x.share - q.share * jnp.int64(1 << m_i)
    return q, rem


def _bior_lut_gen(x, lut_table, truncation, s_out_cap: int | None = None):
    """Round generator: exact index then one-hot opening of a bior/spline_lut.

    Returns the state `_bior_lut_finish_state` turns into the table output.
    """
    from prix.protocols import _bior_lut_open_gen
    from prix.protocols import _bior_lut_scaled_tables

    msb, lsb = yield from _exact_truncmod_gen(x, truncation)
    luts_scaled, defer, s_out = _bior_lut_scaled_tables(
        msb, lut_table, truncation, s_out_cap=s_out_cap
    )
    lut0, dlut = yield from _bior_lut_open_gen(msb, luts_scaled)
    return msb, lsb, lut0, dlut, defer, s_out


def _bior_lut_finish_state(state, truncation):
    """Finish `_bior_lut_gen` as `msb.evaluate_bior_lut(table, lsb, m)`."""
    from prix.protocols import _bior_lut_finish

    msb, lsb, lut0, dlut, defer, s_out = state
    out = _bior_lut_finish(msb, lut0, dlut, lsb, truncation, defer, s_out)
    result = msb.clone()
    result.share = out.share
    if out.precision > 0:
        result.precision = out.precision
    return result


def _bior_lut_finish_state_gen(state, truncation):
    """Round generator counterpart of `_bior_lut_finish_state`."""
    from prix.protocols import _bior_lut_finish_gen

    msb, lsb, lut0, dlut, defer, s_out = state
    out = yield from _bior_lut_finish_gen(
        msb, lut0, dlut, lsb, truncation, defer, s_out
    )
    result = msb.clone()
    result.share = out.share
    if out.precision > 0:
        result.precision = out.precision
    return result


def _bior_lut_prob_gen(x, lut_table, truncation, s_out_cap: int | None = None):
    """Round generator: TruncPr index then one-hot opening of a bior LUT."""
    from prix.diagnostics.cost_model import _MetaShare
    from prix.protocols import _bior_lut_open_gen
    from prix.protocols import _bior_lut_scaled_tables
    from prix.protocols import _prob_trunc_gen

    t_i = int(truncation)
    if t_i > 0:
        msb = yield from _prob_trunc_gen(x, 62, t_i)
        lsb = x.clone()
        lsb.share = (
            _MetaShare(x.shape, np.int64)
            if isinstance(x.share, _MetaShare)
            else x.share - msb.share * jnp.int64(1 << t_i)
        )
    else:
        msb = x
        lsb = x.clone()
        lsb.share = (
            _MetaShare(x.shape, np.int64)
            if isinstance(x.share, _MetaShare)
            else jnp.zeros_like(x.share)
        )
    luts_scaled, defer, s_out = _bior_lut_scaled_tables(
        msb, lut_table, truncation, s_out_cap=s_out_cap
    )
    lut0, dlut = yield from _bior_lut_open_gen(msb, luts_scaled)
    return msb, lsb, lut0, dlut, defer, s_out


@functools.partial(jax.jit, static_argnames=("j_depths", "scales", "act_ks"))
def _multi_window_assemble_jit(
    x_sh,
    q_shares,
    j_depths: tuple[int, ...],
    scales: tuple[int, ...],
    act_ks: tuple[int, ...],
):
    """Fused assembly of `(msbs_sh, lsb_act_sh)` for multi-window bior LUT."""
    q_by_k = {k: q_shares[i] for i, k in enumerate(act_ks)}
    msb_list = []
    lsb_act_list = []
    for k, (j_k, e_k) in enumerate(zip(j_depths, scales, strict=True)):
        if j_k == 0:
            msb_list.append(x_sh)
        elif j_k < 0:
            msb_list.append(x_sh * jnp.int64(1 << (-j_k)))
        else:
            q_k = q_by_k[k]
            msb_list.append(q_k)
            rem = x_sh - q_k * jnp.int64(1 << j_k)
            if e_k > 0:
                rem = rem * jnp.int64(1 << e_k)
            lsb_act_list.append(rem)
    msbs_sh = jnp.stack(msb_list, axis=0)
    lsb_act_sh = jnp.stack(lsb_act_list, axis=0) if lsb_act_list else None
    return msbs_sh, lsb_act_sh


@functools.partial(jax.jit, static_argnames=("k_wins", "act_ks"))
def _multi_window_gather_active_jit(
    msbs_sh, lut0_sh, dlut_sh, k_wins: int, act_ks: tuple[int, ...]
):
    """Gather active window slices for `_bior_lut_finish` in one fused op."""
    idx = jnp.asarray(act_ks, dtype=jnp.int32)
    msbs_act = msbs_sh[idx]
    l0_2d = lut0_sh.reshape((k_wins, -1))
    dl_2d = dlut_sh.reshape((k_wins, -1))
    return msbs_act, l0_2d[idx].reshape((-1,)), dl_2d[idx].reshape((-1,))


@functools.partial(jax.jit, static_argnames=("k_wins", "win_shape", "act_ks"))
def _multi_window_scatter_out_jit(
    lut0_sh,
    act_out_sh,
    k_wins: int,
    win_shape: tuple[int, ...],
    act_ks: tuple[int, ...],
):
    """Reassemble `j == 0` passthrough and active interpolated windows."""
    l0_r = lut0_sh.reshape((k_wins,) + win_shape)
    act_pos = {k: i for i, k in enumerate(act_ks)}
    wins = [
        act_out_sh[act_pos[k]] if k in act_pos else l0_r[k]
        for k in range(k_wins)
    ]
    return jnp.stack(wins, axis=0)


def _multi_window_bior_lut_gen(
    x, scales, tables, truncation, s_out_cap: int | None = None
):
    """Round generator: unshifted Step-ARS per window + one-hot opening.

    For each window `e` with `j = truncation - e`:
      - `j == 0`: uses `x` directly as index (`msb = x`, `lsb = 0`, skipping
        both the index Step-ARS and the interpolation multiply/truncation).
      - `j > 0`: truncates `x` by `j` (not `truncation`) via batched Step-ARS,
        deriving `lsb = (x - 2^j * msb) << e` locally.
    """
    from prix.diagnostics.cost_model import _MetaShare
    from prix.protocols import _bior_lut_open_gen
    from prix.protocols import _bior_lut_scaled_tables
    from prix.step import truncation as step_truncation

    use_f2, use_sum = _exact_step_ars_flags()
    j_depths = [int(truncation) - int(e) for e in scales]
    active = [
        (k, j_k, int(e_k))
        for k, (j_k, e_k) in enumerate(zip(j_depths, scales, strict=True))
        if j_k > 0
    ]
    if active:
        qs = yield from step_truncation.step_ars_batch_gen(
            [(x, j_k) for _, j_k, _ in active],
            round_nearest=False,
            f2_monos=use_f2,
            sum_mode=use_sum,
        )
    else:
        qs = ()

    q_by_k = {k: q for (k, _, _), q in zip(active, qs, strict=True)}
    if not isinstance(x.share, _MetaShare) and not (
        prix.is_grad_enabled() and x.requires_grad
    ):
        from prix.array import Array

        act_ks = tuple(k for k, _, _ in active)
        j_t = tuple(int(j) for j in j_depths)
        s_t = tuple(int(e) for e in scales)
        msbs_sh, lsb_act_sh = _multi_window_assemble_jit(
            x.share, tuple(q.share for q in qs), j_t, s_t, act_ks
        )
        msbs = Array.from_shares(
            msbs_sh, precision=x.precision, device=x.device
        )
        lsb_act = (
            Array.from_shares(
                lsb_act_sh, precision=x.precision, device=x.device
            )
            if lsb_act_sh is not None
            else None
        )
        luts_scaled, defer, s_out = _bior_lut_scaled_tables(
            msbs, tables, truncation, s_out_cap=s_out_cap
        )
        lut0, dlut = yield from _bior_lut_open_gen(msbs, luts_scaled)
        return msbs, lsb_act, lut0, dlut, defer, s_out, active, True

    msb_list = []
    lsb_list = []
    for k, (j_k, e_k) in enumerate(zip(j_depths, scales, strict=True)):
        if j_k == 0:
            msb_list.append(x)
            lsb_list.append(None)
        elif j_k < 0:
            msb_list.append(_shl(x, -j_k))
            lsb_list.append(None)
        else:
            q_k = q_by_k[k]
            msb_list.append(q_k)
            rem = x.clone()
            if isinstance(x.share, _MetaShare):
                rem.share = _MetaShare(x.shape, np.int64)
            else:
                r_sh = x.share - q_k.share * jnp.int64(1 << j_k)
                if e_k > 0:
                    r_sh = r_sh * jnp.int64(1 << e_k)
                rem.share = r_sh
            lsb_list.append(rem)

    msbs = prix.stack(msb_list)
    luts_scaled, defer, s_out = _bior_lut_scaled_tables(
        msbs, tables, truncation, s_out_cap=s_out_cap
    )
    lut0, dlut = yield from _bior_lut_open_gen(msbs, luts_scaled)
    return msbs, lsb_list, lut0, dlut, defer, s_out, active, False


def _multi_window_bior_finish(state, x, scales, truncation):
    """Finish `_multi_window_bior_lut_gen`, skipping mul/trunc when `j == 0`."""
    from prix.communicator.lockstep import drive

    return drive(_multi_window_bior_finish_gen(state, x, scales, truncation))


def _multi_window_bior_finish_gen(state, x, scales, truncation):
    """Round generator: finish `_multi_window_bior_lut_gen` non-blockingly."""
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare
    from prix.protocols import _bior_lut_finish_gen

    msbs, lsb_data, lut0, dlut, defer, s_out, active, fused = state
    k_wins = len(scales)
    win_shape = x.size()
    n_win = int(x.nelement())
    out_prec = int(cfg.encoder.precision_bits) + s_out if defer else x.precision

    if fused:
        if len(active) == k_wins:
            out = yield from _bior_lut_finish_gen(
                msbs, lut0, dlut, lsb_data, truncation, defer, s_out
            )
            return Array.from_shares(
                out.share,
                precision=out.precision if out.precision > 0 else out_prec,
                device=x.device,
            )
        if not active:
            return Array.from_shares(
                lut0.share.reshape((k_wins,) + win_shape),
                precision=out_prec,
                device=x.device,
            )
        act_ks = tuple(k for k, _, _ in active)
        msbs_act_sh, l0_act_sh, dl_act_sh = _multi_window_gather_active_jit(
            msbs.share, lut0.share, dlut.share, k_wins, act_ks
        )
        msbs_act = Array.from_shares(
            msbs_act_sh, precision=msbs.precision, device=x.device
        )
        l0_act = Array.from_shares(
            l0_act_sh, precision=lut0.precision, device=x.device
        )
        dl_act = Array.from_shares(
            dl_act_sh, precision=dlut.precision, device=x.device
        )
        act_out = yield from _bior_lut_finish_gen(
            msbs_act, l0_act, dl_act, lsb_data, truncation, defer, s_out
        )
        return Array.from_shares(
            _multi_window_scatter_out_jit(
                lut0.share, act_out.share, k_wins, win_shape, act_ks
            ),
            precision=out_prec,
            device=x.device,
        )

    lsb_list = lsb_data
    if len(active) == k_wins:
        lsb_all = prix.stack(lsb_list)
        out = yield from _bior_lut_finish_gen(
            msbs, lut0, dlut, lsb_all, truncation, defer, s_out
        )
        result = msbs.clone()
        result.share = out.share
        if out.precision > 0:
            result.precision = out.precision
        return result

    if isinstance(lut0.share, _MetaShare):
        lut0_2d = [_MetaShare(win_shape, np.int64) for _ in range(k_wins)]
        dlut_2d = [_MetaShare(win_shape, np.int64) for _ in range(k_wins)]
    else:
        l0_r = lut0.share.reshape((k_wins,) + win_shape)
        dl_r = dlut.share.reshape((k_wins,) + win_shape)
        lut0_2d = [l0_r[k] for k in range(k_wins)]
        dlut_2d = [dl_r[k] for k in range(k_wins)]

    out_wins = [None] * k_wins
    for k in range(k_wins):
        if lsb_list[k] is None:
            out_wins[k] = Array.from_shares(
                lut0_2d[k], precision=out_prec, device=x.device
            )

    if active:
        act_ks = [k for k, _, _ in active]
        msbs_act = prix.stack([msbs[k] for k in act_ks])
        lsb_act = prix.stack([lsb_list[k] for k in act_ks])
        n_act = len(act_ks) * n_win
        if isinstance(lut0.share, _MetaShare):
            l0_act = Array.from_shares(
                _MetaShare((n_act,), np.int64),
                precision=lut0.precision,
                device=x.device,
            )
            dl_act = Array.from_shares(
                _MetaShare((n_act,), np.int64),
                precision=dlut.precision,
                device=x.device,
            )
        else:
            l0_act = Array.from_shares(
                jnp.concatenate([lut0_2d[k].reshape(-1) for k in act_ks]),
                precision=lut0.precision,
                device=x.device,
            )
            dl_act = Array.from_shares(
                jnp.concatenate([dlut_2d[k].reshape(-1) for k in act_ks]),
                precision=dlut.precision,
                device=x.device,
            )
        act_out = yield from _bior_lut_finish_gen(
            msbs_act, l0_act, dl_act, lsb_act, truncation, defer, s_out
        )
        for idx, k in enumerate(act_ks):
            out_wins[k] = act_out[idx]
            out_wins[k].precision = out_prec

    return prix.stack(out_wins)


def multi_window_bior_lut_and_lt_multi(
    x,
    scales,
    tables,
    truncation,
    thresholds,
    nbits,
    *,
    s_out_cap: int | None = None,
):
    """Multi-window bior LUT with unshifted per-window depths + lockstep cmp."""
    from prix import comparisons
    from prix.protocol_registry import get_comparison
    from prix.step import lut2r

    if lut2r.step_bior2r_active(x, tables, truncation, scales=scales):
        from prix.diagnostics.breakdown import cost_scope

        with cost_scope("lut2r+cmp.step_sum"):
            return lut2r.step_bior2r(
                x,
                tables,
                truncation,
                scales=scales,
                cmp_thresholds=thresholds,
                cmp_nbits=nbits,
                s_out_cap=s_out_cap,
            )

    backend = comparisons.active_backend()
    if (
        cfg.encoder.lut_indexing == "exact"
        and backend in ("step_sum", "step_2r", "step_3r")
        and get_comparison(backend) is None
        and _step_exact_index_active()
    ):
        from prix.communicator.lockstep import run_concurrently
        from prix.diagnostics.breakdown import cost_scope
        from prix.step import comparisons as step_comparisons

        with cost_scope(f"lut+cmp.{backend}"):
            state, lt = run_concurrently(
                _multi_window_bior_lut_gen(
                    x, scales, tables, truncation, s_out_cap=s_out_cap
                ),
                step_comparisons.step_lt_multi_gen(
                    x,
                    thresholds,
                    nbits=nbits,
                    f2_monos=(backend == "step_3r"),
                    sum_mode=(backend == "step_sum"),
                ),
            )
            return _multi_window_bior_finish(state, x, scales, truncation), lt
    xs = prix.stack([_shl(x, e) for e in scales])
    return lut_and_lt_multi(
        xs, tables, truncation, x, thresholds, nbits, s_out_cap=s_out_cap
    )


def lut_and_lt_multi(
    x_lut,
    lut_table,
    truncation,
    x_cmp,
    thresholds,
    nbits,
    *,
    x_lut_offset: float = 0.0,
    s_out_cap: int | None = None,
):
    """First-order table at `x_lut + x_lut_offset` and `[x_cmp < t_k]`."""
    from prix import comparisons
    from prix.protocol_registry import get_comparison
    from prix.step import lut2r

    if x_lut is x_cmp and lut2r.step_bior2r_active(
        x_lut, lut_table, truncation
    ):
        from prix.diagnostics.breakdown import cost_scope

        shift_raw = (
            int(round(float(x_lut_offset) * float(1 << int(x_lut.precision))))
            if float(x_lut_offset) != 0.0
            else 0
        )
        with cost_scope("lut2r+cmp.step_sum"):
            return lut2r.step_bior2r(
                x_lut,
                lut_table,
                truncation,
                shift_raw=shift_raw,
                cmp_thresholds=thresholds,
                cmp_nbits=nbits,
                s_out_cap=s_out_cap,
            )

    x_eval = x_lut + x_lut_offset if float(x_lut_offset) != 0.0 else x_lut
    if lut2r.step_bior2r_active(x_eval, lut_table, truncation):
        from prix.communicator.lockstep import run_concurrently
        from prix.diagnostics.breakdown import cost_scope
        from prix.step import comparisons as step_comparisons

        with cost_scope("lut2r+cmp.step_sum"):
            return run_concurrently(
                lut2r.step_bior2r_gen(
                    x_eval, lut_table, truncation, s_out_cap=s_out_cap
                ),
                step_comparisons.step_lt_multi_gen(
                    x_cmp,
                    thresholds,
                    nbits=nbits,
                    f2_monos=False,
                    sum_mode=True,
                ),
            )
    backend = comparisons.active_backend()
    step_exact = (
        cfg.encoder.lut_indexing == "exact" and _step_exact_index_active()
    )
    step_prob = (
        cfg.encoder.lut_indexing == "prob" and cfg.encoder.truncation == "prob"
    )
    if (
        (step_exact or step_prob)
        and backend in ("step_sum", "step_2r", "step_3r")
        and get_comparison(backend) is None
    ):
        from prix.communicator.lockstep import run_concurrently
        from prix.diagnostics.breakdown import cost_scope
        from prix.step import comparisons as step_comparisons

        lut_gen = (
            _bior_lut_gen(x_eval, lut_table, truncation, s_out_cap=s_out_cap)
            if step_exact
            else _bior_lut_prob_gen(
                x_eval, lut_table, truncation, s_out_cap=s_out_cap
            )
        )
        with cost_scope(f"lut+cmp.{backend}"):
            state, lt = run_concurrently(
                lut_gen,
                step_comparisons.step_lt_multi_gen(
                    x_cmp,
                    thresholds,
                    nbits=nbits,
                    f2_monos=(backend == "step_3r"),
                    sum_mode=(backend == "step_sum"),
                ),
            )
            return _bior_lut_finish_state(state, truncation), lt
    lut = _eval_bior_lut(x_eval, lut_table, truncation, s_out_cap=s_out_cap)
    return lut, comparisons.lt_multi(x_cmp, thresholds, nbits=nbits)


def _poly_rows(x, rows, consts):
    """Evaluate polynomials sharing powers of `x` with one truncation.

    Computes p_i(x) = consts[i] + sum_j rows[i][j] x^(j+1) and returns a
    stacked Array of shape (len(rows), ...).
    """
    rows = np.asarray(rows, dtype=np.float64)
    deg = rows.shape[1]
    terms = prix.stack([x, x.square()])
    while terms.size(0) < deg:
        highest = terms.index_select(0, jnp.asarray([terms.size(0) - 1]))
        terms = prix.cat([terms, terms * highest])
    terms = terms[:deg]
    coeffs_enc = prix.encoder.encode(
        rows.reshape(rows.shape + (1,) * (terms.dim() - 1)),
        precision=terms.precision,
        device=terms.device,
    )
    res = x.clone()
    from prix.diagnostics.cost_model import _MetaShare

    if isinstance(terms.share, _MetaShare):
        res.share = _MetaShare((len(rows),) + x.size(), np.int64)
    else:
        res.share = jnp.sum(
            jnp.expand_dims(terms.share, 0) * coeffs_enc, axis=1
        )
    res.precision = terms.precision
    if res.precision > 0:
        res = res.trunc_pr(62, res.precision)
    c = jnp.asarray(
        np.asarray(consts, dtype=np.float64).reshape((-1,) + (1,) * x.dim())
    )
    return res + c


def _shl(arr, k):
    """Multiply a share by the public power of two 2^k without truncation."""
    return (
        arr.from_shares(
            arr.share * (1 << k), precision=arr.precision, device=arr.device
        )
        if k
        else arr
    )


def _fss_gated_wave_active(method=None) -> bool:
    """Return True if PriX's shared-mask 2PC Wave-indexed FSS LUT is active."""
    return comm.fss_active(
        cfg.encoder.lut_indexing == "wave"
        and getattr(cfg.mpc, "protocol", "beaver") == "fss"
        and (
            method in ("spline_lut", "spline_lut_scaled")
            or int(getattr(cfg.mpc, "fss_bits", 64) or 64) < 64
        )
    )


def _msb_onehot_normalize(
    x, kmin, kmax, out_bits, below=False, round_nearest=False
):
    """Normalize `x` by MSB bucket using one batched comparison.

    Buckets are [2^k, 2^(k+1)) for k in [kmin, kmax) in real units (the top
    bucket also takes x >= 2^kmax).

    Returns:
      onehot: stacked precision-0 Array (B, ...) with onehot[b] = 1 for x's
              bucket.
      ks:     bucket exponents (None for optional `below` bucket x < 2^kmin).
      t:      floor(x / 2^(k+1) * 2^out_bits) at precision `out_bits`, i.e.
              mantissa u = x / 2^(k+1) in [0.5, 1) (0 for `below` bucket).
    The scale factor S = sum_b onehot_b * 2^(P - k_b - 1) is a local public
    combination of bits, and t = TruncPr(x * S, f + P - out_bits): 1 Beaver
    round + 1 TruncPr round. Needs kmin >= -f and kmax <= 60 - f.
    """
    from prix.array import Array
    from prix.array import IgnoreEncodings

    f = int(cfg.encoder.precision_bits)
    if x.precision != f:
        if x.precision > f:
            x = x.trunc_pr(62, x.precision - f)
            x.precision = f
        else:
            x = x.clone()
            x.encode_(f)
    kmin, kmax = int(kmin), int(kmax)
    if kmin < -f or kmax > 60 - f or kmax - kmin < 2:
        raise ValueError(
            f"MSB normalisation range [{kmin}, {kmax}) unsupported at f={f}"
        )
    thr = list(range(kmin if below else kmin + 1, kmax))
    from prix import comparisons

    raw_thr = [1 << (k + f) for k in thr]
    ge = 1 - comparisons.lt_multi(x, raw_thr, thresholds_are_raw=True)
    if len(thr) > 1:
        onehot = prix.cat([1 - ge[0:1], ge[:-1] - ge[1:], ge[-1:]])
    else:
        onehot = prix.cat([1 - ge[0:1], ge[0:1]])
    ks = ([None] if below else []) + list(range(kmin, kmax))
    P = kmax
    weights = np.asarray(
        [0 if k is None else (1 << (P - k - 1)) for k in ks], dtype=np.int64
    )
    w = jnp.asarray(
        weights.reshape((-1,) + (1,) * (onehot.dim() - 1)), dtype=DATATYPE
    )
    from prix.diagnostics.cost_model import _MetaShare

    if isinstance(onehot.share, _MetaShare):
        S = Array.from_shares(
            _MetaShare(x.size(), np.int64), precision=0, device=x.device
        )
    else:
        S = Array.from_shares(
            jnp.sum(onehot.share * w, axis=0), precision=0, device=x.device
        )
    xs = x.clone()
    with IgnoreEncodings([xs, S]):
        prod = xs * S
    shift = f + P - int(out_bits)
    # sigma_ars and step_ars[_3r] already add half-ULP for round-half-up
    # inside trunc_pr; floor-mode ARS still needs an explicit half-ULP shift.
    if (
        round_nearest
        and shift > 0
        and (
            comm.fss_active(cfg.encoder.truncation == "sigma_ars_floor")
            or cfg.encoder.truncation in _STEP_ARS_FLOOR_MODES
        )
    ):
        if comm.get().get_rank() == 0:
            prod.share = prod.share + jnp.int64(1 << (shift - 1))
    t = prod.trunc_pr(62, shift)
    t.precision = int(out_bits)
    return onehot, ks, t


def _onehot_combine(onehot, ks, fn):
    """Compute local public combination sum_b onehot_b * fn(k_b)."""
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare

    if isinstance(onehot.share, _MetaShare):
        return Array.from_shares(
            _MetaShare(onehot.size()[1:], np.int64),
            precision=0,
            device=onehot.device,
        )
    coeffs = np.asarray([int(fn(k)) for k in ks], dtype=np.int64)
    w = jnp.asarray(
        coeffs.reshape((-1,) + (1,) * (onehot.dim() - 1)), dtype=DATATYPE
    )
    return Array.from_shares(
        jnp.sum(onehot.share * w, axis=0), precision=0, device=onehot.device
    )


def _mul_pow2_factor(r, factor, q):
    """Multiply `r` (precision f) by precision-`q` `factor` to precision f."""
    from prix.array import IgnoreEncodings

    f = int(cfg.encoder.precision_bits)
    rr = r.clone()
    with IgnoreEncodings([rr, factor]):
        y = rr * factor
    y = y.trunc_pr(62, int(q))
    y.precision = f
    return y


def _float_kmax(default):
    from prix import comparisons

    f = int(cfg.encoder.precision_bits)
    kmax = builtins.min(int(default), 60 - f)
    lim = comparisons.max_real_bits()
    if lim is not None:
        kmax = builtins.min(kmax, lim)
    return kmax


def _erf_np(x):
    if _scipy_erf is not None:
        return _scipy_erf(x)
    return np.asarray(jax.scipy.special.erf(jnp.asarray(x, dtype=jnp.float64)))


def _diff_gelu_np(x):
    gelu_x = 0.5 * x * (1.0 + _erf_np(x / math.sqrt(2.0)))
    relu_x = np.maximum(x, 0.0)
    return np.sign(x) * (gelu_x - relu_x)


def _diff_silu_np(x):
    silu_x = x / (1.0 + np.exp(-x))
    relu_x = np.maximum(x, 0.0)
    return np.sign(x) * (silu_x - relu_x)


@functools.lru_cache(maxsize=64)
def _cached_fourier_coeffs(func_name, width, terms):
    if func_name == "gelu" and width == 4.0 and terms == 8:
        return (
            0.0,
            np.zeros(8, dtype=np.float32),
            np.array(
                [
                    -0.0818,
                    -0.0809,
                    -0.0424,
                    -0.0176,
                    -0.0079,
                    -0.0043,
                    -0.0026,
                    -0.0017,
                ],
                dtype=np.float32,
            ),
        )
    if func_name == "silu" and width == 8.0 and terms == 12:
        return (
            0.0,
            np.zeros(12, dtype=np.float32),
            np.array(
                [
                    -0.1299,
                    -0.1220,
                    -0.0743,
                    -0.0394,
                    -0.0216,
                    -0.0118,
                    -0.0074,
                    -0.0044,
                    -0.0033,
                    -0.0021,
                    -0.0018,
                    -0.0011,
                ],
                dtype=np.float32,
            ),
        )
    fn_map = {
        "erf": _erf_np,
        "tanh": np.tanh,
        "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
        "gelu": _diff_gelu_np,
        "silu": _diff_silu_np,
    }
    return fourier_series(fn_map[func_name], width, terms)


@functools.partial(jax.jit, static_argnames=("terms",))
def _fourier_linear_comb_jit(
    u_share,
    v_share,
    delta_int,
    period_scaled,
    inv_scale_f,
    freq1_f32,
    beta_sin_scaled,
    terms: int,
):
    from prix.dealer.kernels import _trig_harmonics_f32

    delta = jnp.mod(delta_int, period_scaled).astype(jnp.float32) * inv_scale_f
    s, c = _trig_harmonics_f32(delta * freq1_f32, terms)
    wv = jnp.round(s * beta_sin_scaled).astype(DATATYPE)
    wu = jnp.round(c * beta_sin_scaled).astype(DATATYPE)
    return jnp.sum(v_share * wv + u_share * wu, axis=0)


@functools.partial(jax.jit, static_argnames=("terms",))
def _fourier_linear_comb_cos_jit(
    u_share,
    v_share,
    delta_int,
    period_scaled,
    inv_scale_f,
    freq1_f32,
    beta_sin_scaled,
    beta_cos_scaled,
    terms: int,
):
    from prix.dealer.kernels import _trig_harmonics_f32

    delta = jnp.mod(delta_int, period_scaled).astype(jnp.float32) * inv_scale_f
    s, c = _trig_harmonics_f32(delta * freq1_f32, terms)
    wv = jnp.round(s * beta_sin_scaled + c * beta_cos_scaled).astype(DATATYPE)
    wu = jnp.round(c * beta_sin_scaled - s * beta_cos_scaled).astype(DATATYPE)
    return jnp.sum(v_share * wv + u_share * wu, axis=0)


def _fourier_series(
    self, terms, period, alpha=None, beta_cos=None, beta_sin=None
):
    """Evaluate a Fourier series at `self` in 1 round using trig triples."""
    if beta_sin is None and beta_cos is None:
        raise ValueError(
            "At least one of beta_sin or beta_cos must be provided"
        )

    x = self
    if x.precision > cfg.encoder.precision_bits:
        x = x.trunc_pr(62, x.precision - cfg.encoder.precision_bits)
        x.precision = cfg.encoder.precision_bits

    terms_int = int(terms)
    period_f = float(period)
    scale_f = float(1 << x.precision)
    inv_scale_f = jnp.float32(1.0 / scale_f)
    period_scaled = jnp.int64(int(round(period_f * scale_f)))
    dealer = prix.get_dealer()
    t, u, v = dealer.generate_trig_triple(
        x.size(), period_f, terms_int, device=x.device
    )

    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        comm.get().all_reduce(x.share - t.share)
        res = x.clone()
        res.share = _MetaShare(x.size(), np.int64)
        res.precision = x.precision
        if res.precision > 0:
            res = res.trunc_pr(62, res.precision)
        if alpha is not None and float(alpha) != 0.0:
            res = res + float(alpha)
        return res

    delta_int = to_jax(
        comm.get().all_reduce(x.share - t.share),
        device=x.device,
        dtype=DATATYPE,
    )
    bcast_shape = (terms_int,) + (1,) * x.dim()
    freq1_f32 = jnp.float32(2.0 * math.pi / period_f)
    if beta_sin is not None:
        beta_sin_scaled = to_jax(
            np.asarray(beta_sin, dtype=np.float32).reshape(bcast_shape)
            * scale_f,
            device=x.device,
            dtype=jnp.float32,
        )
    else:
        beta_sin_scaled = jnp.zeros(bcast_shape, dtype=jnp.float32)

    if beta_cos is None:
        sum_share = _fourier_linear_comb_jit(
            u.share,
            v.share,
            delta_int,
            period_scaled,
            inv_scale_f,
            freq1_f32,
            beta_sin_scaled,
            terms_int,
        )
    else:
        beta_cos_scaled = to_jax(
            np.asarray(beta_cos, dtype=np.float32).reshape(bcast_shape)
            * scale_f,
            device=x.device,
            dtype=jnp.float32,
        )
        sum_share = _fourier_linear_comb_cos_jit(
            u.share,
            v.share,
            delta_int,
            period_scaled,
            inv_scale_f,
            freq1_f32,
            beta_sin_scaled,
            beta_cos_scaled,
            terms_int,
        )

    res = x.clone()
    res.share = sum_share
    res.precision = x.precision
    if res.precision > 0:
        res = res.trunc_pr(62, res.precision)

    if alpha is not None and float(alpha) != 0.0:
        res = res + float(alpha)
    return res


def _on_sum_of_exps(x, fn_name, upper):
    """Evaluate log(x) or 1/x on [1, upper] (e.g. a softmax denominator).

    LUT methods: the table domain [0, 2^lut_max_bits) is widened to cover
    `upper` and enlarged by the same factor, so the accuracy near 1 is
    unchanged (SIGMA Sec. 5.2.3 sizes the inverse table from the softmax
    length). Iterative methods (CrypTen's NR reciprocal and iterative log) are
    valid on about (0.01, 250): for larger `upper`, both x and x / 2^k are
    evaluated and one is selected with a secure comparison (x < 128).
    """
    fcfg = getattr(cfg.functions, fn_name)
    method = fcfg.method
    # The registered (precision-normalizing) functions, as Array methods use.
    from prix import approximations

    lut_fn = (
        approximations.log if fn_name == "log" else approximations.reciprocal
    )

    def fn(v):
        return lut_fn(v, at_least_one=True)

    override = (
        {"functions.reciprocal.all_pos": True}
        if fn_name == "reciprocal"
        else {}
    )
    need_bits = int(math.ceil(math.log2(upper + 1)))
    if method in ("spline", "fusefss", "step_spline_2r") and need_bits > int(
        fcfg.lut_max_bits
    ):
        override[f"functions.{fn_name}.lut_max_bits"] = need_bits
    if method in _LUT_METHODS:
        extra = need_bits - int(fcfg.lut_max_bits)
        if extra > 0:
            override[f"functions.{fn_name}.lut_max_bits"] = need_bits
            if method == "spline_lut":
                override[f"functions.{fn_name}.lut_size_bits"] = (
                    int(fcfg.lut_size_bits) + extra
                )
            elif method == "bior":
                override[f"functions.{fn_name}.bior_size_bits"] = (
                    int(fcfg.bior_size_bits) + extra
                )
            else:
                override[f"functions.{fn_name}.haar_size_bits"] = (
                    int(fcfg.haar_size_bits) + extra
                )
        with cfg.temp_override(override):
            return fn(x)
    if fn_name == "reciprocal" and method in (
        "haar_scaled",
        "bior_scaled",
        "spline_lut_scaled",
    ):
        nb = max(2, int(math.ceil(math.log2(upper + 1))))
        scales = sorted(
            set(list(range(0, max(0, nb - 2) + 1, 2)) + [nb - 2]),
            reverse=True,
        )
        override["functions.reciprocal.lut_max_bits"] = nb
        override["functions.reciprocal.range_scales"] = scales
        override["functions.reciprocal.saturate"] = False
        with cfg.temp_override(override):
            return fn(x)
    if method in ("iter", "NR") and upper > 128:
        k = need_bits - 7
        with cfg.temp_override(override):
            small = fn(x)
            large = fn(x.div(2**k))
        large = (
            large + k * math.log(2.0) if fn_name == "log" else large.div(2**k)
        )
        return large + (x < 128) * (small - large)
    with cfg.temp_override(override):
        return fn(x)

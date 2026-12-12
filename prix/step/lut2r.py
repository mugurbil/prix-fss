#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""2-round N-party Step first-order LUT and step_prob Y0 gate protocols."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from prix import protocols
import prix.communicator as comm
from prix.communicator.bits import unpack_summed_mod_from_packed
from prix.config import cfg
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.encoder import DATATYPE
from prix.encoder import replicated_device
from prix.encoder import to_jax
from prix.step import comparisons as step_comparisons
from prix.step import sum_kernels

try:
    from scipy.special import erf as _scipy_erf
except ImportError:
    _scipy_erf = None

_BIOR2R_TABLE_CACHE: dict = {}
_Y0_TABLE_CACHE: dict = {}
_Y0_MULTI_TABLE_CACHE: dict = {}


def step_bior2r_active(
    x,
    luts,
    truncation: int,
    scales: tuple[int, ...] | None = None,
    *,
    rem_shift: int = 0,
) -> bool:
    """Return True if NO-F Pi^2r_LUT can evaluate `(x, luts)`."""
    import prix
    from prix import comparisons
    from prix.approximations.dispatch import _step_exact_index_active
    from prix.protocol_registry import get_comparison

    if cfg.encoder.lut_indexing != "exact" or not _step_exact_index_active():
        return False
    if (
        comparisons.active_backend() != "step_sum"
        or get_comparison("step_sum") is not None
    ):
        return False
    if prix.is_grad_enabled() and x.requires_grad:
        return False
    s_sz = int(luts.shape[-1])
    if s_sz <= 0 or (s_sz & (s_sz - 1)) != 0:
        return False
    if scales is None and getattr(luts, "ndim", 2) != 2:
        return False
    f = int(cfg.encoder.precision_bits)
    extra_p = max(0, int(x.precision) - f)
    if extra_p > 0 and not bool(getattr(cfg.encoder, "lut_defer_shift", False)):
        return False
    rs_i = int(rem_shift)
    if rs_i < 0 or rs_i > 62:
        return False
    t_i = int(truncation)
    base_jd = (t_i,) if scales is None else tuple(t_i - int(e) for e in scales)
    if extra_p > 0 and any(j < 0 for j in base_jd):
        return False
    j_depths = tuple(j + extra_p for j in base_jd)
    if any(j < 0 or j > 62 for j in j_depths):
        return False
    if rs_i > 0 and any(0 < j < rs_i for j in j_depths):
        return False
    return True


@functools.partial(
    jax.jit,
    static_argnames=(
        "j_depths",
        "bias",
        "extra_bits",
        "act_indices",
        "rem_shift",
    ),
)
def _scale_bior2r_tables_jit(
    luts_k,
    j_depths: tuple[int, ...],
    bias: int,
    extra_bits: int,
    act_indices: tuple[int, ...],
    rem_shift: int = 0,
):
    """Build `(len(act_indices), 4, S)` active and `(K, S)` constant tables."""
    k_wins = len(j_depths)
    c0_list = []
    act_list = []
    act_set = set(act_indices)
    for k in range(k_wins):
        l0 = luts_k[k, 0, :]
        l1 = luts_k[k, 1, :]
        sh0 = bias - extra_bits
        if sh0 > 0:
            c0_eff = (l0 + jnp.int64(1 << (sh0 - 1))) >> jnp.int64(sh0)
        elif sh0 == 0:
            c0_eff = l0
        else:
            c0_eff = l0 << jnp.int64(-sh0)
        c0_list.append(c0_eff)

        if k in act_set:
            j_base = j_depths[k] - rem_shift if rem_shift > 0 else j_depths[k]
            sh1 = j_base + bias - extra_bits
            dl = l1 - l0
            if rem_shift > 0 and j_base == 0:
                ds_eff = jnp.zeros_like(dl)
            elif sh1 > 0:
                if sh1 >= 64:
                    ds_eff = jnp.zeros_like(dl)
                else:
                    ds_eff = (dl + jnp.int64(1 << (sh1 - 1))) >> jnp.int64(sh1)
            elif sh1 == 0:
                ds_eff = dl
            else:
                ds_eff = dl << jnp.int64(-sh1)
            c0_prev = jnp.roll(c0_eff, 1, axis=-1)
            ds_prev = jnp.roll(ds_eff, 1, axis=-1)
            act_list.append(
                jnp.stack([c0_eff, ds_eff, c0_prev, ds_prev], axis=0)
            )
    c0_all = jnp.stack(c0_list, axis=0)
    act_tbls = (
        jnp.stack(act_list, axis=0)
        if act_list
        else jnp.zeros((0, 4, int(luts_k.shape[-1])), dtype=DATATYPE)
    )
    return c0_all, act_tbls


def _get_bior2r_tables(
    x,
    luts,
    bias: int,
    j_depths: tuple[int, ...],
    s_out_cap: int | None = None,
    extra_p: int = 0,
    rem_shift: int = 0,
):
    """Scale public bior LUT rows into active 4-table + constant tensors."""
    dev = replicated_device(x.device)
    bias_i = int(bias)
    ep_i = max(0, int(extra_p))
    rs_i = max(0, int(rem_shift))
    ep_eff = max(0, ep_i - rs_i)
    jd = tuple(int(j) for j in j_depths)
    act_indices = tuple(k for k, j in enumerate(jd) if j > 0)
    n_act = len(act_indices)
    defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
    if n_act == 0:
        defer_eff = False
        extra_bits = 0
        s_out = 0
    elif defer:
        from prix.fss.wave import _lut_scale_bits

        s_raw = _lut_scale_bits(bias_i) if bias_i > 0 else 0
        extra_bits = ep_eff + s_raw
        if s_out_cap is not None:
            extra_bits = min(extra_bits, max(0, int(s_out_cap)))
        if str(getattr(cfg.encoder, "truncation", "")) == "step_tele_2":
            extra_bits = min(
                extra_bits, max(0, 24 - int(cfg.encoder.precision_bits))
            )
        s_out = max(0, extra_bits - ep_eff)
        defer_eff = True
    else:
        defer_eff = False
        extra_bits = bias_i
        s_out = 0

    use_cache = isinstance(luts, jax.Array)
    cache_key = (id(luts), jd, bias_i, extra_bits, rs_i, dev)
    if use_cache:
        cached = _BIOR2R_TABLE_CACHE.get(cache_key)
        if cached is not None and cached[0] is luts:
            return (
                cached[1],
                cached[2],
                act_indices,
                defer_eff,
                s_out,
                extra_bits,
            )

    luts_j = to_jax(luts, device=dev, dtype=DATATYPE)
    if luts_j.ndim == 2:
        luts_k = luts_j[None, :, :]
    else:
        luts_k = luts_j
    c0_all, act_tbls = _scale_bior2r_tables_jit(
        luts_k, jd, bias_i, extra_bits, act_indices, rs_i
    )
    if use_cache:
        if len(_BIOR2R_TABLE_CACHE) >= 64:
            _BIOR2R_TABLE_CACHE.clear()
        _BIOR2R_TABLE_CACHE[cache_key] = (luts, c0_all, act_tbls)
    return c0_all, act_tbls, act_indices, defer_eff, s_out, extra_bits


@functools.partial(jax.jit, static_argnames=("j_act", "s_sz"))
def _bior2r_c_hi_jit(c_lut_u, j_act: tuple[int, ...], s_sz: int):
    """Extract concatenated `(n_act * n,)` int64 LUT window indices."""
    mask = jnp.uint64(s_sz - 1)
    if len(j_act) == 1:
        return ((c_lut_u >> jnp.uint64(j_act[0])) & mask).astype(DATATYPE)
    return jnp.concatenate(
        [
            ((c_lut_u >> jnp.uint64(j_k)) & mask).astype(DATATYPE)
            for j_k in j_act
        ],
        axis=0,
    )


def _lut_dot_4_windows(e_share, c_hi, tbls_3d, use_ffi: bool | None = None):
    """Evaluate `m_tables == 4` dot products across `k_wins` windows."""
    if use_ffi is None:
        use_ffi = protocols._lut_dot_ffi_ok(e_share, c_hi, tbls_3d)
    if use_ffi:
        n_rows = int(e_share.shape[0])
        k_wins, m_tables, size = (
            int(tbls_3d.shape[0]),
            int(tbls_3d.shape[1]),
            int(tbls_3d.shape[2]),
        )
        return protocols._lut_dot_cpu_ffi(
            e_share, c_hi, tbls_3d, n_rows, k_wins, m_tables, size
        )
    return jnp.stack(
        protocols._bior_lut_gather_dot_jit(e_share, c_hi, tbls_3d), axis=0
    )


def _slice_e_act_jax(e_all_sh, act_indices: tuple[int, ...], n: int, s_sz: int):
    """Slice active window rows from `(K, n, S)` inside XLA."""
    n_act = len(act_indices)
    if act_indices == tuple(range(int(e_all_sh.shape[0]))):
        return e_all_sh.reshape((n_act * n, s_sz))
    if n_act == 1:
        return e_all_sh[act_indices[0]]
    start = act_indices[0]
    stop = act_indices[-1] + 1
    if act_indices == tuple(range(start, stop)):
        return e_all_sh[start:stop].reshape((n_act * n, s_sz))
    return jnp.concatenate([e_all_sh[k] for k in act_indices], axis=0)


@functools.partial(
    jax.jit,
    static_argnames=(
        "jd",
        "act_indices",
        "zero_ks",
        "s_sz",
        "shift_raw",
        "k_cmp",
        "lays_b",
        "lay_cmp",
        "is_rank0",
        "use_lut_ffi",
        "raw_thr_t",
        "rem_shift",
    ),
)
def _bior2r_r1_all_jit(
    c,
    e_all_sh,
    c0_all,
    act_tbls,
    u_pqr_sh,
    rho_b_shs,
    bb_shs,
    tele_t_sh,
    cmp_rho_sh,
    cmp_blk_sh,
    jd: tuple[int, ...],
    act_indices: tuple[int, ...],
    zero_ks: tuple[int, ...],
    s_sz: int,
    shift_raw: int,
    k_cmp: int,
    lays_b: tuple[sum_kernels.SumLayout, ...],
    lay_cmp: sum_kernels.SumLayout | None,
    is_rank0: bool,
    use_lut_ffi: bool,
    raw_thr_t: tuple[int, ...],
    rem_shift: int = 0,
):
    """Fused Round-1 `step_bior2r` computation across all LUT + cmp windows."""
    n = int(c.shape[0])
    n_act = len(act_indices)
    rs_i = int(rem_shift)
    c_lut = (c + jnp.int64(shift_raw)) if shift_raw != 0 else c
    c_lut_u = jax.lax.bitcast_convert_type(c_lut, jnp.uint64)

    zero_res = []
    if zero_ks:
        c_hi_0 = (c_lut_u & jnp.uint64(s_sz - 1)).astype(DATATYPE)
        if use_lut_ffi:
            for k in zero_ks:
                zero_res.append(
                    protocols._lut_dot_cpu_ffi(
                        e_all_sh[k],
                        c_hi_0,
                        c0_all[k][None, None, :],
                        n,
                        1,
                        1,
                        s_sz,
                    )[0]
                )
        else:
            for k in zero_ks:
                zero_res.append(
                    protocols._lut_gather_dot_jit(
                        e_all_sh[k], c_hi_0, c0_all[k]
                    )
                )

    has_cmp = lay_cmp is not None
    if n_act == 0 and not has_cmp:
        return tuple(zero_res), (), (), None

    wire_segs = []
    a0_list = []
    d0_list = []
    if n_act > 0:
        e_act = _slice_e_act_jax(e_all_sh, act_indices, n, s_sz)
        c_hi_act = _bior2r_c_hi_jit(
            c_lut_u, tuple(jd[k] for k in act_indices), s_sz
        )
        dot4_all = _lut_dot_4_windows(
            e_act, c_hi_act, act_tbls, use_ffi=use_lut_ffi
        ).reshape((4, n_act, n))
        for idx, k in enumerate(act_indices):
            a0_k, dp_k, dq_k, dr_k = _bior2r_r1_prep_jit(
                c_lut, dot4_all[:, idx, :], u_pqr_sh[idx], jd[k], rs_i
            )
            a0_list.append(a0_k)
            if rs_i > 0:
                d0_list.append(dot4_all[1, idx, :])
            wire_segs.extend([dp_k, dq_k, dr_k])
        if rs_i > 0:
            acc_t = tele_t_sh[0]
            for h in range(rs_i):
                bit_h = jax.lax.bitcast_convert_type(
                    -((c_lut_u >> jnp.uint64(h)) & jnp.uint64(1)), DATATYPE
                )
                acc_t = acc_t + (tele_t_sh[1 + h] & bit_h)
            wire_segs.append(acc_t)
        for rho_b, bb_b, lay_b in zip(rho_b_shs, bb_shs, lays_b, strict=True):
            wire_segs.append(
                sum_kernels.sum_masked_sums_wire(
                    c_lut, bb_b, rho_b, lay_b, is_rank0
                )
            )

    if has_cmp:
        offsets = jnp.asarray(raw_thr_t, dtype=DATATYPE)
        wire_segs.append(
            sum_kernels.sum_multi_masked_sums_wire(
                c, offsets, cmp_blk_sh, cmp_rho_sh, lay_cmp, is_rank0
            )
        )

    r2_wire = (
        wire_segs[0]
        if len(wire_segs) == 1
        else jnp.concatenate(wire_segs, axis=0)
    )
    return tuple(zero_res), tuple(a0_list), tuple(d0_list), r2_wire


@functools.partial(
    jax.jit,
    static_argnames=(
        "shape",
        "k_wins",
        "act_indices",
        "zero_ks",
        "lays_b",
        "lay_cmp",
        "k_cmp",
        "is_rank0",
        "raw_thr_t",
        "rem_shift",
    ),
)
def _bior2r_r2_all_jit(
    c,
    gathered_t: tuple,
    zero_res: tuple,
    a0_tuple: tuple,
    d0_tuple: tuple,
    u_pqr_sh,
    bb_shs: tuple,
    cmp_blk_sh,
    shape: tuple[int, ...],
    k_wins: int,
    act_indices: tuple[int, ...],
    zero_ks: tuple[int, ...],
    lays_b: tuple[sum_kernels.SumLayout, ...],
    lay_cmp: sum_kernels.SumLayout | None,
    k_cmp: int,
    is_rank0: bool,
    raw_thr_t: tuple[int, ...],
    rem_shift: int = 0,
):
    """Fused Round-2 `step_bior2r` unpack + finish over all LUT/cmp windows."""
    n = int(c.shape[0])
    n_act = len(act_indices)
    rs_i = int(rem_shift)
    has_tele = rs_i > 0 and n_act > 0
    n_arith_segs = 3 * n_act + (1 if has_tele else 0)
    seg_pos = n_arith_segs * n
    opened_arith = (
        _sum_gathered_segs_jit(
            tuple(p_arr[:seg_pos] for p_arr in gathered_t),
            n_arith_segs,
            n,
        )
        if n_act > 0
        else None
    )
    opened_pqr = (
        opened_arith[: 3 * n_act].reshape((n_act, 3, n)) if n_act > 0 else None
    )
    d_t = opened_arith[3 * n_act] if has_tele else None

    win_results: list = [None] * k_wins
    for z_idx, k in enumerate(zero_ks):
        win_results[k] = zero_res[z_idx]
    for idx, (k, lay_b, bb_b) in enumerate(
        zip(act_indices, lays_b, bb_shs, strict=True)
    ):
        wb = (n * sum(lay_b.l_ks) + 63) // 64
        sb = unpack_summed_mod_from_packed(
            tuple(p_arr[seg_pos : seg_pos + wb] for p_arr in gathered_t),
            0,
            (n,),
            lay_b.l_ks,
        )
        seg_pos += wb
        if has_tele:
            win_results[k] = _bior2r_finish_win_rem_jit(
                a0_tuple[idx],
                d0_tuple[idx],
                opened_pqr[idx, 0],
                opened_pqr[idx, 1],
                opened_pqr[idx, 2],
                d_t,
                u_pqr_sh[idx, 2],
                sb,
                bb_b,
                lay_b,
                is_rank0,
                sum_kernels._step_eval_chunk(),
            )
        else:
            win_results[k] = _bior2r_finish_win(
                a0_tuple[idx],
                opened_pqr[idx, 0],
                opened_pqr[idx, 1],
                opened_pqr[idx, 2],
                sb,
                bb_b,
                lay_b,
                is_rank0,
            )

    ys_sh = (
        win_results[0].reshape(shape)
        if k_wins == 1
        else jnp.stack([w.reshape(shape) for w in win_results], axis=0)
    )
    if lay_cmp is not None:
        wc = (k_cmp * n * sum(lay_cmp.l_ks) + 63) // 64
        s_cmp = unpack_summed_mod_from_packed(
            tuple(p_arr[seg_pos : seg_pos + wc] for p_arr in gathered_t),
            0,
            (k_cmp, n),
            lay_cmp.l_ks,
        )
        offsets = jnp.asarray(raw_thr_t, dtype=DATATYPE)
        lt_sh = sum_kernels.sum_multi_output_shares_from_offsets(
            c, offsets, s_cmp, cmp_blk_sh, lay_cmp, is_rank0
        )
        return ys_sh, lt_sh.reshape((k_cmp,) + shape)
    return ys_sh, None


@functools.partial(jax.jit, static_argnames=("j_k", "rem_shift"))
def _bior2r_r1_prep_jit(c_lut, dot4, u_pqr_k, j_k: int, rem_shift: int = 0):
    """Compute `(A0, dP_sh, dQ_sh, dR_sh)` for one active window."""
    c_u = jax.lax.bitcast_convert_type(c_lut, jnp.uint64)
    if rem_shift > 0:
        j_base = j_k - rem_shift
        c_lo = (
            (c_u & jnp.uint64((1 << j_k) - 1)) >> jnp.uint64(rem_shift)
        ).astype(DATATYPE)
        step_lo = jnp.int64(1 << j_base)
    else:
        c_lo = (c_u & jnp.uint64((1 << j_k) - 1)).astype(DATATYPE)
        step_lo = jnp.int64(1 << j_k)
    c0_v, d0_v, c1_v, d1_v = dot4[0], dot4[1], dot4[2], dot4[3]
    a0 = c0_v + c_lo * d0_v
    a1 = c1_v + (c_lo + step_lo) * d1_v
    return (
        a0,
        d0_v - u_pqr_k[0],
        (a1 - a0) - u_pqr_k[1],
        (d1_v - d0_v) - u_pqr_k[2],
    )


@functools.partial(jax.jit, static_argnames=("n_segs", "n"))
def _sum_gathered_segs_jit(parts, n_segs: int, n: int):
    """Sum gathered peer segments and reshape into `(n_segs, n)`."""
    acc = parts[0]
    for p in parts[1:]:
        acc = acc + p
    return acc.reshape((n_segs, n))


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _bior2r_finish_win_jit(
    a0,
    d_p,
    d_q,
    d_r,
    s_borrow,
    borrow_blk,
    lay: sum_kernels.SumLayout,
    is_rank0: bool,
    chunk_size: int = 0,
):
    """Assemble Round-2 share `A0 - dP*r_lo - uPr + dQ*b - dR*(b*r_lo) + bv`."""
    n = a0.shape[0]
    cdf_w = lay.cdf_words
    lw = lay.lut_words
    cols = 3 * lw + 3
    sub_all = borrow_blk[cdf_w : cdf_w + cols]
    m_blocks = len(lay.l_ks)
    one_r0 = jnp.int64(1) if is_rank0 else jnp.int64(0)

    def _one(a0_b, dp_b, dq_b, dr_b, s_b, sub):
        r_lo = sub[3 * lw]
        v = sub[3 * lw + 1]
        u_pr = sub[3 * lw + 2]
        one_vec = jnp.full((a0_b.shape[0],), one_r0, dtype=DATATYPE)
        z_coeffs = jnp.stack([one_vec, r_lo, v], axis=0)
        vals = sum_kernels._eval_lut_sum_batched(s_b, sub, lay, 0, z_coeffs)
        return (
            a0_b
            - dp_b * r_lo
            - u_pr
            + dq_b * vals[0]
            - dr_b * vals[1]
            + vals[2]
        )

    if chunk_size <= 0 or n <= chunk_size:
        return _one(a0, d_p, d_q, d_r, s_borrow, sub_all)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        a0[:n_main].reshape((n_full, chunk_size)),
        d_p[:n_main].reshape((n_full, chunk_size)),
        d_q[:n_main].reshape((n_full, chunk_size)),
        d_r[:n_main].reshape((n_full, chunk_size)),
        s_borrow[:, :n_main]
        .reshape((m_blocks, n_full, chunk_size))
        .swapaxes(0, 1),
        sub_all[:, :n_main].reshape((cols, n_full, chunk_size)).swapaxes(0, 1),
    )
    _, ys = jax.lax.scan(lambda _, it: (None, _one(*it)), None, xs)
    out = ys.reshape((n_main,))
    if tail > 0:
        res = _one(
            a0[n_main:],
            d_p[n_main:],
            d_q[n_main:],
            d_r[n_main:],
            s_borrow[:, n_main:],
            sub_all[:, n_main:],
        )
        out = jnp.concatenate([out, res], axis=0)
    return out


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _bior2r_finish_win_ffi(
    a0,
    d_p,
    d_q,
    d_r,
    s_borrow,
    borrow_blk,
    lay: sum_kernels.SumLayout,
    is_rank0: bool,
):
    """Assemble Round-2 `step_bior2r` share via C/OpenMP XLA CPU FFI."""
    n = a0.shape[0]
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_bior2r_finish",
        jax.ShapeDtypeStruct((n,), DATATYPE),
        vmap_method="sequential",
    )(a0, d_p, d_q, d_r, s_borrow, borrow_blk, jnp.int64(is_rank0), meta)


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _bior2r_finish_win_rem_jit(
    a0,
    d0,
    d_p,
    d_q,
    d_r,
    d_t,
    u_r,
    s_borrow,
    borrow_blk,
    lay: sum_kernels.SumLayout,
    is_rank0: bool,
    chunk_size: int = 0,
):
    """Assemble Round-2 share with `d_t` low-bit `step_tele` masking."""
    n = a0.shape[0]
    cdf_w = lay.cdf_words
    lw = lay.lut_words
    cols = 4 * lw + 3
    sub_all = borrow_blk[cdf_w : cdf_w + cols]
    m_blocks = len(lay.l_ks)
    one_r0 = jnp.int64(1) if is_rank0 else jnp.int64(0)

    def _one(a0_b, d0_b, dp_b, dq_b, dr_b, dt_b, ur_b, s_b, sub):
        r_eff = sub[4 * lw]
        v = sub[4 * lw + 1]
        u_pr = sub[4 * lw + 2]
        one_vec = jnp.full((a0_b.shape[0],), one_r0, dtype=DATATYPE)
        z_coeffs = jnp.stack([one_vec, r_eff, v, ur_b], axis=0)
        vals = sum_kernels._eval_lut_sum_batched(s_b, sub, lay, 0, z_coeffs)
        return (
            a0_b
            - dt_b * d0_b
            - dp_b * r_eff
            - u_pr
            + (dq_b - dt_b * dr_b) * vals[0]
            - dr_b * vals[1]
            + vals[2]
            - dt_b * vals[3]
        )

    if chunk_size <= 0 or n <= chunk_size:
        return _one(a0, d0, d_p, d_q, d_r, d_t, u_r, s_borrow, sub_all)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        a0[:n_main].reshape((n_full, chunk_size)),
        d0[:n_main].reshape((n_full, chunk_size)),
        d_p[:n_main].reshape((n_full, chunk_size)),
        d_q[:n_main].reshape((n_full, chunk_size)),
        d_r[:n_main].reshape((n_full, chunk_size)),
        d_t[:n_main].reshape((n_full, chunk_size)),
        u_r[:n_main].reshape((n_full, chunk_size)),
        s_borrow[:, :n_main]
        .reshape((m_blocks, n_full, chunk_size))
        .swapaxes(0, 1),
        sub_all[:, :n_main].reshape((cols, n_full, chunk_size)).swapaxes(0, 1),
    )
    _, ys = jax.lax.scan(lambda _, it: (None, _one(*it)), None, xs)
    out = ys.reshape((n_main,))
    if tail > 0:
        res = _one(
            a0[n_main:],
            d0[n_main:],
            d_p[n_main:],
            d_q[n_main:],
            d_r[n_main:],
            d_t[n_main:],
            u_r[n_main:],
            s_borrow[:, n_main:],
            sub_all[:, n_main:],
        )
        out = jnp.concatenate([out, res], axis=0)
    return out


def _bior2r_finish_win(
    a0,
    d_p,
    d_q,
    d_r,
    s_borrow,
    borrow_blk,
    lay: sum_kernels.SumLayout,
    is_rank0: bool,
):
    """Dispatch `step_bior2r` Round-2 assembly to C/OpenMP FFI or JAX JIT."""
    if a0.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if sum_kernels._step_sum_ffi_ok(lay):
        return _bior2r_finish_win_ffi(
            a0, d_p, d_q, d_r, s_borrow, borrow_blk, lay, is_rank0
        )
    return _bior2r_finish_win_jit(
        a0,
        d_p,
        d_q,
        d_r,
        s_borrow,
        borrow_blk,
        lay,
        is_rank0,
        sum_kernels._step_eval_chunk(),
    )


def step_bior2r_gen(
    x,
    luts,
    truncation: int,
    *,
    shift_raw: int = 0,
    scales: tuple[int, ...] | None = None,
    cmp_thresholds=None,
    cmp_nbits=None,
    s_out_cap: int | None = None,
    rem_shift: int = 0,
):
    """Round generator: 2-round NO-F Step first-order LUT (+ lt_multi)."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    shape = x.size()
    n = int(x.nelement())
    f = int(cfg.encoder.precision_bits)
    t_i = int(truncation)
    rs_i = int(rem_shift)
    extra_p = max(0, int(x.precision) - f)
    if scales is None:
        jd = (t_i + extra_p,)
        single_win = True
    else:
        jd = tuple(t_i + extra_p - int(e) for e in scales)
        single_win = False
    k_wins = len(jd)
    s_sz = int(luts.shape[-1])
    b_s = s_sz.bit_length() - 1
    c0_all, act_tbls, act_indices, defer_eff, s_out, extra_bits = (
        _get_bior2r_tables(
            x,
            luts,
            t_i,
            jd,
            s_out_cap=s_out_cap,
            extra_p=extra_p,
            rem_shift=rs_i,
        )
    )
    n_act = len(act_indices)
    out_shape = shape if single_win else (k_wins,) + shape
    win_prec = f + extra_bits

    has_cmp = cmp_thresholds is not None and len(cmp_thresholds) > 0
    k_cmp = len(cmp_thresholds) if has_cmp else 0
    if has_cmp:
        ringprobe.record("cmp", x.share)
        cmp_cap = 62 if rs_i > 0 else int(getattr(cfg.mpc, "cmp_bits", 48))
        c_nb = cmp_cap if cmp_nbits is None else min(cmp_cap, int(cmp_nbits))
        raw_thr = [
            int(round(float(t) * float(1 << int(x.precision))))
            for t in cmp_thresholds
        ]
    else:
        c_nb = 0
        raw_thr = []

    if n == 0:
        ys_z = Array.from_shares(
            to_jax(
                jnp.zeros(out_shape, dtype=DATATYPE),
                device=x.device,
                dtype=DATATYPE,
            ),
            precision=f if not defer_eff else win_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if cmp_thresholds is None:
            return ys_z
        lt_z = Array.from_shares(
            to_jax(
                jnp.zeros((k_cmp,) + shape, dtype=DATATYPE),
                device=x.device,
                dtype=DATATYPE,
            ),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return ys_z, lt_z

    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    dealer = get_dealer()
    dlr_out = dealer.generate_step_bior2r(
        n,
        jd,
        s_sz,
        cmp_nbits=c_nb,
        k_cmp=k_cmp,
        chunk_bits=chunk_bits,
        device=x.device,
        rem_shift=rs_i,
    )
    if rs_i > 0:
        r, e_all, u_pqr_all, rho_b_list, bb_list, cmp_rho, cmp_blk, tele_t = (
            dlr_out
        )
    else:
        r, e_all, u_pqr_all, rho_b_list, bb_list, cmp_rho, cmp_blk = dlr_out
        tele_t = None
    open_bits = min(64, max([c_nb] + [j_k + b_s for j_k in jd]))
    k_lut_b = 4 if rs_i > 0 else 3
    base_w_b = 7 if rs_i > 0 else 6
    lays_b = [
        sum_kernels.resolve_sum_layout_custom(
            jd[k],
            "ars",
            k_masks=1,
            k_lut=k_lut_b,
            base_words=base_w_b,
            chunk_bits=chunk_bits,
        )
        for k in act_indices
    ]
    lay_cmp = (
        sum_kernels.resolve_sum_layout(
            c_nb, chunk_bits, kind="ltz", mode=f"multi_{k_cmp}"
        )
        if has_cmp
        else None
    )
    need_r2 = n_act > 0 or has_cmp

    if is_symbolic_mode():
        yield step_comparisons._open_masked_c_symbolic(
            n, open_bits, needs_full_ring=False, async_op=True
        )
        if need_r2:
            r2_words = 3 * n_act * n
            if rs_i > 0 and n_act > 0:
                r2_words += n
            for lay_b in lays_b:
                r2_words += (n * sum(lay_b.l_ks) + 63) // 64
            if lay_cmp is not None:
                r2_words += (k_cmp * n * sum(lay_cmp.l_ks) + 63) // 64
            yield comm.get().all_gather(
                _MetaShare((r2_words,), np.int64), async_op=True
            )
        ys_arr = Array.from_shares(
            _MetaShare(out_shape, np.int64),
            precision=win_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if not defer_eff and n_act > 0 and t_i > 0:
            ys_arr = yield from protocols._to_base_precision_gen(ys_arr)
        if cmp_thresholds is None:
            return ys_arr
        lt_arr = Array.from_shares(
            _MetaShare((k_cmp,) + shape, np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return ys_arr, lt_arr

    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = yield step_comparisons._open_masked_c(
        x_flat, r.share, open_bits, needs_full_ring=False, async_op=True
    )
    sh_raw = int(shift_raw)
    zero_ks = tuple(k for k in range(k_wins) if jd[k] == 0)
    lays_bt = tuple(lays_b)
    raw_thr_t = tuple(int(v) for v in raw_thr)
    use_lut_ffi = protocols._lut_dot_ffi_ok(
        e_all.share, c, c0_all, act_tbls
    ) and not isinstance(x.device, jax.sharding.NamedSharding)

    zero_res, a0_tuple, d0_tuple, r2_wire = _bior2r_r1_all_jit(
        c,
        e_all.share,
        c0_all,
        act_tbls,
        u_pqr_all.share,
        tuple(rb.share for rb in rho_b_list),
        tuple(bb.share for bb in bb_list),
        tele_t.share if rs_i > 0 else None,
        cmp_rho.share if has_cmp else None,
        cmp_blk.share if has_cmp else None,
        jd,
        act_indices,
        zero_ks,
        s_sz,
        sh_raw,
        k_cmp,
        lays_bt,
        lay_cmp,
        is_rank0,
        use_lut_ffi,
        raw_thr_t,
        rs_i,
    )

    if need_r2:
        gathered = yield comm.get().all_gather(r2_wire, async_op=True)
        ys_sh, lt_sh = _bior2r_r2_all_jit(
            c,
            tuple(gathered),
            zero_res,
            a0_tuple,
            d0_tuple,
            u_pqr_all.share,
            tuple(bb.share for bb in bb_list),
            cmp_blk.share if has_cmp else None,
            shape,
            k_wins,
            act_indices,
            zero_ks,
            lays_bt,
            lay_cmp,
            k_cmp,
            is_rank0,
            raw_thr_t,
            rs_i,
        )
        lt_arr = (
            Array.from_shares(
                lt_sh,
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            if has_cmp
            else None
        )
    else:
        ys_sh = (
            zero_res[0].reshape(shape)
            if single_win
            else jnp.stack([w.reshape(shape) for w in zero_res], axis=0)
        )
        lt_arr = None
    ys_arr = Array.from_shares(
        ys_sh,
        precision=win_prec,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if not defer_eff and n_act > 0 and t_i > 0:
        ys_arr = yield from protocols._to_base_precision_gen(ys_arr)
    if cmp_thresholds is None:
        return ys_arr
    if lt_arr is None:
        lt_arr = Array.from_shares(
            to_jax(
                jnp.zeros((0,) + shape, dtype=DATATYPE),
                device=x.device,
                dtype=DATATYPE,
            ),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    return ys_arr, lt_arr


def step_bior2r(
    x,
    luts,
    truncation: int,
    *,
    shift_raw: int = 0,
    scales: tuple[int, ...] | None = None,
    cmp_thresholds=None,
    cmp_nbits=None,
    s_out_cap: int | None = None,
    rem_shift: int = 0,
):
    """Evaluate 2-round NO-F Step first-order LUT (+ optional `lt_multi`)."""
    from prix.communicator.lockstep import drive

    return drive(
        step_bior2r_gen(
            x,
            luts,
            truncation,
            shift_raw=shift_raw,
            scales=scales,
            cmp_thresholds=cmp_thresholds,
            cmp_nbits=cmp_nbits,
            s_out_cap=s_out_cap,
            rem_shift=rem_shift,
        )
    )


def _erf_np(x):
    if _scipy_erf is not None:
        return _scipy_erf(x)
    return np.vectorize(math.erf, otypes=[np.float64])(x)


def _sigmoid_np(x):
    xc = np.clip(x, -500.0, 500.0)
    return np.where(
        xc >= 0.0,
        1.0 / (1.0 + np.exp(-xc)),
        np.exp(xc) / (1.0 + np.exp(xc)),
    )


_Y0_REF_FNS = {
    "gelu": lambda x: 0.5 * x * (1.0 + _erf_np(x / math.sqrt(2.0))),
    "silu": lambda x: x * _sigmoid_np(x),
    "sigmoid": _sigmoid_np,
    "tanh": np.tanh,
    "erf": _erf_np,
    "nexp": lambda x: np.exp(-np.clip(x, -64.0, 500.0)),
}


def _centered_y0_table(
    fn_name: str,
    width: float,
    lut_size: int,
    j_bits: int,
    f: int,
    s_work: int,
    one_sided: bool,
    device,
):
    """Fit centered optimal-tangent `(a_int, b_int)` table of shape `(2, S)`."""
    dev = replicated_device(device)
    s_sz = int(lut_size)
    j_i = int(j_bits)
    f_i = int(f)
    sw = int(s_work)
    w_f = float(width)
    os_b = bool(one_sided)
    cache_key = (fn_name, w_f, s_sz, j_i, f_i, sw, os_b, dev)
    cached = _Y0_TABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    fn = _Y0_REF_FNS[fn_name]
    h = float(1 << j_i) / float(1 << f_i)
    x_m = (0.0 if os_b else -w_f) + np.arange(s_sz, dtype=np.float64) * h
    xi, wi = np.polynomial.legendre.leggauss(8)
    u_neg = 0.5 * h * (xi - 1.0)
    w_neg = (1.0 + u_neg / h) * (0.5 * h * wi)
    u_pos = 0.5 * h * (xi + 1.0)
    w_pos = (1.0 - u_pos / h) * (0.5 * h * wi)
    u_both = np.concatenate([u_neg, u_pos])
    w_both = np.concatenate([w_neg, w_pos])

    weights = np.broadcast_to(w_both, (s_sz, 16)).copy()
    weights[0, :8] = 0.0
    weights[-1, 8:] = 0.0

    f_vals = fn(x_m[:, None] + u_both[None, :])
    w0 = weights.sum(axis=1)
    w1 = (weights * u_both[None, :]).sum(axis=1)
    w2 = (weights * (u_both[None, :] ** 2)).sum(axis=1)
    y0 = (weights * f_vals).sum(axis=1)
    y1 = (weights * u_both[None, :] * f_vals).sum(axis=1)
    det = w0 * w2 - w1 * w1
    a_m = (w2 * y0 - w1 * y1) / det
    b_m = (w0 * y1 - w1 * y0) / det

    a_int = np.rint(a_m * float(1 << (f_i + sw))).astype(np.int64)
    b_int = np.rint(b_m * float(1 << sw)).astype(np.int64)
    tbl = jax.device_put(
        jnp.asarray(np.stack([a_int, b_int], axis=0), dtype=DATATYPE), dev
    )
    if len(_Y0_TABLE_CACHE) >= 64:
        _Y0_TABLE_CACHE.clear()
    _Y0_TABLE_CACHE[cache_key] = tbl
    return tbl


def _y0_cmp_nbits(width: float, f: int, one_sided: bool) -> int:
    cmp_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    gb = getattr(cfg.mpc, "gate_input_bits", None)
    c_nb = min(cmp_bits, int(gb) + int(f) + 2) if gb is not None else cmp_bits
    if one_sided:
        w_bits = int(math.ceil(math.log2(max(2.0, float(width)))))
        c_nb = min(cmp_bits, max(c_nb, w_bits + int(f) + 2))
    return c_nb


def step_y0_gate_active(
    x,
    fn_name: str,
    lut_size: int,
    truncation: int,
    *,
    width: float,
    one_sided: bool = False,
) -> bool:
    """Return True if step_prob 2-round Y0 gate may evaluate `x`.

    Strictly gated on `encoder.truncation == "prob"` (Curl's cutoff-revealing
    functionality) and NEVER active under `step_ars*` / `sigma_ars*`.
    """
    import prix
    from prix import comparisons
    from prix.protocol_registry import get_comparison

    if cfg.encoder.truncation != "prob" or cfg.encoder.lut_indexing != "exact":
        return False
    if (
        comparisons.active_backend() != "step_sum"
        or get_comparison("step_sum") is not None
    ):
        return False
    if fn_name not in _Y0_REF_FNS:
        return False
    if prix.is_grad_enabled() and x.requires_grad:
        return False
    s_sz = int(lut_size)
    if s_sz < 2 or (s_sz & (s_sz - 1)) != 0:
        return False
    j_i = int(truncation)
    f = int(cfg.encoder.precision_bits)
    if f <= 0 or j_i <= 0 or j_i > min(40, f - 2):
        return False
    s_in = int(x.precision) - f
    if s_in < 0:
        return False
    c_nb = _y0_cmp_nbits(width, f, one_sided)
    b_s = s_sz.bit_length() - 1
    if s_in > 0:
        if s_in > f or c_nb > 62 - s_in or j_i + b_s > 62 - s_in:
            return False
    return True


def step_y0_accepts_precision(
    fn_name: str,
    x_prec: int,
    f: int,
    fcfg,
    method: str,
    *,
    requires_grad: bool = False,
) -> bool:
    """Return True if step_y0_gate can directly read a deferred `>f` input."""
    import prix
    from prix import comparisons
    from prix.approximations.dispatch import _lut_size_bits
    from prix.protocol_registry import get_comparison

    if prix.is_grad_enabled() and requires_grad:
        return False

    if cfg.encoder.truncation != "prob" or cfg.encoder.lut_indexing != "exact":
        return False
    if (
        comparisons.active_backend() != "step_sum"
        or get_comparison("step_sum") is not None
    ):
        return False
    if method not in ("bior", "spline_lut") or fn_name not in (
        "gelu",
        "silu",
        "sigmoid",
        "tanh",
        "erf",
    ):
        return False
    s_in = int(x_prec) - int(f)
    if s_in <= 0 or s_in > int(f):
        return False
    if fn_name == "sigmoid":
        max_bits = int(fcfg.sigmoid_lut_max_bits)
    elif fn_name == "tanh":
        max_bits = int(fcfg.tanh_lut_max_bits)
    else:
        max_bits = int(fcfg.lut_max_bits)
    size_bits = _lut_size_bits(fcfg, method)
    j_i = max_bits + int(f) - size_bits
    if int(f) <= 0 or j_i <= 0 or j_i > min(40, int(f) - 2):
        return False
    c_nb = _y0_cmp_nbits(float(1 << max_bits), int(f), False)
    return c_nb <= 62 - s_in and j_i + size_bits + 1 <= 62 - s_in


@functools.partial(jax.jit, static_argnames=("s_in", "is_rank0"))
def _y0_trunc_post_reveal_jit(
    c_open, r_sh, b_wrap_sh, s_in: int, is_rank0: bool
):
    """Extract `c_f` and `x_f_sh` from Round-1 `c_open` when `s_in > 0`."""
    c_p_u = jax.lax.bitcast_convert_type(c_open, jnp.uint64) >> jnp.uint64(1)
    body = (c_p_u & jnp.uint64((1 << 62) - 1)) >> jnp.uint64(s_in)
    c_f = body.astype(DATATYPE) - jnp.int64(1 << (62 - s_in - 1))
    x_f_sh = protocols._prob_trunc_post_reveal(
        c_open, r_sh, b_wrap_sh, 62, s_in, is_rank0
    )
    return c_f, x_f_sh


@functools.partial(jax.jit, static_argnames=("j_i", "s_sz", "shift_raw"))
def _y0_r1_indices_jit(c_f, j_i: int, s_sz: int, shift_raw: int):
    c_lut = (c_f + jnp.int64(shift_raw)) if shift_raw != 0 else c_f
    c_lut_u = jax.lax.bitcast_convert_type(c_lut, jnp.uint64)
    c_lo = (c_lut_u & jnp.uint64((1 << j_i) - 1)).astype(DATATYPE)
    c_hi = ((c_lut_u >> jnp.uint64(j_i)) & jnp.uint64(s_sz - 1)).astype(
        DATATYPE
    )
    return c_lo, c_hi


@functools.partial(jax.jit, static_argnames=("with_x_mask", "s_work"))
def _y0_r2_prep_jit(
    a_raw, b_val, c_lo, u_mask_sh, x_f_sh, with_x_mask: bool, s_work: int
):
    a_val = a_raw + c_lo * b_val
    d_a = a_val - u_mask_sh[0]
    d_b = b_val - u_mask_sh[1]
    if with_x_mask:
        x_sh = (x_f_sh << jnp.int64(s_work)) if s_work > 0 else x_f_sh
        return x_sh, [d_a, d_b, x_sh - u_mask_sh[2]]
    return x_f_sh, [d_a, d_b]


def _eval_scaled_ltz(p_t, s_t, cmp_blk, lay_cmp, off_t: int, alpha_sh, aq_sh):
    """Evaluate `[x < T_t] * alpha` from `s_t` and dealer scaled-LUT rows."""
    ac = alpha_sh - 2 * aq_sh
    z_terms = [jnp.int64(dk) * ac for dk in lay_cmp.d_ks]
    qb = aq_sh + sum_kernels._eval_lut_sum(
        s_t, cmp_blk, lay_cmp, off_t, z_terms
    )
    return p_t * alpha_sh + (1 - 2 * p_t) * qb


def _eval_scaled_ltz_batched(
    p_t, s_t, cmp_blk, lay_cmp, off_t: int, alphas, aqs
):
    """Batched `[x < T_t] * alpha` over `B` scales sharing selector `s_t`."""
    coeffs = alphas - 2 * aqs
    qb = aqs + sum_kernels._eval_lut_sum_batched(
        s_t, cmp_blk, lay_cmp, off_t, coeffs
    )
    return p_t[None, :] * alphas + (1 - 2 * p_t[None, :]) * qb


@functools.partial(
    jax.jit,
    static_argnames=(
        "lay_cmp",
        "is_rank0",
        "one_sided",
        "with_x_mask",
        "left_neg_one",
        "out_prec",
        "chunk_size",
    ),
)
def _y0_finish_jit(
    c_f,
    offsets,
    d_a,
    d_b,
    d_x,
    x_sh,
    s_cmp,
    cmp_blk,
    lay_cmp: sum_kernels.SumLayout,
    is_rank0: bool,
    one_sided: bool,
    with_x_mask: bool,
    left_neg_one: bool,
    out_prec: int,
    chunk_size: int = 0,
):
    n = c_f.shape[0]
    cdf_w = lay_cmp.cdf_words
    lw = lay_cmp.lut_words
    k_c = 1 if one_sided else 2
    n_sc = 7 if with_x_mask else 5
    cols = n_sc + 3 * k_c * lw
    sub_all = cmp_blk[cdf_w : cdf_w + cols]
    m_blocks = len(lay_cmp.l_ks)
    one_r0 = jnp.int64(1) if is_rank0 else jnp.int64(0)
    nb_sh = jnp.uint64(lay_cmp.nbits - 1)

    def _one(cf_b, da_b, db_b, dx_b, x_b, s_b, sub):
        q = sub[0]
        r_lo = sub[1]
        rq = sub[2]
        v0 = sub[3]
        vq0 = sub[4]
        if with_x_mask:
            v1 = sub[5]
            vq1 = sub[6]
            l_base = 7
        else:
            v1 = v0
            vq1 = vq0
            l_base = 5
        one_vec = jnp.full((cf_b.shape[0],), one_r0, dtype=DATATYPE)

        def _one_thr(t: int):
            c_t = cf_b - offsets[t]
            p_t = (
                (jax.lax.bitcast_convert_type(c_t, jnp.uint64) >> nb_sh)
                & jnp.uint64(1)
            ).astype(DATATYPE)
            vt, vqt = (v1, vq1) if (with_x_mask and t == 1) else (v0, vq0)
            alphas = jnp.stack([one_vec, r_lo, vt], axis=0)
            aqs = jnp.stack([q, rq, vqt], axis=0)
            vals = _eval_scaled_ltz_batched(
                p_t, s_b[t], sub, lay_cmp, l_base + 3 * t * lw, alphas, aqs
            )
            return vals[0], vals[1], vals[2]

        z0, rz0, vz0 = _one_thr(0)
        if one_sided:
            return da_b * z0 - db_b * rz0 + vz0
        z1, rz1, vz1 = _one_thr(1)
        if with_x_mask:
            return (
                x_b
                + da_b * (z1 - z0)
                - dx_b * z1
                - db_b * (rz1 - rz0)
                + vz1
                - vz0
            )
        tail = one_r0 - z1 - (z0 if left_neg_one else jnp.int64(0))
        return (
            da_b * (z1 - z0)
            - db_b * (rz1 - rz0)
            + vz1
            - vz0
            + (tail << jnp.int64(out_prec))
        )

    if chunk_size <= 0 or n <= chunk_size:
        return _one(c_f, d_a, d_b, d_x, x_sh, s_cmp, sub_all)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        c_f[:n_main].reshape((n_full, chunk_size)),
        d_a[:n_main].reshape((n_full, chunk_size)),
        d_b[:n_main].reshape((n_full, chunk_size)),
        d_x[:n_main].reshape((n_full, chunk_size)) if with_x_mask else None,
        x_sh[:n_main].reshape((n_full, chunk_size)) if with_x_mask else None,
        jnp.moveaxis(
            s_cmp[:, :, :n_main].reshape((k_c, m_blocks, n_full, chunk_size)),
            2,
            0,
        ),
        sub_all[:, :n_main].reshape((cols, n_full, chunk_size)).swapaxes(0, 1),
    )
    _, ys = jax.lax.scan(lambda _, it: (None, _one(*it)), None, xs)
    out = ys.reshape((n_main,))
    if tail > 0:
        res = _one(
            c_f[n_main:],
            d_a[n_main:],
            d_b[n_main:],
            d_x[n_main:] if with_x_mask else None,
            x_sh[n_main:] if with_x_mask else None,
            s_cmp[:, :, n_main:],
            sub_all[:, n_main:],
        )
        out = jnp.concatenate([out, res], axis=0)
    return out


@functools.partial(
    jax.jit,
    static_argnames=(
        "lay_cmp",
        "is_rank0",
        "one_sided",
        "with_x_mask",
        "left_neg_one",
        "out_prec",
    ),
)
def _y0_finish_ffi(
    c_f,
    offsets,
    d_a,
    d_b,
    d_x,
    x_sh,
    s_cmp,
    cmp_blk,
    lay_cmp: sum_kernels.SumLayout,
    is_rank0: bool,
    one_sided: bool,
    with_x_mask: bool,
    left_neg_one: bool,
    out_prec: int,
):
    """Assemble `step_y0_gate` Round-2 output share via C/OpenMP FFI."""
    n = c_f.shape[0]
    flags = jnp.asarray(
        [
            int(is_rank0),
            int(one_sided),
            int(with_x_mask),
            int(left_neg_one),
            int(out_prec),
        ],
        dtype=DATATYPE,
    )
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay_cmp))
    return jax.ffi.ffi_call(
        "prix_step_y0_finish",
        jax.ShapeDtypeStruct((n,), DATATYPE),
        vmap_method="sequential",
    )(c_f, offsets, d_a, d_b, d_x, x_sh, s_cmp, cmp_blk, flags, meta)


def _y0_finish(
    c_f,
    offsets,
    d_a,
    d_b,
    d_x,
    x_sh,
    s_cmp,
    cmp_blk,
    lay_cmp: sum_kernels.SumLayout,
    is_rank0: bool,
    one_sided: bool,
    with_x_mask: bool,
    left_neg_one: bool,
    out_prec: int,
):
    """Dispatch `step_y0_gate` Round-2 assembly to C/OpenMP FFI or JAX JIT."""
    if c_f.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if sum_kernels._step_sum_ffi_ok(lay_cmp):
        return _y0_finish_ffi(
            c_f,
            offsets,
            d_a,
            d_b,
            d_x,
            x_sh,
            s_cmp,
            cmp_blk,
            lay_cmp,
            is_rank0,
            one_sided,
            with_x_mask,
            left_neg_one,
            out_prec,
        )
    return _y0_finish_jit(
        c_f,
        offsets,
        d_a,
        d_b,
        d_x,
        x_sh,
        s_cmp,
        cmp_blk,
        lay_cmp,
        is_rank0,
        one_sided,
        with_x_mask,
        left_neg_one,
        out_prec,
        sum_kernels._step_eval_chunk(),
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "j_i",
        "s_sz",
        "shift_raw",
        "k_cmp",
        "s_in",
        "with_x_mask",
        "s_work",
        "lay_cmp",
        "is_rank0",
        "use_lut_ffi",
        "raw_thr_t",
    ),
)
def _y0_r1_all_jit(
    c_open_or_cf,
    x_flat_sh,
    r_sh,
    bw_sh,
    e_mat_sh,
    tbl_2xs,
    u_mask_sh,
    cmp_rho_sh,
    cmp_blk_sh,
    j_i: int,
    s_sz: int,
    shift_raw: int,
    k_cmp: int,
    s_in: int,
    with_x_mask: bool,
    s_work: int,
    lay_cmp: sum_kernels.SumLayout,
    is_rank0: bool,
    use_lut_ffi: bool,
    raw_thr_t: tuple[int, ...],
):
    """Fused Round-1 `step_y0_gate` truncation reveal + LUT dot + cmp wire."""
    if s_in == 0:
        c_f, x_f_sh = c_open_or_cf, x_flat_sh
    else:
        c_f, x_f_sh = _y0_trunc_post_reveal_jit(
            c_open_or_cf, r_sh, bw_sh, s_in, is_rank0
        )
    c_lo, c_hi = _y0_r1_indices_jit(c_f, j_i, s_sz, shift_raw)
    if use_lut_ffi:
        two_outs = protocols._lut_dot_cpu_ffi(
            e_mat_sh,
            c_hi,
            tbl_2xs[None, :, :],
            int(e_mat_sh.shape[0]),
            1,
            2,
            s_sz,
        )
        a_raw, b_val = two_outs[0], two_outs[1]
    else:
        a_raw, b_val = protocols._bior_lut_gather_dot_jit(
            e_mat_sh, c_hi, tbl_2xs
        )
    x_sh, u_segs = _y0_r2_prep_jit(
        a_raw, b_val, c_lo, u_mask_sh, x_f_sh, with_x_mask, s_work
    )
    offsets = jnp.asarray(raw_thr_t, dtype=DATATYPE)
    sw_c = sum_kernels.sum_multi_masked_sums_wire(
        c_f, offsets, cmp_blk_sh, cmp_rho_sh, lay_cmp, is_rank0
    )
    return c_f, x_sh, jnp.concatenate(u_segs + [sw_c], axis=0)


@functools.partial(
    jax.jit,
    static_argnames=(
        "shape",
        "n",
        "n_u",
        "k_cmp",
        "lay_cmp",
        "is_rank0",
        "one_sided",
        "with_x_mask",
        "left_neg_one",
        "out_prec",
        "raw_thr_t",
    ),
)
def _y0_r2_all_jit(
    c_f,
    x_sh,
    gathered_t: tuple,
    cmp_blk_sh,
    shape: tuple[int, ...],
    n: int,
    n_u: int,
    k_cmp: int,
    lay_cmp: sum_kernels.SumLayout,
    is_rank0: bool,
    one_sided: bool,
    with_x_mask: bool,
    left_neg_one: bool,
    out_prec: int,
    raw_thr_t: tuple[int, ...],
):
    """Fused Round-2 `step_y0_gate` gather-sum + unpack + finish assembly."""
    seg_pos = n_u * n
    opened_u = _sum_gathered_segs_jit(
        tuple(p[:seg_pos] for p in gathered_t), n_u, n
    )
    d_a = opened_u[0]
    d_b = opened_u[1]
    d_x = opened_u[2] if with_x_mask else c_f
    wc = (k_cmp * n * sum(lay_cmp.l_ks) + 63) // 64
    s_cmp = unpack_summed_mod_from_packed(
        tuple(p[seg_pos : seg_pos + wc] for p in gathered_t),
        0,
        (k_cmp, n),
        lay_cmp.l_ks,
    )
    offsets = jnp.asarray(raw_thr_t, dtype=DATATYPE)
    out_flat = _y0_finish(
        c_f,
        offsets,
        d_a,
        d_b,
        d_x,
        x_sh,
        s_cmp,
        cmp_blk_sh,
        lay_cmp,
        is_rank0,
        one_sided,
        with_x_mask,
        left_neg_one,
        out_prec,
    )
    return out_flat.reshape(shape)


def step_y0_gate_gen(
    x,
    fn_name: str,
    width: float,
    lut_size: int,
    truncation: int,
    *,
    left_tail: str = "zero",
    right_tail: str = "x",
    one_sided: bool = False,
    s_out_cap: int | None = None,
):
    """Round generator: 2-round step_prob optimal-tangent Y0 gate."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.fss.wave import _lut_scale_bits

    shape = x.size()
    n = int(x.nelement())
    f = int(cfg.encoder.precision_bits)
    s_in = max(0, int(x.precision) - f)
    j_i = int(truncation)
    s_sz = int(lut_size)
    b_s = s_sz.bit_length() - 1

    defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
    s_work = _lut_scale_bits(j_i) if defer else min(j_i, 8)
    if defer and s_out_cap is not None:
        s_work = min(s_work, max(0, int(s_out_cap)))
    out_prec = f + s_work
    with_x_mask = (not one_sided) and (left_tail, right_tail) == ("zero", "x")
    k_cmp = 1 if one_sided else 2
    c_nb = _y0_cmp_nbits(width, f, one_sided)

    w_f = float(width)
    if one_sided:
        raw_thr = [
            int(
                round((w_f - (float(1 << j_i) / float(1 << f))) * float(1 << f))
            )
        ]
        shift_raw = 0
    else:
        h = float(1 << j_i) / float(1 << f)
        raw_thr = [
            int(round(-w_f * float(1 << f))),
            int(round((w_f - h) * float(1 << f))),
        ]
        shift_raw = int(round(w_f * float(1 << f)))

    if n == 0:
        return Array.from_shares(
            to_jax(
                jnp.zeros(shape, dtype=DATATYPE),
                device=x.device,
                dtype=DATATYPE,
            ),
            precision=out_prec if defer else f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    dealer = get_dealer()
    r, e_mat, u_mask, cmp_rho, cmp_blk, r_mask, b_wrap = (
        dealer.generate_step_y0_gate(
            n,
            s_sz,
            j_i,
            c_nb,
            k_cmp,
            s_in=s_in,
            with_x_mask=with_x_mask,
            chunk_bits=chunk_bits,
            device=x.device,
        )
    )
    lay_cmp = sum_kernels.resolve_sum_layout_custom(
        c_nb,
        "ltz",
        k_masks=k_cmp,
        k_lut=3 * k_cmp,
        base_words=(9 if with_x_mask else 7),
        chunk_bits=chunk_bits,
    )
    n_u = 3 if with_x_mask else 2
    wc = (k_cmp * n * sum(lay_cmp.l_ks) + 63) // 64
    open_bits = min(64, max(c_nb, j_i + b_s))

    if is_symbolic_mode():
        if s_in == 0:
            yield step_comparisons._open_masked_c_symbolic(
                n, open_bits, needs_full_ring=False, async_op=True
            )
        else:
            yield comm.get().all_reduce(
                _MetaShare((n,), np.int64), op="sum", async_op=True
            )
        yield comm.get().all_gather(
            _MetaShare((n_u * n + wc,), np.int64), async_op=True
        )
        out = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if not defer and s_work > 0:
            out = yield from protocols._trunc_shift_gen(
                out, s_work, out_precision=f
            )
        return out

    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    if s_in == 0:
        ringprobe.record("cmp", x.share)
        c_open = yield step_comparisons._open_masked_c(
            x_flat, r.share, open_bits, needs_full_ring=False, async_op=True
        )
        r_arg = None
        bw_arg = None
    else:
        a_p = (x_flat + jnp.int64(1 << 61)) if is_rank0 else x_flat
        c_open = yield comm.get().all_reduce(
            (a_p + r_mask.share) << jnp.int64(1), op="sum", async_op=True
        )
        r_arg = r.share
        bw_arg = b_wrap.share
        if ringprobe.enabled():
            _, x_f_probe = _y0_trunc_post_reveal_jit(
                c_open, r.share, b_wrap.share, s_in, is_rank0
            )
            ringprobe.record("cmp", x_f_probe.reshape(shape))

    tbl_2xs = _centered_y0_table(
        fn_name, w_f, s_sz, j_i, f, s_work, one_sided, x.device
    )
    raw_thr_t = tuple(int(v) for v in raw_thr)
    use_lut_ffi = protocols._lut_dot_ffi_ok(
        e_mat.share, tbl_2xs, u_mask.share
    ) and not isinstance(x.device, jax.sharding.NamedSharding)
    c_f, x_sh, r2_wire = _y0_r1_all_jit(
        c_open,
        x_flat,
        r_arg,
        bw_arg,
        e_mat.share,
        tbl_2xs,
        u_mask.share,
        cmp_rho.share,
        cmp_blk.share,
        j_i,
        s_sz,
        shift_raw,
        k_cmp,
        s_in,
        with_x_mask,
        s_work,
        lay_cmp,
        is_rank0,
        use_lut_ffi,
        raw_thr_t,
    )
    gathered = yield comm.get().all_gather(r2_wire, async_op=True)
    out_sh = _y0_r2_all_jit(
        c_f,
        x_sh,
        tuple(gathered),
        cmp_blk.share,
        shape,
        n,
        n_u,
        k_cmp,
        lay_cmp,
        is_rank0,
        one_sided,
        with_x_mask,
        left_tail == "neg_one",
        out_prec,
        raw_thr_t,
    )
    out = Array.from_shares(
        out_sh,
        precision=out_prec,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if not defer and s_work > 0:
        out = yield from protocols._trunc_shift_gen(
            out, s_work, out_precision=f
        )
    return out


def step_y0_gate(
    x,
    fn_name: str,
    width: float,
    lut_size: int,
    truncation: int,
    *,
    left_tail: str = "zero",
    right_tail: str = "x",
    one_sided: bool = False,
    s_out_cap: int | None = None,
):
    """2-round step_prob optimal-tangent Y0 gate (also handles `2f` x)."""
    from prix.communicator.lockstep import drive

    return drive(
        step_y0_gate_gen(
            x,
            fn_name,
            width,
            lut_size,
            truncation,
            left_tail=left_tail,
            right_tail=right_tail,
            one_sided=one_sided,
            s_out_cap=s_out_cap,
        )
    )


def step_y0_multi_gate_active(
    x,
    fn_name: str,
    lut_size: int,
    j_depths: tuple[int, ...],
    cmp_nbits: int,
    *,
    k_cmp: int,
    s_in: int | None = None,
) -> bool:
    """Return True if step_prob 2-round multi-window Y0 gate may run on `x`.

    Strictly gated on `encoder.truncation == "prob"` (Curl's cutoff-revealing
    functionality) and NEVER active under `step_ars*` / `sigma_ars*`.
    """
    import prix
    from prix import comparisons
    from prix.protocol_registry import get_comparison

    if cfg.encoder.truncation != "prob" or cfg.encoder.lut_indexing != "exact":
        return False
    if (
        comparisons.active_backend() != "step_sum"
        or get_comparison("step_sum") is not None
    ):
        return False
    if fn_name not in ("inv_sqrt", "reciprocal"):
        return False
    if prix.is_grad_enabled() and x.requires_grad:
        return False
    if int(k_cmp) < 1 or len(j_depths) < 2:
        return False
    s_sz = int(lut_size)
    if s_sz < 2 or (s_sz & (s_sz - 1)) != 0:
        return False
    if any(int(j) < 0 or int(j) > 40 for j in j_depths):
        return False
    f = int(cfg.encoder.precision_bits)
    if f <= 0:
        return False
    s_in_v = max(0, int(x.precision) - f) if s_in is None else int(s_in)
    if s_in_v < 0:
        return False
    b_s = s_sz.bit_length() - 1
    if s_in_v > 0:
        c_nb = int(cmp_nbits)
        if (
            c_nb > 62 - s_in_v
            or max(int(j) for j in j_depths) + b_s > 62 - s_in_v
        ):
            return False
    return True


def _centered_y0_multi_table(
    fn_name: str,
    max_bits: int,
    scales: tuple[int, ...],
    lut_size: int,
    f: int,
    s_work: int,
    out_scale: float,
    at_least_one: bool,
    device,
):
    """Fit centered optimal-tangent `(K, 2, S)` multi-window table."""
    dev = replicated_device(device)
    sc_t = tuple(int(e) for e in scales)
    s_sz = int(lut_size)
    b_s = s_sz.bit_length() - 1
    f_i = int(f)
    sw = int(s_work)
    mb = int(max_bits)
    os_f = float(out_scale)
    alo = bool(at_least_one)
    cache_key = (fn_name, mb, sc_t, s_sz, f_i, sw, os_f, alo, dev)
    cached = _Y0_MULTI_TABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    x_lo_clamp = 1.0 if alo else (2.0 ** (-f_i))
    if fn_name == "inv_sqrt":

        def _ref_fn(z):
            return os_f / np.sqrt(np.maximum(z, x_lo_clamp))

    elif fn_name == "reciprocal":

        def _ref_fn(z):
            val = os_f / np.maximum(z, x_lo_clamp)
            return np.minimum(val, os_f) if alo else val

    else:
        raise ValueError(f"Unsupported multi Y0 function {fn_name!r}")

    xi, wi = np.polynomial.legendre.leggauss(8)
    win_tables = []
    for e_k in sc_t:
        j_k = mb + f_i - b_s - e_k
        d_k = max(0, j_k - 12)
        h_k = float(1 << j_k) / float(1 << f_i)
        x_m = np.arange(s_sz, dtype=np.float64) * h_k
        if j_k == 0:
            a_int = np.rint(_ref_fn(x_m) * float(1 << (f_i + sw))).astype(
                np.int64
            )
            b_int = np.zeros((s_sz,), dtype=np.int64)
        else:
            u_neg = 0.5 * h_k * (xi - 1.0)
            w_neg = (1.0 + u_neg / h_k) * (0.5 * h_k * wi)
            u_pos = 0.5 * h_k * (xi + 1.0)
            w_pos = (1.0 - u_pos / h_k) * (0.5 * h_k * wi)
            u_both = np.concatenate([u_neg, u_pos])
            w_both = np.concatenate([w_neg, w_pos])

            weights = np.broadcast_to(w_both, (s_sz, 16)).copy()
            weights[0, :8] = 0.0
            weights[-1, 8:] = 0.0
            if alo:
                # At the x=1.0 kink of min(1/x, 1), fit only [1.0, 1.0 + h_k]
                # so x=1.0 (e.g., all-masked row sums) suffers no -h/6 sag.
                weights[np.isclose(x_m, 1.0, atol=1e-12), :8] = 0.0

            f_vals = _ref_fn(x_m[:, None] + u_both[None, :])
            w0 = weights.sum(axis=1)
            w1 = (weights * u_both[None, :]).sum(axis=1)
            w2 = (weights * (u_both[None, :] ** 2)).sum(axis=1)
            y0 = (weights * f_vals).sum(axis=1)
            y1 = (weights * u_both[None, :] * f_vals).sum(axis=1)
            det = w0 * w2 - w1 * w1
            a_m = (w2 * y0 - w1 * y1) / det
            b_m = (w0 * y1 - w1 * y0) / det
            a_int = np.rint(a_m * float(1 << (f_i + sw))).astype(np.int64)
            b_int = np.rint(b_m * float(1 << (sw + d_k))).astype(np.int64)
        win_tables.append(np.stack([a_int, b_int], axis=0))

    tbl = jax.device_put(
        jnp.asarray(np.stack(win_tables, axis=0), dtype=DATATYPE), dev
    )
    if len(_Y0_MULTI_TABLE_CACHE) >= 64:
        _Y0_MULTI_TABLE_CACHE.clear()
    _Y0_MULTI_TABLE_CACHE[cache_key] = tbl
    return tbl


@functools.partial(jax.jit, static_argnames=("s_in",))
def _y0_multi_trunc_cf_jit(c_open, s_in: int):
    c_p_u = jax.lax.bitcast_convert_type(c_open, jnp.uint64) >> jnp.uint64(1)
    body = (c_p_u & jnp.uint64((1 << 62) - 1)) >> jnp.uint64(s_in)
    return body.astype(DATATYPE) - jnp.int64(1 << (62 - s_in - 1))


@functools.partial(
    jax.jit,
    static_argnames=(
        "jd",
        "d_shifts",
        "w_los",
        "s_sz",
        "k_cmp",
        "s_in",
        "lay_cmp",
        "is_rank0",
        "use_lut_ffi",
        "raw_thr_t",
    ),
)
def _y0_multi_r1_all_jit(
    c_open_or_cf,
    e_all_sh,
    tbl_kxs,
    u_mask_sh,
    cmp_rho_sh,
    cmp_blk_sh,
    jd: tuple[int, ...],
    d_shifts: tuple[int, ...],
    w_los: tuple[int, ...],
    s_sz: int,
    k_cmp: int,
    s_in: int,
    lay_cmp: sum_kernels.SumLayout,
    is_rank0: bool,
    use_lut_ffi: bool,
    raw_thr_t: tuple[int, ...],
):
    """Fused Round-1 multi-window `step_y0_multi_gate` computation."""
    c_f = (
        c_open_or_cf
        if s_in == 0
        else _y0_multi_trunc_cf_jit(c_open_or_cf, s_in)
    )
    n = int(c_f.shape[0])
    k_wins = len(jd)
    c_f_u = jax.lax.bitcast_convert_type(c_f, jnp.uint64)
    mask_s = jnp.uint64(s_sz - 1)
    c_hi_all = jnp.concatenate(
        [
            ((c_f_u >> jnp.uint64(jd[k])) & mask_s).astype(DATATYPE)
            for k in range(k_wins)
        ],
        axis=0,
    )
    c_lo_list = []
    for k in range(k_wins):
        if w_los[k] == 0:
            c_lo_list.append(jnp.zeros((n,), dtype=DATATYPE))
        else:
            c_lo_list.append(
                (
                    (c_f_u >> jnp.uint64(d_shifts[k]))
                    & jnp.uint64((1 << w_los[k]) - 1)
                ).astype(DATATYPE)
            )
    c_lo_all = jnp.stack(c_lo_list, axis=0)

    e_2d = e_all_sh.reshape((k_wins * n, s_sz))
    if use_lut_ffi:
        dot2 = protocols._lut_dot_cpu_ffi(
            e_2d, c_hi_all, tbl_kxs, k_wins * n, k_wins, 2, s_sz
        )
        a_raw_f, b_val_f = dot2[0], dot2[1]
    else:
        a_raw_f, b_val_f = protocols._bior_lut_gather_dot_jit(
            e_2d, c_hi_all, tbl_kxs
        )
    a_raw = a_raw_f.reshape((k_wins, n))
    b_val = b_val_f.reshape((k_wins, n))
    a_val = a_raw + c_lo_all * b_val
    d_a = a_val - u_mask_sh[:, 0, :]
    d_b = b_val - u_mask_sh[:, 1, :]
    offsets = jnp.asarray(raw_thr_t, dtype=DATATYPE)
    sw_c = sum_kernels.sum_multi_masked_sums_wire(
        c_f, offsets, cmp_blk_sh, cmp_rho_sh, lay_cmp, is_rank0
    )
    r2_wire = jnp.concatenate([d_a.reshape(-1), d_b.reshape(-1), sw_c], axis=0)
    return c_f, a_val[0], r2_wire


@functools.partial(
    jax.jit,
    static_argnames=(
        "shape",
        "n",
        "k_wins",
        "k_cmp",
        "saturate",
        "c_hi_enc",
        "c_lo_enc",
        "lay_cmp",
        "is_rank0",
        "raw_thr_t",
        "chunk_size",
    ),
)
def _y0_multi_r2_all_jit(
    c_f,
    a_val_0,
    gathered_t: tuple,
    cmp_blk_sh,
    shape: tuple[int, ...],
    n: int,
    k_wins: int,
    k_cmp: int,
    saturate: bool,
    c_hi_enc: int,
    c_lo_enc: int,
    lay_cmp: sum_kernels.SumLayout,
    is_rank0: bool,
    raw_thr_t: tuple[int, ...],
    chunk_size: int = 0,
):
    """Fused Round-2 multi-window `step_y0_multi_gate` unpack + assembly."""
    kn = k_wins * n
    seg_pos = 2 * kn
    opened_u = _sum_gathered_segs_jit(
        tuple(p[:seg_pos] for p in gathered_t), 2 * k_wins, n
    )
    d_a = opened_u[:k_wins]
    d_b = opened_u[k_wins:]
    wc = (k_cmp * n * sum(lay_cmp.l_ks) + 63) // 64
    s_cmp = unpack_summed_mod_from_packed(
        tuple(p[seg_pos : seg_pos + wc] for p in gathered_t),
        0,
        (k_cmp, n),
        lay_cmp.l_ks,
    )

    cdf_w = lay_cmp.cdf_words
    lw = lay_cmp.lut_words
    n_sc = 1 + 2 * k_wins + 2 * k_cmp + (0 if saturate else 1)
    n_lut_blocks = 4 * (k_wins - 1) + (6 if saturate else 0)
    cols = n_sc + n_lut_blocks * lw
    sub_all = cmp_blk_sh[cdf_w : cdf_w + cols]
    m_blocks = len(lay_cmp.l_ks)

    one_r0 = jnp.int64(1) if is_rank0 else jnp.int64(0)
    nb_sh = jnp.uint64(lay_cmp.nbits - 1)
    offsets = jnp.asarray(raw_thr_t, dtype=DATATYPE)
    c_hi_e = jnp.int64(c_hi_enc)
    c_lo_e = jnp.int64(c_lo_enc)

    def _one(cf_b, a0_b, da_b, db_b, s_b, sub):
        n_b = cf_b.shape[0]
        q = sub[0]
        r_lo = [sub[1 + 2 * k] for k in range(k_wins)]
        rq = [sub[2 + 2 * k] for k in range(k_wins)]
        v_sc = [sub[1 + 2 * k_wins + 2 * t] for t in range(k_cmp)]
        vq_sc = [sub[2 + 2 * k_wins + 2 * t] for t in range(k_cmp)]
        one_vec = jnp.full((n_b,), one_r0, dtype=DATATYPE)

        def _p_t(t: int):
            c_t = cf_b - offsets[t]
            return (
                (jax.lax.bitcast_convert_type(c_t, jnp.uint64) >> nb_sh)
                & jnp.uint64(1)
            ).astype(DATATYPE)

        if saturate:
            out = jnp.full(
                (n_b,), c_hi_e if is_rank0 else jnp.int64(0), dtype=DATATYPE
            )
        else:
            ub_rlo_0 = sub[1 + 2 * k_wins + 2 * k_cmp]
            out = a0_b - db_b[0] * r_lo[0] - ub_rlo_0

        for t in range(k_wins - 1):
            p_t = _p_t(t)
            off_t = n_sc + 4 * t * lw
            alphas = jnp.stack([one_vec, r_lo[t + 1], r_lo[t], v_sc[t]], axis=0)
            aqs = jnp.stack([q, rq[t + 1], rq[t], vq_sc[t]], axis=0)
            vals = _eval_scaled_ltz_batched(
                p_t, s_b[t], sub, lay_cmp, off_t, alphas, aqs
            )
            out = (
                out
                + (da_b[t + 1] - da_b[t]) * vals[0]
                - db_b[t + 1] * vals[1]
                + db_b[t] * vals[2]
                + vals[3]
            )

        if saturate:
            t_hi = k_wins - 1
            off_hi = n_sc + 4 * (k_wins - 1) * lw
            p_hi = _p_t(t_hi)
            vals_hi = _eval_scaled_ltz_batched(
                p_hi,
                s_b[t_hi],
                sub,
                lay_cmp,
                off_hi,
                jnp.stack([one_vec, r_lo[0], v_sc[t_hi]], axis=0),
                jnp.stack([q, rq[0], vq_sc[t_hi]], axis=0),
            )
            out = (
                out
                + (da_b[0] - c_hi_e) * vals_hi[0]
                - db_b[0] * vals_hi[1]
                + vals_hi[2]
            )

            t_lo = k_wins
            off_lo = off_hi + 3 * lw
            p_lo = _p_t(t_lo)
            vals_lo = _eval_scaled_ltz_batched(
                p_lo,
                s_b[t_lo],
                sub,
                lay_cmp,
                off_lo,
                jnp.stack([one_vec, r_lo[k_wins - 1], v_sc[t_lo]], axis=0),
                jnp.stack([q, rq[k_wins - 1], vq_sc[t_lo]], axis=0),
            )
            out = (
                out
                + (c_lo_e - da_b[k_wins - 1]) * vals_lo[0]
                + db_b[k_wins - 1] * vals_lo[1]
                + vals_lo[2]
            )
        return out

    if chunk_size <= 0 or n <= chunk_size:
        return _one(c_f, a_val_0, d_a, d_b, s_cmp, sub_all).reshape(shape)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        c_f[:n_main].reshape((n_full, chunk_size)),
        None if saturate else a_val_0[:n_main].reshape((n_full, chunk_size)),
        d_a[:, :n_main].reshape((k_wins, n_full, chunk_size)).swapaxes(0, 1),
        d_b[:, :n_main].reshape((k_wins, n_full, chunk_size)).swapaxes(0, 1),
        jnp.moveaxis(
            s_cmp[:, :, :n_main].reshape((k_cmp, m_blocks, n_full, chunk_size)),
            2,
            0,
        ),
        sub_all[:, :n_main].reshape((cols, n_full, chunk_size)).swapaxes(0, 1),
    )
    _, ys = jax.lax.scan(lambda _, it: (None, _one(*it)), None, xs)
    out = ys.reshape((n_main,))
    if tail > 0:
        res = _one(
            c_f[n_main:],
            None if saturate else a_val_0[n_main:],
            d_a[:, n_main:],
            d_b[:, n_main:],
            s_cmp[:, :, n_main:],
            sub_all[:, n_main:],
        )
        out = jnp.concatenate([out, res], axis=0)
    return out.reshape(shape)


def step_y0_multi_gate_gen(
    x,
    fn_name: str,
    max_bits: int,
    scales: tuple[int, ...],
    lut_size: int,
    cmp_thresholds,
    cmp_nbits: int,
    *,
    x_hi_out: float,
    x_lo_out: float,
    saturate: bool,
    out_scale: float = 1.0,
    at_least_one: bool = False,
    s_out_cap: int | None = None,
):
    """Round generator: 2-round multi-window step_prob Y0 gate."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.fss.wave import _lut_scale_bits

    shape = x.size()
    n = int(x.nelement())
    f = int(cfg.encoder.precision_bits)
    s_in = max(0, int(x.precision) - f)
    sc_t = tuple(int(e) for e in scales)
    s_sz = int(lut_size)
    b_s = s_sz.bit_length() - 1
    jd = tuple(int(max_bits) + f - b_s - e for e in sc_t)
    d_shifts = tuple(max(0, j - 12) for j in jd)
    w_los = tuple(j - d for j, d in zip(jd, d_shifts, strict=True))
    k_wins = len(jd)
    k_cmp = len(cmp_thresholds)
    sat = bool(saturate)
    c_nb = int(cmp_nbits)

    defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
    max_j = max(jd)
    s_work = _lut_scale_bits(max_j) if (defer and max_j > 0) else min(max_j, 8)
    if defer and s_out_cap is not None:
        s_work = min(s_work, max(0, int(s_out_cap)))
    out_prec = f + s_work

    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=out_prec if defer else f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    ringprobe.record("cmp", x.share)
    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    dealer = get_dealer()
    r, e_all, u_mask, cmp_rho, cmp_blk, r_mask = (
        dealer.generate_step_y0_multi_gate(
            n,
            s_sz,
            jd,
            c_nb,
            k_cmp,
            sat,
            s_in=s_in,
            chunk_bits=chunk_bits,
            device=x.device,
        )
    )
    n_lut_blocks = 4 * (k_wins - 1) + (6 if sat else 0)
    n_sc = 1 + 2 * k_wins + 2 * k_cmp + (0 if sat else 1)
    base_words = 2 + n_sc
    lay_cmp = sum_kernels.resolve_sum_layout_custom(
        c_nb,
        "ltz",
        k_masks=k_cmp,
        k_lut=n_lut_blocks,
        base_words=base_words,
        chunk_bits=chunk_bits,
    )
    wc = (k_cmp * n * sum(lay_cmp.l_ks) + 63) // 64
    open_bits = min(64, max(c_nb, max_j + b_s))

    if is_symbolic_mode():
        if s_in == 0:
            yield step_comparisons._open_masked_c_symbolic(
                n, open_bits, needs_full_ring=False, async_op=True
            )
        else:
            yield comm.get().all_reduce(
                _MetaShare((n,), np.int64), op="sum", async_op=True
            )
        yield comm.get().all_gather(
            _MetaShare((2 * k_wins * n + wc,), np.int64), async_op=True
        )
        out = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if not defer and s_work > 0:
            out = yield from protocols._trunc_shift_gen(
                out, s_work, out_precision=f
            )
        return out

    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    if s_in == 0:
        c_open = yield step_comparisons._open_masked_c(
            x_flat, r.share, open_bits, needs_full_ring=False, async_op=True
        )
    else:
        a_p = (x_flat + jnp.int64(1 << 61)) if is_rank0 else x_flat
        c_open = yield comm.get().all_reduce(
            (a_p + r_mask.share) << jnp.int64(1), op="sum", async_op=True
        )

    tbl_kxs = _centered_y0_multi_table(
        fn_name,
        max_bits,
        sc_t,
        s_sz,
        f,
        s_work,
        out_scale,
        at_least_one,
        x.device,
    )
    eff_thr = [float(t) for t in cmp_thresholds]
    for t_idx in range(k_wins - 1):
        if jd[t_idx + 1] > 0:
            h_next = float(1 << jd[t_idx + 1]) / float(1 << f)
            eff_thr[t_idx] = eff_thr[t_idx] - h_next
    if sat and jd[0] > 0:
        h_0 = float(1 << jd[0]) / float(1 << f)
        eff_thr[k_wins - 1] = eff_thr[k_wins - 1] - h_0
    raw_thr_t = tuple(int(round(t * float(1 << f))) for t in eff_thr)
    use_lut_ffi = protocols._lut_dot_ffi_ok(
        e_all.share, tbl_kxs, u_mask.share
    ) and not isinstance(x.device, jax.sharding.NamedSharding)

    c_f, a_val_0, r2_wire = _y0_multi_r1_all_jit(
        c_open,
        e_all.share,
        tbl_kxs,
        u_mask.share,
        cmp_rho.share,
        cmp_blk.share,
        jd,
        d_shifts,
        w_los,
        s_sz,
        k_cmp,
        s_in,
        lay_cmp,
        is_rank0,
        use_lut_ffi,
        raw_thr_t,
    )
    gathered = yield comm.get().all_gather(r2_wire, async_op=True)
    scale_out = float(1 << out_prec)
    c_hi_enc = int(np.rint(float(x_hi_out) * float(out_scale) * scale_out))
    c_lo_enc = int(np.rint(float(x_lo_out) * float(out_scale) * scale_out))
    out_sh = _y0_multi_r2_all_jit(
        c_f,
        a_val_0,
        tuple(gathered),
        cmp_blk.share,
        shape,
        n,
        k_wins,
        k_cmp,
        sat,
        c_hi_enc,
        c_lo_enc,
        lay_cmp,
        is_rank0,
        raw_thr_t,
        sum_kernels._step_eval_chunk(),
    )
    out = Array.from_shares(
        out_sh,
        precision=out_prec,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if not defer and s_work > 0:
        out = yield from protocols._trunc_shift_gen(
            out, s_work, out_precision=f
        )
    return out


def step_y0_multi_gate(
    x,
    fn_name: str,
    max_bits: int,
    scales: tuple[int, ...],
    lut_size: int,
    cmp_thresholds,
    cmp_nbits: int,
    *,
    x_hi_out: float,
    x_lo_out: float,
    saturate: bool,
    out_scale: float = 1.0,
    at_least_one: bool = False,
    s_out_cap: int | None = None,
):
    """2-round multi-window step_prob optimal-tangent Y0 gate."""
    from prix.communicator.lockstep import drive

    return drive(
        step_y0_multi_gate_gen(
            x,
            fn_name,
            max_bits,
            scales,
            lut_size,
            cmp_thresholds,
            cmp_nbits,
            x_hi_out=x_hi_out,
            x_lo_out=x_lo_out,
            saturate=saturate,
            out_scale=out_scale,
            at_least_one=at_least_one,
            s_out_cap=s_out_cap,
        )
    )

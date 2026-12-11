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


def step_bior2r_active(
    x, luts, truncation: int, scales: tuple[int, ...] | None = None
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
    t_i = int(truncation)
    j_depths = (t_i,) if scales is None else tuple(t_i - int(e) for e in scales)
    if any(j < 0 or j > 63 for j in j_depths):
        return False
    return True


@functools.partial(
    jax.jit,
    static_argnames=("j_depths", "bias", "extra_bits", "act_indices"),
)
def _scale_bior2r_tables_jit(
    luts_k,
    j_depths: tuple[int, ...],
    bias: int,
    extra_bits: int,
    act_indices: tuple[int, ...],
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
            j_k = j_depths[k]
            sh1 = j_k + bias - extra_bits
            dl = l1 - l0
            if sh1 > 0:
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
):
    """Scale public bior LUT rows into active 4-table + constant tensors."""
    dev = replicated_device(x.device)
    bias_i = int(bias)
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

        s_out = _lut_scale_bits(bias_i) if bias_i > 0 else 0
        if s_out_cap is not None:
            s_out = min(s_out, max(0, int(s_out_cap)))
        defer_eff = True
        extra_bits = s_out
    else:
        defer_eff = False
        extra_bits = bias_i
        s_out = 0

    use_cache = isinstance(luts, jax.Array)
    cache_key = (id(luts), jd, bias_i, extra_bits, dev)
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
        luts_k, jd, bias_i, extra_bits, act_indices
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


def _slice_bior2r_e_act_np(
    e_np: np.ndarray, act_indices: tuple[int, ...], n: int, s_sz: int
) -> np.ndarray:
    """Slice active rows from 3D `(K, n, S)`, zero-copy when contiguous."""
    if len(act_indices) == 1:
        return e_np[act_indices[0]]
    start = act_indices[0]
    stop = act_indices[-1] + 1
    if act_indices == tuple(range(start, stop)):
        return e_np[start:stop].reshape(len(act_indices) * n, s_sz)
    return np.concatenate([e_np[k] for k in act_indices], axis=0)


def _lut_dot_4_windows(e_share, c_hi, tbls_3d):
    """Evaluate `m_tables == 4` dot products across `k_wins` windows."""
    if jax.default_backend() == "cpu" and not any(
        isinstance(a, jax.core.Tracer) for a in (e_share, c_hi, tbls_3d)
    ):
        c_out = protocols._lut_dot_cpu_c(e_share, c_hi, tbls_3d)
        if c_out is not None:
            return c_out
    return jnp.stack(
        protocols._bior_lut_gather_dot_jit(e_share, c_hi, tbls_3d), axis=0
    )


@functools.partial(jax.jit, static_argnames=("j_k",))
def _bior2r_r1_prep_jit(c_lut, dot4, u_pqr_k, j_k: int):
    """Compute `(A0, dP_sh, dQ_sh, dR_sh)` for one active window."""
    c_lo = (
        jax.lax.bitcast_convert_type(c_lut, jnp.uint64)
        & jnp.uint64((1 << j_k) - 1)
    ).astype(DATATYPE)
    c0_v, d0_v, c1_v, d1_v = dot4[0], dot4[1], dot4[2], dot4[3]
    a0 = c0_v + c_lo * d0_v
    a1 = c1_v + (c_lo + jnp.int64(1 << j_k)) * d1_v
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


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _bior2r_finish_win_jit(
    a0,
    d_p,
    d_q,
    d_r,
    s_borrow,
    borrow_blk,
    lay: sum_kernels.SumLayout,
    is_rank0: bool,
):
    """Assemble Round-2 share `A0 - dP*r_lo - uPr + dQ*b - dR*(b*r_lo) + bv`."""
    n = a0.shape[0]
    cdf_w = lay.cdf_words
    lw = lay.lut_words
    r_lo = borrow_blk[cdf_w + 3 * lw]
    v = borrow_blk[cdf_w + 3 * lw + 1]
    u_pr = borrow_blk[cdf_w + 3 * lw + 2]

    r0 = jnp.int64(1) if is_rank0 else jnp.int64(0)
    z0_terms = [
        jnp.full((n,), r0 * jnp.int64(dk), dtype=DATATYPE) for dk in lay.d_ks
    ]
    z1_terms = [r_lo * jnp.int64(dk) for dk in lay.d_ks]
    z2_terms = [v * jnp.int64(dk) for dk in lay.d_ks]

    b = sum_kernels._eval_lut_sum(s_borrow, borrow_blk, lay, cdf_w, z0_terms)
    br = sum_kernels._eval_lut_sum(
        s_borrow, borrow_blk, lay, cdf_w + lw, z1_terms
    )
    bv = sum_kernels._eval_lut_sum(
        s_borrow, borrow_blk, lay, cdf_w + 2 * lw, z2_terms
    )
    return a0 - d_p * r_lo - u_pr + d_q * b - d_r * br + bv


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
        a0, d_p, d_q, d_r, s_borrow, borrow_blk, lay, is_rank0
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
    if scales is None:
        jd = (t_i,)
        single_win = True
    else:
        jd = tuple(t_i - int(e) for e in scales)
        single_win = False
    k_wins = len(jd)
    s_sz = int(luts.shape[-1])
    b_s = s_sz.bit_length() - 1
    c0_all, act_tbls, act_indices, defer_eff, s_out, extra_bits = (
        _get_bior2r_tables(x, luts, t_i, jd, s_out_cap=s_out_cap)
    )
    n_act = len(act_indices)
    out_shape = shape if single_win else (k_wins,) + shape
    win_prec = f + extra_bits

    has_cmp = cmp_thresholds is not None and len(cmp_thresholds) > 0
    k_cmp = len(cmp_thresholds) if has_cmp else 0
    if has_cmp:
        ringprobe.record("cmp", x.share)
        c_nb = (
            int(getattr(cfg.mpc, "cmp_bits", 48))
            if cmp_nbits is None
            else min(int(getattr(cfg.mpc, "cmp_bits", 48)), int(cmp_nbits))
        )
        raw_thr = [
            int(round(float(t) * float(1 << int(x.precision))))
            for t in cmp_thresholds
        ]
    else:
        c_nb = 0
        raw_thr = []

    if n == 0:
        ys_z = Array.from_shares(
            jnp.zeros(out_shape, dtype=DATATYPE),
            precision=f if not defer_eff else win_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if cmp_thresholds is None:
            return ys_z
        lt_z = Array.from_shares(
            jnp.zeros((k_cmp,) + shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return ys_z, lt_z

    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    dealer = get_dealer()
    r, e_all, u_pqr_all, rho_b_list, bb_list, cmp_rho, cmp_blk = (
        dealer.generate_step_bior2r(
            n,
            jd,
            s_sz,
            cmp_nbits=c_nb,
            k_cmp=k_cmp,
            chunk_bits=chunk_bits,
            device=x.device,
        )
    )
    open_bits = min(64, max([c_nb] + [j_k + b_s for j_k in jd]))
    lays_b = [
        sum_kernels.resolve_sum_layout_custom(
            jd[k],
            "ars",
            k_masks=1,
            k_lut=3,
            base_words=6,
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
    c_lut = (c + jnp.int64(sh_raw)) if sh_raw != 0 else c
    c_lut_u = jax.lax.bitcast_convert_type(c_lut, jnp.uint64)

    win_results: list = [None] * k_wins
    zero_ks = [k for k in range(k_wins) if jd[k] == 0]
    use_cpu_np = (
        jax.default_backend() == "cpu"
        and not isinstance(x.device, jax.sharding.NamedSharding)
        and not any(
            isinstance(a, jax.core.Tracer)
            for a in (e_all.share, c_lut_u, c0_all, act_tbls)
        )
    )
    e_np = (
        np.asarray(e_all.share, dtype=np.int64)
        if use_cpu_np and (zero_ks or n_act > 0)
        else None
    )
    for k in zero_ks:
        c_hi_k = (c_lut_u & jnp.uint64(s_sz - 1)).astype(DATATYPE)
        e_k = e_np[k] if e_np is not None else e_all.share[k]
        win_results[k] = protocols.lut_dot(e_k, c_hi_k, c0_all[k])

    if need_r2:
        wire_segs = []
        seg_lens = []
        a0_list = []
        if n_act > 0:
            if e_np is not None:
                e_act = _slice_bior2r_e_act_np(e_np, act_indices, n, s_sz)
            elif act_indices == tuple(range(k_wins)):
                e_act = e_all.share.reshape(n_act * n, s_sz)
            elif len(act_indices) == 1:
                e_act = e_all.share[act_indices[0]]
            else:
                e_act = jnp.concatenate(
                    [e_all.share[k] for k in act_indices], axis=0
                )
            c_hi_act = _bior2r_c_hi_jit(
                c_lut_u, tuple(jd[k] for k in act_indices), s_sz
            )
            dot4_all = _lut_dot_4_windows(e_act, c_hi_act, act_tbls).reshape(
                4, n_act, n
            )
            for idx, k in enumerate(act_indices):
                a0_k, dp_k, dq_k, dr_k = _bior2r_r1_prep_jit(
                    c_lut, dot4_all[:, idx, :], u_pqr_all.share[idx], jd[k]
                )
                a0_list.append(a0_k)
                wire_segs.extend([dp_k, dq_k, dr_k])
                seg_lens.extend([n, n, n])
            for rho_b, bb_b, lay_b in zip(
                rho_b_list, bb_list, lays_b, strict=True
            ):
                sw = sum_kernels.sum_masked_sums_wire(
                    c_lut, bb_b.share, rho_b.share, lay_b, is_rank0
                )
                wire_segs.append(sw)
                seg_lens.append((n * sum(lay_b.l_ks) + 63) // 64)

        if has_cmp:
            offsets = jnp.asarray(raw_thr, dtype=DATATYPE)
            sw_c = sum_kernels.sum_multi_masked_sums_wire(
                c, offsets, cmp_blk.share, cmp_rho.share, lay_cmp, is_rank0
            )
            wire_segs.append(sw_c)
            seg_lens.append((k_cmp * n * sum(lay_cmp.l_ks) + 63) // 64)

        r2_wire = (
            wire_segs[0]
            if len(wire_segs) == 1
            else jnp.concatenate(wire_segs, axis=0)
        )
        gathered = yield comm.get().all_gather(r2_wire, async_op=True)

        seg_pos = 3 * n_act * n
        opened_pqr = (
            _sum_gathered_segs_jit(
                tuple(p_arr[:seg_pos] for p_arr in gathered),
                3 * n_act,
                n,
            ).reshape((n_act, 3, n))
            if n_act > 0
            else None
        )

        for idx, (k, lay_b, bb_b) in enumerate(
            zip(act_indices, lays_b, bb_list, strict=True)
        ):
            wb = (n * sum(lay_b.l_ks) + 63) // 64
            sb = unpack_summed_mod_from_packed(
                [p_arr[seg_pos : seg_pos + wb] for p_arr in gathered],
                0,
                (n,),
                lay_b.l_ks,
            )
            seg_pos += wb
            win_results[k] = _bior2r_finish_win(
                a0_list[idx],
                opened_pqr[idx, 0],
                opened_pqr[idx, 1],
                opened_pqr[idx, 2],
                sb,
                bb_b.share,
                lay_b,
                is_rank0,
            )

        if has_cmp:
            wc = (k_cmp * n * sum(lay_cmp.l_ks) + 63) // 64
            s_cmp = unpack_summed_mod_from_packed(
                [p_arr[seg_pos : seg_pos + wc] for p_arr in gathered],
                0,
                (k_cmp, n),
                lay_cmp.l_ks,
            )
            lt_sh = sum_kernels.sum_multi_output_shares_from_offsets(
                c, offsets, s_cmp, cmp_blk.share, lay_cmp, is_rank0
            )
            lt_arr = Array.from_shares(
                lt_sh.reshape((k_cmp,) + shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
        else:
            lt_arr = None
    else:
        lt_arr = None

    ys_sh = (
        win_results[0].reshape(shape)
        if single_win
        else jnp.stack([w.reshape(shape) for w in win_results], axis=0)
    )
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
            jnp.zeros((0,) + shape, dtype=DATATYPE),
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
    fn_name: str, x_prec: int, f: int, fcfg, method: str
) -> bool:
    """Return True if step_y0_gate can directly read a deferred `>f` input."""
    from prix import comparisons
    from prix.approximations.dispatch import _lut_size_bits
    from prix.protocol_registry import get_comparison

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
):
    n = c_f.shape[0]
    cdf_w = lay_cmp.cdf_words
    lw = lay_cmp.lut_words
    q = cmp_blk[cdf_w]
    r_lo = cmp_blk[cdf_w + 1]
    rq = cmp_blk[cdf_w + 2]
    v0 = cmp_blk[cdf_w + 3]
    vq0 = cmp_blk[cdf_w + 4]
    if with_x_mask:
        v1 = cmp_blk[cdf_w + 5]
        vq1 = cmp_blk[cdf_w + 6]
        lut_base = cdf_w + 7
    else:
        v1 = v0
        vq1 = vq0
        lut_base = cdf_w + 5

    one_r0 = jnp.int64(1) if is_rank0 else jnp.int64(0)
    one_vec = jnp.full((n,), one_r0, dtype=DATATYPE)
    nb_sh = jnp.uint64(lay_cmp.nbits - 1)

    def _one_thr(t: int):
        c_t = c_f - offsets[t]
        p_t = (
            (jax.lax.bitcast_convert_type(c_t, jnp.uint64) >> nb_sh)
            & jnp.uint64(1)
        ).astype(DATATYPE)
        off_t = lut_base + 3 * t * lw
        z_t = _eval_scaled_ltz(
            p_t, s_cmp[t], cmp_blk, lay_cmp, off_t, one_vec, q
        )
        rz_t = _eval_scaled_ltz(
            p_t, s_cmp[t], cmp_blk, lay_cmp, off_t + lw, r_lo, rq
        )
        vt, vqt = (v1, vq1) if (with_x_mask and t == 1) else (v0, vq0)
        vz_t = _eval_scaled_ltz(
            p_t, s_cmp[t], cmp_blk, lay_cmp, off_t + 2 * lw, vt, vqt
        )
        return z_t, rz_t, vz_t

    z0, rz0, vz0 = _one_thr(0)
    if one_sided:
        return d_a * z0 - d_b * rz0 + vz0
    z1, rz1, vz1 = _one_thr(1)
    if with_x_mask:
        return x_sh + d_a * (z1 - z0) - d_x * z1 - d_b * (rz1 - rz0) + vz1 - vz0
    tail = one_r0 - z1 - (z0 if left_neg_one else jnp.int64(0))
    return (
        d_a * (z1 - z0)
        - d_b * (rz1 - rz0)
        + vz1
        - vz0
        + (tail << jnp.int64(out_prec))
    )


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
    )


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
    h = float(1 << j_i) / float(1 << f)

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
        raw_thr = [int(round((w_f - h) * float(1 << f)))]
        shift_raw = 0
    else:
        raw_thr = [
            int(round(-w_f * float(1 << f))),
            int(round((w_f - h) * float(1 << f))),
        ]
        shift_raw = int(round(w_f * float(1 << f)))

    if n == 0:
        out = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=out_prec if defer else f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return out

    ringprobe.record("cmp", x.share)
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
            step_comparisons._open_masked_c_symbolic(
                n, open_bits, needs_full_ring=False
            )
        else:
            comm.get().all_reduce(_MetaShare((n,), np.int64), op="sum")
        comm.get().all_gather(_MetaShare((n_u * n + wc,), np.int64))
        out = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if not defer and s_work > 0:
            out = out.trunc_pr(62, s_work)
            out.precision = f
        return out

    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    if s_in == 0:
        c_f = step_comparisons._open_masked_c(
            x_flat, r.share, open_bits, needs_full_ring=False
        )
        x_f_sh = x_flat
    else:
        a_p = (x_flat + jnp.int64(1 << 61)) if is_rank0 else x_flat
        c_open = comm.get().all_reduce(
            (a_p + r_mask.share) << jnp.int64(1), op="sum"
        )
        c_f, x_f_sh = _y0_trunc_post_reveal_jit(
            c_open, r.share, b_wrap.share, s_in, is_rank0
        )

    tbl_2xs = _centered_y0_table(
        fn_name, w_f, s_sz, j_i, f, s_work, one_sided, x.device
    )
    c_lo, c_hi = _y0_r1_indices_jit(c_f, j_i, s_sz, shift_raw)
    a_raw, b_val = protocols.bior_lut_dot(e_mat.share, c_hi, tbl_2xs)
    x_sh, u_segs = _y0_r2_prep_jit(
        a_raw, b_val, c_lo, u_mask.share, x_f_sh, with_x_mask, s_work
    )
    offsets = jnp.asarray(raw_thr, dtype=DATATYPE)
    sw_c = sum_kernels.sum_multi_masked_sums_wire(
        c_f, offsets, cmp_blk.share, cmp_rho.share, lay_cmp, is_rank0
    )
    gathered = comm.get().all_gather(jnp.concatenate(u_segs + [sw_c], axis=0))

    seg_pos = n_u * n
    opened_u = _sum_gathered_segs_jit(
        tuple(p[:seg_pos] for p in gathered), n_u, n
    )
    d_a = opened_u[0]
    d_b = opened_u[1]
    d_x = opened_u[2] if with_x_mask else c_f

    s_cmp = unpack_summed_mod_from_packed(
        [p[seg_pos : seg_pos + wc] for p in gathered],
        0,
        (k_cmp, n),
        lay_cmp.l_ks,
    )
    out_flat = _y0_finish(
        c_f,
        offsets,
        d_a,
        d_b,
        d_x,
        x_sh,
        s_cmp,
        cmp_blk.share,
        lay_cmp,
        is_rank0,
        one_sided,
        with_x_mask,
        left_tail == "neg_one",
        out_prec,
    )
    out = Array.from_shares(
        out_flat.reshape(shape),
        precision=out_prec,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if not defer and s_work > 0:
        out = out.trunc_pr(62, s_work)
        out.precision = f
    return out

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""FuseFSS-style fused spline gates (Ma, Li and Schmid, ICML 2026).

FuseFSS compiles a scalar nonlinearity `F` into one gate on the opened masked
input `x_hat = x + r_in`: a piecewise polynomial over a public partition of
the ring, evaluated by one vector interval lookup that returns additive shares
of the active interval's coefficients, followed by local arithmetic and one
truncation. This module implements that gate for PriX's 2-party FSS stack:

- `vdcf_gen_jit` / `vdcf_eval_jit`: Boyle et al. (2021) DCF for `1{x < alpha}`
  with a vector payload `beta in Z_{2^64}^p` (p <= 3). Per tree level it expands
  the active child via a domain-separated single-block PRG or fused C AES-NI
  kernels.
- `spline_gen_jit`: the dealer's key for one spline gate. The payload of
  interval `i` is linear in `rho = (1, -r, r^2, ...)` with public
  coefficients (`spline_tables`), so one vector DCF for `rho 1{z < r_k}` (the
  mask's low `k` bits as threshold) serves every interval start `a_i`.
  With cyclic telescoping `W[i] = A_{(i-1) mod m} - A_i`, the sum of `W[i]` mod
  2^64 vanishes identically, eliminating the global `d0` pass and supporting
  arbitrary partitions without `starts[0] == 0`.
- Horner evaluation in the public `x_hat` runs in 64-bit ring arithmetic, so
  coarse interval indexing (`spline_frac_bits`) with 1-coarse-ULP overlapped
  Chebyshev fits and quantized midpoint origins reduces DCF depth and key size
  while keeping full fixed-point precision.
- `spline_gate`: the online protocol, `spline_spec`: the public partitions
  and fitted coefficients.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.fss.fusefss import _VCF_BASE_NONCE
from prix.fss.fusefss import _VCF_LEAF_NONCE
from prix.fss.fusefss import VDCF_MAX_PAYLOAD
from prix.fss.fusefss import _chacha_vdcf_child  # noqa: F401
from prix.fss.fusefss import _select_pow2
from prix.fss.fusefss import vdcf_gen_jit
from prix.fss.fusefss import vdcf_leaf_pack_bits
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_spline_eval_jax
from prix.fss.primitives import _aes128_vdcf_eval_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block_split
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _metal_chacha_spline_eval_jax
from prix.fss.primitives import _metal_chacha_vdcf_eval_jax
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems

_EVAL_LANES = 1 << 19
_EVAL_LANES_TPU = 1 << 17
_STATIC_EXPAND_MAX = 64


def spline_leaf_bits(nbits: int) -> int:
    """Trailing bits folded into a spline gate's single-key vDCF leaf table.

    Folding 4 bits (16-way leaf, `min(4, nbits)`) eliminates 2 more internal
    tree levels across every interval query for +128 B/gate (`p=2`, +13–20% per
    gate key) or +208 B/gate (`p=3`) because a spline gate holds one key per
    element independent of the interval count.
    """
    return min(4, int(nbits))


def spline_cw_levels(nbits: int) -> int:
    """Number of internal tree CW levels in a spline gate's vector-DCF key."""
    return max(0, int(nbits) - spline_leaf_bits(nbits))


def spline_n_leaves(nbits: int) -> int:
    """Number of leaf entries per element in a spline gate's `g_cw`."""
    return 1 << spline_leaf_bits(nbits)


def _eval_lanes() -> int:
    """Tile lane budget; smaller on TPU so live ChaCha state fits in VMEM."""
    if jax.default_backend() == "tpu":
        return min(_EVAL_LANES, _EVAL_LANES_TPU)
    return _EVAL_LANES


def _vdcf_chacha_step_soa(
    s_lo, s_hi, t32, accs, b_i32, cw_lo_1d, cw_hi_1d, vcw_p_1d, p: int, rounds
):
    """Advances `tile_n`-minor SoA `(s_lo, s_hi, t32, accs)` one tree level."""
    one32 = jnp.uint32(1)
    zero = jnp.uint64(0)
    bc = functools.partial(jax.lax.bitcast_convert_type, new_dtype=DATATYPE)
    t_mask = zero - t32.astype(jnp.uint64)
    t_on = t32 == one32
    nonce = jnp.uint32(_VCF_BASE_NONCE) + b_i32
    w = _chacha_block_split(
        s_lo,
        s_hi,
        nonce,
        rounds,
        barrier=True,
        word_slice=slice(0, 6 + 2 * p),
    )
    s_child_lo = _u64(w[0], w[1]) & _SEED_MASK
    s_child_hi = _u64(w[2], w[3])
    t_child32 = w[4] & one32

    cw_lo = cw_lo_1d[None, :]
    cw_hi = cw_hi_1d[None, :]
    t_cw32 = (cw_lo.astype(jnp.uint32) >> b_i32) & one32
    accs_next = tuple(
        accs[j]
        + (
            bc(_u64(w[6 + 2 * j], w[7 + 2 * j]))
            + jnp.where(t_on, vcw_p_1d[j][None, :], jnp.int64(0))
        )
        for j in range(p)
    )
    s_next_lo = s_child_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
    s_next_hi = s_child_hi ^ (cw_hi & t_mask)
    t_next32 = t_child32 ^ (t32 & t_cw32)
    return s_next_lo, s_next_hi, t_next32, accs_next


def _vdcf_chacha_leaf_soa(
    s_lo, s_hi, t32, accs, x_lo_32, g_cw_lp, pid, p: int, leaf_bits: int, rounds
):
    """Evaluates packed ChaCha vDCF leaf in `tile_n`-minor SoA layout."""
    one32 = jnp.uint32(1)
    bc = functools.partial(jax.lax.bitcast_convert_type, new_dtype=DATATYPE)
    n_leaves = 1 << leaf_bits
    pack_bits = vdcf_leaf_pack_bits(p, leaf_bits)
    per_blk = 1 << pack_bits
    blk = x_lo_32 >> jnp.uint32(pack_bits)
    slot = x_lo_32 & jnp.uint32(per_blk - 1)
    w_leaf = _chacha_block_split(
        s_lo,
        s_hi,
        jnp.uint32(_VCF_LEAF_NONCE) + blk,
        rounds,
        barrier=True,
        word_slice=slice(0, 2 * per_blk * p),
    )
    t_on = t32 == one32
    outs = []
    for c in range(p):
        v_cands = [
            bc(_u64(w_leaf[2 * (sl * p + c)], w_leaf[2 * (sl * p + c) + 1]))
            for sl in range(per_blk)
        ]
        v_leaf = _select_pow2(v_cands, slot, pack_bits)
        g_b = _select_pow2(
            [g_cw_lp[lb_i][c][None, :] for lb_i in range(n_leaves)],
            x_lo_32,
            leaf_bits,
        )
        out_c = accs[c] + (v_leaf + jnp.where(t_on, g_b, jnp.int64(0)))
        outs.append(jnp.where(pid == 1, -out_c, out_c))
    return tuple(outs)


def _expand_prefix_stage(arr, borrow, p_nb_t, p_b_t):
    """Expands `(W_prev, tile_n)` along axis 0 without a batched gather.

    For `W_next <= _STATIC_EXPAND_MAX`, uses static row slices + `jnp.where` +
    `jnp.stack`, emitting zero `stablehlo.gather` ops; for larger tables
    (`inv_sqrt`, `m=391`), uses 1D row indexing + `jnp.where` (no 3D batched
    `take_along_axis`).
    """
    if len(p_nb_t) <= _STATIC_EXPAND_MAX:
        rows = [
            arr[nb] if nb == b else jnp.where(borrow[q], arr[b], arr[nb])
            for q, (nb, b) in enumerate(zip(p_nb_t, p_b_t, strict=True))
        ]
        return jnp.stack(rows, axis=0)
    return jnp.where(
        borrow,
        arr[jnp.asarray(p_b_t, dtype=jnp.int32)],
        arr[jnp.asarray(p_nb_t, dtype=jnp.int32)],
    )


def spline_prefix_plan(
    starts,
    nbits: int,
    max_stages: int = 3,
    gather_cost: float = 1.5,
    leaf_bits: int | None = None,
):
    """Precomputes a static multi-stage prefix-sharing schedule for `starts`.

    For shifted queries `z_q = (xk - starts[q]) mod 2^nbits`, at any depth
    `L in [1, cw_lvls]` with `S = nbits - L`, the top `L` bits of every `z_q`
    equal `((xk >> S) - v) mod 2^L` for some offset `v` in the static set
    `V_L = {a_q >> S} U {(a_q >> S) + 1 : a_q mod 2^S > 0} (mod 2^L)`.
    Every element of `V_{L_s}` maps to one of two static parent indices in
    `V_{L_{s-1}}` determined solely by a single unsigned borrow comparison.

    Returns `(prefix_spec, prefix_vals)` where `prefix_spec` is a hashable
    static tuple `(prefix_levels, rest_idx_tuples, (q_noborrow, q_borrow))`
    (or `None` when prefix sharing does not reduce work) and `prefix_vals` is a
    pytree of NumPy uint64 arrays `(v0_lo, rest_v_lo, q_rem)` or `None`.
    """
    nb = int(nbits)
    lb = spline_leaf_bits(nb) if leaf_bits is None else int(leaf_bits)
    cw_lvls = max(0, nb - lb)
    starts_np = np.asarray(starts, dtype=np.uint64)
    if nb < 64:
        starts_np = starts_np & np.uint64((1 << nb) - 1)
    m = int(starts_np.shape[0])
    if cw_lvls < 3 or m < 4 or max_stages < 1:
        return None, None

    v_by_l = {}
    for lvl in range(1, cw_lvls + 1):
        shift = nb - lvl
        mask_l = np.uint64((1 << lvl) - 1)
        mask_s = np.uint64((1 << shift) - 1)
        u = (starts_np >> np.uint64(shift)) & mask_l
        rem = starts_np & mask_s
        has_rem = rem > np.uint64(0)
        if np.any(has_rem):
            v = np.unique(
                np.concatenate([u, (u[has_rem] + np.uint64(1)) & mask_l])
            )
        else:
            v = np.unique(u)
        if int(v.shape[0]) < m:
            v_by_l[lvl] = v
    if not v_by_l:
        return None, None

    cand_ls = sorted(v_by_l)
    best_cost = float(m * (cw_lvls + 1))
    best_ls = ()
    dp = {0: (0.0, ())}
    for _ in range(int(max_stages)):
        new_dp = {}
        for lvl in cand_ls:
            w = int(v_by_l[lvl].shape[0])
            best_here = None
            for l_prev, (c_prev, path) in dp.items():
                if l_prev >= lvl:
                    continue
                if l_prev > 0 and int(v_by_l[l_prev].shape[0]) >= w:
                    continue
                step = (lvl - l_prev) * w + (
                    gather_cost * w if l_prev > 0 else 0.0
                )
                cand_c = c_prev + step
                if best_here is None or cand_c < best_here[0]:
                    best_here = (cand_c, path + (lvl,))
            if best_here is not None:
                new_dp[lvl] = best_here
                total = best_here[0] + (cw_lvls + 1 - lvl) * m + gather_cost * m
                if total < best_cost:
                    best_cost = total
                    best_ls = best_here[1]
        dp = new_dp

    if not best_ls:
        return None, None

    v0_lo = v_by_l[best_ls[0]]
    rest_v_lo = []
    rest_idx = []
    for idx in range(1, len(best_ls)):
        l_prev = best_ls[idx - 1]
        lvl = best_ls[idx]
        d = lvl - l_prev
        mask_d = np.uint64((1 << d) - 1)
        mask_prev = np.uint64((1 << l_prev) - 1)
        v_prev = v_by_l[l_prev]
        v_cur = v_by_l[lvl]
        v_lo = v_cur & mask_d
        v_hi = (v_cur >> np.uint64(d)) & mask_prev
        p_noborrow = tuple(int(x) for x in np.searchsorted(v_prev, v_hi))
        v_hi_b = np.where(
            v_lo > np.uint64(0), (v_hi + np.uint64(1)) & mask_prev, v_hi
        )
        p_borrow = tuple(int(x) for x in np.searchsorted(v_prev, v_hi_b))
        rest_v_lo.append(v_lo)
        rest_idx.append((p_noborrow, p_borrow))

    l_last = best_ls[-1]
    s_last = nb - l_last
    mask_s = np.uint64((1 << s_last) - 1)
    mask_last = np.uint64((1 << l_last) - 1)
    v_last = v_by_l[l_last]
    q_rem = starts_np & mask_s
    q_hi = (starts_np >> np.uint64(s_last)) & mask_last
    q_noborrow = tuple(int(x) for x in np.searchsorted(v_last, q_hi))
    q_hi_b = np.where(
        q_rem > np.uint64(0), (q_hi + np.uint64(1)) & mask_last, q_hi
    )
    q_borrow = tuple(int(x) for x in np.searchsorted(v_last, q_hi_b))
    prefix_spec = (best_ls, tuple(rest_idx), (q_noborrow, q_borrow))
    prefix_vals = (v0_lo, tuple(rest_v_lo), q_rem)
    return prefix_spec, prefix_vals


def _vdcf_eval_prefix_soa(
    xk,
    starts,
    s0_lo,
    s0_hi,
    cw_lo_all,
    cw_hi_all,
    v_cw_p,
    g_cw_lp,
    party_id: int,
    nbits: int,
    p: int,
    leaf_bits: int,
    prefix_spec,
    prefix_vals,
):
    """Evaluates ChaCha vDCF at `(xk - starts) mod 2^nbits` via prefix DAG."""
    n_elems = int(xk.shape[0])
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    one32 = jnp.uint32(1)
    t0_32 = pid.astype(jnp.uint32) & one32
    rounds = _chacha_rounds()
    prefix_levels, rest_idx, (q_nb_t, q_b_t) = prefix_spec
    v0_lo, rest_v_lo, q_rem = prefix_vals

    def _walk_bits(s_lo, s_hi, t32, accs, lvl_start, lvl_end, bits_u64):
        d_bits = lvl_end - lvl_start
        shifts = jnp.arange(d_bits - 1, -1, -1, dtype=jnp.uint32)
        cw_lo_st = cw_lo_all[lvl_start:lvl_end]
        cw_hi_st = cw_hi_all[lvl_start:lvl_end]
        vcw_st = tuple(v[lvl_start:lvl_end] for v in v_cw_p)
        if d_bits <= 32:
            bits_32 = bits_u64.astype(jnp.uint32)

            def body(carry, step_in):
                sh, clo, chi, vcw_l = step_in
                b_i32 = (bits_32 >> sh) & one32
                return (
                    _vdcf_chacha_step_soa(
                        carry[0],
                        carry[1],
                        carry[2],
                        carry[3],
                        b_i32,
                        clo,
                        chi,
                        vcw_l,
                        p,
                        rounds,
                    ),
                    None,
                )
        else:
            b_lo32, b_hi32 = _u64_to_u32_pair(bits_u64)

            def body(carry, step_in):
                sh, clo, chi, vcw_l = step_in
                b_i32 = _bit_at_u32(b_lo32, b_hi32, sh)
                return (
                    _vdcf_chacha_step_soa(
                        carry[0],
                        carry[1],
                        carry[2],
                        carry[3],
                        b_i32,
                        clo,
                        chi,
                        vcw_l,
                        p,
                        rounds,
                    ),
                    None,
                )

        carry_out, _ = jax.lax.scan(
            body, (s_lo, s_hi, t32, accs), (shifts, cw_lo_st, cw_hi_st, vcw_st)
        )
        return carry_out

    l0 = prefix_levels[0]
    w0 = int(v0_lo.shape[0])
    s_lo = jnp.broadcast_to((s0_lo & _SEED_MASK)[None, :], (w0, n_elems))
    s_hi = jnp.broadcast_to(s0_hi[None, :], (w0, n_elems))
    t32 = jnp.full((w0, n_elems), t0_32, dtype=jnp.uint32)
    accs = tuple(jnp.zeros((w0, n_elems), dtype=DATATYPE) for _ in range(p))
    mask_l0 = jnp.uint64((1 << l0) - 1)
    x_top = (xk >> jnp.uint64(nbits - l0)) & mask_l0
    s_lo, s_hi, t32, accs = _walk_bits(
        s_lo,
        s_hi,
        t32,
        accs,
        0,
        l0,
        (x_top[None, :] - v0_lo[:, None]) & mask_l0,
    )

    l_prev = l0
    for lvl, v_lo, (p_nb_t, p_b_t) in zip(
        prefix_levels[1:], rest_v_lo, rest_idx, strict=True
    ):
        d = lvl - l_prev
        mask_d = jnp.uint64((1 << d) - 1)
        x_mid = (xk >> jnp.uint64(nbits - lvl)) & mask_d
        borrow = x_mid[None, :] < v_lo[:, None]
        s_lo = _expand_prefix_stage(s_lo, borrow, p_nb_t, p_b_t)
        s_hi = _expand_prefix_stage(s_hi, borrow, p_nb_t, p_b_t)
        t32 = _expand_prefix_stage(t32, borrow, p_nb_t, p_b_t)
        accs = tuple(
            _expand_prefix_stage(a, borrow, p_nb_t, p_b_t) for a in accs
        )
        s_lo, s_hi, t32, accs = _walk_bits(
            s_lo,
            s_hi,
            t32,
            accs,
            l_prev,
            lvl,
            (x_mid[None, :] - v_lo[:, None]) & mask_d,
        )
        l_prev = lvl

    s_last = nbits - l_prev
    mask_s = jnp.uint64((1 << s_last) - 1)
    x_rem = xk & mask_s
    q_borrow = x_rem[None, :] < q_rem[:, None]
    s_lo = _expand_prefix_stage(s_lo, q_borrow, q_nb_t, q_b_t)
    s_hi = _expand_prefix_stage(s_hi, q_borrow, q_nb_t, q_b_t)
    t32 = _expand_prefix_stage(t32, q_borrow, q_nb_t, q_b_t)
    accs = tuple(_expand_prefix_stage(a, q_borrow, q_nb_t, q_b_t) for a in accs)

    mask_all = jnp.uint64((1 << nbits) - 1) if nbits < 64 else ~jnp.uint64(0)
    z = (xk[None, :] - starts[:, None]) & mask_all
    cw_lvls = nbits - leaf_bits
    leaf_mask32 = jnp.uint32((1 << leaf_bits) - 1)
    if l_prev < cw_lvls:
        s_lo, s_hi, t32, accs = _walk_bits(
            s_lo, s_hi, t32, accs, l_prev, cw_lvls, z >> jnp.uint64(leaf_bits)
        )
    return _vdcf_chacha_leaf_soa(
        s_lo,
        s_hi,
        t32,
        accs,
        z.astype(jnp.uint32) & leaf_mask32,
        g_cw_lp,
        pid,
        p,
        leaf_bits,
        rounds,
    )


def _vdcf_eval_soa(
    x_2d,
    s0_lo,
    s0_hi,
    cw_lo_all,
    cw_hi_all,
    v_cw_p,
    g_cw_lp,
    party_id: int,
    nbits: int,
    p: int,
    leaf_bits: int,
):
    """Evaluates ChaCha vDCF on 2D `(R, N)` queries in `N`-minor SoA layout."""
    r_queries, n_elems = int(x_2d.shape[0]), int(x_2d.shape[1])
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    one32 = jnp.uint32(1)
    t0_32 = pid.astype(jnp.uint32) & one32
    rounds = _chacha_rounds()
    x_lo32, x_hi32 = _u64_to_u32_pair(x_2d)

    cw_lvls = int(nbits) - leaf_bits
    leaf_mask32 = jnp.uint32((1 << leaf_bits) - 1)
    l_top = (
        min(cw_lvls, min(7, (r_queries // 2).bit_length() - 1))
        if (r_queries >= 16 and cw_lvls >= 3)
        else 0
    )
    if l_top >= 2:
        w_top = 1 << l_top
        s_lo = jnp.broadcast_to((s0_lo & _SEED_MASK)[None, :], (w_top, n_elems))
        s_hi = jnp.broadcast_to(s0_hi[None, :], (w_top, n_elems))
        t32 = jnp.full((w_top, n_elems), t0_32, dtype=jnp.uint32)
        accs = tuple(
            jnp.zeros((w_top, n_elems), dtype=DATATYPE) for _ in range(p)
        )
        pref = jnp.arange(w_top, dtype=jnp.uint32)[:, None]
        top_shifts = jnp.arange(l_top - 1, -1, -1, dtype=jnp.uint32)

        def top_body(carry, step_in):
            sh, clo, chi, vcw_l = step_in
            b_i32 = (pref >> sh) & one32
            return (
                _vdcf_chacha_step_soa(
                    carry[0],
                    carry[1],
                    carry[2],
                    carry[3],
                    b_i32,
                    clo,
                    chi,
                    vcw_l,
                    p,
                    rounds,
                ),
                None,
            )

        (s_lo, s_hi, t32, accs), _ = jax.lax.scan(
            top_body,
            (s_lo, s_hi, t32, accs),
            (
                top_shifts,
                cw_lo_all[:l_top],
                cw_hi_all[:l_top],
                tuple(v[:l_top] for v in v_cw_p),
            ),
        )
        top_shift = nbits - l_top
        if top_shift >= 32:
            top_idx_u = x_hi32 >> jnp.uint32(top_shift - 32)
        else:
            lo_part = x_lo32 >> jnp.uint32(top_shift)
            if nbits <= 32:
                top_idx_u = lo_part
            else:
                hi_part = x_hi32 << jnp.uint32(32 - top_shift)
                top_idx_u = lo_part | hi_part
        top_idx = (top_idx_u & jnp.uint32(w_top - 1)).astype(jnp.int32)
        s_lo = jnp.take_along_axis(s_lo, top_idx, axis=0)
        s_hi = jnp.take_along_axis(s_hi, top_idx, axis=0)
        t32 = jnp.take_along_axis(t32, top_idx, axis=0)
        accs = tuple(jnp.take_along_axis(a, top_idx, axis=0) for a in accs)
    else:
        s_lo = jnp.broadcast_to(
            (s0_lo & _SEED_MASK)[None, :], (r_queries, n_elems)
        )
        s_hi = jnp.broadcast_to(s0_hi[None, :], (r_queries, n_elems))
        t32 = jnp.full((r_queries, n_elems), t0_32, dtype=jnp.uint32)
        accs = tuple(
            jnp.zeros((r_queries, n_elems), dtype=DATATYPE) for _ in range(p)
        )

    if l_top < cw_lvls:
        low_shifts = jnp.arange(
            nbits - 1 - l_top, leaf_bits - 1, -1, dtype=jnp.uint32
        )

        def low_body(carry, step_in):
            sh, clo, chi, vcw_l = step_in
            x_i32 = _bit_at_u32(x_lo32, x_hi32, sh)
            return (
                _vdcf_chacha_step_soa(
                    carry[0],
                    carry[1],
                    carry[2],
                    carry[3],
                    x_i32,
                    clo,
                    chi,
                    vcw_l,
                    p,
                    rounds,
                ),
                None,
            )

        (s_lo, s_hi, t32, accs), _ = jax.lax.scan(
            low_body,
            (s_lo, s_hi, t32, accs),
            (
                low_shifts,
                cw_lo_all[l_top:cw_lvls],
                cw_hi_all[l_top:cw_lvls],
                tuple(v[l_top:cw_lvls] for v in v_cw_p),
            ),
        )

    return _vdcf_chacha_leaf_soa(
        s_lo,
        s_hi,
        t32,
        accs,
        x_lo32 & leaf_mask32,
        g_cw_lp,
        pid,
        p,
        leaf_bits,
        rounds,
    )


@_fss_jit(static_argnames=("nbits",), eager_aes=True)
def vdcf_eval_jit(x, s_init, cw_all, v_cw_all, g_cw, party_id: int, nbits: int):
    """Evaluates a vector-payload DCF on `x` (R * N,) or (R, N) uint64.

    The `N` keys are evaluated at `R` points each; each level's correction
    words are broadcast across query rows without materializing the key R times.

    Returns (R * N, p) or (R, N, p) additive shares matching input rank with
    `share_0 + share_1 = beta 1{x < alpha}`.
    """
    if _use_aes_fss():
        return _aes128_vdcf_eval_jax(
            x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits
        )
    if _use_metal_fss() and x.size >= metal_min_elems():
        return _metal_chacha_vdcf_eval_jax(
            x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits
        )

    p = int(g_cw.shape[-1])
    n_leaves = int(g_cw.shape[1])
    leaf_bits = n_leaves.bit_length() - 1
    is_2d = x.ndim == 2
    if is_2d:
        r_queries, n_elems = int(x.shape[0]), int(x.shape[1])
        x_2d = x
    else:
        n_elems = int(g_cw.shape[0])
        r_queries = int(x.shape[0]) // n_elems if n_elems > 0 else 0
        x_2d = x.reshape(r_queries, n_elems)

    if r_queries == 0 or n_elems == 0:
        empty_shape = (
            (r_queries, n_elems, p) if is_2d else (r_queries * n_elems, p)
        )
        return jnp.zeros(empty_shape, dtype=DATATYPE)

    cw_lo_all = cw_all[:, 0, :]
    cw_hi_all = cw_all[:, 1, :]
    v_cw_p = tuple(v_cw_all[:, :, c] for c in range(p))
    g_cw_lp = tuple(
        tuple(g_cw[:, lb_i, c] for c in range(p)) for lb_i in range(n_leaves)
    )
    out_p = _vdcf_eval_soa(
        x_2d,
        s_init[0],
        s_init[1],
        cw_lo_all,
        cw_hi_all,
        v_cw_p,
        g_cw_lp,
        party_id,
        nbits,
        p,
        leaf_bits,
    )
    out = jnp.stack(out_p, axis=-1)
    return out if is_2d else out.reshape(x.shape[0], p)


def _wrap64(v):
    """Python int to the int64 ring representative of `v mod 2^64`."""
    v %= 1 << 64
    return v - (1 << 64) if v >= 1 << 63 else v


def spline_tables(offsets, coeffs):
    """Public lookup tables `(W, A_last)` of the single-key spline gate.

    Interval `i` evaluates `P_i(X) = sum_k C_{i,k} (X - O_i)^k`. With
    `X = x_hat - r`, its coefficients in `x_hat` are
    `v_{i,j} = sum_s A_{i,j,s} (-r)^s` where
    `A_{i,j,s} = sum_k C_{i,k} binom(k, j) binom(k - j, s) (-O_i)^(k-j-s)`
    (mod 2^64). Cyclic summation by parts over all `m` interval indicators gives
    `W[i] = A_{(i - 1) mod m} - A_i` for all `i in 0..m-1`. Because
    `sum_{i=0}^{m-1} W[i] = 0 (mod 2^64)`, the global `d0` evaluation cancels
    identically for any partition.

    Args:
        offsets: (m,) int64 expansion points `O_i`.
        coeffs: (m, p) int64 coefficients `C_{i,k}`.

    Returns:
        `W` (m, p, p) int64 with `W[i] = A_{(i - 1) mod m} - A_i`, and
        `A_last` (p, p) int64, both indexed `[j, s]`.
    """
    offsets = np.asarray(offsets)
    coeffs = np.asarray(coeffs)
    m, p = coeffs.shape
    A = [[[0] * p for _ in range(p)] for _ in range(m)]
    for i in range(m):
        neg_o = -int(offsets[i])
        for j in range(p):
            for s_ in range(p - j):
                acc = 0
                for k in range(j + s_, p):
                    acc += (
                        int(coeffs[i, k])
                        * math.comb(k, j)
                        * math.comb(k - j, s_)
                        * neg_o ** (k - j - s_)
                    )
                A[i][j][s_] = acc
    W = np.zeros((m, p, p), dtype=np.int64)
    for i in range(m):
        for j in range(p):
            for s_ in range(p):
                W[i, j, s_] = _wrap64(A[(i - 1) % m][j][s_] - A[i][j][s_])
    a_last = np.array(
        [[_wrap64(v) for v in row] for row in A[m - 1]], dtype=np.int64
    )
    return W, a_last


def spline_wrap_tables(offsets, coeffs, poly_nbits: int = 64):
    """Public lookup tables `(W, W_lo, W_hi, A_last)` with wrap correction.

    When `poly_nbits < 64`, polynomials are evaluated in reduced-precision
    shifted coordinates `zh_p, r_p in [0, M_p)` (`M_p = 2^poly_nbits`).
    Whenever `zh_p < r_p`, the ring difference `zh_p - r_p` wraps across `M_p`,
    so the binomial shift `X -> X + M_p` (`S_{j,k} = binom(k, j) M_p^(k - j)`)
    is folded into `(W_lo, W_hi)` at zero extra DCF or online cost.
    """
    W, a_last = spline_tables(offsets, coeffs)
    if poly_nbits >= 64:
        return W, W, W, a_last
    p = coeffs.shape[1]
    mp = 1 << int(poly_nbits)
    S = [
        [math.comb(k, j) * (mp ** (k - j)) if k >= j else 0 for k in range(p)]
        for j in range(p)
    ]

    def matmul64(M1, M2):
        out = np.zeros((p, p), dtype=np.int64)
        for j in range(p):
            for s_ in range(p):
                acc = sum(int(M1[j][k]) * int(M2[k][s_]) for k in range(p))
                out[j, s_] = _wrap64(acc)
        return out

    SmI = [[S[j][k] - (1 if j == k else 0) for k in range(p)] for j in range(p)]
    W_lo = W.copy()
    delta0 = matmul64(SmI, a_last)
    for j in range(p):
        for s_ in range(p):
            W_lo[0, j, s_] = _wrap64(int(W[0, j, s_]) + int(delta0[j, s_]))
    W_hi = W_lo.copy()
    for q in range(1, W.shape[0]):
        W_hi[q] = matmul64(S, W[q])
    return W, W_lo, W_hi, a_last


def _rho(r, p):
    """`(1, -r, r^2, ...)` (N, p) for masks `r` (N,) int64."""
    neg = -r
    pows = [jnp.ones_like(r)]
    for _ in range(1, p):
        pows.append(pows[-1] * neg)
    return jnp.stack(pows, axis=-1)


@_fss_jit(
    static_argnames=("nbits", "p", "index_shift", "poly_shift", "poly_nbits"),
    eager_aes=False,
)
def spline_gen_jit(
    r,
    k0_0,
    k1_0,
    nbits: int,
    p: int,
    index_shift: int = 0,
    poly_shift: int = 0,
    poly_nbits: int = 64,
):
    """Dealer key generation for one spline gate per element.

    Args:
        r: (N,) int64 input masks.
        k0_0: (2, N) party 0 DCF root seeds.
        k1_0: (2, N) party 1 DCF root seeds.
        nbits: comparison bit-width `k`.
        p: payload width (`degree + 1`).
        index_shift: coarse index shift `f - eff_frac`.
        poly_shift: shift for reduced-precision polynomial evaluation.
        poly_nbits: bit-width for reduced-precision polynomial evaluation.

    Returns:
        `(rho, cw_all, v_cw_all, g_cw)`: the payload `rho = (1, -r, r^2, ...)`
        (N, p) (to be secret-shared) and the `N` vector-DCF keys for
        `rho 1{z < (r >> shift) mod 2^k}`.
    """
    mask = jnp.uint64((1 << nbits) - 1) if nbits < 64 else ~jnp.uint64(0)
    if poly_shift > 0:
        r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
        r_k = (r_u >> jnp.uint64(index_shift)) & mask
        p_mask = (
            jnp.uint64((1 << poly_nbits) - 1)
            if poly_nbits < 64
            else ~jnp.uint64(0)
        )
        r_poly = jax.lax.bitcast_convert_type(
            (r_u >> jnp.uint64(poly_shift)) & p_mask, DATATYPE
        )
    else:
        r_idx = (r >> jnp.int64(index_shift)) if index_shift > 0 else r
        r_k = jax.lax.bitcast_convert_type(r_idx, jnp.uint64) & mask
        r_poly = r
    rho = _rho(r_poly, p)
    cw_all, v_cw_all, g_cw = vdcf_gen_jit(
        r_k, rho, k0_0, k1_0, nbits, leaf_bits=spline_leaf_bits(nbits)
    )
    return rho, cw_all, v_cw_all, g_cw


@_fss_jit(
    static_argnames=(
        "nbits",
        "index_shift",
        "poly_shift",
        "poly_nbits",
        "prefix_spec",
    ),
    eager_aes=True,
)
def spline_eval_jit(
    x_hat,
    rho_sh,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    starts,
    W,
    a_last,
    party_id: int,
    nbits: int,
    index_shift: int = 0,
    W_lo=None,
    W_hi=None,
    poly_shift: int = 0,
    poly_nbits: int = 64,
    prefix_spec=None,
    prefix_vals=None,
):
    """Local spline evaluation from the opened `x_hat` (N,) int64.

    Evaluates the gate's one vector DCF at the `m` public starts
    `z_i = (x_hat >> shift) - a_i (mod 2^k)`, forms shares of active polynomial
    coefficients via cyclic telescoping `W`, and evaluates Horner in `x_hat` or
    reduced-precision `xh_poly`.

    Returns (N,) int64 shares of `P_{i*}(x)` at the coefficient scale.
    """
    w_lo = W if W_lo is None else W_lo
    w_hi = W if W_hi is None else W_hi
    if _use_aes_fss():
        return _aes128_spline_eval_jax(
            x_hat,
            rho_sh,
            s_init,
            cw_all,
            v_cw_all,
            g_cw,
            starts,
            W,
            w_lo,
            w_hi,
            a_last,
            party_id,
            nbits,
            index_shift,
            poly_shift,
            poly_nbits,
        )
    if (
        _use_metal_fss()
        and int(x_hat.shape[0]) * int(starts.shape[0]) >= metal_min_elems()
    ):
        return _metal_chacha_spline_eval_jax(
            x_hat,
            rho_sh,
            s_init,
            cw_all,
            v_cw_all,
            g_cw,
            starts,
            W,
            w_lo,
            w_hi,
            a_last,
            party_id,
            nbits,
            index_shift,
            poly_shift,
            poly_nbits,
        )

    mask = jnp.uint64((1 << nbits) - 1) if nbits < 64 else ~jnp.uint64(0)
    if poly_shift > 0:
        p_mask = (
            jnp.uint64((1 << poly_nbits) - 1)
            if poly_nbits < 64
            else ~jnp.uint64(0)
        )
        bias_u64 = jnp.uint64(1) << jnp.uint64(poly_shift + poly_nbits - 1)
        zh_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64) + bias_u64
        xk = (zh_u >> jnp.uint64(index_shift)) & mask
        xh_poly = jax.lax.bitcast_convert_type(
            (zh_u >> jnp.uint64(poly_shift)) & p_mask, DATATYPE
        )
    else:
        xh_idx = (x_hat >> jnp.int64(index_shift)) if index_shift > 0 else x_hat
        xk = jax.lax.bitcast_convert_type(xh_idx, jnp.uint64) & mask
        xh_poly = x_hat
    n = int(xk.shape[0])
    if n == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    m = int(starts.shape[0])
    p = int(g_cw.shape[-1])
    n_leaves = int(g_cw.shape[1])
    leaf_bits = n_leaves.bit_length() - 1

    cw_lo_all = cw_all[:, 0, :]
    cw_hi_all = cw_all[:, 1, :]
    v_cw_p = tuple(v_cw_all[:, :, c] for c in range(p))
    g_cw_lp = tuple(
        tuple(g_cw[:, lb_i, c] for c in range(p)) for lb_i in range(n_leaves)
    )
    rho_p = tuple(rho_sh[:, c] for c in range(p))

    def _eval_tile(
        xk_s, xh_s, rho_s, s0_lo_s, s0_hi_s, cw_lo_s, cw_hi_s, vcw_s, gcw_s
    ):
        if prefix_spec is not None and prefix_vals is not None:
            d_p = _vdcf_eval_prefix_soa(
                xk_s,
                starts,
                s0_lo_s,
                s0_hi_s,
                cw_lo_s,
                cw_hi_s,
                vcw_s,
                gcw_s,
                party_id,
                nbits,
                p,
                leaf_bits,
                prefix_spec,
                prefix_vals,
            )
        else:
            z = (xk_s[None, :] - starts[:, None]) & mask
            d_p = _vdcf_eval_soa(
                z,
                s0_lo_s,
                s0_hi_s,
                cw_lo_s,
                cw_hi_s,
                vcw_s,
                gcw_s,
                party_id,
                nbits,
                p,
                leaf_bits,
            )
        # Fold `b_tab[cnt] = a_last + sum_{xk < starts[q]} W[q]` directly into
        # the 2D `(m, tile_n)` contraction: zero searchsorted, zero gather, and
        # zero 4D `(m, tile_n, p, p)` tensor.
        below = xk_s[None, :] < starts[:, None]
        if poly_shift > 0:
            e_list = []
            for j in range(p):
                ej = a_last[j, 0] * rho_s[0]
                for s in range(1, p):
                    ej = ej + a_last[j, s] * rho_s[s]
                for s in range(p):
                    w_sum = jnp.where(
                        below, W[:, j, s][:, None], jnp.int64(0)
                    ).sum(axis=0)
                    w_eff = jnp.where(
                        below, w_hi[:, j, s][:, None], w_lo[:, j, s][:, None]
                    )
                    ej = ej + w_sum * rho_s[s] + (d_p[s] * w_eff).sum(axis=0)
                e_list.append(ej)
        else:
            d_eff = tuple(
                d_p[s] + jnp.where(below, rho_s[s][None, :], jnp.int64(0))
                for s in range(p)
            )
            e_list = []
            for j in range(p):
                ej = a_last[j, 0] * rho_s[0]
                for s in range(1, p):
                    ej = ej + a_last[j, s] * rho_s[s]
                for s in range(p):
                    ej = ej + (d_eff[s] * W[:, j, s][:, None]).sum(axis=0)
                e_list.append(ej)
        y = e_list[-1]
        for j in range(p - 2, -1, -1):
            y = y * xh_s + e_list[j]
        return y

    lanes = _eval_lanes()
    if m * n <= lanes:
        return _eval_tile(
            xk,
            xh_poly,
            rho_p,
            s_init[0],
            s_init[1],
            cw_lo_all,
            cw_hi_all,
            v_cw_p,
            g_cw_lp,
        )

    budget_n = max(1, lanes // max(m, 1))
    tile_n = min(n, 1 << (budget_n.bit_length() - 1))
    if tile_n >= n:
        return _eval_tile(
            xk,
            xh_poly,
            rho_p,
            s_init[0],
            s_init[1],
            cw_lo_all,
            cw_hi_all,
            v_cw_p,
            g_cw_lp,
        )

    steps = -(-n // tile_n)
    pad = steps * tile_n - n

    def _tile1(a):
        if pad:
            a = jnp.pad(a, (0, pad))
        return a.reshape(steps, tile_n)

    def _tile2(a):
        if pad:
            a = jnp.pad(a, ((0, 0), (0, pad)))
        return a.reshape(a.shape[0], steps, tile_n).swapaxes(0, 1)

    xs = (
        _tile1(xk),
        _tile1(xh_poly),
        tuple(_tile1(r) for r in rho_p),
        _tile1(s_init[0]),
        _tile1(s_init[1]),
        _tile2(cw_lo_all),
        _tile2(cw_hi_all),
        tuple(_tile2(v) for v in v_cw_p),
        tuple(tuple(_tile1(g) for g in gl) for gl in g_cw_lp),
    )

    def tile_step(_, args):
        return None, _eval_tile(*args)

    _, y_tiles = jax.lax.scan(tile_step, None, xs)
    return y_tiles.reshape(steps * tile_n)[:n]


# ------------------------------------------------------------------------------
# Public spline specifications.
# ------------------------------------------------------------------------------


def _gelu(x):
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


_CHEB_T = np.cos(np.pi * (np.arange(256) + 0.5) / 256.0)
_CHEB_PINV = {
    d: np.linalg.pinv(np.vander(_CHEB_T, d + 1, increasing=True))
    for d in (1, 2)
}


def _fit(fn, a, b, origin, degree):
    """Near-minimax fit of `fn` on `[a, b]` in powers of `z = x - origin`.

    Least squares on 256 Chebyshev nodes; local coefficients keep the
    fixed-point rounding error at `O(2^-scale (b - a)^k)` per term.
    """
    half_w = 0.5 * (b - a)
    if degree not in _CHEB_PINV or half_w == 0.0:
        xs = 0.5 * (a + b) + half_w * _CHEB_T
        poly = np.polynomial.Polynomial.fit(
            xs - origin, fn(xs), degree, domain=[a - origin, b - origin]
        )
        return poly.convert().coef
    mid = 0.5 * (a + b)
    c = _CHEB_PINV[degree] @ fn(mid + half_w * _CHEB_T)
    shift = (mid - origin) / half_w
    if degree == 1:
        return np.array([c[0] - c[1] * shift, c[1] / half_w])
    return np.array(
        [
            c[0] - c[1] * shift + c[2] * shift * shift,
            (c[1] - 2.0 * c[2] * shift) / half_w,
            c[2] / (half_w * half_w),
        ]
    )


def _edges(fn_name, params, eff_frac):
    """Interior breakpoints rounded to the coarse grid `2^-eff_frac`."""
    m_in = int(params["intervals"])
    bound = float(params["bound"])
    d = int(params["degree"])
    if fn_name in ("gelu", "silu", "erf", "sigmoid", "tanh"):
        if m_in % 2:
            raise ValueError(f"functions.{fn_name}.intervals must be even")
        if fn_name == "gelu":
            fn = _gelu
        elif fn_name == "silu":
            fn = _silu
        elif fn_name == "erf":
            from scipy.special import erf

            fn = erf
        elif fn_name == "sigmoid":
            fn = _sigmoid
        else:
            fn = np.tanh

        grid = np.linspace(-bound, bound, 4097)
        dx = grid[1] - grid[0]
        deriv = fn(grid)
        for _ in range(d + 1):
            deriv = np.gradient(deriv, dx)
        density = (np.abs(deriv) + 1e-4) ** (1.0 / (d + 1))
        cdf = np.cumsum(density) - density[0]
        cdf = cdf / cdf[-1]
        u = np.linspace(0.0, 1.0, m_in + 1)
        edges = np.interp(u, cdf, grid)
        edges = 0.5 * (edges - edges[::-1])
    elif fn_name == "exp":
        u = np.linspace(np.exp(-bound / 3.0), 1.0, m_in + 1)
        edges = 3.0 * np.log(u)
        edges[0], edges[-1] = -bound, 0.0
    else:
        raise ValueError(f"no spline gate for {fn_name!r}")
    edges_rounded = np.round(edges * (1 << eff_frac)) / (1 << eff_frac)
    return np.unique(edges_rounded)


def _pieces(fn_name, params, f, eff_frac, out_scale=1.0):
    """Pieces `[(start, origin, coef), ...]`: `P(x) = sum_k coef_k (x - o)^k`.

    `start = -inf` marks the piece that wraps through `-2^(input_bits)`.
    Overlaps interior fits by 1 coarse ULP (`delta`) so low-bit truncation
    carries fall cleanly into a fitted polynomial piece.
    """
    if fn_name in POWER_GATES:
        return _power_pieces(fn_name, params, f, eff_frac, out_scale=out_scale)
    if float(out_scale) != 1.0:
        raise ValueError("out_scale != 1.0 is supported only on power gates")
    d = int(params["degree"])
    edges = _edges(fn_name, params, eff_frac)
    lo, hi = float(edges[0]), float(edges[-1])
    delta = (1.0 / (1 << eff_frac)) if eff_frac < f else 0.0

    if fn_name in ("gelu", "silu"):
        fn = _gelu if fn_name == "gelu" else _silu
        tail_lo = np.zeros(1)
        tail_hi = np.array([hi, 1.0])
    elif fn_name == "sigmoid":
        fn = _sigmoid
        tail_lo = np.zeros(1)
        tail_hi = np.array([1.0])
    elif fn_name in ("tanh", "erf"):
        from scipy.special import erf

        fn = erf if fn_name == "erf" else np.tanh
        tail_lo = np.array([-1.0])
        tail_hi = np.array([1.0])
    else:
        fn = np.exp
        tail_lo = np.zeros(1)
        tail_hi = np.array([1.0])

    pieces = [(-np.inf, lo, tail_lo)]
    for i in range(len(edges) - 1):
        a_start = float(edges[i])
        a_fit = a_start - delta
        b_fit = float(edges[i + 1])
        origin = round(0.5 * (a_fit + b_fit) * (1 << f)) / (1 << f)
        pieces.append((a_start, origin, _fit(fn, a_fit, b_fit, origin, d)))

    hi_start = hi + delta if (fn_name == "exp" and delta > 0.0) else hi
    pieces.append((hi_start, hi, tail_hi))
    return pieces


# Tolerance of power-gate pieces: relative, or 1/16 of a precision-f ULP if
# larger, so the output stays accurate below f bits when it keeps
# `spline_scale_bits` extra bits for the next product.
_POWER_REL_TOL = 1e-5
_POWER_ABS_TOL_ULPS = 0.0625
_POWER_EXACT_ULPS = 16

# Power gates `x^p` on the exact `2^-f` grid: name -> (p, x >= 1 known).
# `reciprocal_ge1` is a softmax denominator: 1 / max(x, 1).
POWER_GATES = {
    "inv_sqrt": (-0.5, False),
    "reciprocal": (-1.0, False),
    "reciprocal_ge1": (-1.0, True),
}


def _power_fit_ok(a, b, coef, origin, f, scale, ref_fn):
    """True if the quantized piece meets the tolerance on `[a, b)` (in ULPs)."""
    n = b - a
    if n <= 0:
        return True
    if n <= 129:
        xs = np.arange(a, b, dtype=np.int64)
    else:
        xs = np.unique(
            np.concatenate(
                [np.linspace(a, b - 1, 129).astype(np.int64), [a, b - 1]]
            )
        )
    row = [
        int(round(float(c) * 2.0 ** (scale - k * f)))
        for k, c in enumerate(coef)
    ]
    max_z = max(abs(int(xs[0]) - origin), abs(int(xs[-1]) - origin))
    bound_y = 0
    max_bound = 0
    for c in reversed(row):
        bound_y = bound_y * max_z + abs(c)
        if bound_y > max_bound:
            max_bound = bound_y
    if max_bound < (1 << 62):
        z = xs - np.int64(origin)
        acc = np.full(xs.shape, row[-1], dtype=np.int64)
        for c in reversed(row[:-1]):
            acc = acc * z + np.int64(c)
        got = acc.astype(np.float64) * 2.0**-scale
    else:
        z_list = [int(v) - origin for v in xs]
        acc_list = []
        for zz in z_list:
            y = 0
            for c in reversed(row):
                y = y * zz + c
            acc_list.append(y)
        got = np.array([float(v) for v in acc_list]) * 2.0**-scale
    ref = ref_fn(xs * 2.0**-f)
    tol = np.maximum(_POWER_ABS_TOL_ULPS * 2.0**-f, _POWER_REL_TOL * ref)
    return bool((np.abs(got - ref) <= tol).all())


def _power_pieces(fn_name, params, f, eff_frac, out_scale=1.0):
    """Pieces of a power gate (`POWER_GATES`) on the exact `2^-f` grid.

    Below the fitted range: `x^p` at 1 ULP for `x < 1` ULP and exact
    constants on the first `_POWER_EXACT_ULPS` ULPs, or 1 for `x < 1` when
    `x >= 1` is known. Then greedy pieces up to `bound`, each the widest one
    whose quantized degree-2 or degree-1 fit (centred origin) stays within
    `_POWER_REL_TOL` (or 1/16 ULP), and `bound^p` from `bound` on. Degree 1
    takes over where the `z^2` coefficient, at the gate's shared scale, would
    round too coarsely for wide pieces. Every comparison is exact
    (`frac_bits = f`), so the input mask's carries never move a piece
    boundary.
    """
    if eff_frac != f:
        raise ValueError("power spline gates need frac_bits = poly_bits = f")
    scale_f = float(out_scale)
    if not 0.0 < scale_f <= 1.0:
        raise ValueError(
            f"power gate out_scale must be in (0, 1], got {scale_f}"
        )
    power, ge1 = POWER_GATES[fn_name]
    scale = 2 * f + int(params["coeff_bits"])
    hi_u = int(round(float(params["bound"]) * 2.0**f))
    ulp = 2.0**-f

    if scale_f == 1.0:

        def fn(x):
            return x**power
    else:

        def fn(x):
            return scale_f * (x**power)

    if ge1:
        pieces = [(-np.inf, 0.0, np.array([scale_f]))]
        a = 1 << f
    else:
        pieces = [(-np.inf, 0.0, np.array([fn(ulp)]))]
        for u in range(1, _POWER_EXACT_ULPS):
            pieces.append((u * ulp, u * ulp, np.array([fn(u * ulp)])))
        a = _POWER_EXACT_ULPS
    while a < hi_u:
        best = None
        for d in (2, 1):
            ok, w = None, 1
            while True:
                b = min(a + w, hi_u)
                o = (a + b) // 2
                c = _fit(fn, a * ulp, b * ulp, o * ulp, d)
                if not _power_fit_ok(a, b, c, o, f, scale, fn):
                    break
                ok = (b, o, c)
                if b == hi_u:
                    break
                w *= 2
            if ok is None:
                continue
            lo_b, hi_b = ok[0], min(a + w, hi_u)
            while hi_b - lo_b > max(1, (lo_b - a) // 64):
                mid = (lo_b + hi_b) // 2
                o = (a + mid) // 2
                c = _fit(fn, a * ulp, mid * ulp, o * ulp, d)
                if _power_fit_ok(a, mid, c, o, f, scale, fn):
                    lo_b, ok = mid, (mid, o, c)
                else:
                    hi_b = mid
            if best is None or ok[0] > best[0]:
                best = ok
        if best is None:
            raise ValueError(f"{fn_name}: no piece meets the tolerance at {a}")
        b, o, c = best
        pieces.append((a * ulp, o * ulp, c))
        a = b
    pieces.append((hi_u * ulp, hi_u * ulp, np.array([fn(hi_u * ulp)])))
    return pieces


def power_params(fn_name, fcfg, f):
    """Spline parameters of a power gate (`method: spline`).

    One exact-grid degree-2 gate (`frac_bits = poly_bits = f`) saturating at
    `2^lut_max_bits`, with coefficient scale `58 - log2(max output)` so the
    largest output (`2^(-p f)` at 1 ULP, or 1 when `x >= 1`) fits the 62-bit
    truncation.
    """
    power, ge1 = POWER_GATES[fn_name]
    f = int(f)
    scale = 58 - (0 if ge1 else math.ceil(-power * f))
    return {
        "degree": 2,
        "intervals": 0,
        "bound": float(2.0 ** int(fcfg.lut_max_bits)),
        "input_bits": int(fcfg.spline_input_bits),
        "coeff_bits": scale - 2 * f,
        "frac_bits": f,
        "poly_bits": f,
    }


def power_gate(x, fn_name, fcfg, out_scale: float = 1.0):
    """Evaluates power gate `fn_name` on `x` (2 rounds, 16 B/elem online).

    With `encoder.power_defer_shift`, the output keeps `spline_scale_bits`
    extra bits for the next product; the gate's coefficient scale is too wide
    to defer whole. `encoder.spline_defer_shift` covers only the activation
    and exp gates.
    """
    from prix.config import cfg

    s_cfg = getattr(cfg.encoder, "spline_scale_bits", None)
    defer = (
        bool(getattr(cfg.encoder, "power_defer_shift", False))
        and s_cfg is not None
    )
    f = int(cfg.encoder.precision_bits)
    params = power_params(fn_name, fcfg, f)
    if defer:
        s_out = max(0, min(int(s_cfg), f + int(params["coeff_bits"])))
        if fn_name == "reciprocal_ge1":
            s_out = min(s_out, max(0, 58 - 2 * f - int(s_cfg)))
    else:
        s_out = 0
    if float(out_scale) != 1.0:
        return spline_gate(
            x,
            fn_name,
            params,
            out_bits=s_out,
            out_scale=out_scale,
        )
    return spline_gate(
        x,
        fn_name,
        params,
        out_bits=s_out,
    )


def _effective_poly_and_scale(params, f, eff_frac, target_scale=0):
    d = int(params["degree"])
    raw_pb = params.get("poly_bits")
    poly_bits = f if raw_pb is None else int(raw_pb)
    if poly_bits < 0:
        raise ValueError(f"poly_bits must be >= 0, got {poly_bits}")
    eff_poly = max(eff_frac, min(f, poly_bits))
    if int(target_scale) > 0:
        max_poly = (int(target_scale) - 8) // d
        if max_poly < eff_frac:
            raise ValueError(
                f"target_scale {target_scale} too small for degree {d} and "
                f"frac_bits {eff_frac}"
            )
        eff_poly = min(eff_poly, max_poly)
        scale = int(target_scale)
    else:
        scale = d * eff_poly + int(params["coeff_bits"])
    return eff_poly, scale


@functools.lru_cache(maxsize=64)
def _spec_cached(fn_name, items, precision_bits, target_scale=0, out_scale=1.0):
    params = dict(items)
    f = int(precision_bits)
    d = int(params["degree"])
    if not 1 <= d <= VDCF_MAX_PAYLOAD - 1:
        raise ValueError(
            f"functions.{fn_name}.degree must be in [1, "
            f"{VDCF_MAX_PAYLOAD - 1}], got {d}"
        )
    in_bits = int(params["input_bits"])
    raw_fb = params.get("frac_bits")
    frac_bits = f if raw_fb is None else int(raw_fb)
    if frac_bits < 0:
        raise ValueError(
            f"functions.{fn_name}.frac_bits must be >= 0, got {frac_bits}"
        )
    eff_frac = min(f, frac_bits)
    nbits = eff_frac + in_bits + 1
    if nbits > 64:
        raise ValueError(f"eff_frac + input_bits + 1 = {nbits} exceeds 64")
    if f + in_bits + 1 > 64:
        raise ValueError(f"f + input_bits + 1 = {f + in_bits + 1} exceeds 64")
    eff_poly, scale = _effective_poly_and_scale(
        params, f, eff_frac, target_scale
    )
    if scale > 61:
        raise ValueError(f"coefficient scale {scale} exceeds 61 bits")

    starts, offsets, coeffs = [], [], []
    if eff_poly < f:
        bias_poly = 1 << (eff_poly + in_bits)
        bias_coarse = 1 << (eff_frac + in_bits)
        half_poly = bias_poly
        half_coarse = bias_coarse
        for start, origin, coef in _pieces(
            fn_name, params, eff_poly, eff_frac, out_scale=out_scale
        ):
            o_raw = int(round(origin * (1 << eff_poly)))
            if not -half_poly <= o_raw < half_poly:
                raise ValueError(
                    f"functions.{fn_name}.bound exceeds 2^input_bits"
                )
            o_int = o_raw + bias_poly
            s_raw = (
                -half_coarse
                if np.isinf(start)
                else int(round(start * (1 << eff_frac)))
            )
            if not -half_coarse <= s_raw < half_coarse:
                raise ValueError(
                    f"functions.{fn_name} start exceeds 2^input_bits"
                )
            s_int = s_raw + bias_coarse
            row = [0] * (d + 1)
            for k, c in enumerate(coef[: d + 1]):
                row[k] = int(round(float(c) * 2.0 ** (scale - k * eff_poly)))
            starts.append(s_int)
            offsets.append(o_int)
            coeffs.append(row)
    else:
        half_coarse = 1 << (nbits - 1)
        half_full = 1 << (f + in_bits)
        for start, origin, coef in _pieces(
            fn_name, params, f, eff_frac, out_scale=out_scale
        ):
            o_int = int(round(origin * (1 << f)))
            if not -half_full <= o_int < half_full:
                raise ValueError(
                    f"functions.{fn_name}.bound exceeds 2^input_bits"
                )
            s_int = (
                -half_coarse
                if np.isinf(start)
                else int(round(start * (1 << eff_frac)))
            )
            if not -half_coarse <= s_int < half_coarse:
                raise ValueError(
                    f"functions.{fn_name} start exceeds 2^input_bits"
                )
            row = [0] * (d + 1)
            for k, c in enumerate(coef[: d + 1]):
                row[k] = int(round(float(c) * 2.0 ** (scale - k * f)))
            starts.append(s_int % (1 << nbits))
            offsets.append(o_int)
            coeffs.append(row)

    order = np.argsort(np.array(starts, dtype=np.uint64))
    starts = np.array(starts, dtype=np.uint64)[order]
    offsets = np.array(offsets, dtype=np.int64)[order]
    coeffs = np.array(coeffs, dtype=np.int64)[order]
    if len(np.unique(starts)) != len(starts):
        raise ValueError(f"{fn_name}: redundant starts in spline partition")
    return starts, offsets, coeffs, nbits, scale


SPEC_KEYS = (
    "degree",
    "intervals",
    "bound",
    "input_bits",
    "coeff_bits",
    "frac_bits",
    "poly_bits",
)


def spline_spec(
    fn_name,
    params,
    precision_bits,
    target_scale: int = 0,
    out_scale: float = 1.0,
):
    """Returns `(starts, offsets, coeffs, nbits, scale)` for a spline gate."""
    items = tuple((k, params.get(k)) for k in SPEC_KEYS)
    return _spec_cached(
        fn_name,
        items,
        int(precision_bits),
        int(target_scale),
        float(out_scale),
    )


def spec_args(fn_name, params, precision_bits, target_scale: int = 0):
    """Plain scalar arguments that identify a spline gate (dealer requests)."""
    f = int(precision_bits)
    fb = f if params.get("frac_bits") is None else int(params["frac_bits"])
    pb = f if params.get("poly_bits") is None else int(params["poly_bits"])
    return (
        str(fn_name),
        int(params["degree"]),
        int(params["intervals"]),
        float(params["bound"]),
        int(params["input_bits"]),
        int(params["coeff_bits"]),
        fb,
        f,
        pb,
        int(target_scale),
    )


def spec_from_args(
    fn_name,
    degree,
    intervals,
    bound,
    input_bits,
    coeff_bits,
    frac_bits,
    f=None,
    poly_bits=None,
    target_scale=0,
    out_scale: float = 1.0,
):
    """Inverse of `spec_args`: the gate's public partition and coefficients."""
    if f is None:
        f = frac_bits
        fb = f
    else:
        fb = frac_bits
    pb = f if poly_bits is None else poly_bits
    params = {
        "degree": degree,
        "intervals": intervals,
        "bound": bound,
        "input_bits": input_bits,
        "coeff_bits": coeff_bits,
        "frac_bits": fb,
        "poly_bits": pb,
    }
    return spline_spec(
        fn_name,
        params,
        f,
        int(target_scale),
        out_scale=float(out_scale),
    )


def poly_params_from_args(
    fn_name,
    degree,
    intervals,
    bound,
    input_bits,
    coeff_bits,
    frac_bits,
    f=None,
    poly_bits=None,
    target_scale=0,
):
    """Returns `(index_shift, poly_shift, poly_nbits)` for a spline gate."""
    del fn_name, intervals, bound
    if f is None:
        return 0, 0, 64
    f_int = int(f)
    eff_frac = min(f_int, int(frac_bits))
    index_shift = f_int - eff_frac
    eff_poly, _ = _effective_poly_and_scale(
        {
            "degree": degree,
            "coeff_bits": coeff_bits,
            "poly_bits": poly_bits,
        },
        f_int,
        eff_frac,
        int(target_scale),
    )
    poly_shift = f_int - eff_poly
    poly_nbits = (eff_poly + int(input_bits) + 1) if poly_shift > 0 else 64
    return index_shift, poly_shift, poly_nbits


def index_shift_from_args(
    fn_name,
    degree,
    intervals,
    bound,
    input_bits,
    coeff_bits,
    frac_bits,
    f=None,
    poly_bits=None,
    target_scale=0,
):
    """Shift from fixed-point fractional bits to coarse comparison bits."""
    return poly_params_from_args(
        fn_name,
        degree,
        intervals,
        bound,
        input_bits,
        coeff_bits,
        frac_bits,
        f,
        poly_bits,
        target_scale,
    )[0]


def valid_upper_bound(fcfg, precision_bits):
    """Strict upper bound of exact domain: 2^input_bits - 2^-frac_bits."""
    in_bits = int(fcfg.spline_input_bits)
    f = int(precision_bits)
    fb = (
        f
        if getattr(fcfg, "spline_frac_bits", None) is None
        else int(fcfg.spline_frac_bits)
    )
    eff_frac = min(f, fb)
    delta = (1.0 / (1 << eff_frac)) if eff_frac < f else 0.0
    return float(2**in_bits) - delta


def spline_key_bits(n, p, nbits):
    """One party's key size in bits for `n` gates (128-bit seeds).

    One vector DCF of `cw_lvls = spline_cw_levels(nbits)` internal levels and
    `n_leaves = spline_n_leaves(nbits)` leaf value CWs (4-bit / 16-way leaf
    for `nbits >= 4`), plus shares of the input mask and of `rho`; independent
    of the interval count.
    """
    cw_lvls = spline_cw_levels(nbits)
    n_leaves = spline_n_leaves(nbits)
    per_dcf = cw_lvls * 128 + (cw_lvls + n_leaves) * p * 64
    return n * (per_dcf + (1 + p) * 64)


@functools.lru_cache(maxsize=64)
def _tables_cached(*args, out_scale: float = 1.0):
    _, offsets, coeffs, _, _ = spec_from_args(*args, out_scale=out_scale)
    _, _, poly_nbits = poly_params_from_args(*args)
    return spline_wrap_tables(offsets, coeffs, poly_nbits)


@functools.lru_cache(maxsize=64)
def _prefix_plan_cached(*args, out_scale: float = 1.0):
    starts, _, _, nbits, _ = spec_from_args(*args, out_scale=out_scale)
    return spline_prefix_plan(starts, nbits)


def params_from_cfg(fcfg):
    """Spline parameters from a `cfg.functions.<fn>` node (`spline_*` keys)."""
    return {k: getattr(fcfg, f"spline_{k}", None) for k in SPEC_KEYS}


def accepts_input_precision(params, p_in, f):
    """True if a gate can read an input at precision `p_in` without a shift.

    A deferred GEMM output (`encoder.matmul_defer_shift`) arrives at `p_in`
    up to 2f. The gate's interval index (`x_hat >> (p_in - frac_bits)`) and
    reduced-precision polynomial (`x_hat >> (p_in - poly_bits)`) read the
    masked input at any scale when `encoder.truncation == "prob"` (shifting the
    opened input locally is cutoff-revealing and disabled under `sigma_ars`),
    so the input's extra bits cost nothing as long as `p_in + input_bits + 1`
    fits the ring and both shifts stay positive.
    """
    from prix.config import cfg

    p_in, f = int(p_in), int(f)
    if p_in == f:
        return True
    if p_in < f or cfg.encoder.truncation != "prob":
        return False
    fb = params.get("frac_bits")
    pb = params.get("poly_bits")
    eff_frac = p_in if fb is None else min(p_in, int(fb))
    eff_poly = p_in if pb is None else max(eff_frac, min(p_in, int(pb)))
    return (
        p_in + int(params["input_bits"]) + 1 <= 64
        and eff_frac < p_in
        and eff_poly < p_in
    )


def spline_gate(x, fn_name, params, out_bits=None, out_scale: float = 1.0):
    """Evaluates the spline gate for `fn_name` on `Array` `x`.

    - Round 1: open `x_hat = x + r_in` (8 B/elem); evaluate the gate's vector
      DCF at the `m` interval starts and the polynomial locally.
    - If `cfg.encoder.spline_defer_shift: True`, returns shares at scale
      `2^scale` directly in 1 round (8 B/elem) for downstream folding into GEMM.
    - Otherwise truncates by `scale - f` (`x.trunc_pr`, 2 rounds total).
    - `out_bits=s` instead always truncates by `scale - f - s` (2 rounds) and
      returns shares at precision `f + s`, for gates whose coefficient scale is
      too wide to defer whole.
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.array import _to_base_precision
    from prix.config import cfg
    from prix.dealer import get_dealer

    comm.check_fss_parties()
    ws = comm.get().get_world_size()
    if ws != 2:
        raise ValueError(
            "Spline gates (method: 'spline') are 2-party only, got "
            f"world_size={ws}."
        )
    f_out = int(cfg.encoder.precision_bits)
    if not accepts_input_precision(params, int(x.precision), f_out):
        x = _to_base_precision(x)
        if int(x.precision) < f_out:
            x = x.clone()
            x.encode_(f_out)
    f = int(x.precision)
    defer = out_bits is None and bool(
        getattr(cfg.encoder, "spline_defer_shift", False)
    )
    target_scale = 0
    if defer:
        s_cfg = getattr(cfg.encoder, "spline_scale_bits", None)
        if s_cfg is not None:
            target_scale = f_out + int(s_cfg)
    starts, offsets, coeffs, nbits, scale = spline_spec(
        fn_name, params, f, target_scale, out_scale=float(out_scale)
    )
    s_out = 0 if out_bits is None else int(out_bits)
    if not defer and scale - f_out - s_out < 0:
        raise ValueError(
            f"spline gate scale {scale} < precision {f_out} + out_bits {s_out}"
        )
    shape = x.size()
    flat = x.share.reshape(-1)
    s_args = spec_args(fn_name, params, f, target_scale)
    shift, poly_shift, poly_nbits = poly_params_from_args(*s_args)
    if (shift > 0 or poly_shift > 0) and cfg.encoder.truncation != "prob":
        raise ValueError(
            "Coarse-indexed or reduced-precision spline gates "
            f"(index_shift={shift}, poly_shift={poly_shift}) locally shift "
            "the opened masked input and realize only Curl's cutoff-revealing "
            "functionality; set encoder.truncation='prob' or set "
            f"spline_frac_bits=spline_poly_bits={f}."
        )
    selector = cfg.encoder.spline_selector
    if selector not in ("vdcf", "grotto"):
        raise ValueError(
            "encoder.spline_selector must be 'vdcf' or 'grotto', got "
            f"{selector!r}"
        )
    if int(flat.size) == 0:
        out = x.clone()
        out.precision = scale if defer else (f_out + s_out)
        return out
    W, W_lo, W_hi, a_last = _tables_cached(*s_args, out_scale=float(out_scale))
    if selector == "grotto":
        from prix.fss import grotto

        y = grotto.grotto_eval(
            flat,
            shape,
            s_args,
            starts,
            W,
            W_lo,
            W_hi,
            a_last,
            nbits,
            shift,
            poly_shift,
            poly_nbits,
            x.device,
        )
    elif selector == "vdcf":
        party_id = comm.get().get_rank()
        r_sh, rho_sh, s_init, cw_all, v_cw_all, g_cw = (
            get_dealer().generate_spline_key(
                tuple(shape), *s_args, device=x.device
            )
        )
        x_hat = comm.get().all_reduce(flat + r_sh.reshape(-1), op="sum")
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        if is_symbolic_mode():
            y = _MetaShare((int(flat.size),), np.int64)
        else:
            if _use_aes_fss() or _use_metal_fss():
                prefix_spec, prefix_vals = None, None
            else:
                prefix_spec, prefix_vals_np = _prefix_plan_cached(
                    *s_args, out_scale=float(out_scale)
                )
                prefix_vals = (
                    None
                    if prefix_vals_np is None
                    else jax.tree.map(jnp.asarray, prefix_vals_np)
                )
            y = spline_eval_jit(
                x_hat,
                rho_sh,
                s_init,
                cw_all,
                v_cw_all,
                g_cw,
                jnp.asarray(starts),
                jnp.asarray(W),
                jnp.asarray(a_last),
                party_id,
                nbits,
                shift,
                jnp.asarray(W_lo),
                jnp.asarray(W_hi),
                poly_shift,
                poly_nbits,
                prefix_spec,
                prefix_vals,
            )
    else:
        raise ValueError(
            "encoder.spline_selector must be 'vdcf' or 'grotto', got "
            f"{selector!r}"
        )
    if defer:
        return Array.from_shares(
            y.reshape(shape),
            precision=scale,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    out = Array.from_shares(
        y.reshape(shape),
        precision=f_out,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    out = out.trunc_pr(62, scale - f_out - s_out)
    out.precision = f_out + s_out
    return out

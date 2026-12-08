#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Wave Section 6.2 full-domain bior(5,3) LUT protocol."""

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.diagnostics import ringprobe
from prix.encoder import to_jax
from prix.fss import wave as _wave
from prix.fss.comparisons import _dpf_eval_lt_batched_soa
from prix.fss.comparisons import dpf_eval_lt_jit
from prix.fss.comparisons import dpf_gen_jit
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_grotto_window_parities_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block_split
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _dpf_expand_full_tree_soa_xla
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _metal_chacha_grotto_window_parities_jax
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_mask
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems
from prix.fss.truncation import _dcf_eval_arith_xla_jit
from prix.fss.truncation import dcf_eval_arith_jit
from prix.fss.truncation import dcf_gen_arith_jit
from prix.fss.wave import _bior_coeffs
from prix.fss.wave import _i64_binary_matmul
from prix.fss.wave import _lut_chunk
from prix.fss.wave import _lut_output
from prix.fss.wave import _lut_scale_bits
from prix.fss.wave import _split_wave_open_jit
from prix.fss.wave import _wave_bior_r2_jit


@_fss_jit(static_argnames=("party_id", "nbits", "J", "j_depth"))
def _grotto_window_parities_aes_jit(
    e_val, s_init, cw_all, party_id: int, nbits: int, J: int, j_depth: int
):
    e_u = jax.lax.bitcast_convert_type(e_val, jnp.uint64)
    return _aes128_grotto_window_parities_jax(
        e_u, s_init, cw_all, party_id, nbits, J, j_depth
    )


def _grotto_window_parities_soa_xla(
    e_val, s_init, cw_all, party_id: int, nbits: int, J: int, j_depth: int
):
    """SoA XLA window parity evaluation on the active `2^J + 1` window nodes."""
    zero = jnp.uint64(0)
    one = jnp.uint64(1)
    zero32 = jnp.uint32(0)
    one32 = jnp.uint32(1)
    rounds = _chacha_rounds()
    up = int(nbits) - int(J) - int(j_depth)
    n = int(e_val.shape[0])
    e = jax.lax.bitcast_convert_type(e_val, jnp.uint64) & _u64_mask(nbits)
    e_lo = e & _u64_mask(j_depth) if j_depth > 0 else jnp.zeros_like(e)
    e_hi = e >> jnp.uint64(j_depth) if j_depth > 0 else e
    off = (e_hi & _u64_mask(J)).astype(jnp.int32)

    s0_lo_base = s_init[0] & _SEED_MASK
    s0_hi_base = s_init[1]
    t_init32 = jnp.uint32(int(party_id) & 1)
    s_lo = jnp.broadcast_to(s0_lo_base[None, :], (2, n))
    s_hi = jnp.broadcast_to(s0_hi_base[None, :], (2, n))
    t32 = jnp.full((2, n), t_init32, dtype=jnp.uint32)

    if up > 0:
        blk0 = e_hi >> jnp.uint64(J)
        blks = jnp.stack([blk0, blk0 + one]) & _u64_mask(up)  # (2, n)
        blks_lo32, blks_hi32 = _u64_to_u32_pair(blks)
        up_shifts = jnp.arange(up - 1, -1, -1, dtype=jnp.uint32)

        def down_body(carry, step_in):
            s_lo_k, s_hi_k, t32_k = carry
            sh, clo, chi = step_in
            t_mask = zero - t32_k.astype(jnp.uint64)
            go_r32 = _bit_at_u32(blks_lo32, blks_hi32, sh)
            r_m32 = zero32 - go_r32
            l_m32 = ~r_m32

            w = _chacha_block_split(
                s_lo_k,
                s_hi_k,
                0x50524734,
                rounds,
                barrier=True,
                word_slice=slice(0, 10),
            )
            w_s_lo = (w[0] & l_m32) | (w[4] & r_m32)
            w_s_hi = (w[1] & l_m32) | (w[5] & r_m32)
            w_s2_lo = (w[2] & l_m32) | (w[6] & r_m32)
            w_s2_hi = (w[3] & l_m32) | (w[7] & r_m32)
            w_t = (w[8] & l_m32) | (w[9] & r_m32)

            s_nr_lo = _u64(w_s_lo, w_s_hi) & _SEED_MASK
            s_nr_hi = _u64(w_s2_lo, w_s2_hi)
            t_nr32 = w_t & one32

            cw_lo = clo[None, :]
            cw_hi = chi[None, :]
            t_cw32 = (cw_lo.astype(jnp.uint32) >> go_r32) & one32
            s_next_lo = s_nr_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
            s_next_hi = s_nr_hi ^ (cw_hi & t_mask)
            t_next32 = t_nr32 ^ (t32_k & t_cw32)
            return (s_next_lo, s_next_hi, t_next32), None

        (s_lo, s_hi, t32), _ = jax.lax.scan(
            down_body,
            (s_lo, s_hi, t32),
            (up_shifts, cw_all[:up, 0], cw_all[:up, 1]),
        )

    s_lo, s_hi, t32 = _dpf_expand_full_tree_soa_xla(
        s_lo, s_hi, t32, cw_all[up : up + J, 0], cw_all[up : up + J, 1], J
    )

    # Slice the `2^J + 1` active window nodes BEFORE the `j_depth` loop
    # (halving the low-level ChaCha evaluations vs evaluating all `2^(J+1)`).
    win_len = (1 << J) + 1
    idx_win = off[None, :] + jnp.arange(win_len, dtype=jnp.int32)[:, None]
    P32 = jnp.take_along_axis(t32, idx_win, axis=0)

    if j_depth > 0:
        s_lo_w = jnp.take_along_axis(s_lo, idx_win, axis=0)
        s_hi_w = jnp.take_along_axis(s_hi, idx_win, axis=0)
        e_lo32, e_hi32 = _u64_to_u32_pair(e_lo)
        low_shifts = jnp.arange(j_depth - 1, -1, -1, dtype=jnp.uint32)
        beta0 = jnp.zeros_like(P32)

        def low_body(carry, step_in):
            s_lo_k, s_hi_k, t32_k, beta_k = carry
            sh, clo, chi = step_in
            t_mask = zero - t32_k.astype(jnp.uint64)
            go_r32 = _bit_at_u32(e_lo32, e_hi32, sh)[None, :]
            r_m32 = zero32 - go_r32
            l_m32 = ~r_m32

            w = _chacha_block_split(
                s_lo_k,
                s_hi_k,
                0x50524734,
                rounds,
                barrier=True,
                word_slice=slice(0, 10),
            )
            w_s_lo = (w[0] & l_m32) | (w[4] & r_m32)
            w_s_hi = (w[1] & l_m32) | (w[5] & r_m32)
            w_s2_lo = (w[2] & l_m32) | (w[6] & r_m32)
            w_s2_hi = (w[3] & l_m32) | (w[7] & r_m32)
            w_t = (w[8] & l_m32) | (w[9] & r_m32)

            s_nr_lo = _u64(w_s_lo, w_s_hi) & _SEED_MASK
            s_nr_hi = _u64(w_s2_lo, w_s2_hi)
            t_nr32 = w_t & one32

            cw_lo = clo[None, :]
            cw_hi = chi[None, :]
            cw_lo32 = cw_lo.astype(jnp.uint32)
            t_cw32 = (cw_lo32 >> go_r32) & one32
            t_cw_r32 = (cw_lo32 >> one32) & one32

            s_next_lo = s_nr_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
            s_next_hi = s_nr_hi ^ (cw_hi & t_mask)
            t_next32 = t_nr32 ^ (t32_k & t_cw32)
            t_r32 = (w[9] & one32) ^ (t32_k & t_cw_r32)
            beta_next = beta_k ^ ((one32 - go_r32) & t_r32)
            return (s_next_lo, s_next_hi, t_next32, beta_next), None

        (_, _, t_end32, beta_end), _ = jax.lax.scan(
            low_body,
            (s_lo_w, s_hi_w, P32, beta0),
            (
                low_shifts,
                cw_all[up + J : up + J + j_depth, 0],
                cw_all[up + J : up + J + j_depth, 1],
            ),
        )
        B32 = (beta_end ^ t_end32) & one32
    else:
        B32 = P32

    out32 = B32[:-1] ^ P32[1:] ^ B32[1:]
    return out32.astype(jnp.bool_) if J > 5 else out32.astype(jnp.uint64)


@_fss_jit(
    static_argnames=("party_id", "nbits", "J", "j_depth"), eager_aes=False
)
def _grotto_window_parities_xla_jit(
    e_val, s_init, cw_all, party_id: int, nbits: int, J: int, j_depth: int
):
    """XLA implementation of `grotto_window_parities_jit` for ChaCha / TPU."""
    return _grotto_window_parities_soa_xla(
        e_val, s_init, cw_all, party_id, nbits, J, j_depth
    )


def grotto_window_parities_jit(
    e_val, s_init, cw_all, party_id: int, nbits: int, J: int, j_depth: int
):
    """XOR shares of the window one-hot from one `nbits`-level DPF.

    The DPF is for the point `alpha` (the mask). Segment `i < 2^J` is
    `alpha in [E + i 2^j, E + (i + 1) 2^j)` (mod 2^nbits) for the public
    `E = e_val`. With `Y_i = (E >> j) + i`, `P(Y) = 1{alpha >> j == Y}` and
    `B(Y) = P(Y) 1{alpha mod 2^j >= E mod 2^j}`, segment `i` is
    `B(Y_i) ^ P(Y_{i+1}) ^ B(Y_{i+1})` (Grotto's prefix parities). The
    `2^J + 1` nodes `Y_i` lie in two adjacent blocks of `2^J` nodes at depth
    `nbits - j`: each party descends to both block roots along their public
    path, expands `J` levels, and walks the low `j` levels along `E mod 2^j`,
    adding the right sibling's control bit whenever the path goes left.

    Returns `(2^J, N)` bits (`bool` for `J > 5`, `uint64` otherwise).
    """
    if _use_aes_fss():
        return _grotto_window_parities_aes_jit(
            e_val,
            s_init,
            cw_all,
            int(party_id),
            int(nbits),
            int(J),
            int(j_depth),
        )
    if (
        _use_metal_fss()
        and (1 << int(J)) * int(e_val.size) >= metal_min_elems()
    ):
        return _metal_chacha_grotto_window_parities_jax(
            e_val,
            s_init,
            cw_all,
            int(party_id),
            int(nbits),
            int(J),
            int(j_depth),
        )
    return _grotto_window_parities_xla_jit(
        e_val, s_init, cw_all, int(party_id), int(nbits), int(J), int(j_depth)
    )


def wave_full_tuple_rows(linear: bool) -> int:
    """Product-correlation rows: Wave's 8-tuple, plus 5 for a linear tail."""
    return 13 if linear else 8


@_fss_jit(static_argnames=("nbits", "j_depth", "linear"), eager_aes=False)
def wave_full_gen_jit(
    r,
    k0_dpf,
    k1_dpf,
    k0_dcf,
    k1_dcf,
    masks,
    nbits: int,
    j_depth: int,
    linear: bool,
):
    """Dealer keys for the full-domain Wave bior(5,3) LUT (Section 6.2).

    Args:
        r: (N,) int64 masks; the parties open `x_open = r - a`.
        k0_dpf: (2, N) party 0 DPF root seeds.
        k1_dpf: (2, N) party 1 DPF root seeds.
        k0_dcf: (2, N) party 0 DCF root seeds.
        k1_dcf: (2, N) party 1 DCF root seeds.
        masks: (5, N) int64 uniform `U, A, B, X, D` (D unused unless linear).
        nbits: DPF depth (the full input width).
        j_depth: low bits `j` interpolated inside a table bin.
        linear: whether a tail is linear in the input (adds the `D` rows).

    Returns:
        `(cw_dpf, r_lo, cw_dcf, v_cw_dcf, g_cw_dcf, rows)`: the DPF for the
        point `r mod 2^nbits`, the low-bit DCF of Wave's `bior` mode and the
        product correlation `U, A, B, X, AX - B, UX, UA, U(AX - B)` (then
        `D, UD, Dr, Ur, UDr` when `linear`), to be secret-shared.
    """
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    lo_mask = _u64_mask(j_depth)
    r_lo = r_u & lo_mask
    alpha_lo = lo_mask - r_lo
    cw_dpf = dpf_gen_jit(r_u & _u64_mask(nbits), k0_dpf, k1_dpf, nbits)
    cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
        alpha_lo, k0_dcf, k1_dcf, j_depth
    )
    U, A, B, X, D = (masks[i] for i in range(5))
    axmb = A * X - B
    rows = [U, A, B, X, axmb, U * X, U * A, U * axmb]
    if linear:
        rows += [D, U * D, D * r, U * r, U * D * r]
    return (
        cw_dpf,
        jax.lax.bitcast_convert_type(r_lo, DATATYPE),
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        jnp.stack(rows, axis=0),
    )


@_fss_jit(static_argnames=("nbits", "J", "j_depth"), eager_aes=False)
def _wave_full_pre_jit(x_open, nbits: int, J: int, j_depth: int):
    """Prepare batched boundary threshold queries and low-bit split."""
    mask = _u64_mask(nbits)
    e = jax.lax.bitcast_convert_type(x_open, jnp.uint64) & mask
    v_win = (e + (jnp.uint64(1) << jnp.uint64(J + j_depth))) & mask
    v_half = (e + (jnp.uint64(1) << jnp.uint64(nbits - 1))) & mask
    qs = (jnp.stack([v_win, v_half, e], axis=0) - jnp.uint64(1)) & mask
    _, x_lo, z_lo = _split_wave_open_jit(x_open, int(J), np.int32(j_depth))
    return v_win, v_half, e, qs, x_lo, z_lo


@_fss_jit(static_argnames=("party_id", "J", "linear"), eager_aes=False)
def _wave_full_r1_tail_jit(
    seg,
    lts,
    v_win,
    v_half,
    e,
    x_lo,
    r_lo_sh,
    borrow_sh,
    c0_aug,
    c1_aug,
    d_aug,
    t_sh,
    j_depth_i32: jnp.ndarray,
    party_id: int,
    J: int,
    linear: bool,
):
    first = jnp.uint64(1 if int(party_id) == 0 else 0)
    q_win = jnp.where(v_win == jnp.uint64(0), first, lts[0])
    q_half = jnp.where(v_half == jnp.uint64(0), first, lts[1])
    q_e = jnp.where(e == jnp.uint64(0), first, lts[2])
    right = q_win ^ q_half ^ jnp.where(v_win > v_half, first, jnp.uint64(0))
    left = q_half ^ q_e ^ jnp.where(v_half > e, first, jnp.uint64(0))
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    if J <= 5:
        p = jnp.concatenate([seg, right[None], left[None]], axis=0)
        v = p.astype(DATATYPE) * jnp.int64(1 - 2 * int(party_id))
        u_sh = v.sum(axis=0)
        a_sh = (v * c1_aug[:, None]).sum(axis=0)
        b_sh = (v * c0_aug[:, None]).sum(axis=0)
        d_sh = (v * d_aug[:, None]).sum(axis=0) if linear else None
    else:
        p = jnp.concatenate(
            [
                seg.astype(jnp.bool_),
                right[None].astype(jnp.bool_),
                left[None].astype(jnp.bool_),
            ],
            axis=0,
        )
        w_rows = [jnp.ones_like(c1_aug), c1_aug, c0_aug]
        if linear:
            w_rows.append(d_aug)
        W = jnp.stack(w_rows, axis=0)
        res = _i64_binary_matmul(W, p, pid)
        u_sh, a_sh, b_sh = res[0], res[1], res[2]
        d_sh = res[3] if linear else None

    sh = jnp.clip(jnp.asarray(j_depth_i32, dtype=DATATYPE), 0, 63)
    x_lsb_sh = r_lo_sh + (jnp.int64(1) << sh) * borrow_sh
    if int(party_id) == 0:
        x_lsb_sh = x_lsb_sh - jax.lax.bitcast_convert_type(x_lo, DATATYPE)
    rows = [
        u_sh + t_sh[0],
        a_sh + t_sh[1],
        b_sh + t_sh[2],
        x_lsb_sh + t_sh[3],
    ]
    if linear:
        rows.append(d_sh + t_sh[8])
    return jnp.stack(rows, axis=0)


@_fss_jit(
    static_argnames=("party_id", "nbits", "J", "j_depth", "linear", "chunk"),
    eager_aes=False,
)
def _wave_full_r1_xla_jit(
    x_open,
    r_lo_sh,
    s_dpf,
    cw_dpf,
    s_dcf,
    cw_dcf,
    v_cw_dcf,
    g_cw_dcf,
    c0_aug,
    c1_aug,
    d_aug,
    t_sh,
    party_id: int,
    nbits: int,
    J: int,
    j_depth: int,
    linear: bool,
    chunk: int,
):
    """Fused XLA Round 1 scanning VMEM-sized tiles inside one compiled call."""
    n = int(x_open.shape[0])
    out_rows = 5 if linear else 4

    def eval_tile(xo, rl, sp, cw, sd, cwd, vd, gd, t):
        v_win, v_half, e, qs, x_lo, z_lo = _wave_full_pre_jit(
            xo, int(nbits), int(J), int(j_depth)
        )
        seg = _grotto_window_parities_soa_xla(
            xo, sp, cw, int(party_id), int(nbits), int(J), int(j_depth)
        )
        lts = _dpf_eval_lt_batched_soa(
            qs,
            sp[0],
            sp[1],
            cw[:, 0],
            cw[:, 1],
            int(party_id),
            int(nbits),
            False,
        )
        if int(j_depth) == 0:
            borrow_sh = jnp.zeros(z_lo.shape, dtype=DATATYPE)
        else:
            if int(cwd.shape[0]) == 0:
                cwd_use = jnp.zeros((1,) + cwd.shape[1:], dtype=cwd.dtype)
                vd_use = jnp.zeros((1,) + vd.shape[1:], dtype=vd.dtype)
            else:
                cwd_use, vd_use = cwd, vd
            borrow_sh = _dcf_eval_arith_xla_jit(
                z_lo, sd, cwd_use, vd_use, gd, int(party_id), np.int32(j_depth)
            )
        return _wave_full_r1_tail_jit(
            seg,
            lts,
            v_win,
            v_half,
            e,
            x_lo,
            rl,
            borrow_sh,
            c0_aug,
            c1_aug,
            d_aug,
            t,
            np.int32(j_depth),
            int(party_id),
            int(J),
            bool(linear),
        )

    return _wave._scan_last_axis(
        eval_tile,
        (
            x_open,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            t_sh,
        ),
        n,
        int(chunk),
        out_rows,
    )


def _wave_full_r1_jit(
    x_open,
    r_lo_sh,
    s_dpf,
    cw_dpf,
    s_dcf,
    cw_dcf,
    v_cw_dcf,
    g_cw_dcf,
    c0_aug,
    c1_aug,
    d_aug,
    t_sh,
    party_id: int,
    nbits: int,
    J: int,
    j_depth: int,
    linear: bool,
):
    """Round 1: masked `(u, a, b, x_lsb[, d])` from one full-domain DPF."""
    v_win, v_half, e, qs, x_lo, z_lo = _wave_full_pre_jit(
        x_open, int(nbits), int(J), int(j_depth)
    )
    seg = grotto_window_parities_jit(
        x_open, s_dpf, cw_dpf, int(party_id), int(nbits), int(J), int(j_depth)
    )
    lts = dpf_eval_lt_jit(
        qs, s_dpf[:, None, :], cw_dpf[:, :, None, :], int(party_id), int(nbits)
    )
    borrow_sh = dcf_eval_arith_jit(
        z_lo, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, int(party_id), int(j_depth)
    )
    return _wave_full_r1_tail_jit(
        seg,
        lts,
        v_win,
        v_half,
        e,
        x_lo,
        r_lo_sh,
        borrow_sh,
        c0_aug,
        c1_aug,
        d_aug,
        t_sh,
        np.int32(j_depth),
        int(party_id),
        int(J),
        bool(linear),
    )


@_fss_jit(static_argnames=("linear",), eager_aes=False)
def _wave_full_r2_jit(hat, x_open, r_sh, t_sh, is_rank0, linear: bool):
    """Round 2: `u (a x_lsb + b + d (r - x_open))`, all at scale 2^(f + s)."""
    y = _wave_bior_r2_jit(hat[:4], t_sh[:8], is_rank0)
    if not linear:
        return y
    uu, dd = hat[0], hat[4]
    U, D, UD, Dr, Ur, UDr = (
        t_sh[0],
        t_sh[8],
        t_sh[9],
        t_sh[10],
        t_sh[11],
        t_sh[12],
    )
    ud = uu * dd
    udr = ud * r_sh - uu * Dr - dd * Ur + UDr
    ud_sh = jnp.where(is_rank0, ud, jnp.int64(0)) - uu * D - dd * U + UD
    return y + udr - x_open * ud_sh


def wave_bior_full_lut(x, luts, truncation, left, right):
    """Wave bior(5,3) LUT on the full input domain (Wave Section 6.2).

    `x` is the table input (the caller's input shifted so that the table
    window is `[0, 2^(J + j))`); `left` and `right` are `(c, d)` tails
    `c + d x` for `x` below and above the window, in real units.

    One `nbits`-level DPF for the mask selects among the `2^J` window bins
    and the two tails (Grotto prefix parities), and Wave's generalized Beaver
    product evaluates the selected line:
      - Round 1 (8 B/elem): open `x_open = r - a`.
      - Round 2 (32 B/elem, 40 B with a linear tail): open the masked
        `(u, a, b, x_lsb[, d])` and evaluate `u (a x_lsb + b + d x)` locally.
    The output keeps `s` extra bits (`encoder.lut_scale_bits`), handled as in
    `wave_bior_lut`.
    """
    ringprobe.record("lut_in", x.share)
    from prix.dealer import get_dealer

    comm.check_fss_parties()
    ws = comm.get().get_world_size()
    if ws != 2:
        raise ValueError(
            f"wave_bior_full_lut is 2-party only, got world_size={ws}"
        )
    if int(x.share.size) == 0:
        out = x.clone()
        out.precision = int(cfg.encoder.precision_bits)
        return out

    luts_jax = to_jax(luts, device=x.device, dtype=DATATYPE)
    size = int(luts_jax.shape[-1])
    J = int(round(np.log2(size)))
    if (1 << J) != size or luts_jax.ndim != 2:
        raise ValueError(
            "wave_bior_full_lut requires one (2, 2^J) table, got shape "
            f"{tuple(luts_jax.shape)}"
        )
    j_depth = int(truncation)
    if j_depth <= 0:
        raise ValueError(
            f"wave_bior_full_lut requires truncation > 0, got {j_depth}"
        )
    from prix.fss.comparisons import get_fss_nbits

    nbits = get_fss_nbits()
    if J + j_depth >= nbits:
        raise ValueError(
            f"table window 2^{J + j_depth} must be below 2^{nbits}"
        )
    f = int(cfg.encoder.precision_bits)
    s_out = _lut_scale_bits(j_depth)
    c0, c1 = _bior_coeffs(luts_jax[0], luts_jax[1], j_depth, s_out)
    (c_l, d_l), (c_r, d_r) = left, right
    scale = float(2 ** (f + s_out))
    tails_c = jnp.asarray(
        [round(c_r * scale), round(c_l * scale)], dtype=DATATYPE
    )
    linear = bool(d_l or d_r)
    if any(
        float(d) * (1 << s_out) != round(float(d) * (1 << s_out))
        for d in (d_l, d_r)
    ):
        raise ValueError("tail slopes must be multiples of 2^-s")
    c0_aug = jnp.concatenate([c0.astype(DATATYPE), tails_c])
    c1_aug = jnp.concatenate([c1.astype(DATATYPE), jnp.zeros(2, DATATYPE)])
    d_aug = jnp.concatenate(
        [
            jnp.zeros(size, DATATYPE),
            jnp.asarray(
                [round(d_r * (1 << s_out)), round(d_l * (1 << s_out))],
                dtype=DATATYPE,
            ),
        ]
    )

    shape = x.size()
    x_flat = x.share.reshape(-1)
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    (
        r_sh,
        r_lo_sh,
        s_dpf,
        cw_dpf,
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        t_sh,
    ) = get_dealer().generate_wave_full_key(
        shape,
        J=J,
        j_depth=j_depth,
        nbits=nbits,
        linear=linear,
        device=x.device,
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        n_tot = int(x_flat.size)
        comm.get().all_reduce(_MetaShare((n_tot,), np.int64), op="sum")
        comm.get().all_reduce(
            _MetaShare((5 if linear else 4, n_tot), np.int64), op="sum"
        )
        return _lut_output(
            _MetaShare((n_tot,), np.int64), s_out, shape, x.device
        )
    x_open = comm.get().all_reduce(r_sh.reshape(-1) - x_flat, op="sum")
    chunk = _lut_chunk(size)
    if _use_aes_fss() or _use_metal_fss():
        hat_sh = _wave._map_chunks(
            lambda xo, rl, sp, cw, sd, cwd, vd, gd, t: _wave_full_r1_jit(
                xo,
                rl,
                sp,
                cw,
                sd,
                cwd,
                vd,
                gd,
                c0_aug,
                c1_aug,
                d_aug,
                t,
                party_id,
                nbits,
                J,
                j_depth,
                linear,
            ),
            int(x_flat.size),
            chunk,
            [
                x_open,
                r_lo_sh,
                s_dpf,
                cw_dpf,
                s_dcf,
                cw_dcf,
                v_cw_dcf,
                g_cw_dcf,
                t_sh,
            ],
        )
    else:
        hat_sh = _wave_full_r1_xla_jit(
            x_open,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            c0_aug,
            c1_aug,
            d_aug,
            t_sh,
            int(party_id),
            int(nbits),
            int(J),
            int(j_depth),
            bool(linear),
            int(chunk),
        )
    hat = comm.get().all_reduce(hat_sh, op="sum")
    y_raw = _wave_full_r2_jit(
        hat, x_open, r_sh.reshape(-1), t_sh, is_rank0, linear
    )
    return _lut_output(y_raw, s_out, shape, x.device)

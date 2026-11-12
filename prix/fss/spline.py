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
- `spline_gate`: the online protocol, `fusefss_spec`: the public partitions
  and fitted coefficients.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_spline_eval_jax
from prix.fss.primitives import _aes128_vdcf_eval_jax
from prix.fss.primitives import _aes128_vdcf_gen_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _cw_pack
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _lane_select
from prix.fss.primitives import _smask
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss

VDCF_MAX_PAYLOAD = 3
_EVAL_LANES = 1 << 19
_VCF_BASE_NONCE = 0x56434630  # Nonce base "VCF0" (child 0: VCF0, child 1: VCF1)


def _chacha_vdcf_child(seed, branch, barrier: bool = False):
    """Expands tree seeds `(2, ...)` to `(child_seed, child_t, child_v)`.

    Runs ONE ChaCha block keyed by `seed` with branch nonce
    `0x56434630 + branch`. `branch` can be a scalar int or a uint32 array
    of shape `seed.shape[1:]`.
    """
    nonce = jnp.uint32(_VCF_BASE_NONCE) + jnp.asarray(branch, dtype=jnp.uint32)
    w = _chacha_block(seed, nonce, _chacha_rounds())
    if barrier:
        w = jax.lax.optimization_barrier(w[:12])
    s = _lane_select(_u64(w[0], w[1]) & _SEED_MASK, _u64(w[2], w[3]))
    t = w[4].astype(jnp.uint64) & jnp.uint64(1)
    bc = functools.partial(jax.lax.bitcast_convert_type, new_dtype=DATATYPE)
    v = jnp.stack(
        [bc(_u64(w[6], w[7])), bc(_u64(w[8], w[9])), bc(_u64(w[10], w[11]))],
        axis=-1,
    )
    return s, t, v


@_fss_jit(static_argnames=("nbits",), eager_aes=True)
def vdcf_gen_jit(alpha, beta, k0_0, k1_0, nbits: int):
    """Generates vector-payload DCF keys for `beta * 1{x < alpha}`.

    Args:
        alpha: (N,) uint64 thresholds in `[0, 2^nbits)`.
        beta: (N, p) int64 payloads, `p <= VDCF_MAX_PAYLOAD`.
        k0_0: (2, N) party 0 root seeds.
        k1_0: (2, N) party 1 root seeds.
        nbits: input bit-width.

    Returns:
        `(cw_all, v_cw_all, g_cw)` of shapes (nbits - 1, 2, N),
        (nbits - 1, N, p) and (N, 2, p).
    """
    if _use_aes_fss():
        return _aes128_vdcf_gen_jax(alpha, beta, k0_0, k1_0, nbits)

    p = beta.shape[-1]
    s0 = _smask(k0_0, True)
    s1 = _smask(k1_0, True)
    t0 = jnp.zeros_like(alpha)
    t1 = jnp.ones_like(alpha)
    V = jnp.zeros(beta.shape, dtype=DATATYPE)
    br = jnp.broadcast_to(
        jnp.array([0, 1], dtype=jnp.uint32).reshape((1, 2) + (1,) * alpha.ndim),
        (2, 2) + alpha.shape,
    )

    def scan_lanes(carry, shift):
        s0, t0, s1, t1, V = carry
        alpha_i = (alpha >> shift) & jnp.uint64(1)
        go_right = alpha_i == jnp.uint64(1)
        gr = go_right[:, None]

        # Batch both parties x both branches in one (2, 2, 2, *alpha.shape) PRG.
        s_4 = jnp.broadcast_to(
            jnp.stack([s0, s1], axis=1)[:, :, None], (2, 2, 2) + alpha.shape
        )
        s_ch, t_ch, v_ch = _chacha_vdcf_child(s_4, br, barrier=False)
        s0L, s1L = s_ch[:, 0, 0], s_ch[:, 1, 0]
        s0R, s1R = s_ch[:, 0, 1], s_ch[:, 1, 1]
        t0L, t1L = t_ch[0, 0], t_ch[1, 0]
        t0R, t1R = t_ch[0, 1], t_ch[1, 1]
        v0L, v1L = v_ch[0, 0, ..., :p], v_ch[1, 0, ..., :p]
        v0R, v1R = v_ch[0, 1, ..., :p], v_ch[1, 1, ..., :p]

        s_lose_0 = jnp.where(go_right, s0L, s0R)
        s_lose_1 = jnp.where(go_right, s1L, s1R)
        s_cw = s_lose_0 ^ s_lose_1

        t_cw_L = t0L ^ t1L ^ alpha_i ^ jnp.uint64(1)
        t_cw_R = t0R ^ t1R ^ alpha_i
        cw_packed = _cw_pack(s_cw, t_cw_L, t_cw_R, True)

        v0_lose = jnp.where(gr, v0L, v0R)
        v1_lose = jnp.where(gr, v1L, v1R)
        v0_keep = jnp.where(gr, v0R, v0L)
        v1_keep = jnp.where(gr, v1R, v1L)

        sign_t1 = jnp.where(t1 == jnp.uint64(1), jnp.int64(-1), jnp.int64(1))
        sign_t1 = sign_t1[:, None]
        target_lose = alpha_i.astype(DATATYPE)[:, None] * beta
        v_cw = sign_t1 * (target_lose - V - (v0_lose - v1_lose))
        V_next = V + (v0_keep - v1_keep) + sign_t1 * v_cw

        s0_keep = jnp.where(go_right, s0R, s0L)
        s1_keep = jnp.where(go_right, s1R, s1L)
        t0_keep = jnp.where(go_right, t0R, t0L)
        t1_keep = jnp.where(go_right, t1R, t1L)
        t_cw_keep = jnp.where(go_right, t_cw_R, t_cw_L)

        s0_next = s0_keep ^ jnp.where(t0 == jnp.uint64(1), s_cw, jnp.uint64(0))
        s1_next = s1_keep ^ jnp.where(t1 == jnp.uint64(1), s_cw, jnp.uint64(0))
        t0_next = t0_keep ^ (t0 & t_cw_keep)
        t1_next = t1_keep ^ (t1 & t_cw_keep)
        return (s0_next, t0_next, s1_next, t1_next, V_next), (cw_packed, v_cw)

    if nbits > 1:
        shifts = jnp.arange(nbits - 1, 0, -1, dtype=jnp.uint64)
        (s0_end, _, s1_end, t1_end, V_end), (cw_all, v_cw_all) = jax.lax.scan(
            scan_lanes, (s0, t0, s1, t1, V), shifts
        )
    else:
        s0_end, s1_end, t1_end, V_end = s0, s1, t1, V
        cw_all = jnp.zeros((0, 2) + alpha.shape, dtype=jnp.uint64)
        v_cw_all = jnp.zeros((0,) + alpha.shape + (p,), dtype=DATATYPE)

    s_end_4 = jnp.broadcast_to(
        jnp.stack([s0_end, s1_end], axis=1)[:, :, None],
        (2, 2, 2) + alpha.shape,
    )
    _, _, v_end = _chacha_vdcf_child(s_end_4, br, barrier=True)
    dL = v_end[0, 0, ..., :p] - v_end[1, 0, ..., :p]
    dR = v_end[0, 1, ..., :p] - v_end[1, 1, ..., :p]
    a0 = (alpha & jnp.uint64(1)).astype(DATATYPE)[:, None]
    sign_end = jnp.where(t1_end == jnp.uint64(1), jnp.int64(-1), jnp.int64(1))[
        :, None
    ]
    g0 = sign_end * (a0 * beta - V_end - dL)
    g1 = sign_end * (-V_end - dR)
    g_cw = jnp.stack([g0, g1], axis=1)
    return cw_all, v_cw_all, g_cw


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

    p = g_cw.shape[-1]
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

    pid = jnp.asarray(party_id, dtype=jnp.int32)
    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    one32 = jnp.uint32(1)
    rounds = _chacha_rounds()
    bc = functools.partial(jax.lax.bitcast_convert_type, new_dtype=DATATYPE)
    nb_m1 = jnp.uint32(nbits - 1)
    x_lo32, x_hi32 = _u64_to_u32_pair(x_2d)

    def _vdcf_step(lvl, carry, b_i32):
        st, acc = carry
        lo = st[0]
        t32 = lo.astype(jnp.uint32) & one32
        t_mask = zero - t32.astype(jnp.uint64)
        nonce = jnp.uint32(_VCF_BASE_NONCE) + b_i32
        w = _chacha_block(st, nonce, rounds)
        s_child_lo = _u64(w[0], w[1]) & _SEED_MASK
        s_child_hi = _u64(w[2], w[3])
        t_child32 = w[4] & one32
        v_raw = jnp.stack(
            [bc(_u64(w[6 + 2 * j], w[7 + 2 * j])) for j in range(p)],
            axis=-1,
        )

        cw_lvl = cw_all[lvl]
        cw_lo = cw_lvl[0][None, :]
        cw_hi = cw_lvl[1][None, :]
        t_cw32 = (cw_lo.astype(jnp.uint32) >> b_i32) & one32
        v_cw = v_cw_all[lvl][None, :, :]

        acc_next = acc + (
            v_raw + jnp.where((t32 == one32)[:, :, None], v_cw, jnp.int64(0))
        )
        s_next_lo = s_child_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
        s_next_hi = s_child_hi ^ (cw_hi & t_mask)
        t_next32 = t_child32 ^ (t32 & t_cw32)
        st_next = _lane_select(
            s_next_lo | t_next32.astype(jnp.uint64), s_next_hi
        )
        return st_next, acc_next

    l_top = (
        min(nbits - 1, min(7, (r_queries // 2).bit_length() - 1))
        if (r_queries >= 16 and nbits >= 4)
        else 0
    )
    t0_bit = pid.astype(jnp.uint64) & one
    if l_top >= 2:
        w_top = 1 << l_top
        s0_lo = jnp.broadcast_to(
            (s_init[0] & _SEED_MASK)[None, :] | t0_bit, (w_top, n_elems)
        )
        s0_hi = jnp.broadcast_to(s_init[1][None, :], (w_top, n_elems))
        st_top = _lane_select(s0_lo, s0_hi)
        acc_top = jnp.zeros((w_top, n_elems, p), dtype=DATATYPE)
        pref = jnp.arange(w_top, dtype=jnp.uint32)[:, None]

        def top_body(lvl, carry):
            sh = jnp.uint32(l_top - 1) - lvl.astype(jnp.uint32)
            b_i32 = (pref >> sh) & one32
            return _vdcf_step(lvl, carry, b_i32)

        st_top, acc_top = jax.lax.fori_loop(
            0, l_top, top_body, (st_top, acc_top)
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
        st = jnp.take_along_axis(st_top, top_idx[None, :, :], axis=1)
        acc = jnp.take_along_axis(acc_top, top_idx[:, :, None], axis=0)
    else:
        s0_lo = jnp.broadcast_to(
            (s_init[0] & _SEED_MASK)[None, :] | t0_bit, (r_queries, n_elems)
        )
        s0_hi = jnp.broadcast_to(s_init[1][None, :], (r_queries, n_elems))
        st = _lane_select(s0_lo, s0_hi)
        acc = jnp.zeros((r_queries, n_elems, p), dtype=DATATYPE)

    if l_top < nbits - 1:

        def low_body(i, carry):
            shift32 = nb_m1 - i.astype(jnp.uint32)
            x_i32 = _bit_at_u32(x_lo32, x_hi32, shift32)
            return _vdcf_step(i, carry, x_i32)

        st, acc = jax.lax.fori_loop(l_top, nbits - 1, low_body, (st, acc))

    s_end = _lane_select(st[0] & _SEED_MASK, st[1])
    t_end32 = st[0].astype(jnp.uint32) & one32
    x_0_32 = x_lo32 & one32
    w_leaf = jax.lax.optimization_barrier(
        _chacha_block(s_end, jnp.uint32(_VCF_BASE_NONCE) + x_0_32, rounds)[
            6 : 6 + 2 * p
        ]
    )
    v_leaf = jnp.stack(
        [bc(_u64(w_leaf[2 * j], w_leaf[2 * j + 1])) for j in range(p)],
        axis=-1,
    )
    g_b = jnp.where(
        (x_0_32 == one32)[:, :, None],
        g_cw[None, :, 1, :],
        g_cw[None, :, 0, :],
    )
    on = (t_end32 == one32)[:, :, None]
    out = acc + (v_leaf + jnp.where(on, g_b, jnp.int64(0)))
    out = jnp.where(pid == 1, -out, out)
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
    cw_all, v_cw_all, g_cw = vdcf_gen_jit(r_k, rho, k0_0, k1_0, nbits)
    return rho, cw_all, v_cw_all, g_cw


@_fss_jit(
    static_argnames=(
        "nbits",
        "index_shift",
        "poly_shift",
        "poly_nbits",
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
    n = xk.shape[0]
    if n == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    m = starts.shape[0]

    suffix = jnp.cumsum(W[::-1], axis=0)[::-1]
    b_tab = a_last[None] + jnp.concatenate(
        [suffix, jnp.zeros((1, *a_last.shape), dtype=DATATYPE)], axis=0
    )

    def _eval_tile(xk_s, rho_s, s_s, cw_s, vcw_s, gcw_s, xh_s):
        cnt = jnp.searchsorted(starts, xk_s, side="right")
        e0 = jnp.einsum("njs,ns->nj", b_tab[cnt], rho_s)
        z = (xk_s[None, :] - starts[:, None]) & mask
        d = vdcf_eval_jit(z, s_s, cw_s, vcw_s, gcw_s, party_id, nbits)
        if poly_shift > 0:
            below = (xk_s[None, :] < starts[:, None])[:, :, None]
            d_hi = jnp.where(below, d, jnp.int64(0))
            d_lo = jnp.where(below, jnp.int64(0), d)
            e = (
                e0
                + jnp.einsum("mns,mjs->nj", d_lo, w_lo)
                + jnp.einsum("mns,mjs->nj", d_hi, w_hi)
            )
        else:
            e = e0 + jnp.einsum("mns,mjs->nj", d, W)
        y = e[:, -1]
        for j in range(e.shape[-1] - 2, -1, -1):
            y = y * xh_s + e[:, j]
        return y

    if m * n <= _EVAL_LANES:
        return _eval_tile(xk, rho_sh, s_init, cw_all, v_cw_all, g_cw, xh_poly)

    budget_n = max(1, _EVAL_LANES // max(m, 1))
    tile_n = min(n, 1 << (budget_n.bit_length() - 1))
    if tile_n >= n:
        return _eval_tile(xk, rho_sh, s_init, cw_all, v_cw_all, g_cw, xh_poly)

    steps = -(-n // tile_n)
    pad = steps * tile_n - n
    xk_t = jnp.pad(xk, (0, pad)).reshape(steps, tile_n)
    rho_t = jnp.pad(rho_sh, ((0, pad), (0, 0))).reshape(
        steps, tile_n, rho_sh.shape[1]
    )
    s_t = (
        jnp.pad(s_init, ((0, 0), (0, pad)))
        .reshape(2, steps, tile_n)
        .swapaxes(0, 1)
    )
    cw_t = jnp.moveaxis(
        jnp.pad(cw_all, ((0, 0), (0, 0), (0, pad))).reshape(
            cw_all.shape[0], 2, steps, tile_n
        ),
        2,
        0,
    )
    vcw_t = (
        jnp.pad(v_cw_all, ((0, 0), (0, pad), (0, 0)))
        .reshape(v_cw_all.shape[0], steps, tile_n, v_cw_all.shape[2])
        .swapaxes(0, 1)
    )
    gcw_t = jnp.pad(g_cw, ((0, pad), (0, 0), (0, 0))).reshape(
        steps, tile_n, g_cw.shape[1], g_cw.shape[2]
    )
    xh_t = jnp.pad(xh_poly, (0, pad)).reshape(steps, tile_n)

    def tile_step(_, args):
        return None, _eval_tile(*args)

    _, y_tiles = jax.lax.scan(
        tile_step, None, (xk_t, rho_t, s_t, cw_t, vcw_t, gcw_t, xh_t)
    )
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
        raise ValueError(f"no FuseFSS spline for {fn_name!r}")
    edges_rounded = np.round(edges * (1 << eff_frac)) / (1 << eff_frac)
    return np.unique(edges_rounded)


def _pieces(fn_name, params, f, eff_frac):
    """Pieces `[(start, origin, coef), ...]`: `P(x) = sum_k coef_k (x - o)^k`.

    `start = -inf` marks the piece that wraps through `-2^(input_bits)`.
    Overlaps interior fits by 1 coarse ULP (`delta`) so low-bit truncation
    carries fall cleanly into a fitted polynomial piece.
    """
    if fn_name in POWER_GATES:
        return _power_pieces(fn_name, params, f, eff_frac)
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


def _power_pieces(fn_name, params, f, eff_frac):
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
    power, ge1 = POWER_GATES[fn_name]
    scale = 2 * f + int(params["coeff_bits"])
    hi_u = int(round(float(params["bound"]) * 2.0**f))
    ulp = 2.0**-f

    def fn(x):
        return x**power

    if ge1:
        pieces = [(-np.inf, 0.0, np.ones(1))]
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
    """Spline parameters of a power gate (`method: fusefss`).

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


def power_gate(x, fn_name, fcfg):
    """Evaluates power gate `fn_name` on `x` (2 rounds, 16 B/elem online).

    With `encoder.spline_defer_shift` (egk), the output keeps
    `spline_scale_bits` extra bits for the next product; the gate's coefficient
    scale is too wide to defer whole.
    """
    from prix.config import cfg

    s_cfg = getattr(cfg.encoder, "spline_scale_bits", None)
    defer = (
        bool(getattr(cfg.encoder, "spline_defer_shift", False))
        and cfg.encoder.truncation == "egk"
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
def _spec_cached(fn_name, items, precision_bits, target_scale=0):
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
        for start, origin, coef in _pieces(fn_name, params, eff_poly, eff_frac):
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
        for start, origin, coef in _pieces(fn_name, params, f, eff_frac):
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


def fusefss_spec(fn_name, params, precision_bits, target_scale: int = 0):
    """Returns `(starts, offsets, coeffs, nbits, scale)` for a spline gate."""
    items = tuple((k, params.get(k)) for k in SPEC_KEYS)
    return _spec_cached(fn_name, items, int(precision_bits), int(target_scale))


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
    return fusefss_spec(fn_name, params, f, int(target_scale))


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

    One vector DCF of `nbits - 1` internal levels, 2 leaf value CWs,
    plus shares of the input mask and of `rho`; independent of the
    interval count.
    """
    per_dcf = (nbits - 1) * 128 + (nbits + 1) * p * 64
    return n * (per_dcf + (1 + p) * 64)


@functools.lru_cache(maxsize=64)
def _tables_cached(*args):
    _, offsets, coeffs, _, _ = spec_from_args(*args)
    _, _, poly_nbits = poly_params_from_args(*args)
    return spline_wrap_tables(offsets, coeffs, poly_nbits)


def params_from_cfg(fcfg):
    """Spline parameters from a `cfg.functions.<fn>` node (`spline_*` keys)."""
    return {k: getattr(fcfg, f"spline_{k}", None) for k in SPEC_KEYS}


def accepts_input_precision(params, p_in, f):
    """True if a gate can read an input at precision `p_in` without a shift.

    A deferred GEMM output (`encoder.matmul_defer_shift`) arrives at `p_in`
    up to 2f. The gate's interval index (`x_hat >> (p_in - frac_bits)`) and
    reduced-precision polynomial (`x_hat >> (p_in - poly_bits)`) read the
    masked input at any scale, so the input's extra bits cost nothing as long
    as `p_in + input_bits + 1` fits the ring and both shifts stay positive.
    """
    from prix.config import cfg

    p_in, f = int(p_in), int(f)
    if p_in == f:
        return True
    if p_in < f or cfg.encoder.truncation != "egk":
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


def spline_gate(x, fn_name, params, out_bits=None):
    """Evaluates the FuseFSS spline gate for `fn_name` on `Array` `x`.

    - Round 1: open `x_hat = x + r_in` (8 B/elem); evaluate the gate's vector
      DCF at the `m` interval starts and the polynomial locally.
    - If `cfg.encoder.spline_defer_shift: True`, returns shares at scale
      `2^scale` directly in 1 round (8 B/elem) for downstream folding into GEMM.
    - Otherwise truncates by `scale - f` (`x.egk_trunc_pr`, 2 rounds total).
    - `out_bits=s` instead always truncates by `scale - f - s` (2 rounds) and
      returns shares at precision `f + s` (`s > 0` needs `egk` truncation), for
      gates whose coefficient scale is too wide to defer whole.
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
            "FuseFSS spline gates (method: 'fusefss') are 2-party only, got "
            f"world_size={ws}."
        )
    f_out = int(cfg.encoder.precision_bits)
    if not accepts_input_precision(params, int(x.precision), f_out):
        x = _to_base_precision(x)
        if int(x.precision) < f_out:
            x = x.clone()
            x.encode_(f_out)
    f = int(x.precision)
    defer = (
        out_bits is None
        and bool(getattr(cfg.encoder, "spline_defer_shift", False))
        and cfg.encoder.truncation == "egk"
    )
    target_scale = 0
    if defer:
        s_cfg = getattr(cfg.encoder, "spline_scale_bits", None)
        if s_cfg is not None:
            target_scale = f_out + int(s_cfg)
    starts, offsets, coeffs, nbits, scale = fusefss_spec(
        fn_name, params, f, target_scale
    )
    s_out = 0 if out_bits is None else int(out_bits)
    if not defer:
        if s_out > 0 and cfg.encoder.truncation != "egk":
            raise ValueError("spline gate out_bits > 0 needs egk truncation")
        if scale - f_out - s_out < 0:
            raise ValueError(
                f"spline gate scale {scale} < precision {f_out} + out_bits "
                f"{s_out}"
            )
    shape = x.size()
    flat = x.share.reshape(-1)
    if int(flat.size) == 0:
        out = x.clone()
        out.precision = scale if defer else (f_out + s_out)
        return out
    s_args = spec_args(fn_name, params, f, target_scale)
    W, W_lo, W_hi, a_last = _tables_cached(*s_args)
    shift, poly_shift, poly_nbits = poly_params_from_args(*s_args)
    party_id = comm.get().get_rank()
    r_sh, rho_sh, s_init, cw_all, v_cw_all, g_cw = (
        get_dealer().generate_spline_key(tuple(shape), *s_args, device=x.device)
    )
    x_hat = comm.get().all_reduce(flat + r_sh.reshape(-1), op="sum")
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
    out = out.egk_trunc_pr(62, scale - f_out - s_out)
    out.precision = f_out + s_out
    return out

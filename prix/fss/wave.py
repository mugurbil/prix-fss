#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Grotto segment parities and Wave (PoPETs 2025) Haar / bior(5,3) LUTs."""

import functools
import os

import jax
import jax.numpy as jnp
import numpy as np

from prix import ringprobe
import prix.communicator as comm
from prix.config import cfg
from prix.encoder import to_jax
from prix.fss.comparisons import dpf_gen_jit
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_grotto_parities_jax
from prix.fss.primitives import _cw_unpack
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _lanes
from prix.fss.primitives import _prg2
from prix.fss.primitives import _smask
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import seed_from_raw
from prix.fss.truncation import dcf_eval_arith_jit
from prix.fss.truncation import dcf_gen_arith_jit
from prix.random import _sm64_raw


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def grotto_segment_parities_jit(
    x_J: jnp.ndarray,
    z_lo: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    """Evaluates `(J + j_depth)`-level DPF tree via Grotto segment parities.

    Uses deterministic truncation (`WaveHelloToPrivacy`, Section 3.3 & 5.1):
      1. Full-domain expansion of the top `J` levels to `2^J` nodes
         `(s_tree, t_tree)`.
      2. Prefix-parity evaluation along `z_lo = 2^j - 1 - x_lo` on the bottom
         `j_depth` levels producing `beta[m] = 1{m == r_J} * borrow_J` (in XOR
         sharing).
      3. Borrow-adjusted one-hot parity shares:
           q[m] = t_tree[m] ^ beta[m] ^ beta[(m + 1) mod 2^J]
         shifted cyclically by `x_J` so `p[i] = q[(i + x_J) mod 2^J]` is an
         exact binary share of `1{i == msb_J(a)}`.
    Returns `p` of shape `(2^J, N)` uint64 with values in `{0, 1}`.
    """
    lanes = _lanes(s_init, x_J)
    if lanes:
        if _use_aes_fss():
            return _aes128_grotto_parities_jax(
                x_J, z_lo, s_init, cw_all, party_id, J, j_depth
            )
        s_tree = _smask(s_init, True)[..., None, :]
        t_tree = jnp.full_like(x_J[None, :], jnp.uint64(party_id))

        for lvl in range(J):
            sL, tL, sR, tR = _prg2(s_tree, True, barrier=True)
            s_cw, t_cw_L, t_cw_R = _cw_unpack(cw_all[lvl][..., None, :], True)

            t_is_1 = t_tree == jnp.uint64(1)
            sL_next = sL ^ jnp.where(t_is_1, s_cw, jnp.uint64(0))
            sR_next = sR ^ jnp.where(t_is_1, s_cw, jnp.uint64(0))
            tL_next = tL ^ (t_tree & t_cw_L)
            tR_next = tR ^ (t_tree & t_cw_R)

            s_tree = jnp.stack([sL_next, sR_next], axis=2).reshape(
                2, 1 << (lvl + 1), -1
            )
            t_tree = jnp.stack([tL_next, tR_next], axis=1).reshape(
                1 << (lvl + 1), -1
            )

        t_top = t_tree
        if j_depth > 0:
            beta = jnp.zeros_like(t_tree)

            def low_body(k, carry):
                s_cur, t_cur, beta_cur = carry
                shift = jnp.uint64(j_depth - 1 - k)
                z_k = ((z_lo >> shift) & jnp.uint64(1))[None, :]
                sL, tL, sR, tR = _prg2(s_cur, True)
                s_cw, t_cw_L, t_cw_R = _cw_unpack(
                    cw_all[J + k][..., None, :], True
                )

                go_right = z_k == jnp.uint64(1)
                s_nr = jnp.where(go_right, sR, sL)
                t_nr = jnp.where(go_right, tR, tL)
                t_cw = jnp.where(go_right, t_cw_R, t_cw_L)

                s_next = s_nr ^ jnp.where(
                    t_cur == jnp.uint64(1), s_cw, jnp.uint64(0)
                )
                t_next = t_nr ^ (t_cur & t_cw)
                beta_next = beta_cur ^ (
                    (jnp.uint64(1) - z_k) & (t_cur ^ t_next)
                )
                return s_next, t_next, beta_next

            _, _, beta = jax.lax.fori_loop(
                0, j_depth, low_body, (s_tree, t_tree, beta)
            )
            q = t_top ^ beta ^ jnp.roll(beta, shift=-1, axis=0)
        else:
            q = t_top

        two_J = 1 << J
        idx = (
            jnp.arange(two_J, dtype=jnp.uint64)[:, None]
            + (x_J[None, :] & jnp.uint64(two_J - 1))
        ) & jnp.uint64(two_J - 1)
        if J > 5:
            return jnp.take_along_axis(
                q.astype(jnp.bool_), idx.astype(jnp.int32), axis=0
            )
        return jnp.take_along_axis(q, idx.astype(jnp.int32), axis=0)

    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    seed_mask = ~jnp.uint64(3)
    clear_bit1 = ~jnp.uint64(2)
    c_L = jnp.uint64(0x9E3779B97F4A7C15)
    c_R = jnp.uint64(0x3C6EF372FE94F82A)
    m1 = jnp.uint64(0xBF58476D1CE4E5B9)
    m2 = jnp.uint64(0x94D049BB133111EB)

    st_tree = (s_init & seed_mask)[None, :] | jnp.uint64(party_id & 1)

    for lvl in range(J):
        s_in = st_tree & seed_mask
        t_in = st_tree & one

        z1 = s_in + c_L
        z1 = (z1 ^ (z1 >> jnp.uint64(30))) * m1
        z1 = (z1 ^ (z1 >> jnp.uint64(27))) * m2
        z1 = z1 ^ (z1 >> jnp.uint64(31))

        z2 = s_in + c_R
        z2 = (z2 ^ (z2 >> jnp.uint64(30))) * m1
        z2 = (z2 ^ (z2 >> jnp.uint64(27))) * m2
        z2 = z2 ^ (z2 >> jnp.uint64(31))

        cw = cw_all[lvl][None, :]
        if j_depth == 0 and lvl == J - 1:
            tL_next = (z1 & one) ^ (t_in & (cw & one))
            tR_next = (z2 & one) ^ (t_in & ((cw >> one) & one))
            t_top = jnp.stack([tL_next, tR_next], axis=1).reshape(1 << J, -1)
        else:
            t_mask = zero - t_in
            cw_L = cw & clear_bit1
            cw_R = (cw & seed_mask) | ((cw >> one) & one)
            stL_next = (z1 & clear_bit1) ^ (cw_L & t_mask)
            stR_next = (z2 & clear_bit1) ^ (cw_R & t_mask)
            st_tree = jnp.stack([stL_next, stR_next], axis=1).reshape(
                1 << (lvl + 1), -1
            )

    if j_depth > 0:
        t_top = st_tree & one
        st_cur = st_tree
        beta = jnp.zeros_like(st_tree)
        for k in range(j_depth):
            t_cur = st_cur & one
            z_k = ((z_lo >> jnp.uint64(j_depth - 1 - k)) & one)[None, :]
            z = (st_cur & seed_mask) + (c_L << z_k)
            z = (z ^ (z >> jnp.uint64(30))) * m1
            z = (z ^ (z >> jnp.uint64(27))) * m2
            z = z ^ (z >> jnp.uint64(31))

            cw = cw_all[J + k][None, :]
            cw_aligned = (cw & seed_mask) | ((cw >> z_k) & one)
            st_next = (z & clear_bit1) ^ (cw_aligned & (zero - t_cur))
            beta = beta ^ ((one - z_k) & (st_cur ^ st_next))
            st_cur = st_next
        q = (t_top ^ beta ^ jnp.roll(beta, shift=-1, axis=0)) & one
    else:
        q = t_top

    two_J = 1 << J
    idx = (
        jnp.arange(two_J, dtype=jnp.int32)[:, None]
        + (x_J[None, :].astype(jnp.int32) & jnp.int32(two_J - 1))
    ) & jnp.int32(two_J - 1)
    if J > 5:
        return jnp.take_along_axis(q.astype(jnp.bool_), idx, axis=0)
    return jnp.take_along_axis(q, idx, axis=0)


@_fss_jit(
    static_argnames=("shape", "J", "j_depth", "mode", "is_rank0", "lanes"),
    eager_aes=False,  # fused program; AES C kernels run via pure_callback
)
def _tfp_wave_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    J: int,
    j_depth: int,
    mode: str,
    is_rank0: bool,
    lanes: int = 1,
):
    """Generates correlated Wave FSS keys in the simulated TFP dealer.

    - `mode == 'haar'`: (J + j_depth)-level DPF key + Beaver multiplication
      triple (U, IP, U*IP).
    - `mode == 'bior'`: (J + j_depth)-level DPF key + j_depth-level arithmetic
      DCF key + Generalized Beaver 8-tuple
      (U, A, B, X, A*X - B, U*X, U*A, U*(A*X - B)).
    """
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    two_J_mask = jnp.uint64((1 << J) - 1)
    two_j_mask = (
        jnp.uint64((1 << j_depth) - 1) if j_depth > 0 else jnp.uint64(0)
    )

    if mode == "haar":
        glob_raw = _sm64_raw(s_glob, c_glob, (5 + 2 * (lanes - 1), n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[5] if lanes == 2 else None)
        k1_dpf = seed_from_raw(glob_raw[2], glob_raw[6] if lanes == 2 else None)
        U = glob_raw[3]
        IP = glob_raw[4]
        C = U * IP

        r_J = (r_u >> jnp.uint64(j_depth)) & two_J_mask
        if j_depth > 0:
            r_lo = r_u & two_j_mask
            alpha_lo = two_j_mask - r_lo
            alpha_full = (r_J << jnp.uint64(j_depth)) | alpha_lo
        else:
            alpha_full = r_J

        cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J + j_depth)
        s_dpf = k0_dpf if is_rank0 else k1_dpf

        p0 = _sm64_raw(s0, c0, (4, n))
        p1 = _sm64_raw(s1, c1, (4, n))
        diff = p0 - p1
        if is_rank0:
            r_sh = diff[0] + r_i64
            bvr_sh = diff[1:4] + jnp.stack([U, IP, C], axis=0)
        else:
            r_sh = diff[0]
            bvr_sh = diff[1:4]
        return r_sh, s_dpf, cw_dpf, bvr_sh
    elif mode == "bior_prob":
        glob_raw = _sm64_raw(s_glob, c_glob, (7 + 2 * (lanes - 1), n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[7] if lanes == 2 else None)
        k1_dpf = seed_from_raw(glob_raw[2], glob_raw[8] if lanes == 2 else None)
        U = glob_raw[3]
        A = glob_raw[4]
        B = glob_raw[5]
        X = glob_raw[6]
        AXmB = A * X - B
        UX = U * X
        UA = U * A
        UAXmB = U * AXmB

        r_J = r_u & two_J_mask
        cw_dpf = dpf_gen_jit(r_J, k0_dpf, k1_dpf, J)
        s_dpf = k0_dpf if is_rank0 else k1_dpf

        p0 = _sm64_raw(s0, c0, (9, n))
        p1 = _sm64_raw(s1, c1, (9, n))
        diff = p0 - p1
        bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
        if is_rank0:
            r_sh = diff[0] + r_i64
            bvr_sh = diff[1:9] + bvr_plain
        else:
            r_sh = diff[0]
            bvr_sh = diff[1:9]
        return r_sh, s_dpf, cw_dpf, bvr_sh
    else:
        glob_raw = _sm64_raw(s_glob, c_glob, (9 + 4 * (lanes - 1), n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[9] if lanes == 2 else None)
        k1_dpf = seed_from_raw(
            glob_raw[2], glob_raw[10] if lanes == 2 else None
        )
        k0_dcf = seed_from_raw(
            glob_raw[3], glob_raw[11] if lanes == 2 else None
        )
        k1_dcf = seed_from_raw(
            glob_raw[4], glob_raw[12] if lanes == 2 else None
        )
        U = glob_raw[5]
        A = glob_raw[6]
        B = glob_raw[7]
        X = glob_raw[8]
        AXmB = A * X - B
        UX = U * X
        UA = U * A
        UAXmB = U * AXmB

        r_J = (r_u >> jnp.uint64(j_depth)) & two_J_mask
        r_lo = r_u & two_j_mask
        alpha_lo = two_j_mask - r_lo
        alpha_full = (r_J << jnp.uint64(j_depth)) | alpha_lo

        cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J + j_depth)
        cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
            alpha_lo, k0_dcf, k1_dcf, j_depth
        )
        s_dpf = k0_dpf if is_rank0 else k1_dpf
        s_dcf = k0_dcf if is_rank0 else k1_dcf

        p0 = _sm64_raw(s0, c0, (10, n))
        p1 = _sm64_raw(s1, c1, (10, n))
        diff = p0 - p1
        r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
        bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
        if is_rank0:
            r_sh = diff[0] + r_i64
            r_lo_sh = diff[1] + r_lo_i64
            bvr_sh = diff[2:10] + bvr_plain
        else:
            r_sh = diff[0]
            r_lo_sh = diff[1]
            bvr_sh = diff[2:10]
        return (
            r_sh,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            bvr_sh,
        )


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def _wave_haar_r1_jit(
    x_open: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    lut: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    x_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
    two_J_mask = jnp.uint64((1 << J) - 1)
    x_J = (x_u >> jnp.uint64(j_depth)) & two_J_mask
    if j_depth > 0:
        two_j_mask = jnp.uint64((1 << j_depth) - 1)
        z_lo = two_j_mask - (x_u & two_j_mask)
    else:
        z_lo = jnp.zeros_like(x_u)

    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, party_id, J, j_depth
    )
    if lut.ndim == 2:
        K = int(lut.shape[0])
        W_f64 = jnp.stack([jnp.ones_like(lut), lut], axis=1).astype(jnp.float64)
        if party_id == 1:
            W_f64 = -W_f64
        p_k = p.reshape(1 << J, K, -1).transpose(1, 0, 2).astype(jnp.float64)
        u_ip = (
            jnp.matmul(W_f64, p_k)
            .astype(DATATYPE)
            .transpose(1, 0, 2)
            .reshape(2, -1)
        )
        u_sh, ip_sh = u_ip[0], u_ip[1]
    elif J <= 5:
        v = p.astype(DATATYPE) if party_id == 0 else -p.astype(DATATYPE)
        u_sh = jnp.sum(v, axis=0)
        ip_sh = jnp.sum(v * lut[:, None], axis=0)
    else:
        W_f64 = jnp.stack([jnp.ones_like(lut), lut], axis=0).astype(jnp.float64)
        if party_id == 1:
            W_f64 = -W_f64
        u_ip = jnp.matmul(W_f64, p.astype(jnp.float64)).astype(DATATYPE)
        u_sh, ip_sh = u_ip[0], u_ip[1]
    return jnp.stack([u_sh + bvr_sh[0], ip_sh + bvr_sh[1]], axis=0)


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _wave_haar_r2_jit(
    hat_both: jnp.ndarray, bvr_sh: jnp.ndarray, is_rank0: bool
):
    uu, ii = hat_both[0], hat_both[1]
    U_sh, IP_sh, C_sh = bvr_sh[0], bvr_sh[1], bvr_sh[2]
    if is_rank0:
        return uu * (ii - IP_sh) - ii * U_sh + C_sh
    return -uu * IP_sh - ii * U_sh + C_sh


def _lut_chunk(size):
    """Returns elements per full-domain LUT kernel call.

    Evaluating a 2^J-entry table expands an (2^J, n) DPF domain plus a few
    same-sized temporaries, so large n is processed in chunks (default budget
    1 GiB per call; PRIX_LUT_MEM_MB or PRIX_LUT_CHUNK override it).
    """
    v = os.environ.get("PRIX_LUT_CHUNK")
    if v:
        return max(1, int(v))
    budget = int(float(os.environ.get("PRIX_LUT_MEM_MB", "1024")) * (1 << 20))
    return max(256, budget // (16 * int(size)))


def _map_chunks(fn, n, chunk, per_elem, **static):
    """Applies fn(*per_elem, **static) over chunks of the last axis."""
    if n <= chunk or any(int(a.shape[-1]) != n for a in per_elem):
        return fn(*per_elem, **static)
    outs = []
    for i in range(0, n, chunk):
        sl = [a[..., i : i + chunk] for a in per_elem]
        rem = int(sl[0].shape[-1])
        if rem < chunk:
            pad_len = chunk - rem
            sl = [
                jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad_len)]) for a in sl
            ]
            outs.append(fn(*sl, **static)[..., :rem])
        else:
            outs.append(fn(*sl, **static))
    return jnp.concatenate(outs, axis=-1)


def _bior_inner_products(p, table, party_id: int, J: int, j_depth: int):
    """Computes `([u], [a_ip], [b_ip])` from segment parities and `table`."""
    if table.ndim == 3:
        K = int(table.shape[0])
        c0 = table[:, 0, :]
        c1 = jnp.round(
            (table[:, 1, :] - table[:, 0, :]) / float(1 << j_depth)
        ).astype(DATATYPE)
        W_f64 = jnp.stack([jnp.ones_like(c1), c1, c0], axis=1).astype(
            jnp.float64
        )
        if party_id == 1:
            W_f64 = -W_f64
        p_k = p.reshape(1 << J, K, -1).transpose(1, 0, 2).astype(jnp.float64)
        u_a_b = (
            jnp.matmul(W_f64, p_k)
            .astype(DATATYPE)
            .transpose(1, 0, 2)
            .reshape(3, -1)
        )
        return u_a_b[0], u_a_b[1], u_a_b[2]
    c0 = table[0]
    c1 = jnp.round((table[1] - table[0]) / float(1 << j_depth)).astype(DATATYPE)
    if J <= 5:
        v = p.astype(DATATYPE) if party_id == 0 else -p.astype(DATATYPE)
        u_sh = jnp.sum(v, axis=0)
        a_ip_sh = jnp.sum(v * c1[:, None], axis=0)
        b_ip_sh = jnp.sum(v * c0[:, None], axis=0)
        return u_sh, a_ip_sh, b_ip_sh
    W_f64 = jnp.stack([jnp.ones_like(c1), c1, c0], axis=0).astype(jnp.float64)
    if party_id == 1:
        W_f64 = -W_f64
    u_a_b = jnp.matmul(W_f64, p.astype(jnp.float64)).astype(DATATYPE)
    return u_a_b[0], u_a_b[1], u_a_b[2]


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def _wave_bior_r1_jit(
    x_open: jnp.ndarray,
    r_lo_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    s_dcf: jnp.ndarray,
    cw_dcf: jnp.ndarray,
    v_cw_dcf: jnp.ndarray,
    g_cw_dcf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    x_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
    two_J_mask = jnp.uint64((1 << J) - 1)
    two_j_mask = jnp.uint64((1 << j_depth) - 1)
    x_J = (x_u >> jnp.uint64(j_depth)) & two_J_mask
    x_lo = x_u & two_j_mask
    z_lo = two_j_mask - x_lo

    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, party_id, J, j_depth
    )
    u_sh, a_ip_sh, b_ip_sh = _bior_inner_products(
        p, table_2d, party_id, J, j_depth
    )

    borrow_sh = dcf_eval_arith_jit(
        z_lo, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, party_id, j_depth
    )
    x_lsb_sh = r_lo_sh + (jnp.int64(1 << j_depth) * borrow_sh)
    if party_id == 0:
        x_lsb_sh = x_lsb_sh - jax.lax.bitcast_convert_type(x_lo, DATATYPE)

    return jnp.stack(
        [
            u_sh + bvr_sh[0],
            a_ip_sh + bvr_sh[1],
            b_ip_sh + bvr_sh[2],
            x_lsb_sh + bvr_sh[3],
        ],
        axis=0,
    )


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def _wave_bior_prob_r1_jit(
    x_open: jnp.ndarray,
    x_lsb_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    x_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
    two_J_mask = jnp.uint64((1 << J) - 1)
    x_J = x_u & two_J_mask
    z_lo = jnp.zeros_like(x_u)

    p = grotto_segment_parities_jit(x_J, z_lo, s_dpf, cw_dpf, party_id, J, 0)
    u_sh, a_ip_sh, b_ip_sh = _bior_inner_products(
        p, table_2d, party_id, J, j_depth
    )

    return jnp.stack(
        [
            u_sh + bvr_sh[0],
            a_ip_sh + bvr_sh[1],
            b_ip_sh + bvr_sh[2],
            x_lsb_sh + bvr_sh[3],
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("j_depth", "is_rank0", "shift"))
def _wave_bior_r2_jit(
    hat_4: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    j_depth: int,
    is_rank0: bool,
    shift: bool = True,
):
    uu, aa, bb, xx = hat_4[0], hat_4[1], hat_4[2], hat_4[3]
    U_sh, A_sh, _, X_sh = bvr_sh[0], bvr_sh[1], bvr_sh[2], bvr_sh[3]
    AXmB_sh, UX_sh, UA_sh, UAXmB_sh = bvr_sh[4], bvr_sh[5], bvr_sh[6], bvr_sh[7]
    axb = aa * xx + bb
    if is_rank0:
        y_raw = (
            uu * (axb - aa * X_sh - xx * A_sh + AXmB_sh)
            - axb * U_sh
            + aa * UX_sh
            + xx * UA_sh
            - UAXmB_sh
        )
    else:
        y_raw = (
            uu * (-aa * X_sh - xx * A_sh + AXmB_sh)
            - axb * U_sh
            + aa * UX_sh
            + xx * UA_sh
            - UAXmB_sh
        )
    if not shift:
        return y_raw
    return y_raw >> jnp.int64(j_depth)


def _lut_shift_mode():
    mode = str(getattr(cfg.encoder, "lut_shift", "exact"))
    if mode not in ("exact", "local"):
        raise ValueError(
            f"encoder.lut_shift must be 'exact' or 'local', got {mode!r}"
        )
    return mode


def _bior_final_shift(
    hat_4, bvr_sh, j_depth: int, is_rank0: bool, shape, device
):
    """Performs final `>> j` of bior LUT output `y_raw = u * (a * x_lsb + b)`.

    The output is at scale 2^(f + j).

    `encoder.lut_shift == "local"` (Wave's `bior.hpp`): each party shifts its
    own share. That is a local (probabilistic) truncation: the result is off by
    2^(64 - j) whenever the two shares wrap, which happens with probability
    ~|y_raw| / 2^64 per element (~2^-20 for a range-extended inv_sqrt window at
    x ~ 2^-16, ~2^-26 at x ~ 1, 2^-37 for GeLU), i.e. far above a 2^-40
    statistical failure bound (audit 2027 numerics #17).

    `encoder.lut_shift == "exact"` (default): the shift is a secure truncation
    (`Array.egk_trunc_pr`, which is [EGK+20] TruncPr, or SIGMA's faithful ARS
    under `trunc_pr: sigma_ars`). It never wraps for |y_raw| < 2^61 (TruncPr:
    result within 1 ULP; ARS: exact floor). Cost: +1 online round and +8 B/elem
    per bior LUT, plus the TruncPr pair (or a j-level DCF for ARS) per element
    in preprocessing.
    """
    from prix.array import Array
    from prix.array import Ptype

    if _lut_shift_mode() == "local":
        if not ringprobe.ENABLED or int(j_depth) == 0:
            return _wave_bior_r2_jit(hat_4, bvr_sh, j_depth, is_rank0)
        y_raw = _wave_bior_r2_jit(hat_4, bvr_sh, j_depth, is_rank0, shift=False)
        y = y_raw >> jnp.int64(j_depth)  # identical to the in-kernel shift
        ringprobe.record_trunc_outcome(
            ringprobe.trunc_tag("trunc_lut_shift"),
            y_raw,
            y,
            int(j_depth),
            bits=True,
        )
        return y
    y_raw = _wave_bior_r2_jit(hat_4, bvr_sh, j_depth, is_rank0, shift=False)
    y = Array.from_shares(
        y_raw.reshape(shape),
        precision=cfg.encoder.precision_bits,
        device=device,
        ptype=Ptype.arithmetic,
    )
    return y.egk_trunc_pr(62, int(j_depth)).share.reshape(-1)


def wave_haar_lut(x, lut, truncation=0, probabilistic=None):
    r"""Evaluates 2-round Wave Haar LUT (\Pi^{LUT-Haar}, Fig. 10 / `Haar.hpp`).

    - Round 1 (8 B/elem): open `x_open = r - a`, evaluate (J + j)-level Grotto
      DPF segment parities with deterministic truncation by `truncation` bits
      (or J-level DPF if `probabilistic=True` / `lut_indexing == 'wave_prob'`).
    - Round 2 (16 B/elem): Beaver multiplication `[u] * [ip]`.
    Total: 2 rounds, 24 B/elem.
    """
    ringprobe.record("lut_in", x.share)
    from prix.array import Array
    from prix.array import Ptype
    import prix.fss as _fss
    from prix.provider import get_default_provider

    if probabilistic is None:
        probabilistic = cfg.encoder.lut_indexing == "wave_prob"

    lut_jax = to_jax(lut, device=x.device, dtype=DATATYPE)
    size = int(lut_jax.shape[-1])
    J = int(round(np.log2(size)))
    if (1 << J) != size:
        raise ValueError(
            f"wave_haar_lut requires power-of-2 LUT size, got {size}"
        )
    j_depth = int(truncation)
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if lut_jax.ndim == 2:
        K = int(lut_jax.shape[0])
        if len(shape) == 0 or int(shape[0]) != K:
            raise ValueError(
                f"wave_haar_lut: got {K} tables, "
                f"but input leading dim {shape[:1]}"
            )
    else:
        lut_jax = lut_jax[None]
        K = 1
    if x_flat.size == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    provider = get_default_provider()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    chunk = _lut_chunk(size)
    n_per = int(x_flat.size) // K

    if probabilistic and j_depth > 0:
        x_flat = x_flat >> jnp.int64(j_depth)
        if is_rank0:
            x_flat = x_flat + jnp.int64(1)
        j_depth = 0

    r_sh, s_dpf, cw_dpf, bvr_sh = provider.generate_wave_key(
        shape, J=J, j_depth=j_depth, mode="haar", device=x.device
    )
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    per_elem = [x_open, s_dpf, cw_dpf, bvr_sh]
    if K == 1:
        hat_both_sh = _fss._map_chunks(
            lambda xo, s, cw, b: _wave_haar_r1_jit(
                xo, s, cw, lut_jax[0], b, party_id, J, j_depth
            ),
            n_per,
            chunk,
            per_elem,
        )
    elif int(x_flat.size) <= chunk:
        hat_both_sh = _wave_haar_r1_jit(
            x_open, s_dpf, cw_dpf, lut_jax, bvr_sh, party_id, J, j_depth
        )
    else:
        outs = []
        for k in range(K):
            sl = [a[..., k * n_per : (k + 1) * n_per] for a in per_elem]
            outs.append(
                _fss._map_chunks(
                    lambda xo, s, cw, b, tbl=lut_jax[k]: _wave_haar_r1_jit(
                        xo, s, cw, tbl, b, party_id, J, j_depth
                    ),
                    n_per,
                    chunk,
                    sl,
                )
            )
        hat_both_sh = jnp.concatenate(outs, axis=-1)
    hat_both = comm.get().all_reduce(hat_both_sh, op="sum")
    y_sh = _wave_haar_r2_jit(hat_both, bvr_sh, is_rank0)
    return Array.from_shares(
        y_sh.reshape(shape),
        precision=cfg.encoder.precision_bits,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def wave_bior_lut(x, luts, truncation, probabilistic=None):
    r"""Evaluates 2-round Wave Biorthogonal (5,3) LUT.

    Implements \Pi^{LUT-bior(5,3)} (Figure 6 / `bior.hpp`):
      - Round 1 (8 B/elem): open `x_open = r - a`, evaluate (J + j)-level Grotto
        DPF segment parities for `([u], [a_ip], [b_ip])` and j-level arithmetic
        DCF for exact `[x_lsb]` (or J-level DPF with local probabilistic
        truncation if `probabilistic=True` / `lut_indexing == 'wave_prob'`).
      - Round 2 (32 B/elem): evaluate `[u * (a_ip * x_lsb + b_ip)]` via Wave's
        generalized Beaver 8-tuple (`beaver.cpp` / Appendix G).
    Total: 2 rounds, 40 B/elem (vs. 4 rounds, 40 B/elem in Curl).
    """
    ringprobe.record("lut_in", x.share)
    from prix.array import Array
    from prix.array import Ptype
    import prix.fss as _fss
    from prix.provider import get_default_provider

    if probabilistic is None:
        probabilistic = cfg.encoder.lut_indexing == "wave_prob"

    luts_jax = to_jax(luts, device=x.device, dtype=DATATYPE)
    size = int(luts_jax.shape[-1])
    J = int(round(np.log2(size)))
    if (1 << J) != size:
        raise ValueError(
            f"wave_bior_lut requires power-of-2 LUT size, got {size}"
        )
    j_depth = int(truncation)
    if j_depth <= 0:
        raise ValueError(
            f"wave_bior_lut requires truncation > 0, got {j_depth}"
        )
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if luts_jax.ndim == 3:
        # Per-window tables: `luts` has shape (K, 2, size) and `x` has leading
        # dimension K; every element of window k is looked up in table k. All
        # windows share (J, j) and a single round of communication, while each
        # window evaluates its shared (2, size) table directly.
        K = int(luts_jax.shape[0])
        if len(shape) == 0 or int(shape[0]) != K:
            raise ValueError(
                f"wave_bior_lut: got {K} tables, "
                f"but input leading dim {shape[:1]}"
            )
    else:
        luts_jax = luts_jax[None]  # (1, 2, size): one shared table
        K = 1
    if x_flat.size == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    provider = get_default_provider()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    chunk = _lut_chunk(size)
    n_per = int(x_flat.size) // K

    def _eval_windows(fn_r1, per_elem):
        if K == 1:
            return _fss._map_chunks(
                lambda *args: fn_r1(*args, luts_jax[0]),
                n_per,
                chunk,
                per_elem,
            )
        if int(x_flat.size) <= chunk:
            return fn_r1(*per_elem, luts_jax)
        outs = []
        for k in range(K):
            sl = [a[..., k * n_per : (k + 1) * n_per] for a in per_elem]
            outs.append(
                _fss._map_chunks(
                    lambda *args, tbl=luts_jax[k]: fn_r1(*args, tbl),
                    n_per,
                    chunk,
                    sl,
                )
            )
        return jnp.concatenate(outs, axis=-1)

    if probabilistic or cfg.encoder.lut_indexing == "sigma":
        if cfg.encoder.lut_indexing == "sigma" and not probabilistic:
            x_high_sh = _fss.sigma_tr_trunc(x, j_depth).share.reshape(-1)
            x_lsb_sh = x_flat - (x_high_sh << jnp.int64(j_depth))
        else:
            x_high_sh = x_flat >> jnp.int64(j_depth)
            x_lsb_sh = x_flat & jnp.int64((1 << j_depth) - 1)
            if is_rank0:
                x_high_sh = x_high_sh + jnp.int64(1)
                x_lsb_sh = x_lsb_sh - jnp.int64(1 << j_depth)
        r_sh, s_dpf, cw_dpf, bvr_sh = provider.generate_wave_key(
            shape, J=J, j_depth=0, mode="bior_prob", device=x.device
        )
        x_open = comm.get().all_reduce(r_sh - x_high_sh, op="sum")
        hat_4_sh = _eval_windows(
            lambda xo, xl, s, cw, b, tbl: _wave_bior_prob_r1_jit(
                xo, xl, s, cw, tbl, b, party_id, J, j_depth
            ),
            [x_open, x_lsb_sh, s_dpf, cw_dpf, bvr_sh],
        )
        hat_4 = comm.get().all_reduce(hat_4_sh, op="sum")
        y_sh = _bior_final_shift(
            hat_4, bvr_sh, j_depth, is_rank0, shape, x.device
        )
        return Array.from_shares(
            y_sh.reshape(shape),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    (
        r_sh,
        r_lo_sh,
        s_dpf,
        cw_dpf,
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        bvr_sh,
    ) = provider.generate_wave_key(
        shape, J=J, j_depth=j_depth, mode="bior", device=x.device
    )
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    hat_4_sh = _eval_windows(
        lambda xo, rl, s, cw, sd, cwd, vd, gd, b, tbl: _wave_bior_r1_jit(
            xo, rl, s, cw, sd, cwd, vd, gd, tbl, b, party_id, J, j_depth
        ),
        [
            x_open,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            bvr_sh,
        ],
    )
    hat_4 = comm.get().all_reduce(hat_4_sh, op="sum")
    y_sh = _bior_final_shift(hat_4, bvr_sh, j_depth, is_rank0, shape, x.device)
    return Array.from_shares(
        y_sh.reshape(shape),
        precision=cfg.encoder.precision_bits,
        device=x.device,
        ptype=Ptype.arithmetic,
    )

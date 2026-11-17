#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Grotto segment parities and Wave (PoPETs 2025) Haar / bior(5,3) LUTs."""

import os

import jax
import jax.numpy as jnp
import numpy as np

from prix import ringprobe
import prix.communicator as comm
from prix.config import cfg
from prix.encoder import to_jax
from prix.fss.comparisons import dpf_gen_jit
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_grotto_parities_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _cw_unpack
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _lane_select
from prix.fss.primitives import _prg2
from prix.fss.primitives import _smask
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import seed_from_raw
from prix.fss.truncation import dcf_eval_arith_jit
from prix.fss.truncation import dcf_gen_arith_jit
from prix.random import _prg_raw

_MAX_DPF_BITS = 64


def _pad_dpf_cw(cw_all: jnp.ndarray) -> jnp.ndarray:
    """Pads DPF correction words along axis 0 to `_MAX_DPF_BITS`."""
    lvls = int(cw_all.shape[0])
    if lvls > _MAX_DPF_BITS:
        raise ValueError(f"DPF levels {lvls} exceed {_MAX_DPF_BITS}")
    if lvls < _MAX_DPF_BITS:
        pad = _MAX_DPF_BITS - lvls
        cw_all = jnp.pad(cw_all, ((0, pad),) + ((0, 0),) * (cw_all.ndim - 1))
    return cw_all


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def _grotto_segment_parities_aes_jit(
    x_J: jnp.ndarray,
    z_lo: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    return _aes128_grotto_parities_jax(
        x_J, z_lo, s_init, cw_all, party_id, J, j_depth
    )


@_fss_jit(static_argnames=("J",))
def _grotto_segment_parities_xla_jit(
    x_J: jnp.ndarray,
    z_lo: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_pad: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth_i32: jnp.ndarray,
):
    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    one32 = jnp.uint32(1)
    zero32 = jnp.uint32(0)
    rounds = _chacha_rounds()

    s_tree = _smask(s_init, True)[..., None, :]
    t_tree = jnp.full_like(
        x_J[None, :], jnp.asarray(party_id, dtype=jnp.uint64) & one
    )

    for lvl in range(J):
        sL, tL, sR, tR = _prg2(s_tree, True, barrier=True)
        s_cw, t_cw_L, t_cw_R = _cw_unpack(cw_pad[lvl][..., None, :], True)

        t_is_1 = t_tree == one
        sL_next = sL ^ jnp.where(t_is_1, s_cw, zero)
        sR_next = sR ^ jnp.where(t_is_1, s_cw, zero)
        tL_next = tL ^ (t_tree & t_cw_L)
        tR_next = tR ^ (t_tree & t_cw_R)

        s_tree = jnp.stack([sL_next, sR_next], axis=2).reshape(
            2, 1 << (lvl + 1), -1
        )
        t_tree = jnp.stack([tL_next, tR_next], axis=1).reshape(
            1 << (lvl + 1), -1
        )

    t_top32 = t_tree.astype(jnp.uint32) & one32
    st_tree = _lane_select((s_tree[0] & _SEED_MASK) | t_tree, s_tree[1])
    jd = jnp.asarray(j_depth_i32, dtype=jnp.int32)
    jd_u = jd.astype(jnp.uint32)
    z_lo32, z_hi32 = _u64_to_u32_pair(z_lo)
    x_J_lo32, _ = _u64_to_u32_pair(x_J)

    def low_body(k, st):
        lo = st[0]
        lo32 = lo.astype(jnp.uint32)
        t32 = lo32 & one32
        beta_b1 = lo32 & jnp.uint32(2)
        t_mask = zero - t32.astype(jnp.uint64)
        shift32 = (jd_u - one32 - k.astype(jnp.uint32)) & jnp.uint32(63)
        z_k32 = _bit_at_u32(z_lo32, z_hi32, shift32)[None, :]
        r_m32 = zero32 - z_k32
        l_m32 = ~r_m32

        w = _chacha_block(st, 0x50524734, rounds)
        w_s_lo = (w[0] & l_m32) | (w[4] & r_m32)
        w_s_hi = (w[1] & l_m32) | (w[5] & r_m32)
        w_s2_lo = (w[2] & l_m32) | (w[6] & r_m32)
        w_s2_hi = (w[3] & l_m32) | (w[7] & r_m32)
        w_t = (w[8] & l_m32) | (w[9] & r_m32)

        s_nr_lo = _u64(w_s_lo, w_s_hi) & _SEED_MASK
        s_nr_hi = _u64(w_s2_lo, w_s2_hi)
        t_nr32 = w_t & one32

        cw_lvl = cw_pad[J + k]
        cw_lo = cw_lvl[0][None, :]
        cw_hi = cw_lvl[1][None, :]
        t_cw32 = (cw_lo.astype(jnp.uint32) >> z_k32) & one32

        s_next_lo = s_nr_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
        s_next_hi = s_nr_hi ^ (cw_hi & t_mask)
        t_next32 = t_nr32 ^ (t32 & t_cw32)
        beta_next_b1 = beta_b1 ^ (((one32 - z_k32) & (t32 ^ t_next32)) << one32)
        st_next_lo = s_next_lo | (beta_next_b1 | t_next32).astype(jnp.uint64)
        return _lane_select(st_next_lo, s_next_hi)

    st_end = jax.lax.fori_loop(jnp.int32(0), jd, low_body, st_tree)
    beta32 = (st_end[0].astype(jnp.uint32) >> one32) & one32
    q = jnp.where(
        jd > jnp.int32(0),
        t_top32 ^ beta32 ^ jnp.roll(beta32, shift=-1, axis=0),
        t_top32,
    )

    two_J = 1 << J
    idx = (
        jnp.arange(two_J, dtype=jnp.uint32)[:, None]
        + (x_J_lo32[None, :] & jnp.uint32(two_J - 1))
    ) & jnp.uint32(two_J - 1)
    if J > 5:
        return jnp.take_along_axis(
            q.astype(jnp.bool_), idx.astype(jnp.int32), axis=0
        )
    return jnp.take_along_axis(q, idx.astype(jnp.int32), axis=0).astype(
        jnp.uint64
    )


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
    if _use_aes_fss():
        return _grotto_segment_parities_aes_jit(
            x_J, z_lo, s_init, cw_all, int(party_id), int(J), int(j_depth)
        )
    return _grotto_segment_parities_xla_jit(
        x_J,
        z_lo,
        s_init,
        _pad_dpf_cw(cw_all),
        int(party_id),
        int(J),
        np.int32(j_depth),
    )


def _dyn_mask_and_alpha(
    r_u: jnp.ndarray, J_i32: jnp.ndarray, jd_i32: jnp.ndarray
):
    """Splits `r_u` into top `J` and low `j` masks plus DPF/DCF targets."""
    J_u = jnp.asarray(J_i32, dtype=jnp.uint64)
    jd_u = jnp.asarray(jd_i32, dtype=jnp.uint64)
    sh_J = jnp.minimum(J_u, jnp.uint64(63))
    two_J_mask = jnp.where(
        J_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh_J) - jnp.uint64(1),
    )
    sh_j = jnp.minimum(jd_u, jnp.uint64(63))
    two_j_mask = jnp.where(
        jd_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh_j) - jnp.uint64(1),
    )
    r_J = jnp.where(
        jd_u >= jnp.uint64(64),
        jnp.uint64(0),
        (r_u >> sh_j) & two_J_mask,
    )
    r_lo = r_u & two_j_mask
    alpha_lo = two_j_mask - r_lo
    alpha_full = jnp.where(
        jd_u > jnp.uint64(0),
        (r_J << sh_j) | alpha_lo,
        r_J,
    )
    return r_J, r_lo, alpha_lo, alpha_full


@_fss_jit(
    static_argnames=("shape", "mode", "lanes"),
    eager_aes=False,  # fused PRG prep; AES C kernels run via pure_callback
)
def _tfp_wave_prep_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    J_i32,
    j_depth_i32,
    mode: str,
    is_rank0: bool,
    lanes: int = 2,
):
    """Generates Wave masks, PRZS shares, and DPF/DCF targets in TFP."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1

    if mode == "haar":
        glob_raw = _prg_raw(s_glob, c_glob, (7, n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[5])
        k1_dpf = seed_from_raw(glob_raw[2], glob_raw[6])
        U = glob_raw[3]
        IP = glob_raw[4]
        C = U * IP

        _, _, _, alpha_full = _dyn_mask_and_alpha(r_u, J_i32, j_depth_i32)
        s_dpf = jnp.where(is_rank0, k0_dpf, k1_dpf)

        p0 = _prg_raw(s0, c0, (4, n))
        p1 = _prg_raw(s1, c1, (4, n))
        diff = p0 - p1
        r_sh = diff[0] + jnp.where(is_rank0, r_i64, jnp.int64(0))
        bvr_sh = diff[1:4] + jnp.where(
            is_rank0, jnp.stack([U, IP, C], axis=0), jnp.int64(0)
        )
        return alpha_full, k0_dpf, k1_dpf, r_sh, s_dpf, bvr_sh
    elif mode == "bior_tr":
        glob_raw = _prg_raw(s_glob, c_glob, (9, n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[7])
        k1_dpf = seed_from_raw(glob_raw[2], glob_raw[8])
        U = glob_raw[3]
        A = glob_raw[4]
        B = glob_raw[5]
        X = glob_raw[6]
        AXmB = A * X - B
        UX = U * X
        UA = U * A
        UAXmB = U * AXmB

        r_J, _, _, _ = _dyn_mask_and_alpha(r_u, J_i32, jnp.int32(0))
        s_dpf = jnp.where(is_rank0, k0_dpf, k1_dpf)

        p0 = _prg_raw(s0, c0, (9, n))
        p1 = _prg_raw(s1, c1, (9, n))
        diff = p0 - p1
        bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
        r_sh = diff[0] + jnp.where(is_rank0, r_i64, jnp.int64(0))
        bvr_sh = diff[1:9] + jnp.where(is_rank0, bvr_plain, jnp.int64(0))
        return r_J, k0_dpf, k1_dpf, r_sh, s_dpf, bvr_sh
    else:
        glob_raw = _prg_raw(s_glob, c_glob, (13, n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[9])
        k1_dpf = seed_from_raw(glob_raw[2], glob_raw[10])
        k0_dcf = seed_from_raw(glob_raw[3], glob_raw[11])
        k1_dcf = seed_from_raw(glob_raw[4], glob_raw[12])
        U = glob_raw[5]
        A = glob_raw[6]
        B = glob_raw[7]
        X = glob_raw[8]
        AXmB = A * X - B
        UX = U * X
        UA = U * A
        UAXmB = U * AXmB

        _, r_lo, alpha_lo, alpha_full = _dyn_mask_and_alpha(
            r_u, J_i32, j_depth_i32
        )
        s_dpf = jnp.where(is_rank0, k0_dpf, k1_dpf)
        s_dcf = jnp.where(is_rank0, k0_dcf, k1_dcf)

        p0 = _prg_raw(s0, c0, (10, n))
        p1 = _prg_raw(s1, c1, (10, n))
        diff = p0 - p1
        r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
        bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
        r_sh = diff[0] + jnp.where(is_rank0, r_i64, jnp.int64(0))
        r_lo_sh = diff[1] + jnp.where(is_rank0, r_lo_i64, jnp.int64(0))
        bvr_sh = diff[2:10] + jnp.where(is_rank0, bvr_plain, jnp.int64(0))
        return (
            alpha_full,
            alpha_lo,
            k0_dpf,
            k1_dpf,
            k0_dcf,
            k1_dcf,
            r_sh,
            r_lo_sh,
            s_dpf,
            s_dcf,
            bvr_sh,
        )


def _tfp_wave_key_impl(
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
    lanes: int = 2,
):
    J_i = int(J)
    jd_i = int(j_depth)
    prep = _tfp_wave_prep_jit(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        np.int32(J_i),
        np.int32(jd_i),
        mode,
        is_rank0,
        lanes,
    )
    if mode == "haar":
        alpha_full, k0_dpf, k1_dpf, r_sh, s_dpf, bvr_sh = prep
        cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + jd_i)
        return r_sh, s_dpf, cw_dpf, bvr_sh
    elif mode == "bior_tr":
        r_J, k0_dpf, k1_dpf, r_sh, s_dpf, bvr_sh = prep
        cw_dpf = dpf_gen_jit(r_J, k0_dpf, k1_dpf, J_i)
        return r_sh, s_dpf, cw_dpf, bvr_sh
    else:
        (
            alpha_full,
            alpha_lo,
            k0_dpf,
            k1_dpf,
            k0_dcf,
            k1_dcf,
            r_sh,
            r_lo_sh,
            s_dpf,
            s_dcf,
            bvr_sh,
        ) = prep
        cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + jd_i)
        cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
            alpha_lo, k0_dcf, k1_dcf, jd_i
        )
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


_tfp_wave_key_aes_jit = _fss_jit(
    _tfp_wave_key_impl,
    static_argnames=("shape", "J", "j_depth", "mode", "lanes"),
    eager_aes=False,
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
    lanes: int = 2,
):
    """Generates correlated Wave FSS keys in the simulated TFP dealer.

    - `mode == 'haar'`: (J + j_depth)-level DPF key + Beaver multiplication
      triple (U, IP, U*IP).
    - `mode == 'bior'`: (J + j_depth)-level DPF key + j_depth-level arithmetic
      DCF key + Generalized Beaver 8-tuple
      (U, A, B, X, A*X - B, U*X, U*A, U*(A*X - B)).
    """
    if _use_aes_fss():
        return _tfp_wave_key_aes_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(J),
            int(j_depth),
            mode,
            is_rank0,
            lanes,
        )
    return _tfp_wave_key_impl(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        J,
        j_depth,
        mode,
        is_rank0,
        lanes,
    )


@_fss_jit(
    static_argnames=(
        "shape",
        "dcf_mode",
        "window_kinds",
        "lanes",
    ),
    eager_aes=False,
)
def _tfp_gated_wave_prep_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits_i32,
    dcf_mode: str,
    J_i32,
    j_depths_i32,
    window_kinds: tuple,
    is_rank0: bool,
    lanes: int = 2,
):
    """Generates correlated comparison/Wave masks and PRZS shares in TFP."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    dcf_s = str(dcf_mode)
    is_multi = dcf_s.startswith("multi_")
    m_multi = int(dcf_s.split("_")[1]) if is_multi else 0

    dcf_glob = (
        (3 + m_multi + 2 * (lanes - 1)) if is_multi else (4 + 2 * (lanes - 1))
    )
    if is_multi:
        dcf_przs = 2 + 2 * m_multi
    elif dcf_s == "ltz":
        dcf_przs = 4
    elif dcf_s == "relu":
        dcf_przs = 5
    elif dcf_s == "ltz_abs_lt_b2a":
        dcf_przs = 6
    else:  # "ltz_abs_lt"
        dcf_przs = 7

    total_glob = dcf_glob
    total_przs = dcf_przs
    for kind_k in window_kinds:
        if kind_k == "haar":
            total_glob += 6
            total_przs += 3
        else:
            total_glob += 12
            total_przs += 9

    glob_raw = _prg_raw(s_glob, c_glob, (total_glob, n))
    p0 = _prg_raw(s0, c0, (total_przs, n))
    p1 = _prg_raw(s1, c1, (total_przs, n))

    # 1. DCF comparison portion
    r_in = glob_raw[0]
    k0_cmp = seed_from_raw(
        glob_raw[1],
        glob_raw[3 + m_multi]
        if (is_multi and lanes == 2)
        else (glob_raw[4] if lanes == 2 else None),
    )
    k1_cmp = seed_from_raw(
        glob_raw[2],
        glob_raw[4 + m_multi]
        if (is_multi and lanes == 2)
        else (glob_raw[5] if lanes == 2 else None),
    )
    r_bits = glob_raw[3 : 3 + m_multi] if is_multi else glob_raw[3]

    neg_r_u = jax.lax.bitcast_convert_type(-r_in, jnp.uint64)
    nb_u = jnp.asarray(nbits_i32, dtype=jnp.uint64)
    sh_nb = jnp.minimum(nb_u, jnp.uint64(63))
    low_mask = jnp.where(
        nb_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh_nb) - jnp.uint64(1),
    )
    alpha_cmp = neg_r_u & low_mask
    msb_r = jnp.where(
        nb_u >= jnp.uint64(64),
        jnp.uint64(0),
        (neg_r_u >> sh_nb) & jnp.uint64(1),
    )
    s_init_cmp = jnp.where(is_rank0, k0_cmp, k1_cmp)

    p0_dcf = p0[:dcf_przs]
    p1_dcf = p1[:dcf_przs]

    if is_multi:
        diff_a = p0_dcf[: 1 + m_multi] - p1_dcf[: 1 + m_multi]
        diff_b = (p0_dcf[1 + m_multi :] ^ p1_dcf[1 + m_multi :]) & jnp.int64(1)
        r_bits_m = r_bits & jnp.int64(1)
        out_b2a_shape = (m_multi,) + shape
        r_in_sh = (diff_a[0] + jnp.where(is_rank0, r_in, jnp.int64(0))).reshape(
            shape
        )
        rA_sh = (
            diff_a[1 : 1 + m_multi]
            + jnp.where(is_rank0, r_bits_m, jnp.int64(0))
        ).reshape(out_b2a_shape)
        msb_r_sh = jax.lax.bitcast_convert_type(
            diff_b[0], jnp.uint64
        ) ^ jnp.where(is_rank0, msb_r, jnp.uint64(0))
        rB_sh = (
            diff_b[1 : 1 + m_multi]
            ^ jnp.where(is_rank0, r_bits_m, jnp.int64(0))
        ).reshape(out_b2a_shape)
        dcf_prep = (
            r_in_sh,
            s_init_cmp,
            alpha_cmp,
            k0_cmp,
            k1_cmp,
            msb_r_sh,
            rA_sh,
            rB_sh,
        )
    elif dcf_s == "ltz":
        diff_a = p0_dcf[:2] - p1_dcf[:2]
        diff_b = (p0_dcf[2:] ^ p1_dcf[2:]) & jnp.int64(1)
        r0 = r_bits & jnp.int64(1)
        r_in_sh = (diff_a[0] + jnp.where(is_rank0, r_in, jnp.int64(0))).reshape(
            shape
        )
        rA_sh = (diff_a[1] + jnp.where(is_rank0, r0, jnp.int64(0))).reshape(
            shape
        )
        msb_r_sh = jax.lax.bitcast_convert_type(
            diff_b[0], jnp.uint64
        ) ^ jnp.where(is_rank0, msb_r, jnp.uint64(0))
        rB_sh = (diff_b[1] ^ jnp.where(is_rank0, r0, jnp.int64(0))).reshape(
            shape
        )
        dcf_prep = (
            r_in_sh,
            s_init_cmp,
            alpha_cmp,
            k0_cmp,
            k1_cmp,
            msb_r_sh,
            rA_sh,
            rB_sh,
        )
    elif dcf_s == "relu":
        diff_a = p0_dcf[:3] - p1_dcf[:3]
        diff_b = (p0_dcf[3:] ^ p1_dcf[3:]) & jnp.int64(1)
        r0 = r_bits & jnp.int64(1)
        w = r0 * r_in
        r_in_sh = (diff_a[0] + jnp.where(is_rank0, r_in, jnp.int64(0))).reshape(
            shape
        )
        rA_sh = (diff_a[1] + jnp.where(is_rank0, r0, jnp.int64(0))).reshape(
            shape
        )
        w_sh = (diff_a[2] + jnp.where(is_rank0, w, jnp.int64(0))).reshape(shape)
        msb_r_sh = jax.lax.bitcast_convert_type(
            diff_b[0], jnp.uint64
        ) ^ jnp.where(is_rank0, msb_r, jnp.uint64(0))
        rB_sh = (diff_b[1] ^ jnp.where(is_rank0, r0, jnp.int64(0))).reshape(
            shape
        )
        dcf_prep = (
            r_in_sh,
            s_init_cmp,
            alpha_cmp,
            k0_cmp,
            k1_cmp,
            msb_r_sh,
            rA_sh,
            rB_sh,
            w_sh,
        )
    elif dcf_s == "ltz_abs_lt_b2a":
        diff_a = p0_dcf[:3] - p1_dcf[:3]
        diff_b = (p0_dcf[3:] ^ p1_dcf[3:]) & jnp.int64(1)
        r0 = r_bits & jnp.int64(1)
        r1 = (r_bits >> jnp.int64(1)) & jnp.int64(1)
        r_pair = jnp.stack([r0, r1], axis=0)
        r_in_sh = (diff_a[0] + jnp.where(is_rank0, r_in, jnp.int64(0))).reshape(
            shape
        )
        rA_sh = (
            diff_a[1:3] + jnp.where(is_rank0, r_pair, jnp.int64(0))
        ).reshape((2,) + shape)
        msb_r_sh = jax.lax.bitcast_convert_type(
            diff_b[0], jnp.uint64
        ) ^ jnp.where(is_rank0, msb_r, jnp.uint64(0))
        rB_sh = (
            diff_b[1:3] ^ jnp.where(is_rank0, r_pair, jnp.int64(0))
        ).reshape((2,) + shape)
        dcf_prep = (
            r_in_sh,
            s_init_cmp,
            alpha_cmp,
            k0_cmp,
            k1_cmp,
            msb_r_sh,
            rA_sh,
            rB_sh,
        )
    else:  # "ltz_abs_lt"
        diff_a = p0_dcf[:4] - p1_dcf[:4]
        diff_b = (p0_dcf[4:] ^ p1_dcf[4:]) & jnp.int64(1)
        r0 = r_bits & jnp.int64(1)
        r1 = (r_bits >> jnp.int64(1)) & jnp.int64(1)
        r_pair = jnp.stack([r0, r1], axis=0)
        w0 = r0 * r_in
        r_in_sh = (diff_a[0] + jnp.where(is_rank0, r_in, jnp.int64(0))).reshape(
            shape
        )
        rA_sh = (
            diff_a[1:3] + jnp.where(is_rank0, r_pair, jnp.int64(0))
        ).reshape((2,) + shape)
        w_sh = (diff_a[3] + jnp.where(is_rank0, w0, jnp.int64(0))).reshape(
            shape
        )
        msb_r_sh = jax.lax.bitcast_convert_type(
            diff_b[0], jnp.uint64
        ) ^ jnp.where(is_rank0, msb_r, jnp.uint64(0))
        rB_sh = (
            diff_b[1:3] ^ jnp.where(is_rank0, r_pair, jnp.int64(0))
        ).reshape((2,) + shape)
        dcf_prep = (
            r_in_sh,
            s_init_cmp,
            alpha_cmp,
            k0_cmp,
            k1_cmp,
            msb_r_sh,
            rA_sh,
            rB_sh,
            w_sh,
        )

    # 2. Wave window portions (sharing r_wave = -r_in)
    r_u = neg_r_u
    outs = list(dcf_prep)
    glob_idx = dcf_glob
    przs_idx = dcf_przs

    for idx, kind_k in enumerate(window_kinds):
        jk_i32 = j_depths_i32[idx]
        _, r_lo, alpha_lo, alpha_full = _dyn_mask_and_alpha(r_u, J_i32, jk_i32)

        if kind_k == "haar":
            gw = glob_raw[glob_idx : glob_idx + 6]
            glob_idx += 6
            k0_dpf = seed_from_raw(gw[0], gw[4])
            k1_dpf = seed_from_raw(gw[1], gw[5])
            U = gw[2]
            IP = gw[3]
            C = U * IP
            s_dpf = jnp.where(is_rank0, k0_dpf, k1_dpf)

            p0_w = p0[przs_idx : przs_idx + 3]
            p1_w = p1[przs_idx : przs_idx + 3]
            przs_idx += 3
            diff = p0_w - p1_w
            bvr_sh = diff + jnp.where(
                is_rank0, jnp.stack([U, IP, C], axis=0), jnp.int64(0)
            )
            outs.extend([s_dpf, alpha_full, k0_dpf, k1_dpf, bvr_sh])
        else:  # "bior" and jk > 0
            gw = glob_raw[glob_idx : glob_idx + 12]
            glob_idx += 12
            k0_dpf = seed_from_raw(gw[0], gw[8])
            k1_dpf = seed_from_raw(gw[1], gw[9])
            k0_dcf = seed_from_raw(gw[2], gw[10])
            k1_dcf = seed_from_raw(gw[3], gw[11])
            U = gw[4]
            A = gw[5]
            B = gw[6]
            X = gw[7]
            AXmB = A * X - B
            UX = U * X
            UA = U * A
            UAXmB = U * AXmB
            s_dpf = jnp.where(is_rank0, k0_dpf, k1_dpf)
            s_dcf = jnp.where(is_rank0, k0_dcf, k1_dcf)

            p0_w = p0[przs_idx : przs_idx + 9]
            p1_w = p1[przs_idx : przs_idx + 9]
            przs_idx += 9
            diff = p0_w - p1_w
            r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
            bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
            r_lo_sh = diff[0] + jnp.where(is_rank0, r_lo_i64, jnp.int64(0))
            bvr_sh = diff[1:9] + jnp.where(is_rank0, bvr_plain, jnp.int64(0))
            outs.extend(
                [
                    r_lo_sh,
                    s_dpf,
                    alpha_full,
                    k0_dpf,
                    k1_dpf,
                    s_dcf,
                    alpha_lo,
                    k0_dcf,
                    k1_dcf,
                    bvr_sh,
                ]
            )

    return tuple(outs)


def _tfp_gated_wave_key_impl(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits: int,
    dcf_mode: str,
    J: int,
    j_depths: tuple,
    wave_mode: str,
    is_rank0: bool,
    lanes: int = 2,
):
    nb_i = int(nbits)
    J_i = int(J)
    j_depths_t = tuple(int(x) for x in j_depths)
    dcf_s = str(dcf_mode)
    wmode = str(wave_mode)
    window_kinds = tuple(
        "haar" if (wmode == "haar" or jk == 0) else "bior" for jk in j_depths_t
    )
    prep = _tfp_gated_wave_prep_jit(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        np.int32(nb_i),
        dcf_s,
        np.int32(J_i),
        np.asarray(j_depths_t, dtype=np.int32),
        window_kinds,
        is_rank0,
        lanes,
    )
    has_w = dcf_s in ("relu", "ltz_abs_lt")
    dcf_n = 9 if has_w else 8
    (
        r_in_sh,
        s_init_cmp,
        alpha_cmp,
        k0_cmp,
        k1_cmp,
        msb_r_sh,
        rA_sh,
        rB_sh,
    ) = prep[:8]
    cw_all_cmp = dpf_gen_jit(alpha_cmp, k0_cmp, k1_cmp, nb_i, early_term=True)
    outs = [r_in_sh, s_init_cmp, cw_all_cmp, msb_r_sh, rA_sh, rB_sh]
    if has_w:
        outs.append(prep[8])

    pidx = dcf_n
    for jk, kind_k in zip(j_depths_t, window_kinds, strict=True):
        if kind_k == "haar":
            s_dpf, alpha_full, k0_dpf, k1_dpf, bvr_sh = prep[pidx : pidx + 5]
            pidx += 5
            cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + jk)
            outs.extend([s_dpf, cw_dpf, bvr_sh])
        else:
            (
                r_lo_sh,
                s_dpf,
                alpha_full,
                k0_dpf,
                k1_dpf,
                s_dcf,
                alpha_lo,
                k0_dcf,
                k1_dcf,
                bvr_sh,
            ) = prep[pidx : pidx + 10]
            pidx += 10
            cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + jk)
            cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
                alpha_lo, k0_dcf, k1_dcf, jk
            )
            outs.extend(
                [
                    r_lo_sh,
                    s_dpf,
                    cw_dpf,
                    s_dcf,
                    cw_dcf,
                    v_cw_dcf,
                    g_cw_dcf,
                    bvr_sh,
                ]
            )

    return tuple(outs)


_tfp_gated_wave_key_aes_jit = _fss_jit(
    _tfp_gated_wave_key_impl,
    static_argnames=(
        "shape",
        "nbits",
        "dcf_mode",
        "J",
        "j_depths",
        "wave_mode",
        "lanes",
    ),
    eager_aes=False,
)


def _tfp_gated_wave_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits: int,
    dcf_mode: str,
    J: int,
    j_depths: tuple,
    wave_mode: str,
    is_rank0: bool,
    lanes: int = 2,
):
    """Generates correlated comparison and Wave FSS keys sharing one input mask.

    Returns a flat tuple: (*dcf_outs, *window_0_outs, *window_1_outs, ...).
    """
    if _use_aes_fss():
        return _tfp_gated_wave_key_aes_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(nbits),
            dcf_mode,
            int(J),
            tuple(int(x) for x in j_depths),
            wave_mode,
            is_rank0,
            lanes,
        )
    return _tfp_gated_wave_key_impl(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        nbits,
        dcf_mode,
        J,
        j_depths,
        wave_mode,
        is_rank0,
        lanes,
    )


def _unpack_gated_wave_key(outs, dcf_mode, j_depths, wave_mode):
    """Unpacks flat tuple returned by generate_gated_wave_key."""
    dcf_s = str(dcf_mode)
    wmode = str(wave_mode)
    dcf_len = 7 if dcf_s in ("relu", "ltz_abs_lt") else 6
    dcf_outs = outs[:dcf_len]
    idx = dcf_len
    win_keys = []
    for jk_int in j_depths:
        jk = int(jk_int)
        if wmode == "haar" or jk == 0:
            win_keys.append((outs[idx], outs[idx + 1], outs[idx + 2]))
            idx += 3
        else:
            win_keys.append(
                (
                    outs[idx],
                    outs[idx + 1],
                    outs[idx + 2],
                    outs[idx + 3],
                    outs[idx + 4],
                    outs[idx + 5],
                    outs[idx + 6],
                    outs[idx + 7],
                )
            )
            idx += 8
    return dcf_outs, win_keys


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _split_wave_open_jit(x_open: jnp.ndarray, J: int, j_depth_i32: jnp.ndarray):
    x_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
    two_J_mask = jnp.uint64((1 << J) - 1)
    jd_u = jnp.asarray(j_depth_i32, dtype=jnp.uint64)
    sh = jnp.minimum(jd_u, jnp.uint64(63))
    two_j_mask = jnp.where(
        jd_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh) - jnp.uint64(1),
    )
    x_J = jnp.where(
        jd_u >= jnp.uint64(64),
        jnp.uint64(0),
        (x_u >> sh) & two_J_mask,
    )
    x_lo = x_u & two_j_mask
    z_lo = two_j_mask - x_lo
    return x_J, x_lo, z_lo


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _haar_r1_tail_jit(
    p: jnp.ndarray,
    lut: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
):
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    if lut.ndim == 2:
        K = int(lut.shape[0])
        W_f64 = jnp.stack([jnp.ones_like(lut), lut], axis=1).astype(jnp.float64)
        W_f64 = jnp.where(pid == 1, -W_f64, W_f64)
        p_k = p.reshape(1 << J, K, -1).transpose(1, 0, 2).astype(jnp.float64)
        u_ip = (
            jnp.matmul(W_f64, p_k)
            .astype(DATATYPE)
            .transpose(1, 0, 2)
            .reshape(2, -1)
        )
        u_sh, ip_sh = u_ip[0], u_ip[1]
    elif J <= 5:
        p_i64 = p.astype(DATATYPE)
        v = jnp.where(pid == 0, p_i64, -p_i64)
        u_sh = jnp.sum(v, axis=0)
        ip_sh = jnp.sum(v * lut[:, None], axis=0)
    else:
        W_f64 = jnp.stack([jnp.ones_like(lut), lut], axis=0).astype(jnp.float64)
        W_f64 = jnp.where(pid == 1, -W_f64, W_f64)
        u_ip = jnp.matmul(W_f64, p.astype(jnp.float64)).astype(DATATYPE)
        u_sh, ip_sh = u_ip[0], u_ip[1]
    return jnp.stack([u_sh + bvr_sh[0], ip_sh + bvr_sh[1]], axis=0)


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
    """Evaluates Wave Haar LUT Round 1 via cached Grotto parities."""
    x_J, _, z_lo = _split_wave_open_jit(x_open, int(J), np.int32(j_depth))
    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, int(party_id), int(J), int(j_depth)
    )
    return _haar_r1_tail_jit(p, lut, bvr_sh, int(party_id), int(J))


@_fss_jit(eager_aes=False)
def _wave_haar_r2_jit(
    hat_both: jnp.ndarray, bvr_sh: jnp.ndarray, is_rank0: bool
):
    uu, ii = hat_both[0], hat_both[1]
    U_sh, IP_sh, C_sh = bvr_sh[0], bvr_sh[1], bvr_sh[2]
    return (
        uu * (jnp.where(is_rank0, ii, jnp.int64(0)) - IP_sh) - ii * U_sh + C_sh
    )


def _lut_chunk(size):
    """Returns elements per full-domain LUT kernel call.

    Evaluating a 2^J-entry table expands a (2^J, n) DPF domain plus multiple
    same-sized temporaries inside `grotto_segment_parities_jit`, so large n
    is processed in chunks (default budget 256 MiB per call; PRIX_LUT_MEM_MB
    or PRIX_LUT_CHUNK override it).
    """
    v = os.environ.get("PRIX_LUT_CHUNK")
    if v:
        return max(1, int(v))
    budget = int(float(os.environ.get("PRIX_LUT_MEM_MB", "256")) * (1 << 20))
    return max(256, budget // (128 * int(size)))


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


def _bior_coeffs(t0, t1, j_depth: int, s: int, base_j: int = None):
    """Returns `(c0, c1)` at output scale 2^(f + s) from a 2^(f + j) table.

    `c0 = t0 / 2^(j - s)` and `c1 = (t1 - t0) / 2^(2j - s)`, so that
    `c1 * x_lsb + c0` (with `x_lsb` in [0, 2^j)) is at scale 2^(f + s).
    `s = j` is exact for c0 (PriX's default); `s = 0` is Wave's Figure 6
    scaling `A_c0 = 2^(f - j/2) a_J`, `A_c1 = 2^(f - 3j/2) (a_J << 1 - a_J)`.
    `base_j` allows knot spacing 2^j while table values are scaled to
    2^(f + base_j).
    """
    bj = int(j_depth) if base_j is None else int(base_j)
    if s == bj:
        c0 = t0
    else:
        c0 = jnp.round(t0.astype(jnp.float64) / float(1 << (bj - s)))
        c0 = c0.astype(DATATYPE)
    if int(j_depth) == 0:
        c1 = jnp.zeros_like(c0)
    else:
        c1 = jnp.round(
            (t1 - t0).astype(jnp.float64) / float(1 << (bj + int(j_depth) - s))
        ).astype(DATATYPE)
    return c0, c1


def _bior_scale_params(j_depth: int, s: int, base_j: int = None):
    """Returns scalar shift parameters for biorthogonal tail kernels."""
    bj = int(j_depth) if base_j is None else int(base_j)
    jd_i = int(j_depth)
    s_i = int(s)
    exact_c0 = bool(s_i == bj)
    zero_c1 = bool(jd_i == 0)
    exp0 = bj - s_i
    div0 = np.float64(
        1.0 if s_i == bj else (float(1 << exp0) if exp0 >= 0 else 2.0**exp0)
    )
    exp1 = bj + jd_i - s_i
    div1 = np.float64(
        1.0 if jd_i == 0 else (float(1 << exp1) if exp1 >= 0 else 2.0**exp1)
    )
    return div0, div1, exact_c0, zero_c1


def _bior_matmul_from_coeffs(p, c0, c1, party_id: int, J: int):
    """Computes `([u], [a_ip], [b_ip])` from segment parities and `(c0, c1)`."""
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    if c0.ndim == 2:
        K = int(c0.shape[0])
        W_f64 = jnp.stack([jnp.ones_like(c1), c1, c0], axis=1).astype(
            jnp.float64
        )
        W_f64 = jnp.where(pid == 1, -W_f64, W_f64)
        p_k = p.reshape(1 << J, K, -1).transpose(1, 0, 2).astype(jnp.float64)
        u_a_b = (
            jnp.matmul(W_f64, p_k)
            .astype(DATATYPE)
            .transpose(1, 0, 2)
            .reshape(3, -1)
        )
        return u_a_b[0], u_a_b[1], u_a_b[2]
    if J <= 5:
        p_i64 = p.astype(DATATYPE)
        v = jnp.where(pid == 0, p_i64, -p_i64)
        u_sh = jnp.sum(v, axis=0)
        a_ip_sh = jnp.sum(v * c1[:, None], axis=0)
        b_ip_sh = jnp.sum(v * c0[:, None], axis=0)
        return u_sh, a_ip_sh, b_ip_sh
    W_f64 = jnp.stack([jnp.ones_like(c1), c1, c0], axis=0).astype(jnp.float64)
    W_f64 = jnp.where(pid == 1, -W_f64, W_f64)
    u_a_b = jnp.matmul(W_f64, p.astype(jnp.float64)).astype(DATATYPE)
    return u_a_b[0], u_a_b[1], u_a_b[2]


def _bior_inner_products(
    p, table, party_id: int, J: int, j_depth: int, s: int, base_j: int = None
):
    """Computes `([u], [a_ip], [b_ip])` from segment parities and `table`."""
    if table.ndim == 3:
        c0, c1 = _bior_coeffs(
            table[:, 0, :], table[:, 1, :], j_depth, s, base_j=base_j
        )
    else:
        c0, c1 = _bior_coeffs(table[0], table[1], j_depth, s, base_j=base_j)
    return _bior_matmul_from_coeffs(p, c0, c1, party_id, J)


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _bior_r1_tail_jit(
    p: jnp.ndarray,
    table_2d: jnp.ndarray,
    x_lo: jnp.ndarray,
    r_lo_sh: jnp.ndarray,
    borrow_sh: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    div0: jnp.ndarray,
    div1: jnp.ndarray,
    exact_c0: jnp.ndarray,
    zero_c1: jnp.ndarray,
    j_depth_i32: jnp.ndarray,
    party_id: int,
    J: int,
):
    t0 = table_2d[..., 0, :]
    t1 = table_2d[..., 1, :]
    c0 = jnp.where(
        exact_c0, t0, jnp.round(t0.astype(jnp.float64) / div0).astype(DATATYPE)
    )
    c1 = jnp.where(
        zero_c1,
        jnp.zeros_like(c0),
        jnp.round((t1 - t0).astype(jnp.float64) / div1).astype(DATATYPE),
    )
    u_sh, a_ip_sh, b_ip_sh = _bior_matmul_from_coeffs(p, c0, c1, party_id, J)
    sh = jnp.clip(jnp.asarray(j_depth_i32, dtype=DATATYPE), 0, 63)
    x_lsb_sh = r_lo_sh + ((jnp.int64(1) << sh) * borrow_sh)
    x_lsb_sh = jnp.where(
        jnp.asarray(party_id, dtype=jnp.int32) == 0,
        x_lsb_sh - jax.lax.bitcast_convert_type(x_lo, DATATYPE),
        x_lsb_sh,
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
    s: int,
    base_j: int = None,
):
    """Evaluates Wave bior(5,3) LUT Round 1 with cached Grotto and DCF."""
    jd_i32 = np.int32(j_depth)
    x_J, x_lo, z_lo = _split_wave_open_jit(x_open, int(J), jd_i32)
    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, int(party_id), int(J), int(j_depth)
    )
    borrow_sh = dcf_eval_arith_jit(
        z_lo, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, int(party_id), int(j_depth)
    )
    div0, div1, exact_c0, zero_c1 = _bior_scale_params(
        j_depth, s, base_j=base_j
    )
    return _bior_r1_tail_jit(
        p,
        table_2d,
        x_lo,
        r_lo_sh,
        borrow_sh,
        bvr_sh,
        div0,
        div1,
        exact_c0,
        zero_c1,
        jd_i32,
        int(party_id),
        int(J),
    )


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _bior_tr_r1_tail_jit(
    p: jnp.ndarray,
    table_2d: jnp.ndarray,
    x_lsb_sh: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    div0: jnp.ndarray,
    div1: jnp.ndarray,
    exact_c0: jnp.ndarray,
    zero_c1: jnp.ndarray,
    party_id: int,
    J: int,
):
    t0 = table_2d[..., 0, :]
    t1 = table_2d[..., 1, :]
    c0 = jnp.where(
        exact_c0, t0, jnp.round(t0.astype(jnp.float64) / div0).astype(DATATYPE)
    )
    c1 = jnp.where(
        zero_c1,
        jnp.zeros_like(c0),
        jnp.round((t1 - t0).astype(jnp.float64) / div1).astype(DATATYPE),
    )
    u_sh, a_ip_sh, b_ip_sh = _bior_matmul_from_coeffs(p, c0, c1, party_id, J)
    return jnp.stack(
        [
            u_sh + bvr_sh[0],
            a_ip_sh + bvr_sh[1],
            b_ip_sh + bvr_sh[2],
            x_lsb_sh + bvr_sh[3],
        ],
        axis=0,
    )


def _wave_bior_tr_r1_jit(
    x_open: jnp.ndarray,
    x_lsb_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
    s: int,
):
    """Evaluates sigma-indexed Wave bior(5,3) LUT Round 1."""
    x_J, _, z_lo = _split_wave_open_jit(x_open, int(J), np.int32(0))
    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, int(party_id), int(J), 0
    )
    div0, div1, exact_c0, zero_c1 = _bior_scale_params(j_depth, s)
    return _bior_tr_r1_tail_jit(
        p,
        table_2d,
        x_lsb_sh,
        bvr_sh,
        div0,
        div1,
        exact_c0,
        zero_c1,
        int(party_id),
        int(J),
    )


@_fss_jit(static_argnames=("shift",), eager_aes=False)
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
    y_raw = (
        uu
        * (
            jnp.where(is_rank0, axb, jnp.int64(0))
            - aa * X_sh
            - xx * A_sh
            + AXmB_sh
        )
        - axb * U_sh
        + aa * UX_sh
        + xx * UA_sh
        - UAXmB_sh
    )
    if not shift:
        return y_raw
    sh = jnp.clip(jnp.asarray(j_depth, dtype=DATATYPE), 0, 63)
    return y_raw >> sh


def _lut_shift_mode():
    mode = str(getattr(cfg.encoder, "lut_shift", "exact"))
    if mode != "exact":
        raise ValueError(
            "encoder.lut_shift must be 'exact' (insecure local lut_shift was "
            f"removed), got {mode!r}"
        )
    return mode


_FIRST_ORDER_KINDS = ("bior", "spline_lut")


def _lut_scale_bits(j_depth: int) -> int:
    """Returns the extra first-order LUT output scale `s` (`lut_scale_bits`)."""
    s = getattr(cfg.encoder, "lut_scale_bits", None)
    s = int(j_depth) if s is None else int(s)
    if s < 0:
        raise ValueError(f"encoder.lut_scale_bits must be >= 0, got {s}")
    s = min(s, int(j_depth))
    f = int(cfg.encoder.precision_bits)
    if 0 < s < int(j_depth) and int(j_depth) > f:
        s = min(int(j_depth), s + 2 * (int(j_depth) - f))
    return s


def _lut_final_shift(hat_4, bvr_sh, s: int, is_rank0: bool, shape, device):
    """Returns the first-order LUT output as an `Array`.

    The raw output is at scale 2^(f + s). With `s == 0` it is returned as is
    (Wave's two rounds); with `encoder.lut_defer_shift` it is returned at
    precision f + s so that the next product's truncation removes the extra
    s bits; otherwise `>> s` runs via interactive truncation (+1 round).
    """
    from prix.array import Array
    from prix.array import Ptype

    _lut_shift_mode()
    f = int(cfg.encoder.precision_bits)
    y_raw = _wave_bior_r2_jit(hat_4, bvr_sh, s, is_rank0, shift=False)
    defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
    y = Array.from_shares(
        y_raw.reshape(shape),
        precision=f + s if defer else f,
        device=device,
        ptype=Ptype.arithmetic,
    )
    if s == 0 or defer:
        return y
    y = y.egk_trunc_pr(62, int(s))
    y.precision = f
    return y


def wave_haar_lut(x, lut, truncation=0):
    r"""Evaluates 2-round Wave Haar LUT (\Pi^{LUT-Haar}, Fig. 10 / `Haar.hpp`).

    - Round 1 (8 B/elem): open `x_open = r - a`, evaluate (J + j)-level Grotto
      DPF segment parities with deterministic truncation by `truncation` bits.
    - Round 2 (16 B/elem): Beaver multiplication `[u] * [ip]`.
    Total: 2 rounds, 24 B/elem.
    """
    ringprobe.record("lut_in", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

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

    dealer = get_dealer()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    chunk = _lut_chunk(size)
    n_per = int(x_flat.size) // K

    r_sh, s_dpf, cw_dpf, bvr_sh = dealer.generate_wave_key(
        shape, J=J, j_depth=j_depth, mode="haar", device=x.device
    )
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    per_elem = [x_open, s_dpf, cw_dpf, bvr_sh]
    if K == 1:
        hat_both_sh = _map_chunks(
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
                _map_chunks(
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


def wave_bior_lut(x, luts, truncation):
    r"""Evaluates Wave Biorthogonal (5,3) LUT with a secure final shift.

    Implements \Pi^{LUT-bior(5,3)} (Figure 6 / `bior.hpp`):
      - Round 1 (8 B/elem): open `x_open = r - a`, evaluate (J + j)-level Grotto
        DPF segment parities for `([u], [a_ip], [b_ip])` and j-level arithmetic
        DCF for exact `[x_lsb]` (with `lut_indexing == 'sigma'`: SIGMA's
        Truncate-Reduce, then a J-level DPF).
      - Round 2 (32 B/elem): evaluate `[u * (a_ip * x_lsb + b_ip)]` via Wave's
        generalized Beaver 8-tuple (`beaver.cpp` / Appendix G).
      - Round 3 (8 B/elem): final `>> j` via [EGK+20] TruncPr. Wave shifts
        locally here instead, which PriX rejects as insecure.
    Total: 3 rounds, 48 B/elem (Wave as published: 2 rounds, 40 B/elem).
    """
    ringprobe.record("lut_in", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer
    import prix.fss as _fss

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

    dealer = get_dealer()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    chunk = _lut_chunk(size)
    n_per = int(x_flat.size) // K
    s_out = _lut_scale_bits(j_depth)

    def _eval_windows(fn_r1, per_elem):
        if K == 1:
            return _map_chunks(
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
                _map_chunks(
                    lambda *args, tbl=luts_jax[k]: fn_r1(*args, tbl),
                    n_per,
                    chunk,
                    sl,
                )
            )
        return jnp.concatenate(outs, axis=-1)

    if cfg.encoder.lut_indexing == "sigma":
        x_high_sh = _fss.sigma_tr_trunc(x, j_depth).share.reshape(-1)
        x_lsb_sh = x_flat - (x_high_sh << jnp.int64(j_depth))
        r_sh, s_dpf, cw_dpf, bvr_sh = dealer.generate_wave_key(
            shape, J=J, j_depth=0, mode="bior_tr", device=x.device
        )
        x_open = comm.get().all_reduce(r_sh - x_high_sh, op="sum")
        hat_4_sh = _eval_windows(
            lambda xo, xl, sd, cw, b, tbl: _wave_bior_tr_r1_jit(
                xo, xl, sd, cw, tbl, b, party_id, J, j_depth, s_out
            ),
            [x_open, x_lsb_sh, s_dpf, cw_dpf, bvr_sh],
        )
        hat_4 = comm.get().all_reduce(hat_4_sh, op="sum")
        return _lut_final_shift(hat_4, bvr_sh, s_out, is_rank0, shape, x.device)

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
    ) = dealer.generate_wave_key(
        shape, J=J, j_depth=j_depth, mode="bior", device=x.device
    )
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    hat_4_sh = _eval_windows(
        lambda xo, rl, sp, cw, sd, cwd, vd, gd, b, tbl: _wave_bior_r1_jit(
            xo, rl, sp, cw, sd, cwd, vd, gd, tbl, b, party_id, J, j_depth, s_out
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
    return _lut_final_shift(hat_4, bvr_sh, s_out, is_rank0, shape, x.device)


def fss_gated_lut(x, width, lut, truncation, kind="bior", gate_mode="relu_sub"):
    """Evaluates 3-round tail-safe GeLU / SiLU / sigmoid / tanh / erf / nexp.

    - Round 1 (8 B/elem): open comparison input `x + r_in_cmp` once; the Wave
      LUT input derives from `-x_hat_cmp` (sharing `r_in_wave = -r_in_cmp`).
    - Local evaluation: DPF prefix-comparisons and Wave Grotto segment parities
      are evaluated locally.
    - Round 2 (32.25 B/elem): reveal comparison binary shares `b ^ rB` (0.25 B)
      and Wave Beaver shares `hat_4` (32 B) simultaneously.
    - Local reconstruction: reconstruct `ltz`, `check`, `relu(x)`
      (via `w = rA * r_in`), and `lut`.
    - Round 3 (16 B/elem): one Beaver product.
    Total: 3 rounds, 56.25 B/elem (vs 64.25 B with separate Round 1 masks).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer
    from prix.fss.comparisons import _b2a_combine_jit
    from prix.fss.comparisons import _ltz_abs_lt_combine_jit
    from prix.fss.comparisons import fss_msb_eval_3way_jit
    from prix.fss.comparisons import fss_msb_eval_jit
    from prix.fss.comparisons import get_fss_nbits
    from prix.fss.primitives import reveal_packed_bits

    f = int(cfg.encoder.precision_bits)
    if x.precision != f:
        if x.precision > f:
            x = x.egk_trunc_pr(62, x.precision - f)
            x.precision = f
        else:
            x = x.clone()
            x.encode_(f)

    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    shape = x.size()
    w_int = int(round(float(width) * (1 << f)))

    lut_jax = to_jax(lut, device=x.device, dtype=DATATYPE)
    size = int(lut_jax.shape[-1])
    J = int(round(np.log2(size)))
    j_depth = int(truncation)
    chunk = _lut_chunk(size)
    n_per = int(x.share.size)
    s_out = _lut_scale_bits(j_depth) if kind in _FIRST_ORDER_KINDS else 0

    if kind in _FIRST_ORDER_KINDS and cfg.encoder.lut_indexing == "sigma":
        import prix.fss as _fss

        x_shift = x + float(width)
        x_shift_flat = x_shift.share.reshape(-1)
        x_high_sh = _fss.sigma_tr_trunc(x_shift, j_depth).share.reshape(-1)
        x_lsb_sh = x_shift_flat - (x_high_sh << jnp.int64(j_depth))
        (
            r_sh_lut,
            s_dpf_lut,
            cw_dpf_lut,
            bvr_sh_lut,
        ) = dealer.generate_wave_key(
            shape, J=J, j_depth=0, mode="bior_tr", device=x.device
        )
        (
            r_in_cmp_sh,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            rA_cmp_sh,
            rB_cmp_sh,
            w_cmp_sh,
        ) = dealer.generate_dcf_key(
            shape, nbits=nbits, mode="ltz_abs_lt", device=x.device
        )
        h_cmp_r1 = comm.get().all_reduce(
            x.share + r_in_cmp_sh, op="sum", async_op=True
        )
        h_lut_r1 = comm.get().all_reduce(
            r_sh_lut - x_high_sh, op="sum", async_op=True
        )
        x_hat_cmp = h_cmp_r1.wait()
        x_open_lut = h_lut_r1.wait()
        b_both = fss_msb_eval_3way_jit(
            x_hat_cmp,
            w_int,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            party_id,
            nbits,
        )
        hat_lut_sh = _map_chunks(
            lambda xo, xl, sd, cw, b: _wave_bior_tr_r1_jit(
                xo, xl, sd, cw, lut_jax, b, party_id, J, j_depth, s_out
            ),
            n_per,
            chunk,
            [x_open_lut, x_lsb_sh, s_dpf_lut, cw_dpf_lut, bvr_sh_lut],
        )
        h_cmp_r2 = reveal_packed_bits(b_both ^ rB_cmp_sh, async_op=True)
        h_lut_r2 = comm.get().all_reduce(hat_lut_sh, op="sum", async_op=True)
        z_both = h_cmp_r2.wait()
        hat_lut = h_lut_r2.wait()
        ltz_sh, check_sh, neg_part_sh = _ltz_abs_lt_combine_jit(
            x.share, x_hat_cmp, rA_cmp_sh, w_cmp_sh, z_both, is_rank0
        )
        relu_arr = Array.from_shares(
            x.share - neg_part_sh,
            precision=f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            check_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        lut_arr = _lut_final_shift(
            hat_lut, bvr_sh_lut, s_out, is_rank0, shape, x.device
        )
        return relu_arr - lut_arr * check_arr

    # Shared mask path: single Round-1 opening
    if gate_mode == "relu_sub":
        dcf_mode = "ltz_abs_lt"
    elif gate_mode == "lt_mul":
        dcf_mode = "ltz"
    elif gate_mode in ("sym_sigmoid", "sym_signed"):
        dcf_mode = "ltz_abs_lt_b2a"
    else:
        raise ValueError(f"Unsupported gate_mode {gate_mode!r}")

    wave_mode = "bior" if kind in _FIRST_ORDER_KINDS else "haar"
    raw_key = dealer.generate_gated_wave_key(
        shape,
        nbits=nbits,
        dcf_mode=dcf_mode,
        J=J,
        j_depths=(j_depth,),
        wave_mode=wave_mode,
        device=x.device,
    )
    dcf_outs, win_keys = _unpack_gated_wave_key(
        raw_key, dcf_mode, (j_depth,), wave_mode
    )

    r_in_cmp_sh = dcf_outs[0]
    x_hat_cmp = comm.get().all_reduce(x.share + r_in_cmp_sh, op="sum")

    if gate_mode == "lt_mul":
        x_open_lut = (-x_hat_cmp).reshape(-1)
        _, s_init_cmp, cw_all_cmp, msb_r_cmp_sh, rA_cmp_sh, rB_cmp_sh = dcf_outs
        b_cmp = fss_msb_eval_jit(
            x_hat_cmp - jnp.int64(w_int),
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            party_id,
            nbits,
        )
    else:
        x_open_lut = (-x_hat_cmp - jnp.int64(w_int)).reshape(-1)
        (
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            rA_cmp_sh,
            rB_cmp_sh,
        ) = dcf_outs[1:6]
        b_cmp = fss_msb_eval_3way_jit(
            x_hat_cmp,
            w_int,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            party_id,
            nbits,
        )

    wkey = win_keys[0]
    if kind == "haar" or j_depth == 0:
        s_dpf_lut, cw_dpf_lut, bvr_sh_lut = wkey
        if kind in _FIRST_ORDER_KINDS:
            tbl_1d, _ = _bior_coeffs(lut_jax[0], lut_jax[1], 0, s_out, base_j=0)
        else:
            tbl_1d = lut_jax
        hat_lut_sh = _map_chunks(
            lambda xo, s, cw, b: _wave_haar_r1_jit(
                xo, s, cw, tbl_1d, b, party_id, J, j_depth
            ),
            n_per,
            chunk,
            [x_open_lut, s_dpf_lut, cw_dpf_lut, bvr_sh_lut],
        )
    else:
        (
            r_lo_sh_lut,
            s_dpf_lut,
            cw_dpf_lut,
            s_dcf_lut,
            cw_dcf_lut,
            v_cw_dcf_lut,
            g_cw_dcf_lut,
            bvr_sh_lut,
        ) = wkey
        hat_lut_sh = _map_chunks(
            lambda xo, rl, sp, cw, sd, cwd, vd, gd, b: _wave_bior_r1_jit(
                xo,
                rl,
                sp,
                cw,
                sd,
                cwd,
                vd,
                gd,
                lut_jax,
                b,
                party_id,
                J,
                j_depth,
                s_out,
            ),
            n_per,
            chunk,
            [
                x_open_lut,
                r_lo_sh_lut,
                s_dpf_lut,
                cw_dpf_lut,
                s_dcf_lut,
                cw_dcf_lut,
                v_cw_dcf_lut,
                g_cw_dcf_lut,
                bvr_sh_lut,
            ],
        )

    h_cmp_r2 = reveal_packed_bits(b_cmp ^ rB_cmp_sh, async_op=True)
    h_lut_r2 = comm.get().all_reduce(hat_lut_sh, op="sum", async_op=True)
    z_cmp = h_cmp_r2.wait()
    hat_lut = h_lut_r2.wait()

    if kind in _FIRST_ORDER_KINDS and j_depth > 0:
        lut_arr = _lut_final_shift(
            hat_lut, bvr_sh_lut, s_out, is_rank0, shape, x.device
        )
    else:
        y_sh = _wave_haar_r2_jit(hat_lut, bvr_sh_lut, is_rank0)
        lut_arr = Array.from_shares(
            y_sh.reshape(shape),
            precision=f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    if gate_mode == "relu_sub":
        w_cmp_sh = dcf_outs[6]
        ltz_sh, check_sh, neg_part_sh = _ltz_abs_lt_combine_jit(
            x.share, x_hat_cmp, rA_cmp_sh, w_cmp_sh, z_cmp, is_rank0
        )
        relu_arr = Array.from_shares(
            x.share - neg_part_sh,
            precision=f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            check_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        return relu_arr - lut_arr * check_arr

    if gate_mode == "lt_mul":
        check_sh = _b2a_combine_jit(rA_cmp_sh, z_cmp, is_rank0)
        check_arr = Array.from_shares(
            check_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        return lut_arr * check_arr

    if gate_mode == "sym_sigmoid":
        both_sh = _b2a_combine_jit(rA_cmp_sh, z_cmp, is_rank0)
        ltz_arr = Array.from_shares(
            both_sh[0], precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        check_arr = Array.from_shares(
            both_sh[1], precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        limit = 1 - ltz_arr
        return limit + (lut_arr - limit) * check_arr

    if gate_mode == "sym_signed":
        both_sh = _b2a_combine_jit(rA_cmp_sh, z_cmp, is_rank0)
        ltz_arr = Array.from_shares(
            both_sh[0], precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        check_arr = Array.from_shares(
            both_sh[1], precision=0, device=x.device, ptype=Ptype.arithmetic
        )
        tail = 1 - 2 * ltz_arr
        return tail + (lut_arr - tail) * check_arr


def fss_multi_lut_and_lt(
    x,
    xs,
    tables,
    truncation,
    cmp_thresholds,
    kind="bior",
    j_depths=None,
    all_unshifted: bool = False,
):
    """Coalesces Wave multi-window LUT and multi-threshold comparison."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer
    from prix.fss.comparisons import _b2a_combine_jit
    from prix.fss.comparisons import fss_msb_eval_multi_jit
    from prix.fss.comparisons import get_fss_nbits
    from prix.fss.primitives import reveal_packed_bits

    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0

    thr_i64 = jnp.asarray(
        [int(round(float(t) * (1 << x.precision))) for t in cmp_thresholds],
        dtype=DATATYPE,
    )
    m = int(thr_i64.shape[0])

    if all_unshifted:
        tables_jax = to_jax(tables, device=x.device, dtype=DATATYPE)
        size = int(tables_jax.shape[-1])
        J = int(round(np.log2(size)))
        K = int(tables_jax.shape[0])
        j_depths_t = tuple(int(jk) for jk in j_depths)
        base_j = int(truncation)
        s_out = _lut_scale_bits(base_j) if kind in _FIRST_ORDER_KINDS else 0
        wave_mode = "bior" if kind in _FIRST_ORDER_KINDS else "haar"
        chunk = _lut_chunk(size)
        n_per = int(x.share.size)

        raw_key = dealer.generate_gated_wave_key(
            x.size(),
            nbits=nbits,
            dcf_mode=f"multi_{m}",
            J=J,
            j_depths=j_depths_t,
            wave_mode=wave_mode,
            device=x.device,
        )
        dcf_outs, win_keys = _unpack_gated_wave_key(
            raw_key, f"multi_{m}", j_depths_t, wave_mode
        )
        (
            r_in_cmp_sh,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            rA_cmp_sh,
            rB_cmp_sh,
        ) = dcf_outs

        # Round 1: single collective opening
        x_hat_cmp = comm.get().all_reduce(x.share + r_in_cmp_sh, op="sum")
        x_open_lut = (-x_hat_cmp).reshape(-1)

        b_all = fss_msb_eval_multi_jit(
            x_hat_cmp,
            thr_i64,
            s_init_cmp,
            cw_all_cmp,
            msb_r_cmp_sh,
            party_id,
            nbits,
        )

        hat_sh_list = []
        for k in range(K):
            jk = j_depths_t[k]
            wkey = win_keys[k]
            if kind == "haar" or jk == 0:
                s_dpf_k, cw_dpf_k, bvr_sh_k = wkey
                if kind in _FIRST_ORDER_KINDS:
                    tbl_k, _ = _bior_coeffs(
                        tables_jax[k, 0],
                        tables_jax[k, 1],
                        0,
                        s_out,
                        base_j=base_j,
                    )
                else:
                    tbl_k = tables_jax[k]
                hat_k_sh = _map_chunks(
                    lambda xo, s, cw, b, t=tbl_k, j_k=jk: _wave_haar_r1_jit(
                        xo, s, cw, t, b, party_id, J, j_k
                    ),
                    n_per,
                    chunk,
                    [x_open_lut, s_dpf_k, cw_dpf_k, bvr_sh_k],
                )
            else:
                (
                    r_lo_k,
                    s_dpf_k,
                    cw_dpf_k,
                    s_dcf_k,
                    cw_dcf_k,
                    v_cw_k,
                    g_cw_k,
                    bvr_sh_k,
                ) = wkey

                def _eval_k(
                    xo,
                    rl,
                    sp,
                    cw,
                    sd,
                    cwd,
                    vd,
                    gd,
                    b,
                    t=tables_jax[k],
                    j_k=jk,
                ):
                    return _wave_bior_r1_jit(
                        xo,
                        rl,
                        sp,
                        cw,
                        sd,
                        cwd,
                        vd,
                        gd,
                        t,
                        b,
                        party_id,
                        J,
                        j_k,
                        s_out,
                        base_j=base_j,
                    )

                hat_k_sh = _map_chunks(
                    _eval_k,
                    n_per,
                    chunk,
                    [
                        x_open_lut,
                        r_lo_k,
                        s_dpf_k,
                        cw_dpf_k,
                        s_dcf_k,
                        cw_dcf_k,
                        v_cw_k,
                        g_cw_k,
                        bvr_sh_k,
                    ],
                )
            hat_sh_list.append(hat_k_sh)

        hat_all_sh = jnp.concatenate(
            [h.reshape(-1) for h in hat_sh_list], axis=0
        )

        h_cmp_r2 = reveal_packed_bits(b_all ^ rB_cmp_sh, async_op=True)
        h_lut_r2 = comm.get().all_reduce(hat_all_sh, op="sum", async_op=True)
        z_all = h_cmp_r2.wait()
        hat_all = h_lut_r2.wait()

        out_cmp_share = _b2a_combine_jit(rA_cmp_sh, z_all, is_rank0)
        lt_arr = Array.from_shares(
            out_cmp_share,
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

        offset = 0
        y_list = []
        for k in range(K):
            jk = j_depths_t[k]
            rows_k = 2 if (kind == "haar" or jk == 0) else 4
            hat_k = hat_all[offset : offset + rows_k * n_per].reshape(
                (rows_k, n_per)
            )
            offset += rows_k * n_per
            if kind == "haar" or jk == 0:
                y_k = _wave_haar_r2_jit(hat_k, win_keys[k][2], is_rank0)
            else:
                y_k = _wave_bior_r2_jit(
                    hat_k, win_keys[k][7], s_out, is_rank0, shift=False
                )
            y_list.append(y_k)

        y_raw_all = jnp.stack(y_list, axis=0).reshape((K,) + x.size())
        if kind in _FIRST_ORDER_KINDS:
            _lut_shift_mode()
            f = int(cfg.encoder.precision_bits)
            defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
            ys_arr = Array.from_shares(
                y_raw_all,
                precision=f + s_out if defer else f,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            if s_out > 0 and not defer:
                ys_arr = ys_arr.egk_trunc_pr(62, int(s_out))
                ys_arr.precision = f
        else:
            ys_arr = Array.from_shares(
                y_raw_all,
                precision=int(cfg.encoder.precision_bits),
                device=x.device,
                ptype=Ptype.arithmetic,
            )
        return ys_arr, lt_arr
    (
        r_in_cmp_sh,
        s_init_cmp,
        cw_all_cmp,
        msb_r_cmp_sh,
        rA_cmp_sh,
        rB_cmp_sh,
    ) = dealer.generate_dcf_key(
        x.size(), nbits=nbits, mode=f"multi_{m}", device=x.device
    )

    tables_jax = to_jax(tables, device=xs.device, dtype=DATATYPE)
    size = int(tables_jax.shape[-1])
    J = int(round(np.log2(size)))
    j_depth = int(truncation)
    shape_xs = xs.size()
    K = int(tables_jax.shape[0])
    xs_flat = xs.share.reshape(-1)
    n_per = int(xs_flat.size) // K
    chunk = _lut_chunk(size)
    s_out = _lut_scale_bits(j_depth) if kind in _FIRST_ORDER_KINDS else 0

    if kind in _FIRST_ORDER_KINDS:
        if cfg.encoder.lut_indexing == "sigma":
            import prix.fss as _fss

            x_high_sh = _fss.sigma_tr_trunc(xs, j_depth).share.reshape(-1)
            x_lsb_sh = xs_flat - (x_high_sh << jnp.int64(j_depth))
            (
                r_sh_lut,
                s_dpf_lut,
                cw_dpf_lut,
                bvr_sh_lut,
            ) = dealer.generate_wave_key(
                shape_xs, J=J, j_depth=0, mode="bior_tr", device=xs.device
            )
            wave_r1_input = r_sh_lut - x_high_sh
        else:
            (
                r_sh_lut,
                r_lo_sh_lut,
                s_dpf_lut,
                cw_dpf_lut,
                s_dcf_lut,
                cw_dcf_lut,
                v_cw_dcf_lut,
                g_cw_dcf_lut,
                bvr_sh_lut,
            ) = dealer.generate_wave_key(
                shape_xs, J=J, j_depth=j_depth, mode="bior", device=xs.device
            )
            wave_r1_input = r_sh_lut - xs_flat
    else:
        x_h_flat = xs_flat
        (
            r_sh_lut,
            s_dpf_lut,
            cw_dpf_lut,
            bvr_sh_lut,
        ) = dealer.generate_wave_key(
            shape_xs, J=J, j_depth=j_depth, mode="haar", device=xs.device
        )
        wave_r1_input = r_sh_lut - x_h_flat

    h_cmp_r1 = comm.get().all_reduce(
        x.share + r_in_cmp_sh, op="sum", async_op=True
    )
    h_lut_r1 = comm.get().all_reduce(wave_r1_input, op="sum", async_op=True)
    x_hat_cmp = h_cmp_r1.wait()
    x_open_lut = h_lut_r1.wait()

    b_all = fss_msb_eval_multi_jit(
        x_hat_cmp,
        thr_i64,
        s_init_cmp,
        cw_all_cmp,
        msb_r_cmp_sh,
        party_id,
        nbits,
    )

    def _eval_windows(fn_r1, per_elem):
        if K == 1:
            return _map_chunks(
                lambda *args: fn_r1(*args, tables_jax[0]),
                n_per,
                chunk,
                per_elem,
            )
        if int(xs_flat.size) <= chunk:
            return fn_r1(*per_elem, tables_jax)
        outs = []
        for k in range(K):
            sl = [a[..., k * n_per : (k + 1) * n_per] for a in per_elem]
            outs.append(
                _map_chunks(
                    lambda *args, tbl=tables_jax[k]: fn_r1(*args, tbl),
                    n_per,
                    chunk,
                    sl,
                )
            )
        return jnp.concatenate(outs, axis=-1)

    if kind in _FIRST_ORDER_KINDS:
        if cfg.encoder.lut_indexing == "sigma":
            hat_lut_sh = _eval_windows(
                lambda xo, xl, sd, cw, b, tbl: _wave_bior_tr_r1_jit(
                    xo, xl, sd, cw, tbl, b, party_id, J, j_depth, s_out
                ),
                [x_open_lut, x_lsb_sh, s_dpf_lut, cw_dpf_lut, bvr_sh_lut],
            )
        else:

            def _eval_bior(xo, rl, sp, cw, sd, cwd, vd, gd, b, tbl):
                return _wave_bior_r1_jit(
                    xo,
                    rl,
                    sp,
                    cw,
                    sd,
                    cwd,
                    vd,
                    gd,
                    tbl,
                    b,
                    party_id,
                    J,
                    j_depth,
                    s_out,
                )

            hat_lut_sh = _eval_windows(
                _eval_bior,
                [
                    x_open_lut,
                    r_lo_sh_lut,
                    s_dpf_lut,
                    cw_dpf_lut,
                    s_dcf_lut,
                    cw_dcf_lut,
                    v_cw_dcf_lut,
                    g_cw_dcf_lut,
                    bvr_sh_lut,
                ],
            )
    else:
        hat_lut_sh = _eval_windows(
            lambda xo, s, cw, b, tbl: _wave_haar_r1_jit(
                xo, s, cw, tbl, b, party_id, J, j_depth
            ),
            [x_open_lut, s_dpf_lut, cw_dpf_lut, bvr_sh_lut],
        )

    h_cmp_r2 = reveal_packed_bits(b_all ^ rB_cmp_sh, async_op=True)
    h_lut_r2 = comm.get().all_reduce(hat_lut_sh, op="sum", async_op=True)
    z_all = h_cmp_r2.wait()
    hat_lut = h_lut_r2.wait()

    out_cmp_share = _b2a_combine_jit(rA_cmp_sh, z_all, is_rank0)
    lt_arr = Array.from_shares(
        out_cmp_share,
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if kind in _FIRST_ORDER_KINDS:
        ys_arr = _lut_final_shift(
            hat_lut, bvr_sh_lut, s_out, is_rank0, shape_xs, xs.device
        )
    else:
        y_sh = _wave_haar_r2_jit(hat_lut, bvr_sh_lut, is_rank0)
        ys_arr = Array.from_shares(
            y_sh.reshape(shape_xs),
            precision=cfg.encoder.precision_bits,
            device=xs.device,
            ptype=Ptype.arithmetic,
        )
    return ys_arr, lt_arr

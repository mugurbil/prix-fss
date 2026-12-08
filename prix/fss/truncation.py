#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Arithmetic DCF and SIGMA truncation protocols (Truncate-Reduce and ARS)."""

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.diagnostics import ringprobe
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_dcf_eval_arith_jax
from prix.fss.primitives import _aes128_dcf_gen_arith_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block
from prix.fss.primitives import _chacha_block_split
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _cw_pack
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _metal_chacha_dcf_eval_arith_jax
from prix.fss.primitives import _metal_chacha_dcf_gen_arith_jax
from prix.fss.primitives import _prg4
from prix.fss.primitives import _smask
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems
from prix.fss.primitives import seed_from_raw
from prix.random import _prg_raw

_MAX_DCF_BITS = 64
_DCF_ARITH_LEAF_BITS = 3
_DCF_ARITH_N_LEAVES = 1 << _DCF_ARITH_LEAF_BITS
_DCF_ARITH_LEAF_NONCE = 0x4443464C  # "DCFL"


def dcf_arith_cw_levels(nbits: int) -> int:
    """Number of internal tree CW levels in an arithmetic DCF key.

    The bottom `min(3, nbits)` bits are folded into an 8-word leaf correction
    table `g_cw` (1 ChaCha block / 4 AES blocks offline, 1 block online),
    saving 3 tree levels and 16 B/elem when `nbits >= 3`.
    """
    return max(0, int(nbits) - _DCF_ARITH_LEAF_BITS)


def _select8_xla(vals, idx_u32):
    """Selects `vals[idx_u32]` from shape `(8, *rest)` without gather."""
    b0 = (idx_u32 & jnp.uint32(1)) != jnp.uint32(0)
    b1 = (idx_u32 & jnp.uint32(2)) != jnp.uint32(0)
    b2 = (idx_u32 & jnp.uint32(4)) != jnp.uint32(0)
    v01 = jnp.where(b0, vals[1], vals[0])
    v23 = jnp.where(b0, vals[3], vals[2])
    v45 = jnp.where(b0, vals[5], vals[4])
    v67 = jnp.where(b0, vals[7], vals[6])
    v03 = jnp.where(b1, v23, v01)
    v47 = jnp.where(b1, v67, v45)
    return jnp.where(b2, v47, v03)


@_fss_jit(eager_aes=False)
def _dcf_gen_arith_xla_jit(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits_i32: jnp.ndarray,
):
    s0 = _smask(k0_0, True)
    s1 = _smask(k1_0, True)
    t0 = jnp.zeros_like(alpha)
    t1 = jnp.ones_like(alpha)
    V = jnp.zeros(alpha.shape, dtype=DATATYPE)
    nb = jnp.asarray(nbits_i32, dtype=jnp.int32)
    d_lvls = jnp.maximum(jnp.int32(0), nb - jnp.int32(_DCF_ARITH_LEAF_BITS))
    cw_buf = jnp.zeros((_MAX_DCF_BITS, 2) + alpha.shape, dtype=jnp.uint64)
    vcw_buf = jnp.zeros((_MAX_DCF_BITS,) + alpha.shape, dtype=DATATYPE)

    def body(i, carry):
        s0, t0, s1, t1, V, cw_buf, vcw_buf = carry
        shift = jnp.minimum(
            (nb - jnp.int32(1) - i).astype(jnp.uint64), jnp.uint64(63)
        )
        alpha_i = (alpha >> shift) & jnp.uint64(1)
        go_right = alpha_i == jnp.uint64(1)

        s01 = jnp.stack([s0, s1], axis=1)
        sL, tL, vL, sR, tR, vR = _prg4(s01, True, barrier=True)
        s0L, s1L = sL[:, 0], sL[:, 1]
        s0R, s1R = sR[:, 0], sR[:, 1]
        t0L, t1L = tL[0], tL[1]
        t0R, t1R = tR[0], tR[1]
        v0L, v1L = vL[0], vL[1]
        v0R, v1R = vR[0], vR[1]

        s_lose_0 = jnp.where(go_right, s0L, s0R)
        s_lose_1 = jnp.where(go_right, s1L, s1R)
        s_cw = s_lose_0 ^ s_lose_1

        t_cw_L = t0L ^ t1L ^ alpha_i ^ jnp.uint64(1)
        t_cw_R = t0R ^ t1R ^ alpha_i
        cw_packed = _cw_pack(s_cw, t_cw_L, t_cw_R, True)

        v0_lose = jnp.where(go_right, v0L, v0R)
        v1_lose = jnp.where(go_right, v1L, v1R)
        v0_keep = jnp.where(go_right, v0R, v0L)
        v1_keep = jnp.where(go_right, v1R, v1L)

        sign_t1 = jnp.where(t1 == jnp.uint64(1), jnp.int64(-1), jnp.int64(1))
        target_lose = alpha_i.astype(DATATYPE)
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
        cw_buf = cw_buf.at[i].set(cw_packed)
        vcw_buf = vcw_buf.at[i].set(v_cw)
        return s0_next, t0_next, s1_next, t1_next, V_next, cw_buf, vcw_buf

    s0_end, _, s1_end, t1_end, V_end, cw_buf, vcw_buf = jax.lax.fori_loop(
        jnp.int32(0), d_lvls, body, (s0, t0, s1, t1, V, cw_buf, vcw_buf)
    )
    # 3-bit early-terminated leaf: 1 ChaCha block yields all 8 int64 words.
    s01_end = jnp.stack([_smask(s0_end, True), _smask(s1_end, True)], axis=1)
    w = _chacha_block(
        s01_end, _DCF_ARITH_LEAF_NONCE, _chacha_rounds(), barrier=True
    )
    w01 = jnp.stack(
        [
            jax.lax.bitcast_convert_type(_u64(w[2 * b], w[2 * b + 1]), DATATYPE)
            for b in range(_DCF_ARITH_N_LEAVES)
        ],
        axis=0,
    )
    d_leaf = w01[:, 0] - w01[:, 1]
    rem = (nb - d_lvls).astype(jnp.uint64)
    leaf_mask = (jnp.uint64(1) << rem) - jnp.uint64(1)
    a_lo = alpha & leaf_mask
    b_idx = jnp.arange(_DCF_ARITH_N_LEAVES, dtype=jnp.uint64).reshape(
        (_DCF_ARITH_N_LEAVES,) + (1,) * alpha.ndim
    )
    target = (b_idx < a_lo[None, ...]).astype(DATATYPE)
    sign_t1_end = jnp.where(
        t1_end == jnp.uint64(1), jnp.int64(-1), jnp.int64(1)
    )
    g_cw = sign_t1_end[None, ...] * (target - V_end[None, ...] - d_leaf)
    return cw_buf, vcw_buf, g_cw


def dcf_gen_arith_jit(
    alpha: jnp.ndarray, k0_0: jnp.ndarray, k1_0: jnp.ndarray, nbits: int
):
    """Generates Boyle et al. (2021) arithmetic-output DCF keys for `< alpha`.

    Uses payload `beta = 1` in Z_{2^64} with a 3-bit early-terminated leaf
    (`cw_lvls = max(0, nbits - 3)`, 8-word `g_cw`). Returns
    `(cw_all, v_cw_all, g_cw)`.
    """
    nbits_i = int(nbits)
    if nbits_i < 0 or nbits_i > _MAX_DCF_BITS:
        raise ValueError(
            f"dcf_gen_arith_jit requires 0 <= nbits <= {_MAX_DCF_BITS}, "
            f"got {nbits_i}"
        )
    if nbits_i == 0:
        return (
            jnp.zeros((0, 2) + alpha.shape, dtype=jnp.uint64),
            jnp.zeros((0,) + alpha.shape, dtype=DATATYPE),
            jnp.zeros((_DCF_ARITH_N_LEAVES,) + alpha.shape, dtype=DATATYPE),
        )
    if _use_aes_fss():
        return _aes128_dcf_gen_arith_jax(alpha, k0_0, k1_0, nbits_i)
    if _use_metal_fss() and alpha.size >= metal_min_elems():
        return _metal_chacha_dcf_gen_arith_jax(alpha, k0_0, k1_0, nbits_i)
    cw_buf, vcw_buf, g_cw = _dcf_gen_arith_xla_jit(
        alpha, k0_0, k1_0, np.int32(nbits_i)
    )
    cw_lvls = dcf_arith_cw_levels(nbits_i)
    return cw_buf[:cw_lvls], vcw_buf[:cw_lvls], g_cw


def _pad_dcf_cw(cw_all: jnp.ndarray, v_cw_all: jnp.ndarray):
    """Pads DCF correction words along axis 0 to `_MAX_DCF_BITS`."""
    lvls = int(cw_all.shape[0])
    if lvls > _MAX_DCF_BITS:
        raise ValueError(f"DCF levels {lvls} exceed {_MAX_DCF_BITS}")
    if lvls < _MAX_DCF_BITS:
        pad = _MAX_DCF_BITS - lvls
        cw_all = jnp.pad(cw_all, ((0, pad),) + ((0, 0),) * (cw_all.ndim - 1))
        v_cw_all = jnp.pad(
            v_cw_all, ((0, pad),) + ((0, 0),) * (v_cw_all.ndim - 1)
        )
    return cw_all, v_cw_all


@_fss_jit(static_argnames=("party_id", "nbits"))
def _dcf_eval_arith_aes_jit(
    x: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    v_cw_all: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    nbits: int,
):
    return _aes128_dcf_eval_arith_jax(
        x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits
    )


@_fss_jit(eager_aes=False)
def _dcf_eval_arith_xla_jit(
    x: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_pad: jnp.ndarray,
    v_cw_pad: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    nbits_i32: jnp.ndarray,
):
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    nb = jnp.asarray(nbits_i32, dtype=jnp.int32)
    nb_u = nb.astype(jnp.uint32)
    rounds = _chacha_rounds()
    zero = jnp.uint64(0)
    one32 = jnp.uint32(1)
    zero32 = jnp.uint32(0)

    s0_lo = jnp.broadcast_to(s_init[0] & _SEED_MASK, x.shape)
    s0_hi = jnp.broadcast_to(s_init[1], x.shape)
    t0_32 = jnp.full(x.shape, pid.astype(jnp.uint32) & one32, dtype=jnp.uint32)
    acc = jnp.zeros(x.shape, dtype=DATATYPE)
    x_lo32, x_hi32 = _u64_to_u32_pair(x)

    def body(i, carry):
        s_lo, s_hi, t32, acc = carry
        t_mask = zero - t32.astype(jnp.uint64)
        shift32 = (nb_u - one32 - i.astype(jnp.uint32)) & jnp.uint32(63)
        x_i32 = _bit_at_u32(x_lo32, x_hi32, shift32)
        r_m32 = zero32 - x_i32
        l_m32 = ~r_m32

        w = _chacha_block_split(
            s_lo,
            s_hi,
            0x50524734,
            rounds,
            barrier=True,
            word_slice=slice(0, 14),
        )
        w_s_lo = (w[0] & l_m32) | (w[4] & r_m32)
        w_s_hi = (w[1] & l_m32) | (w[5] & r_m32)
        w_s2_lo = (w[2] & l_m32) | (w[6] & r_m32)
        w_s2_hi = (w[3] & l_m32) | (w[7] & r_m32)
        w_t = (w[8] & l_m32) | (w[9] & r_m32)
        w_v_lo = (w[10] & l_m32) | (w[12] & r_m32)
        w_v_hi = (w[11] & l_m32) | (w[13] & r_m32)

        s_nr_lo = _u64(w_s_lo, w_s_hi) & _SEED_MASK
        s_nr_hi = _u64(w_s2_lo, w_s2_hi)
        t_nr32 = w_t & one32
        v_raw = jax.lax.bitcast_convert_type(_u64(w_v_lo, w_v_hi), DATATYPE)

        cw_lo = cw_pad[i, 0]
        cw_hi = cw_pad[i, 1]
        t_cw32 = (cw_lo.astype(jnp.uint32) >> x_i32) & one32
        v_cw = v_cw_pad[i]

        acc = acc + (v_raw + jnp.where(t32 == one32, v_cw, jnp.int64(0)))
        s_next_lo = s_nr_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
        s_next_hi = s_nr_hi ^ (cw_hi & t_mask)
        t_next32 = t_nr32 ^ (t32 & t_cw32)
        return s_next_lo, s_next_hi, t_next32, acc

    d_lvls = jnp.maximum(jnp.int32(0), nb - jnp.int32(_DCF_ARITH_LEAF_BITS))
    s_end_lo, s_end_hi, t_end32, acc = jax.lax.fori_loop(
        jnp.int32(0), d_lvls, body, (s0_lo, s0_hi, t0_32, acc)
    )
    w_leaf = _chacha_block_split(
        s_end_lo, s_end_hi, _DCF_ARITH_LEAF_NONCE, rounds, barrier=True
    )
    v_leaf_all = jnp.stack(
        [
            jax.lax.bitcast_convert_type(
                _u64(w_leaf[2 * b], w_leaf[2 * b + 1]), DATATYPE
            )
            for b in range(_DCF_ARITH_N_LEAVES)
        ],
        axis=0,
    )
    rem32 = (nb - d_lvls).astype(jnp.uint32)
    leaf_mask32 = (one32 << rem32) - one32
    x_lo32_leaf = x_lo32 & leaf_mask32
    v_leaf = _select8_xla(v_leaf_all, x_lo32_leaf)
    g_sel = _select8_xla(g_cw, x_lo32_leaf)
    acc = acc + v_leaf + jnp.where(t_end32 == one32, g_sel, jnp.int64(0))
    res = jnp.where(pid == 1, -acc, acc)
    return jnp.where(nb > jnp.int32(0), res, jnp.int64(0))


def dcf_eval_arith_jit(
    x: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    v_cw_all: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    nbits: int,
):
    """Evaluates Boyle et al. arithmetic DCF on `x`.

    Returns an additive share in Z_{2^64} such that
    `share_0 + share_1 = 1{x < alpha} (mod 2^64)`.
    """
    nbits_i = int(nbits)
    if nbits_i == 0:
        return jnp.zeros(x.shape, dtype=DATATYPE)
    if _use_aes_fss():
        return _dcf_eval_arith_aes_jit(
            x, s_init, cw_all, v_cw_all, g_cw, int(party_id), nbits_i
        )
    if _use_metal_fss() and x.size >= metal_min_elems():
        return _metal_chacha_dcf_eval_arith_jax(
            x, s_init, cw_all, v_cw_all, g_cw, int(party_id), nbits_i
        )
    cw_pad, v_cw_pad = _pad_dcf_cw(cw_all, v_cw_all)
    return _dcf_eval_arith_xla_jit(
        x,
        s_init,
        cw_pad,
        v_cw_pad,
        g_cw,
        int(party_id),
        np.int32(nbits_i),
    )


@_fss_jit(
    static_argnames=("shape", "lanes", "with_msb"),
    eager_aes=False,
)
def _sim_sigma_tr_prep_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    j_depth_i32,
    is_rank0: bool,
    lanes: int = 2,
    with_msb: bool = False,
):
    """Generate Truncate-Reduce masks and DCF inputs in SimulatedDealer."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    jd_u = jnp.asarray(j_depth_i32, dtype=jnp.uint64)
    sh = jnp.minimum(jd_u, jnp.uint64(63))
    two_j_mask = jnp.where(
        jd_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh) - jnp.uint64(1),
    )
    glob_raw = _prg_raw(s_glob, c_glob, (3 + 2 * (lanes - 1), n))
    r_i64 = glob_raw[0]
    r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
    k0_dcf = seed_from_raw(glob_raw[1], glob_raw[3] if lanes == 2 else None)
    k1_dcf = seed_from_raw(glob_raw[2], glob_raw[4] if lanes == 2 else None)

    r_lo = r_u & two_j_mask
    r_hi_i64 = jnp.where(
        jd_u >= jnp.uint64(64),
        jnp.int64(0),
        jax.lax.bitcast_convert_type(r_u >> sh, DATATYPE),
    )
    s_dcf = jnp.where(is_rank0, k0_dcf, k1_dcf)

    k = 3 if with_msb else 2
    p0 = _prg_raw(s0, c0, (k, n))
    p1 = _prg_raw(s1, c1, (k, n))
    diff = p0 - p1
    r_sh = diff[0] + jnp.where(is_rank0, r_i64, jnp.int64(0))
    r_hi_sh = diff[1] + jnp.where(is_rank0, r_hi_i64, jnp.int64(0))
    if not with_msb:
        return r_lo, k0_dcf, k1_dcf, r_sh, r_hi_sh, s_dcf
    msb_r = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(63), DATATYPE)
    msb_sh = diff[2] + jnp.where(is_rank0, msb_r, jnp.int64(0))
    return r_lo, k0_dcf, k1_dcf, r_sh, r_hi_sh, s_dcf, msb_sh


def _sim_sigma_tr_key_impl(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    j_depth: int,
    is_rank0: bool,
    lanes: int = 2,
    with_msb: bool = False,
):
    jd_i = int(j_depth)
    res = _sim_sigma_tr_prep_jit(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        np.int32(jd_i),
        is_rank0,
        lanes,
        with_msb,
    )
    r_lo, k0_dcf, k1_dcf, r_sh, r_hi_sh, s_dcf = res[:6]
    cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(r_lo, k0_dcf, k1_dcf, jd_i)
    if not with_msb:
        return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf
    return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, res[6]


_sim_sigma_tr_key_aes_jit = _fss_jit(
    _sim_sigma_tr_key_impl,
    static_argnames=("shape", "j_depth", "lanes", "with_msb"),
    eager_aes=False,
)


def _sim_sigma_tr_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    j_depth: int,
    is_rank0: bool,
    lanes: int = 2,
    with_msb: bool = False,
):
    """Generates SIGMA's 1-round Truncate-Reduce keys in SimulatedDealer.

    Implements Pi^TR_{n,f} (Theorem 4 / Wave Figure 5): generates mask `r_tr`,
    its high/low shares, and a single-path `j_depth`-level arithmetic DCF key
    for `1{x_hat_lo < r_lo}`.
    """
    if _use_aes_fss():
        return _sim_sigma_tr_key_aes_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(j_depth),
            is_rank0,
            lanes,
            with_msb,
        )
    return _sim_sigma_tr_key_impl(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        j_depth,
        is_rank0,
        lanes,
        with_msb,
    )


@_fss_jit(static_argnames=("party_id", "j_depth"))
def _sigma_tr_eval_aes_jit(
    x_hat: jnp.ndarray,
    r_hi_sh: jnp.ndarray,
    s_dcf: jnp.ndarray,
    cw_dcf: jnp.ndarray,
    v_cw_dcf: jnp.ndarray,
    g_cw_dcf: jnp.ndarray,
    party_id: int,
    j_depth: int,
):
    x_hat_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64)
    two_j_mask = jnp.uint64((1 << j_depth) - 1)
    x_hat_lo = x_hat_u & two_j_mask
    x_hat_hi = jax.lax.bitcast_convert_type(
        x_hat_u >> jnp.uint64(j_depth), DATATYPE
    )
    carry_sh = _dcf_eval_arith_aes_jit(
        x_hat_lo, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, party_id, j_depth
    )
    if party_id == 0:
        return x_hat_hi - r_hi_sh - carry_sh
    return -r_hi_sh - carry_sh


@_fss_jit(eager_aes=False)
def _sigma_tr_eval_xla_jit(
    x_hat: jnp.ndarray,
    r_hi_sh: jnp.ndarray,
    s_dcf: jnp.ndarray,
    cw_pad: jnp.ndarray,
    v_cw_pad: jnp.ndarray,
    g_cw_dcf: jnp.ndarray,
    party_id: int,
    j_depth_i32: jnp.ndarray,
):
    x_hat_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64)
    jd_u = jnp.asarray(j_depth_i32, dtype=jnp.uint64)
    sh = jnp.minimum(jd_u, jnp.uint64(63))
    two_j_mask = jnp.where(
        jd_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh) - jnp.uint64(1),
    )
    x_hat_lo = x_hat_u & two_j_mask
    x_hat_hi = jnp.where(
        jd_u >= jnp.uint64(64),
        jnp.int64(0),
        jax.lax.bitcast_convert_type(x_hat_u >> sh, DATATYPE),
    )
    carry_sh = _dcf_eval_arith_xla_jit(
        x_hat_lo, s_dcf, cw_pad, v_cw_pad, g_cw_dcf, party_id, j_depth_i32
    )
    return (
        jnp.where(
            jnp.asarray(party_id, dtype=jnp.int32) == 0,
            x_hat_hi,
            jnp.int64(0),
        )
        - r_hi_sh
        - carry_sh
    )


def _sigma_tr_eval_jit(
    x_hat: jnp.ndarray,
    r_hi_sh: jnp.ndarray,
    s_dcf: jnp.ndarray,
    cw_dcf: jnp.ndarray,
    v_cw_dcf: jnp.ndarray,
    g_cw_dcf: jnp.ndarray,
    party_id: int,
    j_depth: int,
):
    if _use_aes_fss():
        return _sigma_tr_eval_aes_jit(
            x_hat,
            r_hi_sh,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            int(party_id),
            int(j_depth),
        )
    cw_pad, v_cw_pad = _pad_dcf_cw(cw_dcf, v_cw_dcf)
    return _sigma_tr_eval_xla_jit(
        x_hat,
        r_hi_sh,
        s_dcf,
        cw_pad,
        v_cw_pad,
        g_cw_dcf,
        int(party_id),
        np.int32(j_depth),
    )


def sigma_tr_trunc(x, truncation: int):
    """SIGMA's 1-round faithful Truncate-Reduce (Pi^TR_{n,f}, Theorem 4).

    Truncates `x` by `truncation` bits using 1 online round (8 B/elem) and a
    single-path `truncation`-level arithmetic DCF evaluation (`truncation` PRG
    calls). Keys come from the active dealer (`online`, `offline`, `files`, or
    `simulated`); the result is exact modulo 2^(64 - j), which is all its
    consumers (LUT bin indices, `x - 2^j * x_high`) require.
    """
    ringprobe.record("sigma_tr", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    j_depth = int(truncation)
    if j_depth <= 0:
        return x
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if int(x_flat.size) == 0:
        return x
    party_id = comm.get().get_rank()
    r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf = (
        get_dealer().generate_sigma_tr_key(
            shape, j_depth=j_depth, device=x.device
        )
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        comm.get().all_reduce(
            _MetaShare((int(x_flat.size),), np.int64), op="sum"
        )
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    x_hat = comm.get().all_reduce(x_flat + r_sh.reshape(-1), op="sum")
    msb_sh = _sigma_tr_eval_jit(
        x_hat,
        r_hi_sh.reshape(-1),
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        party_id,
        j_depth,
    )
    return Array.from_shares(
        msb_sh.reshape(shape),
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


# Inputs must satisfy |x| < 2^62 (SIGMA's "ARS with gap");
# TruncPr needs |x| < 2^61.
_ARS_GAP_BITS = 62


@_fss_jit(static_argnames=("party_id", "f"))
def _sigma_ars_eval_aes_jit(
    x_hat,
    r_hi_sh,
    msb_r_sh,
    s_dcf,
    cw_dcf,
    v_cw_dcf,
    g_cw_dcf,
    party_id: int,
    f: int,
):
    tr = _sigma_tr_eval_aes_jit(
        x_hat, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, party_id, f
    )
    x_hat_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64)
    not_msb = (jnp.uint64(1) - (x_hat_u >> jnp.uint64(63))).astype(DATATYPE)
    out = tr + (jnp.int64(1) << jnp.int64(64 - f)) * msb_r_sh * not_msb
    if party_id == 0:
        out = out - (jnp.int64(1) << jnp.int64(_ARS_GAP_BITS - f))
    return out


@_fss_jit(eager_aes=False)
def _sigma_ars_eval_xla_jit(
    x_hat,
    r_hi_sh,
    msb_r_sh,
    s_dcf,
    cw_pad,
    v_cw_pad,
    g_cw_dcf,
    party_id: int,
    f_i32: jnp.ndarray,
):
    tr = _sigma_tr_eval_xla_jit(
        x_hat, r_hi_sh, s_dcf, cw_pad, v_cw_pad, g_cw_dcf, party_id, f_i32
    )
    x_hat_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64)
    not_msb = (jnp.uint64(1) - (x_hat_u >> jnp.uint64(63))).astype(DATATYPE)
    f_i64 = jnp.asarray(f_i32, dtype=DATATYPE)
    sh64 = jnp.clip(jnp.int64(64) - f_i64, 0, 63)
    out = tr + (jnp.int64(1) << sh64) * msb_r_sh * not_msb
    sh_gap = jnp.clip(jnp.int64(_ARS_GAP_BITS) - f_i64, 0, 62)
    return jnp.where(
        jnp.asarray(party_id, dtype=jnp.int32) == 0,
        out - (jnp.int64(1) << sh_gap),
        out,
    )


def _sigma_ars_eval_jit(
    x_hat,
    r_hi_sh,
    msb_r_sh,
    s_dcf,
    cw_dcf,
    v_cw_dcf,
    g_cw_dcf,
    party_id: int,
    f: int,
):
    """Faithful arithmetic right shift by `f` of `x` from `x_hat`.

    Computes from `x_hat = (x + 2^62) + r`:
      floor((x + 2^62) / 2^f) = (x_hat >> f) - (r >> f)
                                - 1{x_hat_lo < r_lo} + 2^(64-f) * w,
    where the wrap bit w = MSB(r) * (1 - MSB(x_hat)) is linear in the shares of
    MSB(r) because x + 2^62 lies in [0, 2^63) (the input gap). Subtracting
    2^(62-f) gives floor(x / 2^f).
    """
    if _use_aes_fss():
        return _sigma_ars_eval_aes_jit(
            x_hat,
            r_hi_sh,
            msb_r_sh,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            int(party_id),
            int(f),
        )
    cw_pad, v_cw_pad = _pad_dcf_cw(cw_dcf, v_cw_dcf)
    return _sigma_ars_eval_xla_jit(
        x_hat,
        r_hi_sh,
        msb_r_sh,
        s_dcf,
        cw_pad,
        v_cw_pad,
        g_cw_dcf,
        int(party_id),
        np.int32(f),
    )


def sigma_ars_trunc(x, truncation: int, *, round_nearest: bool = True):
    """SIGMA's faithful truncation for fixed-point products (ARS with gap).

    Uses 1 online round (8 B/elem), a `truncation`-level arithmetic DCF, and
    shares of (r, r >> f, MSB(r)) per element, realizing standard
    simulation-based security (unlike [EGK+20] TruncPr, which reveals a random
    rounding cutoff). When `round_nearest=True` (`encoder.truncation:
    "sigma_ars"`), party 0 adds `2^(f-1)` locally before opening to compute
    deterministic round-half-up floor((x + 2^(f-1)) / 2^f) for
    |x| < 2^62 - 2^(f-1) at zero extra rounds, traffic, or key size; when
    `round_nearest=False` (`encoder.truncation: "sigma_ars_floor"`), it computes
    exact floor(x / 2^f) (`EzPC`'s `TruncateType::TrFloor`, used by
    `sigma_paper`).
    """
    ringprobe.record(
        "trunc_prob", x.share
    )  # same correctness bound site as TruncPr for the ring probe
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    f = int(truncation)
    if f <= 0:
        return x
    max_f = 61 if round_nearest else 62
    if f > max_f:
        raise ValueError(
            f"sigma_ars_trunc requires truncation <= {max_f} "
            f"(round_nearest={round_nearest}), got {f}"
        )
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if int(x_flat.size) == 0:
        return x
    party_id = comm.get().get_rank()
    r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh = (
        get_dealer().generate_sigma_tr_key(
            shape, j_depth=f, device=x.device, with_msb=True
        )
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        comm.get().all_reduce(
            _MetaShare((int(x_flat.size),), np.int64), op="sum"
        )
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    offset = (1 << _ARS_GAP_BITS) + ((1 << (f - 1)) if round_nearest else 0)
    shifted = x_flat + jnp.int64(offset) if party_id == 0 else x_flat
    x_hat = comm.get().all_reduce(shifted + r_sh.reshape(-1), op="sum")
    y = _sigma_ars_eval_jit(
        x_hat,
        r_hi_sh.reshape(-1),
        msb_sh.reshape(-1),
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        party_id,
        f,
    )
    return Array.from_shares(
        y.reshape(shape),
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )

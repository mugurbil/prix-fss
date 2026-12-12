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
from prix.fss.primitives import _SEED_MASK_U32
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_dcf_eval_arith_jax
from prix.fss.primitives import _aes128_dcf_gen_arith_jax
from prix.fss.primitives import _aes128_sigma_ars_eval_jax
from prix.fss.primitives import _aes128_sigma_tr_eval_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block_u32
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _fss_eval_lanes
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _metal_chacha_dcf_eval_arith_jax
from prix.fss.primitives import _metal_chacha_dcf_gen_arith_jax
from prix.fss.primitives import _metal_chacha_sigma_ars_eval_jax
from prix.fss.primitives import _metal_chacha_sigma_tr_eval_jax
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems
from prix.fss.primitives import seed_from_raw
from prix.random import _prg_raw
from prix.runtime.jit import locked_jit

_MAX_DCF_BITS = 64
_DCF_ARITH_LEAF_BITS = 3
_DCF_ARITH_N_LEAVES = 1 << _DCF_ARITH_LEAF_BITS
_DCF_ARITH_LEAF_NONCE = 0x4443464C  # "DCFL"
_DCF_PAD_MAX = _MAX_DCF_BITS - _DCF_ARITH_LEAF_BITS
_DCF_PAD_BUCKETS = (17, 32, _DCF_PAD_MAX)


def _dcf_pad_bucket(lvls: int) -> int:
    """Returns the smallest static CW depth bucket covering `lvls`."""
    lv = int(lvls)
    if lv > _DCF_PAD_MAX:
        raise ValueError(f"DCF levels {lv} exceed {_DCF_PAD_MAX}")
    for b in _DCF_PAD_BUCKETS:
        if lv <= b:
            return b
    return _DCF_PAD_MAX


@locked_jit
def _sigma_r1_mask_jit(x_flat, r_sh, offset_i64):
    """Fused Round-1 masking `(x_flat + offset_i64) + r_sh`."""
    return (x_flat + offset_i64) + r_sh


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


@_fss_jit(static_argnames=("buf_lvls",), eager_aes=False)
def _dcf_gen_arith_xla_jit(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits_i32: jnp.ndarray,
    buf_lvls: int = _DCF_PAD_MAX,
):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    if n == 0:
        return (
            jnp.zeros((buf_lvls, 2) + rest, dtype=jnp.uint64),
            jnp.zeros((buf_lvls,) + rest, dtype=DATATYPE),
            jnp.zeros((_DCF_ARITH_N_LEAVES,) + rest, dtype=DATATYPE),
        )
    a_flat = alpha.reshape((n,))
    k0_flat = k0_0.reshape((2, n))
    k1_flat = k1_0.reshape((2, n))
    nb = jnp.asarray(nbits_i32, dtype=jnp.int32)
    d_lvls = jnp.maximum(jnp.int32(0), nb - jnp.int32(_DCF_ARITH_LEAF_BITS))
    rounds = _chacha_rounds()
    mask_u32 = jnp.uint32(_SEED_MASK_U32)
    one32 = jnp.uint32(1)
    zero32 = jnp.uint32(0)

    def _gen_tile(a_t, k0_t, k1_t):
        m = int(a_t.shape[0])
        a_lo32, a_hi32 = _u64_to_u32_pair(a_t)
        k0_0_w, k0_1_w = _u64_to_u32_pair(k0_t[0])
        k0_2_w, k0_3_w = _u64_to_u32_pair(k0_t[1])
        k1_0_w, k1_1_w = _u64_to_u32_pair(k1_t[0])
        k1_2_w, k1_3_w = _u64_to_u32_pair(k1_t[1])
        sw0 = jnp.stack([k0_0_w & mask_u32, k1_0_w & mask_u32], axis=0)
        sw1 = jnp.stack([k0_1_w, k1_1_w], axis=0)
        sw2 = jnp.stack([k0_2_w, k1_2_w], axis=0)
        sw3 = jnp.stack([k0_3_w, k1_3_w], axis=0)
        z32 = jnp.zeros((m,), dtype=jnp.uint32)
        o32 = jnp.ones((m,), dtype=jnp.uint32)
        t01_32 = jnp.stack([z32, o32], axis=0)
        V = jnp.zeros((m,), dtype=DATATYPE)
        cw_t = jnp.zeros((buf_lvls, 2, m), dtype=jnp.uint64)
        vcw_t = jnp.zeros((buf_lvls, m), dtype=DATATYPE)
        nb_u = nb.astype(jnp.uint32)

        def body(i, carry):
            w0_s, w1_s, w2_s, w3_s, t32_s, V_s, c_buf, vc_buf = carry
            shift32 = (nb_u - one32 - i.astype(jnp.uint32)) & jnp.uint32(63)
            ai32 = _bit_at_u32(a_lo32, a_hi32, shift32)
            go_r = ai32 != zero32

            w = _chacha_block_u32(
                w0_s,
                w1_s,
                w2_s,
                w3_s,
                0x50524734,
                rounds,
                barrier=True,
                word_slice=slice(0, 14),
            )
            sL0, sL1, sL2, sL3 = w[0] & mask_u32, w[1], w[2], w[3]
            sR0, sR1, sR2, sR3 = w[4] & mask_u32, w[5], w[6], w[7]
            tL32 = w[8] & one32
            tR32 = w[9] & one32
            vL = jax.lax.bitcast_convert_type(_u64(w[10], w[11]), DATATYPE)
            vR = jax.lax.bitcast_convert_type(_u64(w[12], w[13]), DATATYPE)

            s_cw0 = jnp.where(go_r, sL0[0] ^ sL0[1], sR0[0] ^ sR0[1]) & mask_u32
            s_cw1 = jnp.where(go_r, sL1[0] ^ sL1[1], sR1[0] ^ sR1[1])
            s_cw2 = jnp.where(go_r, sL2[0] ^ sL2[1], sR2[0] ^ sR2[1])
            s_cw3 = jnp.where(go_r, sL3[0] ^ sL3[1], sR3[0] ^ sR3[1])
            t_cw_L = tL32[0] ^ tL32[1] ^ ai32 ^ one32
            t_cw_R = tR32[0] ^ tR32[1] ^ ai32
            cw_lo = _u64(s_cw0 | t_cw_L | (t_cw_R << one32), s_cw1)
            cw_hi = _u64(s_cw2, s_cw3)
            cw_packed = jnp.stack([cw_lo, cw_hi], axis=0)

            dL = vL[0] - vL[1]
            dR = vR[0] - vR[1]
            d_lose = jnp.where(go_r, dL, dR)
            d_keep = jnp.where(go_r, dR, dL)
            t1_on = t32_s[1] != zero32
            raw_vcw = ai32.astype(DATATYPE) - V_s - d_lose
            v_cw = jnp.where(t1_on, -raw_vcw, raw_vcw)
            V_next = V_s + d_keep + jnp.where(t1_on, -v_cw, v_cw)

            go_r_2d = go_r[None, :]
            t_on = t32_s != zero32
            t_cw_keep = jnp.where(go_r, t_cw_R, t_cw_L)[None, :]
            w0_next = jnp.where(go_r_2d, sR0, sL0) ^ jnp.where(
                t_on, s_cw0[None, :], zero32
            )
            w1_next = jnp.where(go_r_2d, sR1, sL1) ^ jnp.where(
                t_on, s_cw1[None, :], zero32
            )
            w2_next = jnp.where(go_r_2d, sR2, sL2) ^ jnp.where(
                t_on, s_cw2[None, :], zero32
            )
            w3_next = jnp.where(go_r_2d, sR3, sL3) ^ jnp.where(
                t_on, s_cw3[None, :], zero32
            )
            t_next = jnp.where(go_r_2d, tR32, tL32) ^ (t32_s & t_cw_keep)

            c_buf = c_buf.at[i].set(cw_packed)
            vc_buf = vc_buf.at[i].set(v_cw)
            return (
                w0_next,
                w1_next,
                w2_next,
                w3_next,
                t_next,
                V_next,
                c_buf,
                vc_buf,
            )

        w0_e, w1_e, w2_e, w3_e, t32_e, V_e, cw_t, vcw_t = jax.lax.fori_loop(
            jnp.int32(0),
            d_lvls,
            body,
            (sw0, sw1, sw2, sw3, t01_32, V, cw_t, vcw_t),
        )
        wl = _chacha_block_u32(
            w0_e,
            w1_e,
            w2_e,
            w3_e,
            _DCF_ARITH_LEAF_NONCE,
            rounds,
            barrier=True,
        )
        w01 = jnp.stack(
            [
                jax.lax.bitcast_convert_type(
                    _u64(wl[2 * b], wl[2 * b + 1]), DATATYPE
                )
                for b in range(_DCF_ARITH_N_LEAVES)
            ],
            axis=0,
        )
        d_leaf = w01[:, 0] - w01[:, 1]
        rem32 = (nb - d_lvls).astype(jnp.uint32)
        leaf_mask32 = (one32 << rem32) - one32
        a_lo = a_lo32 & leaf_mask32
        b_idx = jnp.arange(_DCF_ARITH_N_LEAVES, dtype=jnp.uint32)[:, None]
        target = (b_idx < a_lo[None, :]).astype(DATATYPE)
        raw_g = target - V_e[None, :] - d_leaf
        g_t = jnp.where(t32_e[1][None, :] != zero32, -raw_g, raw_g)
        return cw_t, vcw_t, g_t

    tile_n = max(1, _fss_eval_lanes() // 2)
    if n <= tile_n:
        cw_f, vcw_f, g_f = _gen_tile(a_flat, k0_flat, k1_flat)
    else:
        cw_f = jnp.zeros((buf_lvls, 2, n), dtype=jnp.uint64)
        vcw_f = jnp.zeros((buf_lvls, n), dtype=DATATYPE)
        g_f = jnp.zeros((_DCF_ARITH_N_LEAVES, n), dtype=DATATYPE)
        full_steps = n // tile_n
        rem = n % tile_n

        i32_0 = jnp.int32(0)

        def step_fn(k, acc_tup):
            c_b, vc_b, g_b = acc_tup
            off = k * jnp.int32(tile_n)
            at = jax.lax.dynamic_slice(a_flat, (off,), (tile_n,))
            k0t = jax.lax.dynamic_slice(k0_flat, (i32_0, off), (2, tile_n))
            k1t = jax.lax.dynamic_slice(k1_flat, (i32_0, off), (2, tile_n))
            ct, vct, gt = _gen_tile(at, k0t, k1t)
            c_b = jax.lax.dynamic_update_slice(c_b, ct, (i32_0, i32_0, off))
            vc_b = jax.lax.dynamic_update_slice(vc_b, vct, (i32_0, off))
            g_b = jax.lax.dynamic_update_slice(g_b, gt, (i32_0, off))
            return c_b, vc_b, g_b

        if full_steps > 0:
            cw_f, vcw_f, g_f = jax.lax.fori_loop(
                i32_0, jnp.int32(full_steps), step_fn, (cw_f, vcw_f, g_f)
            )
        if rem > 0:
            tail_off = full_steps * tile_n
            tail_off32 = jnp.int32(tail_off)
            ct, vct, gt = _gen_tile(
                a_flat[tail_off:], k0_flat[:, tail_off:], k1_flat[:, tail_off:]
            )
            cw_f = jax.lax.dynamic_update_slice(
                cw_f, ct, (i32_0, i32_0, tail_off32)
            )
            vcw_f = jax.lax.dynamic_update_slice(
                vcw_f, vct, (i32_0, tail_off32)
            )
            g_f = jax.lax.dynamic_update_slice(g_f, gt, (i32_0, tail_off32))

    return (
        cw_f.reshape((buf_lvls, 2) + rest),
        vcw_f.reshape((buf_lvls,) + rest),
        g_f.reshape((_DCF_ARITH_N_LEAVES,) + rest),
    )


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
    cw_lvls = dcf_arith_cw_levels(nbits_i)
    buf_lvls = _dcf_pad_bucket(cw_lvls)
    cw_buf, vcw_buf, g_cw = _dcf_gen_arith_xla_jit(
        alpha, k0_0, k1_0, np.int32(nbits_i), buf_lvls=buf_lvls
    )
    return cw_buf[:cw_lvls], vcw_buf[:cw_lvls], g_cw


def _pad_dcf_cw(cw_all: jnp.ndarray, v_cw_all: jnp.ndarray):
    """Pads DCF correction words along axis 0 to a bucketed static depth."""
    lvls = int(cw_all.shape[0])
    target = _dcf_pad_bucket(lvls)
    if lvls < target:
        pad = target - lvls
        cw_all = jnp.pad(cw_all, ((0, pad),) + ((0, 0),) * (cw_all.ndim - 1))
        v_cw_all = jnp.pad(
            v_cw_all, ((0, pad),) + ((0, 0),) * (v_cw_all.ndim - 1)
        )
    return cw_all, v_cw_all


@_fss_jit(static_argnames=("nbits",), eager_aes=False)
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


def _dcf_eval_arith_xla_impl(
    x: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_pad: jnp.ndarray,
    v_cw_pad: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    nbits_i32: jnp.ndarray,
    *,
    r_hi: jnp.ndarray | None = None,
    msb_r: jnp.ndarray | None = None,
    trunc_mode: int = 0,
):
    """Shared 32-bit ChaCha state walk + fused epilogue with VMEM/L2 tiling."""
    orig_shape = x.shape
    n = int(np.prod(orig_shape)) if len(orig_shape) > 0 else 1
    if n == 0:
        return jnp.zeros(orig_shape, dtype=DATATYPE)

    lvls_pad = int(cw_pad.shape[0])
    if s_init.shape[1:] != orig_shape:
        s_init = jnp.broadcast_to(s_init, (2,) + orig_shape)
    if cw_pad.shape[2:] != orig_shape:
        cw_pad = jnp.broadcast_to(cw_pad, (lvls_pad, 2) + orig_shape)
    if v_cw_pad.shape[1:] != orig_shape:
        v_cw_pad = jnp.broadcast_to(v_cw_pad, (lvls_pad,) + orig_shape)
    if g_cw.shape[1:] != orig_shape:
        g_cw = jnp.broadcast_to(g_cw, (_DCF_ARITH_N_LEAVES,) + orig_shape)
    if trunc_mode >= 1 and r_hi.shape != orig_shape:
        r_hi = jnp.broadcast_to(r_hi, orig_shape)
    if trunc_mode == 2 and msb_r.shape != orig_shape:
        msb_r = jnp.broadcast_to(msb_r, orig_shape)

    x_u_flat = jax.lax.bitcast_convert_type(x, jnp.uint64).reshape((n,))
    s_flat = s_init.reshape((2, n))
    cw_flat = cw_pad.reshape((lvls_pad, 2, n))
    vcw_flat = v_cw_pad.reshape((lvls_pad, n))
    gcw_flat = g_cw.reshape((_DCF_ARITH_N_LEAVES, n))
    rhi_flat = r_hi.reshape((n,)) if trunc_mode >= 1 else None
    msb_flat = msb_r.reshape((n,)) if trunc_mode == 2 else None

    pid = jnp.asarray(party_id, dtype=jnp.int32)
    pid_is_0 = pid == jnp.int32(0)
    pid_is_1 = pid == jnp.int32(1)
    nb = jnp.asarray(nbits_i32, dtype=jnp.int32)
    nb_u = nb.astype(jnp.uint32)
    d_lvls = jnp.maximum(jnp.int32(0), nb - jnp.int32(_DCF_ARITH_LEAF_BITS))
    rem32 = (nb - d_lvls).astype(jnp.uint32)
    leaf_mask32 = (jnp.uint32(1) << rem32) - jnp.uint32(1)
    rounds = _chacha_rounds()
    one32 = jnp.uint32(1)
    zero32 = jnp.uint32(0)
    mask_u32 = jnp.uint32(_SEED_MASK_U32)
    t_init_32 = pid.astype(jnp.uint32) & one32

    if trunc_mode >= 1:
        nb_u64 = nb.astype(jnp.uint64)
        sh64 = jnp.minimum(nb_u64, jnp.uint64(63))
        nb_ge64 = nb_u64 >= jnp.uint64(64)
    if trunc_mode == 2:
        nb_i64 = jnp.asarray(nb, dtype=DATATYPE)
        nb_lt64 = nb_i64 < jnp.int64(64)
        nb_le_gap = nb_i64 <= jnp.int64(_ARS_GAP_BITS)
        sh_gap_shift = jnp.clip(jnp.int64(64) - nb_i64, 0, 63)
        gap_const = jnp.where(
            nb_le_gap,
            jnp.int64(1) << jnp.clip(jnp.int64(_ARS_GAP_BITS) - nb_i64, 0, 62),
            jnp.int64(0),
        )

    def _eval_tile(x_u_t, s_t, g_t, rhi_t, msb_t, slice_off, tlen: int):
        s0_0, s1_0 = _u64_to_u32_pair(s_t[0])
        s2_0, s3_0 = _u64_to_u32_pair(s_t[1])
        s0_0 = s0_0 & mask_u32
        t0_32 = jnp.full((tlen,), t_init_32, dtype=jnp.uint32)
        acc0 = jnp.zeros((tlen,), dtype=DATATYPE)
        x_lo32, x_hi32 = _u64_to_u32_pair(x_u_t)

        def body(i, carry):
            s0, s1, s2, s3, t32, acc = carry
            shift32 = (nb_u - one32 - i.astype(jnp.uint32)) & jnp.uint32(63)
            x_i32 = _bit_at_u32(x_lo32, x_hi32, shift32)
            go_r = x_i32 != zero32

            w = _chacha_block_u32(
                s0,
                s1,
                s2,
                s3,
                0x50524734,
                rounds,
                barrier=True,
                word_slice=slice(0, 14),
            )
            s_nr0 = jnp.where(go_r, w[4], w[0]) & mask_u32
            s_nr1 = jnp.where(go_r, w[5], w[1])
            s_nr2 = jnp.where(go_r, w[6], w[2])
            s_nr3 = jnp.where(go_r, w[7], w[3])
            t_nr32 = jnp.where(go_r, w[9], w[8]) & one32
            w_v_lo = jnp.where(go_r, w[12], w[10])
            w_v_hi = jnp.where(go_r, w[13], w[11])
            v_raw = jax.lax.bitcast_convert_type(_u64(w_v_lo, w_v_hi), DATATYPE)

            if slice_off is None:
                cw_lo = cw_flat[i, 0]
                cw_hi = cw_flat[i, 1]
                v_cw = vcw_flat[i]
            else:
                cw_lo = jax.lax.dynamic_slice(
                    cw_flat, (i, jnp.int32(0), slice_off), (1, 1, tlen)
                )[0, 0]
                cw_hi = jax.lax.dynamic_slice(
                    cw_flat, (i, jnp.int32(1), slice_off), (1, 1, tlen)
                )[0, 0]
                v_cw = jax.lax.dynamic_slice(
                    vcw_flat, (i, slice_off), (1, tlen)
                )[0]

            cw0, cw1 = _u64_to_u32_pair(cw_lo)
            cw2, cw3 = _u64_to_u32_pair(cw_hi)
            t_cw32 = (cw0 >> x_i32) & one32
            t_on = t32 != zero32
            t_m32 = zero32 - t32

            acc_next = acc + (v_raw + jnp.where(t_on, v_cw, jnp.int64(0)))
            s0_next = s_nr0 ^ ((cw0 & mask_u32) & t_m32)
            s1_next = s_nr1 ^ (cw1 & t_m32)
            s2_next = s_nr2 ^ (cw2 & t_m32)
            s3_next = s_nr3 ^ (cw3 & t_m32)
            t_next32 = t_nr32 ^ (t32 & t_cw32)
            return s0_next, s1_next, s2_next, s3_next, t_next32, acc_next

        s0_e, s1_e, s2_e, s3_e, t_e32, acc = jax.lax.fori_loop(
            jnp.int32(0), d_lvls, body, (s0_0, s1_0, s2_0, s3_0, t0_32, acc0)
        )
        w_leaf = _chacha_block_u32(
            s0_e, s1_e, s2_e, s3_e, _DCF_ARITH_LEAF_NONCE, rounds, barrier=True
        )
        x_lo32_leaf = x_lo32 & leaf_mask32
        v_lo = _select8_xla(w_leaf[0::2], x_lo32_leaf)
        v_hi = _select8_xla(w_leaf[1::2], x_lo32_leaf)
        v_leaf = jax.lax.bitcast_convert_type(_u64(v_lo, v_hi), DATATYPE)
        g_sel = _select8_xla(g_t, x_lo32_leaf)
        acc = acc + v_leaf + jnp.where(t_e32 != zero32, g_sel, jnp.int64(0))
        res = jnp.where(pid_is_1, -acc, acc)
        carry_sh = jnp.where(nb > jnp.int32(0), res, jnp.int64(0))
        if trunc_mode == 0:
            return carry_sh

        x_hi = jnp.where(
            nb_ge64,
            jnp.int64(0),
            jax.lax.bitcast_convert_type(x_u_t >> sh64, DATATYPE),
        )
        tr = jnp.where(pid_is_0, x_hi, jnp.int64(0)) - rhi_t - carry_sh
        if trunc_mode == 1:
            return tr

        not_msb_mask = jax.lax.bitcast_convert_type(
            (x_u_t >> jnp.uint64(63)) - jnp.uint64(1), DATATYPE
        )
        wrap_term = jnp.where(
            nb_lt64, (msb_t & not_msb_mask) << sh_gap_shift, jnp.int64(0)
        )
        out_t = tr + wrap_term
        return jnp.where(pid_is_0, out_t - gap_const, out_t)

    tile_n = _fss_eval_lanes()
    if n <= tile_n:
        out_flat = _eval_tile(
            x_u_flat, s_flat, gcw_flat, rhi_flat, msb_flat, None, n
        )
    else:
        out_flat = jnp.zeros((n,), dtype=DATATYPE)
        full_steps = n // tile_n
        rem = n % tile_n
        i32_0 = jnp.int32(0)

        def tile_step(k, o_buf):
            off = k * jnp.int32(tile_n)
            xt = jax.lax.dynamic_slice(x_u_flat, (off,), (tile_n,))
            st = jax.lax.dynamic_slice(s_flat, (i32_0, off), (2, tile_n))
            gt = jax.lax.dynamic_slice(
                gcw_flat, (i32_0, off), (_DCF_ARITH_N_LEAVES, tile_n)
            )
            rht = (
                jax.lax.dynamic_slice(rhi_flat, (off,), (tile_n,))
                if trunc_mode >= 1
                else None
            )
            msbt = (
                jax.lax.dynamic_slice(msb_flat, (off,), (tile_n,))
                if trunc_mode == 2
                else None
            )
            yt = _eval_tile(xt, st, gt, rht, msbt, off, tile_n)
            return jax.lax.dynamic_update_slice(o_buf, yt, (off,))

        if full_steps > 0:
            out_flat = jax.lax.fori_loop(
                i32_0, jnp.int32(full_steps), tile_step, out_flat
            )
        if rem > 0:
            tail_off = full_steps * tile_n
            tail_off32 = jnp.int32(tail_off)
            yt = _eval_tile(
                x_u_flat[tail_off:],
                s_flat[:, tail_off:],
                gcw_flat[:, tail_off:],
                rhi_flat[tail_off:] if trunc_mode >= 1 else None,
                msb_flat[tail_off:] if trunc_mode == 2 else None,
                tail_off32,
                rem,
            )
            out_flat = jax.lax.dynamic_update_slice(out_flat, yt, (tail_off32,))

    return out_flat.reshape(orig_shape)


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
    return _dcf_eval_arith_xla_impl(
        x, s_init, cw_pad, v_cw_pad, g_cw, party_id, nbits_i32, trunc_mode=0
    )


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


@_fss_jit(static_argnames=("j_depth",), eager_aes=False)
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
    return _aes128_sigma_tr_eval_jax(
        x_hat,
        r_hi_sh,
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        party_id,
        j_depth,
    )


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
    return _dcf_eval_arith_xla_impl(
        x_hat,
        s_dcf,
        cw_pad,
        v_cw_pad,
        g_cw_dcf,
        party_id,
        j_depth_i32,
        r_hi=r_hi_sh,
        trunc_mode=1,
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
    if int(j_depth) <= 0:
        return (x_hat - r_hi_sh) if int(party_id) == 0 else -r_hi_sh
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
    if _use_metal_fss() and x_hat.size >= metal_min_elems():
        return _metal_chacha_sigma_tr_eval_jax(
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
    x_hat = comm.get().all_reduce(
        _sigma_r1_mask_jit(x_flat, r_sh.reshape(-1), np.int64(0)), op="sum"
    )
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


@_fss_jit(static_argnames=("f",), eager_aes=False)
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
    return _aes128_sigma_ars_eval_jax(
        x_hat,
        r_hi_sh,
        msb_r_sh,
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        party_id,
        f,
    )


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
    return _dcf_eval_arith_xla_impl(
        x_hat,
        s_dcf,
        cw_pad,
        v_cw_pad,
        g_cw_dcf,
        party_id,
        f_i32,
        r_hi=r_hi_sh,
        msb_r=msb_r_sh,
        trunc_mode=2,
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
    if int(f) <= 0:
        return (
            (x_hat - r_hi_sh - jnp.int64(1 << _ARS_GAP_BITS))
            if int(party_id) == 0
            else -r_hi_sh
        )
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
    if _use_metal_fss() and x_hat.size >= metal_min_elems():
        return _metal_chacha_sigma_ars_eval_jax(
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
    offset = (
        (1 << _ARS_GAP_BITS) + ((1 << (f - 1)) if round_nearest else 0)
        if party_id == 0
        else 0
    )
    x_hat = comm.get().all_reduce(
        _sigma_r1_mask_jit(x_flat, r_sh.reshape(-1), np.int64(offset)),
        op="sum",
    )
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

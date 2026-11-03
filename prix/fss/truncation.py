#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Arithmetic DCF and SIGMA truncation protocols (Truncate-Reduce and ARS)."""

import jax
import jax.numpy as jnp
import numpy as np

from prix import ringprobe
import prix.communicator as comm
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_dcf_eval_arith_jax
from prix.fss.primitives import _aes128_dcf_gen_arith_jax
from prix.fss.primitives import _cw_pack
from prix.fss.primitives import _cw_unpack
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _prg4
from prix.fss.primitives import _smask
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import seed_from_raw
from prix.random import _sm64_raw


@_fss_jit(static_argnames=("nbits",))
def dcf_gen_arith_jit(
    alpha: jnp.ndarray, k0_0: jnp.ndarray, k1_0: jnp.ndarray, nbits: int
):
    """Generates Boyle et al. (2021) arithmetic-output DCF keys for `< alpha`.

    Uses payload `beta = 1` in Z_{2^64}
    (`WaveHelloToPrivacy/experiments/include/dcf.hpp`). Returns
    `(cw_all, v_cw_all, g_cw)`.
    """
    if _use_aes_fss():
        return _aes128_dcf_gen_arith_jax(alpha, k0_0, k1_0, nbits)
    s0 = _smask(k0_0, True)
    s1 = _smask(k1_0, True)
    t0 = jnp.zeros_like(alpha)
    t1 = jnp.ones_like(alpha)
    V = jnp.zeros(alpha.shape, dtype=DATATYPE)

    def scan_lanes(carry, shift):
        s0, t0, s1, t1, V = carry
        alpha_i = (alpha >> shift) & jnp.uint64(1)
        go_right = alpha_i == jnp.uint64(1)

        s0L, t0L, v0L, s0R, t0R, v0R = _prg4(s0, True)
        s1L, t1L, v1L, s1R, t1R, v1R = _prg4(s1, True)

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
        return (s0_next, t0_next, s1_next, t1_next, V_next), (
            cw_packed,
            v_cw,
        )

    shifts = jnp.arange(nbits - 1, -1, -1, dtype=jnp.uint64)
    (_, _, _, t1_end, V_end), (cw_all, v_cw_all) = jax.lax.scan(
        scan_lanes, (s0, t0, s1, t1, V), shifts
    )
    sign_t1_end = jnp.where(
        t1_end == jnp.uint64(1), jnp.int64(-1), jnp.int64(1)
    )
    g_cw = sign_t1_end * (-V_end)
    return cw_all, v_cw_all, g_cw


@_fss_jit(static_argnames=("party_id", "nbits"))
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
    if _use_aes_fss():
        return _aes128_dcf_eval_arith_jax(
            x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits
        )
    s = _smask(s_init, True)
    t = jnp.full_like(x, jnp.uint64(party_id))
    acc = jnp.zeros(x.shape, dtype=DATATYPE)
    sign = jnp.int64(-1 if party_id == 1 else 1)

    def body(i, carry):
        s, t, acc = carry
        shift = jnp.uint64(nbits - 1 - i)
        x_i = (x >> shift) & jnp.uint64(1)
        go_right = x_i == jnp.uint64(1)

        sL, tL, vL, sR, tR, vR = _prg4(s, True)
        s_cw, t_cw_L, t_cw_R = _cw_unpack(cw_all[i], True)
        v_cw = v_cw_all[i]

        s_next_raw = jnp.where(go_right, sR, sL)
        t_next_raw = jnp.where(go_right, tR, tL)
        v_raw = jnp.where(go_right, vR, vL)
        t_cw = jnp.where(go_right, t_cw_R, t_cw_L)

        acc = acc + sign * (
            v_raw + jnp.where(t == jnp.uint64(1), v_cw, jnp.int64(0))
        )
        s_next = s_next_raw ^ jnp.where(t == jnp.uint64(1), s_cw, jnp.uint64(0))
        t_next = t_next_raw ^ (t & t_cw)
        return s_next, t_next, acc

    _, t_end, acc = jax.lax.fori_loop(0, nbits, body, (s, t, acc))
    acc = acc + sign * jnp.where(t_end == jnp.uint64(1), g_cw, jnp.int64(0))
    return acc


@_fss_jit(
    static_argnames=("shape", "j_depth", "is_rank0", "lanes", "with_msb"),
    eager_aes=False,
)
def _tfp_sigma_tr_key_jit(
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
    """Generates SIGMA's 1-round faithful Truncate-Reduce keys in TFP.

    Implements Pi^TR_{n,f} (Theorem 4 / Wave Figure 5): generates mask `r_tr`,
    its high/low shares, and a single-path `j_depth`-level arithmetic DCF key
    for `1{x_hat_lo < r_lo}`.
    """
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    two_j_mask = jnp.uint64((1 << j_depth) - 1)
    glob_raw = _sm64_raw(s_glob, c_glob, (3 + 2 * (lanes - 1), n))
    r_i64 = glob_raw[0]
    r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
    k0_dcf = seed_from_raw(glob_raw[1], glob_raw[3] if lanes == 2 else None)
    k1_dcf = seed_from_raw(glob_raw[2], glob_raw[4] if lanes == 2 else None)

    r_lo = r_u & two_j_mask
    r_hi_i64 = jax.lax.bitcast_convert_type(
        r_u >> jnp.uint64(j_depth), DATATYPE
    )
    cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
        r_lo, k0_dcf, k1_dcf, j_depth
    )
    s_dcf = k0_dcf if is_rank0 else k1_dcf

    k = 3 if with_msb else 2
    p0 = _sm64_raw(s0, c0, (k, n))
    p1 = _sm64_raw(s1, c1, (k, n))
    diff = p0 - p1
    if is_rank0:
        r_sh = diff[0] + r_i64
        r_hi_sh = diff[1] + r_hi_i64
    else:
        r_sh = diff[0]
        r_hi_sh = diff[1]
    if not with_msb:
        return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf
    msb_r = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(63), DATATYPE)
    msb_sh = diff[2] + msb_r if is_rank0 else diff[2]
    return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh


@_fss_jit(static_argnames=("party_id", "j_depth"))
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
    x_hat_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64)
    two_j_mask = jnp.uint64((1 << j_depth) - 1)
    x_hat_lo = x_hat_u & two_j_mask
    x_hat_hi = jax.lax.bitcast_convert_type(
        x_hat_u >> jnp.uint64(j_depth), DATATYPE
    )
    carry_sh = dcf_eval_arith_jit(
        x_hat_lo, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, party_id, j_depth
    )
    if party_id == 0:
        return x_hat_hi - r_hi_sh - carry_sh
    return -r_hi_sh - carry_sh


def sigma_tr_trunc(x, truncation: int):
    """SIGMA's 1-round faithful Truncate-Reduce (Pi^TR_{n,f}, Theorem 4).

    Truncates `x` by `truncation` bits using 1 online round (8 B/elem) and a
    single-path `truncation`-level arithmetic DCF evaluation (`truncation` PRG
    calls). Keys come from the active provider (`TFP` simulated dealer or
    `TTP`); the result is exact modulo 2^(64 - j), which is all its consumers
    (LUT bin indices, `x - 2^j * x_high`) require.
    """
    ringprobe.record("sigma_tr", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    j_depth = int(truncation)
    if j_depth <= 0:
        return x
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if int(x_flat.size) == 0:
        return x
    party_id = comm.get().get_rank()
    r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf = (
        get_default_provider().generate_sigma_tr_key(
            shape, j_depth=j_depth, device=x.device
        )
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
    tr = _sigma_tr_eval_jit(
        x_hat, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, party_id, f
    )
    x_hat_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64)
    not_msb = (jnp.uint64(1) - (x_hat_u >> jnp.uint64(63))).astype(DATATYPE)
    out = tr + (jnp.int64(1) << jnp.int64(64 - f)) * msb_r_sh * not_msb
    if party_id == 0:
        out = out - (jnp.int64(1) << jnp.int64(_ARS_GAP_BITS - f))
    return out


def sigma_ars_trunc(x, truncation: int):
    """SIGMA's faithful truncation for fixed-point products (ARS with gap).

    Uses 1 online round (8 B/elem), a `truncation`-level arithmetic DCF, and
    shares of (r, r >> f, MSB(r)) per element. Computes exact floor(x / 2^f) for
    |x| < 2^62, unlike [EGK+20] TruncPr, which is off by one LSB with some
    probability. Selected with `encoder.trunc_pr: "sigma_ars"` (the `sigma`
    preset).
    """
    ringprobe.record(
        "trunc_egk", x.share
    )  # same correctness bound site as TruncPr for the ring probe
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    f = int(truncation)
    if f <= 0:
        return x
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if int(x_flat.size) == 0:
        return x
    party_id = comm.get().get_rank()
    r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh = (
        get_default_provider().generate_sigma_tr_key(
            shape, j_depth=f, device=x.device, with_msb=True
        )
    )
    shifted = (
        x_flat + jnp.int64(1 << _ARS_GAP_BITS) if party_id == 0 else x_flat
    )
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

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Simulated-dealer FSS key generation kernels (Wave and gated Wave)."""

import jax
import jax.numpy as jnp
import numpy as np

from prix.fss.comparisons import _dcf_mask_rows
from prix.fss.comparisons import _dcf_mask_shares
from prix.fss.comparisons import dpf_gen_jit
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import seed_from_raw
from prix.fss.truncation import dcf_gen_arith_jit
from prix.random import _prg_raw

_MAX_DPF_BITS = 64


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
def _sim_wave_prep_jit(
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
    """Generates Wave masks, PRZS shares, and targets in SimulatedDealer."""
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


def _sim_wave_key_impl(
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
    prep = _sim_wave_prep_jit(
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


_sim_wave_key_aes_jit = _fss_jit(
    _sim_wave_key_impl,
    static_argnames=("shape", "J", "j_depth", "mode", "lanes"),
    eager_aes=False,
)


def _sim_wave_key_jit(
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
    """Generates correlated Wave FSS keys in SimulatedDealer.

    - `mode == 'haar'`: (J + j_depth)-level DPF key + Beaver multiplication
      triple (U, IP, U*IP).
    - `mode == 'bior'`: (J + j_depth)-level DPF key + j_depth-level arithmetic
      DCF key + Generalized Beaver 8-tuple
      (U, A, B, X, A*X - B, U*X, U*A, U*(A*X - B)).
    """
    if _use_aes_fss():
        return _sim_wave_key_aes_jit(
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
    return _sim_wave_key_impl(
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
def _sim_gated_wave_prep_jit(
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
    """Generates comparison/Wave masks and PRZS shares in SimulatedDealer."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    dcf_glob, dcf_przs = _dcf_mask_rows(str(dcf_mode), lanes)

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
    (
        alpha_cmp,
        k0_cmp,
        k1_cmp,
        r_in_sh,
        s_init_cmp,
        msb_r_sh,
        rA_sh,
        rB_sh,
        w_sh,
        neg_r_u,
    ) = _dcf_mask_shares(
        glob_raw,
        p0[:dcf_przs],
        p1[:dcf_przs],
        shape,
        nbits_i32,
        str(dcf_mode),
        is_rank0,
        lanes,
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
    ) + (() if w_sh is None else (w_sh,))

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


def _sim_gated_wave_key_impl(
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
    prep = _sim_gated_wave_prep_jit(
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


_sim_gated_wave_key_aes_jit = _fss_jit(
    _sim_gated_wave_key_impl,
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


def _sim_gated_wave_key_jit(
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
        return _sim_gated_wave_key_aes_jit(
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
    return _sim_gated_wave_key_impl(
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

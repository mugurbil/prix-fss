#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DPF key generation and SIGMA 2-round comparison / ReLU protocols."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.communicator.bits import _pack_bits_1d_jit
from prix.communicator.bits import _unpack_bits_1d_jit
from prix.communicator.bits import reveal_packed_bits
from prix.config import cfg
from prix.diagnostics import ringprobe
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_dpf_eval_lt_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block
from prix.fss.primitives import _chacha_block_split
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _dpf_gen_tree_xla
from prix.fss.primitives import _expand_prefix_stage
from prix.fss.primitives import _fss_eval_lanes
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _lanes
from prix.fss.primitives import _metal_chacha_dpf_eval_lt_jax
from prix.fss.primitives import _metal_chacha_dpf_gen_jax
from prix.fss.primitives import _np_u64_mask
from prix.fss.primitives import _smask
from prix.fss.primitives import _static_prefix_plan
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_mask
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems
from prix.fss.primitives import seed_from_raw
from prix.random import _prg_raw


def dpf_cw_levels(nbits: int, early_term: bool = True) -> int:
    """Returns the number of CW levels in a DPF key.

    When `early_term` is True and `nbits >= 8`, the bottom 7 bits are evaluated
    via a single 128-bit CDF leaf word, saving 6 levels (nbits - 6 levels
    total).
    """
    return (int(nbits) - 6) if (early_term and int(nbits) >= 8) else int(nbits)


_MAX_DPF_GEN_BITS = 64


@_fss_jit(static_argnames=("use_et",), eager_aes=False)
def _dpf_gen_xla_jit(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits_i32: jnp.ndarray,
    use_et: bool,
):
    nb = jnp.asarray(nbits_i32, dtype=jnp.int32)
    if use_et:
        tree_steps = nb - jnp.int32(7)
        s0_d, _, s1_d, _, cw_buf = _dpf_gen_tree_xla(
            alpha, k0_0, k1_0, nb, tree_steps, _MAX_DPF_GEN_BITS
        )
        s_d01 = jnp.stack([_smask(s0_d, True), _smask(s1_d, True)], axis=1)
        w01 = _chacha_block(
            s_d01,
            0x4641454C,
            _chacha_rounds(),
            barrier=True,
            word_slice=slice(0, 4),
        )
        g_lo = _u64(w01[0], w01[1])
        g_hi = _u64(w01[2], w01[3])
        g0_lo, g1_lo = g_lo[0], g_lo[1]
        g0_hi, g1_hi = g_hi[0], g_hi[1]

        a_lo = alpha & jnp.uint64(127)
        sh_lo = jnp.minimum(a_lo, jnp.uint64(63))
        cdf_lo = jnp.where(
            a_lo == jnp.uint64(0),
            jnp.uint64(0),
            jnp.where(
                a_lo >= jnp.uint64(64),
                ~jnp.uint64(0),
                (jnp.uint64(1) << sh_lo) - jnp.uint64(1),
            ),
        )
        sh_hi = jnp.minimum(
            jnp.where(
                a_lo > jnp.uint64(64), a_lo - jnp.uint64(64), jnp.uint64(0)
            ),
            jnp.uint64(63),
        )
        cdf_hi = jnp.where(
            a_lo <= jnp.uint64(64),
            jnp.uint64(0),
            (jnp.uint64(1) << sh_hi) - jnp.uint64(1),
        )
        cw_leaf = jnp.stack(
            [g0_lo ^ g1_lo ^ cdf_lo, g0_hi ^ g1_hi ^ cdf_hi], axis=0
        )
        return cw_buf.at[tree_steps].set(cw_leaf)

    _, _, _, _, cw_buf = _dpf_gen_tree_xla(
        alpha, k0_0, k1_0, nb, nb, _MAX_DPF_GEN_BITS
    )
    return cw_buf


def dpf_gen_jit(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits: int = 63,
    early_term: bool = False,
):
    """Vectorized DPF key generation for prefix comparison `< alpha`.

    Returns `cw_all` of shape `(levels, 2, N)` uint64 where each level packs
    `s_cw | t_cw_L | (t_cw_R << 1)` into a single 64-bit word (and the leaf
    level packs the 128-bit CDF correction word when early_term=True).
    """
    nbits_i = int(nbits)
    if nbits_i < 0 or nbits_i > _MAX_DPF_GEN_BITS:
        raise ValueError(
            f"dpf_gen_jit requires 0 <= nbits <= {_MAX_DPF_GEN_BITS}, "
            f"got {nbits_i}"
        )
    if nbits_i == 0:
        return jnp.zeros((0, 2) + alpha.shape, dtype=jnp.uint64)
    if _use_aes_fss():
        import prix.fss as _fss

        return _fss._aes128_dpf_gen_jax(
            alpha, k0_0, k1_0, nbits_i, early_term=bool(early_term)
        )
    if _use_metal_fss() and alpha.size >= metal_min_elems():
        return _metal_chacha_dpf_gen_jax(
            alpha, k0_0, k1_0, nbits_i, early_term=bool(early_term)
        )
    use_et = bool(early_term) and nbits_i >= 8
    lvls = dpf_cw_levels(nbits_i, bool(early_term))
    cw_buf = _dpf_gen_xla_jit(alpha, k0_0, k1_0, np.int32(nbits_i), use_et)
    return cw_buf[:lvls]


def _dpf_lt_chacha_step_soa(
    s_lo, s_hi, t32, acc32, x_i32, cw_lo, cw_hi, rounds: int
):
    """Advances SoA DPF prefix-comparison state `(s_lo, s_hi, t32, acc32)`."""
    one32 = jnp.uint32(1)
    zero32 = jnp.uint32(0)
    zero = jnp.uint64(0)
    r_m32 = zero32 - x_i32
    l_m32 = ~r_m32
    t_mask = zero - t32.astype(jnp.uint64)

    w = _chacha_block_split(
        s_lo,
        s_hi,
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

    t_cw32 = (cw_lo.astype(jnp.uint32) >> x_i32) & one32
    s_next_lo = s_nr_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
    s_next_hi = s_nr_hi ^ (cw_hi & t_mask)
    t_next32 = t_nr32 ^ (t32 & t_cw32)
    acc_next32 = acc32 ^ ((one32 - x_i32) & (t32 ^ t_next32))
    return s_next_lo, s_next_hi, t_next32, acc_next32


def _dpf_lt_chacha_leaf_soa(
    s_lo, s_hi, t32, acc32, x_lo32, cw_lo_leaf, cw_hi_leaf, rounds: int
):
    """Evaluates the 7-bit early-terminated CDF leaf on SoA state."""
    one32 = jnp.uint32(1)
    zero32 = jnp.uint32(0)
    w = _chacha_block_split(
        s_lo,
        s_hi,
        0x4641454C,
        rounds,
        barrier=True,
        word_slice=slice(0, 4),
    )
    cw_lo0, cw_lo1 = _u64_to_u32_pair(cw_lo_leaf)
    cw_hi0, cw_hi1 = _u64_to_u32_pair(cw_hi_leaf)
    t_m32 = zero32 - t32
    u0 = w[0] ^ (cw_lo0 & t_m32)
    u1 = w[1] ^ (cw_lo1 & t_m32)
    u2 = w[2] ^ (cw_hi0 & t_m32)
    u3 = w[3] ^ (cw_hi1 & t_m32)

    x_lo = x_lo32 & jnp.uint32(127)
    pick_hi32 = (x_lo & jnp.uint32(32)) != zero32
    w_lo = jnp.where(pick_hi32, u1, u0)
    w_hi = jnp.where(pick_hi32, u3, u2)
    u_word = jnp.where(x_lo >= jnp.uint32(64), w_hi, w_lo)
    leaf_bit = (u_word >> (x_lo & jnp.uint32(31))) & one32
    return ((acc32 ^ leaf_bit) & one32).astype(jnp.uint64)


def _dpf_lt_walk_bits_soa(
    s_lo, s_hi, t32, acc32, cw_lo_st, cw_hi_st, bits_u64, d_bits: int, rounds
):
    """Walks `d_bits` tree levels in `N`-minor SoA layout using `lax.scan`."""
    one32 = jnp.uint32(1)
    shifts = jnp.arange(d_bits - 1, -1, -1, dtype=jnp.uint32)
    if d_bits <= 32:
        bits_32 = bits_u64.astype(jnp.uint32)

        def body(carry, step_in):
            sh, clo, chi = step_in
            x_i32 = (bits_32 >> sh) & one32
            return (
                _dpf_lt_chacha_step_soa(
                    carry[0],
                    carry[1],
                    carry[2],
                    carry[3],
                    x_i32,
                    clo[None, :],
                    chi[None, :],
                    rounds,
                ),
                None,
            )
    else:
        b_lo32, b_hi32 = _u64_to_u32_pair(bits_u64)

        def body(carry, step_in):
            sh, clo, chi = step_in
            x_i32 = _bit_at_u32(b_lo32, b_hi32, sh)
            return (
                _dpf_lt_chacha_step_soa(
                    carry[0],
                    carry[1],
                    carry[2],
                    carry[3],
                    x_i32,
                    clo[None, :],
                    chi[None, :],
                    rounds,
                ),
                None,
            )

    carry_out, _ = jax.lax.scan(
        body, (s_lo, s_hi, t32, acc32), (shifts, cw_lo_st, cw_hi_st)
    )
    return carry_out


def _dpf_eval_lt_prefix_soa(
    xk,
    starts,
    s0_lo,
    s0_hi,
    cw_lo_all,
    cw_hi_all,
    party_id,
    nbits: int,
    early_term: bool,
    prefix_spec,
    prefix_vals,
):
    """Evaluates ChaCha DPF-LT at `(xk - starts) mod 2^nbits` via prefix DAG."""
    n_elems = int(xk.shape[0])
    one32 = jnp.uint32(1)
    t0_32 = jnp.asarray(party_id, dtype=jnp.uint32) & one32
    rounds = _chacha_rounds()
    use_et = bool(early_term) and int(nbits) >= 8
    lb = 7 if use_et else 0
    cw_lvls = int(nbits) - lb
    prefix_levels, rest_idx, (q_nb_t, q_b_t) = prefix_spec
    v0_lo, rest_v_lo, q_rem = prefix_vals

    l0 = prefix_levels[0]
    w0 = int(v0_lo.shape[0])
    s_lo = jnp.broadcast_to((s0_lo & _SEED_MASK)[None, :], (w0, n_elems))
    s_hi = jnp.broadcast_to(s0_hi[None, :], (w0, n_elems))
    t32 = jnp.full((w0, n_elems), t0_32, dtype=jnp.uint32)
    acc32 = jnp.zeros((w0, n_elems), dtype=jnp.uint32)
    mask_l0 = _u64_mask(l0)
    sh0 = int(nbits) - l0
    x_top = ((xk >> jnp.uint64(sh0)) & mask_l0) if sh0 > 0 else (xk & mask_l0)
    s_lo, s_hi, t32, acc32 = _dpf_lt_walk_bits_soa(
        s_lo,
        s_hi,
        t32,
        acc32,
        cw_lo_all[:l0],
        cw_hi_all[:l0],
        (x_top[None, :] - v0_lo[:, None]) & mask_l0,
        l0,
        rounds,
    )

    l_prev = l0
    for lvl, v_lo, (p_nb_t, p_b_t) in zip(
        prefix_levels[1:], rest_v_lo, rest_idx, strict=True
    ):
        d = lvl - l_prev
        mask_d = _u64_mask(d)
        sh_m = int(nbits) - lvl
        x_mid = (
            ((xk >> jnp.uint64(sh_m)) & mask_d) if sh_m > 0 else (xk & mask_d)
        )
        borrow = x_mid[None, :] < v_lo[:, None]
        s_lo = _expand_prefix_stage(s_lo, borrow, p_nb_t, p_b_t)
        s_hi = _expand_prefix_stage(s_hi, borrow, p_nb_t, p_b_t)
        t32 = _expand_prefix_stage(t32, borrow, p_nb_t, p_b_t)
        acc32 = _expand_prefix_stage(acc32, borrow, p_nb_t, p_b_t)
        s_lo, s_hi, t32, acc32 = _dpf_lt_walk_bits_soa(
            s_lo,
            s_hi,
            t32,
            acc32,
            cw_lo_all[l_prev:lvl],
            cw_hi_all[l_prev:lvl],
            (x_mid[None, :] - v_lo[:, None]) & mask_d,
            d,
            rounds,
        )
        l_prev = lvl

    s_last = int(nbits) - l_prev
    if s_last > 0:
        x_rem = xk & _u64_mask(s_last)
        q_borrow = x_rem[None, :] < q_rem[:, None]
    else:
        q_borrow = jnp.zeros((int(starts.shape[0]), n_elems), dtype=jnp.bool_)
    s_lo = _expand_prefix_stage(s_lo, q_borrow, q_nb_t, q_b_t)
    s_hi = _expand_prefix_stage(s_hi, q_borrow, q_nb_t, q_b_t)
    t32 = _expand_prefix_stage(t32, q_borrow, q_nb_t, q_b_t)
    acc32 = _expand_prefix_stage(acc32, q_borrow, q_nb_t, q_b_t)

    z = (xk[None, :] - starts[:, None]) & _u64_mask(nbits)
    if l_prev < cw_lvls:
        bits_rem = (z >> jnp.uint64(lb)) if lb > 0 else z
        s_lo, s_hi, t32, acc32 = _dpf_lt_walk_bits_soa(
            s_lo,
            s_hi,
            t32,
            acc32,
            cw_lo_all[l_prev:cw_lvls],
            cw_hi_all[l_prev:cw_lvls],
            bits_rem,
            cw_lvls - l_prev,
            rounds,
        )
    if use_et:
        return _dpf_lt_chacha_leaf_soa(
            s_lo,
            s_hi,
            t32,
            acc32,
            z.astype(jnp.uint32),
            cw_lo_all[cw_lvls][None, :],
            cw_hi_all[cw_lvls][None, :],
            rounds,
        )
    return acc32.astype(jnp.uint64)


def _dpf_eval_lt_batched_soa(
    x_2d,
    s0_lo,
    s0_hi,
    cw_lo_all,
    cw_hi_all,
    party_id,
    nbits: int,
    early_term: bool,
):
    """Evaluates ChaCha DPF-LT on 2D `(M, N)` queries in SoA layout."""
    m_queries, n_elems = int(x_2d.shape[0]), int(x_2d.shape[1])
    one32 = jnp.uint32(1)
    t0_32 = jnp.asarray(party_id, dtype=jnp.uint32) & one32
    rounds = _chacha_rounds()
    use_et = bool(early_term) and int(nbits) >= 8
    lb = 7 if use_et else 0
    cw_lvls = int(nbits) - lb
    x_lo32, x_hi32 = _u64_to_u32_pair(x_2d)

    l_top = (
        min(cw_lvls, min(6, (m_queries // 2).bit_length() - 1))
        if (m_queries >= 16 and cw_lvls >= 3)
        else 0
    )
    if l_top >= 2:
        w_top = 1 << l_top
        s_lo = jnp.broadcast_to((s0_lo & _SEED_MASK)[None, :], (w_top, n_elems))
        s_hi = jnp.broadcast_to(s0_hi[None, :], (w_top, n_elems))
        t32 = jnp.full((w_top, n_elems), t0_32, dtype=jnp.uint32)
        acc32 = jnp.zeros((w_top, n_elems), dtype=jnp.uint32)
        pref = jnp.arange(w_top, dtype=jnp.uint64)[:, None]
        s_lo, s_hi, t32, acc32 = _dpf_lt_walk_bits_soa(
            s_lo,
            s_hi,
            t32,
            acc32,
            cw_lo_all[:l_top],
            cw_hi_all[:l_top],
            pref,
            l_top,
            rounds,
        )
        top_shift = int(nbits) - l_top
        if top_shift >= 32:
            top_idx_u = x_hi32 >> jnp.uint32(top_shift - 32)
        else:
            lo_part = x_lo32 >> jnp.uint32(top_shift)
            if int(nbits) <= 32:
                top_idx_u = lo_part
            else:
                hi_part = x_hi32 << jnp.uint32(32 - top_shift)
                top_idx_u = lo_part | hi_part
        top_idx = (top_idx_u & jnp.uint32(w_top - 1)).astype(jnp.int32)
        s_lo = jnp.take_along_axis(s_lo, top_idx, axis=0)
        s_hi = jnp.take_along_axis(s_hi, top_idx, axis=0)
        t32 = jnp.take_along_axis(t32, top_idx, axis=0)
        acc32 = jnp.take_along_axis(acc32, top_idx, axis=0)
    else:
        s_lo = jnp.broadcast_to(
            (s0_lo & _SEED_MASK)[None, :], (m_queries, n_elems)
        )
        s_hi = jnp.broadcast_to(s0_hi[None, :], (m_queries, n_elems))
        t32 = jnp.full((m_queries, n_elems), t0_32, dtype=jnp.uint32)
        acc32 = jnp.zeros((m_queries, n_elems), dtype=jnp.uint32)

    if l_top < cw_lvls:
        low_shifts = jnp.arange(
            int(nbits) - 1 - l_top, lb - 1, -1, dtype=jnp.uint32
        )

        def low_body(carry, step_in):
            sh, clo, chi = step_in
            x_i32 = _bit_at_u32(x_lo32, x_hi32, sh)
            return (
                _dpf_lt_chacha_step_soa(
                    carry[0],
                    carry[1],
                    carry[2],
                    carry[3],
                    x_i32,
                    clo[None, :],
                    chi[None, :],
                    rounds,
                ),
                None,
            )

        (s_lo, s_hi, t32, acc32), _ = jax.lax.scan(
            low_body,
            (s_lo, s_hi, t32, acc32),
            (low_shifts, cw_lo_all[l_top:cw_lvls], cw_hi_all[l_top:cw_lvls]),
        )

    if use_et:
        return _dpf_lt_chacha_leaf_soa(
            s_lo,
            s_hi,
            t32,
            acc32,
            x_lo32,
            cw_lo_all[cw_lvls][None, :],
            cw_hi_all[cw_lvls][None, :],
            rounds,
        )
    return acc32.astype(jnp.uint64)


@_fss_jit(static_argnames=("nbits", "early_term", "shared_prefix"))
def dpf_eval_lt_jit(
    x: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
    early_term: bool = False,
    shared_prefix: bool = False,
):
    """Vectorized DPF prefix-comparison evaluation returning a `{0, 1}` share.

    Computes an XOR share of `1{x < alpha}` for `nbits`-bit unsigned integer
    `x`. With `shared_prefix` (AES only), `x` is `(m, n)` with one key per
    column (`s_init` `(2, 1, n)`, `cw_all` `(nbits, 2, 1, n)`), and each key's
    `m` points are visited in sorted order so that common tree prefixes are
    expanded once, as in Grotto's path memoizer.
    """
    if _use_aes_fss():
        return _aes128_dpf_eval_lt_jax(
            x,
            s_init,
            cw_all,
            party_id,
            nbits,
            early_term=early_term,
            shared_prefix=shared_prefix,
        )
    if nbits == 0:
        return jnp.zeros(x.shape, dtype=jnp.uint64)
    if _use_metal_fss() and x.size >= metal_min_elems():
        return _metal_chacha_dpf_eval_lt_jax(
            x, s_init, cw_all, party_id, nbits, early_term=early_term
        )

    one32 = jnp.uint32(1)
    rounds = _chacha_rounds()
    use_et = bool(early_term) and int(nbits) >= 8
    d = (int(nbits) - 7) if use_et else int(nbits)

    s_lo = jnp.broadcast_to(s_init[0] & _SEED_MASK, x.shape)
    s_hi = jnp.broadcast_to(s_init[1], x.shape)
    t32 = jnp.full(
        x.shape,
        jnp.asarray(party_id, dtype=jnp.uint32) & one32,
        dtype=jnp.uint32,
    )
    acc32 = jnp.zeros(x.shape, dtype=jnp.uint32)
    x_lo32, x_hi32 = _u64_to_u32_pair(x)
    shifts = jnp.arange(
        int(nbits) - 1, int(nbits) - 1 - d, -1, dtype=jnp.uint32
    )

    def body(carry, step_in):
        sh, cw_lo, cw_hi = step_in
        x_i32 = _bit_at_u32(x_lo32, x_hi32, sh)
        return (
            _dpf_lt_chacha_step_soa(
                carry[0],
                carry[1],
                carry[2],
                carry[3],
                x_i32,
                cw_lo,
                cw_hi,
                rounds,
            ),
            None,
        )

    (s_lo, s_hi, t32, acc32), _ = jax.lax.scan(
        body, (s_lo, s_hi, t32, acc32), (shifts, cw_all[:d, 0], cw_all[:d, 1])
    )
    if use_et:
        return _dpf_lt_chacha_leaf_soa(
            s_lo, s_hi, t32, acc32, x_lo32, cw_all[d, 0], cw_all[d, 1], rounds
        )
    return acc32.astype(jnp.uint64)


@_fss_jit(static_argnames=("nbits", "early_term"))
def fss_msb_eval_jit(
    x_hat_i64: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    msb_r_sh: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
    early_term: bool = True,
):
    """Evaluates signed 2's complement MSB / DReLU (`x < 0`) from `x_hat`.

    Uses SIGMA's Lemma 1 identity:
      MSB_n(x) = MSB_n(x_hat) ^ MSB_n(-r_in)
                 ^ 1{ (~x_hat mod 2^(n-1)) < (-r_in mod 2^(n-1)) }.
    """
    x_hat_u = jax.lax.bitcast_convert_type(x_hat_i64.reshape(-1), jnp.uint64)
    z = (~x_hat_u) & _u64_mask(nbits)
    lt_sh = dpf_eval_lt_jit(
        z, s_init, cw_all, party_id, nbits, early_term=early_term
    )
    msb_xhat = (x_hat_u >> jnp.uint64(nbits)) & jnp.uint64(1)
    out_sh = lt_sh ^ msb_r_sh
    out_sh = jnp.where(
        jnp.asarray(party_id, dtype=jnp.int32) == 1,
        out_sh ^ msb_xhat,
        out_sh,
    )
    return out_sh.astype(DATATYPE).reshape(x_hat_i64.shape)


def _tile_eval_2d(eval_tile, n: int, m: int, x_1d, s_init, cw_all):
    """Tiles 1D `(n,)` inputs along `n` to stay inside `_fss_eval_lanes()`."""
    tile_n = max(1, _fss_eval_lanes() // max(int(m), 1))
    if n == 0:
        return jnp.zeros((int(m), 0), dtype=jnp.uint64)
    if n <= tile_n:
        return eval_tile(x_1d, s_init[0], s_init[1], cw_all[:, 0], cw_all[:, 1])
    steps = -(-n // tile_n)
    pad = steps * tile_n - n
    x_t = jnp.pad(x_1d, (0, pad)).reshape(steps, tile_n)
    s0_t = jnp.pad(s_init[0], (0, pad)).reshape(steps, tile_n)
    s1_t = jnp.pad(s_init[1], (0, pad)).reshape(steps, tile_n)
    lvls = int(cw_all.shape[0])
    cw0_t = jnp.pad(cw_all[:, 0], ((0, 0), (0, pad))).reshape(
        lvls, steps, tile_n
    )
    cw1_t = jnp.pad(cw_all[:, 1], ((0, 0), (0, pad))).reshape(
        lvls, steps, tile_n
    )
    cw0_t = jnp.swapaxes(cw0_t, 0, 1)
    cw1_t = jnp.swapaxes(cw1_t, 0, 1)

    def scan_body(_, xs):
        return None, eval_tile(*xs)

    _, out_t = jax.lax.scan(scan_body, None, (x_t, s0_t, s1_t, cw0_t, cw1_t))
    return jnp.swapaxes(out_t, 0, 1).reshape(int(m), steps * tile_n)[:, :n]


@_fss_jit(static_argnames=("nbits", "early_term"))
def fss_msb_eval_3way_jit(
    x_hat_i64: jnp.ndarray,
    w_int: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    msb_r_sh: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
    early_term: bool = True,
):
    """Evaluates 3 shifted comparisons on one DPF key and one opened `x_hat`.

    Tests:
      1. `x < 0`           at `x_hat`
      2. `x - w < 0`       at `x_hat - w`
      3. `x + w - 1 < 0`   at `x_hat + w - 1` (which is `x <= -w`)
    Returns binary shares `(ltz_bin, check_bin)` of `(1{x < 0}, 1{|x| < w})`
    stacked along axis 0 with shape `(2, *x_hat.shape)`.
    """
    orig_shape = x_hat_i64.shape
    xh0 = jax.lax.bitcast_convert_type(x_hat_i64.reshape(-1), jnp.uint64)
    w_u = jax.lax.bitcast_convert_type(jnp.int64(w_int), jnp.uint64)
    xh1 = xh0 - w_u
    xh2 = xh0 + w_u - jnp.uint64(1)

    low_mask = _u64_mask(nbits)
    if _use_aes_fss() or _use_metal_fss() or int(nbits) == 0:
        z_all = (~jnp.stack([xh0, xh1, xh2], axis=0)) & low_mask
        lanes = _lanes(s_init, xh0)
        s_b = s_init[:, None, :] if lanes else s_init[None, :]
        cw_b = cw_all[:, :, None, :] if lanes else cw_all[:, None, :]
        acc_all = dpf_eval_lt_jit(
            z_all, s_b, cw_b, party_id, nbits, early_term=early_term
        )
    else:
        use_et = bool(early_term) and int(nbits) >= 8
        lb = 7 if use_et else 0
        cw_lvls = int(nbits) - lb
        rounds = _chacha_rounds()
        one32 = jnp.uint32(1)
        t0_32 = jnp.asarray(party_id, dtype=jnp.uint32) & one32
        split_lo = 25
        do_share = int(nbits) >= 40 and (int(nbits) - split_lo) < cw_lvls

        def eval_tile(xh_t, s0_lo_t, s0_hi_t, cw0_t, cw1_t):
            nt = int(xh_t.shape[0])
            z0 = (~xh_t) & low_mask
            z1 = (~(xh_t - w_u)) & low_mask
            z2 = (~(xh_t + w_u - jnp.uint64(1))) & low_mask
            z_t = jnp.stack([z0, z1, z2], axis=0)
            if not do_share:
                return _dpf_eval_lt_batched_soa(
                    z_t, s0_lo_t, s0_hi_t, cw0_t, cw1_t, party_id, nbits, use_et
                )
            split = int(nbits) - split_lo
            hi_mask = _u64_mask(split)
            lo_mask = _u64_mask(split_lo)
            can_share = (w_u >= jnp.uint64(1)) & (
                w_u <= jnp.uint64(1 << (split_lo - 1))
            )

            def shared_branch(_):
                hi0 = (z1 >> jnp.uint64(split_lo)) & hi_mask
                hi1 = (hi0 - jnp.uint64(1)) & hi_mask
                hi_pair = jnp.stack([hi0, hi1], axis=0)
                s_lo2 = jnp.broadcast_to(
                    (s0_lo_t & _SEED_MASK)[None, :], (2, nt)
                )
                s_hi2 = jnp.broadcast_to(s0_hi_t[None, :], (2, nt))
                t2 = jnp.full((2, nt), t0_32, dtype=jnp.uint32)
                acc2 = jnp.zeros((2, nt), dtype=jnp.uint32)
                s_lo2, s_hi2, t2, acc2 = _dpf_lt_walk_bits_soa(
                    s_lo2,
                    s_hi2,
                    t2,
                    acc2,
                    cw0_t[:split],
                    cw1_t[:split],
                    hi_pair,
                    split,
                    rounds,
                )
                z1_lo = z1 & lo_mask
                b0 = z1_lo < w_u
                b2 = z1_lo < (jnp.uint64(2) * w_u - jnp.uint64(1))

                def expand3(arr):
                    return jnp.stack(
                        [
                            jnp.where(b0, arr[1], arr[0]),
                            arr[0],
                            jnp.where(b2, arr[1], arr[0]),
                        ],
                        axis=0,
                    )

                s_lo3 = expand3(s_lo2)
                s_hi3 = expand3(s_hi2)
                t3 = expand3(t2)
                acc3 = expand3(acc2)
                rem_bits = (z_t >> jnp.uint64(lb)) if lb > 0 else z_t
                s_lo3, s_hi3, t3, acc3 = _dpf_lt_walk_bits_soa(
                    s_lo3,
                    s_hi3,
                    t3,
                    acc3,
                    cw0_t[split:cw_lvls],
                    cw1_t[split:cw_lvls],
                    rem_bits,
                    cw_lvls - split,
                    rounds,
                )
                if use_et:
                    return _dpf_lt_chacha_leaf_soa(
                        s_lo3,
                        s_hi3,
                        t3,
                        acc3,
                        z_t.astype(jnp.uint32),
                        cw0_t[cw_lvls][None, :],
                        cw1_t[cw_lvls][None, :],
                        rounds,
                    )
                return acc3.astype(jnp.uint64)

            def full_branch(_):
                return _dpf_eval_lt_batched_soa(
                    z_t, s0_lo_t, s0_hi_t, cw0_t, cw1_t, party_id, nbits, use_et
                )

            return jax.lax.cond(can_share, shared_branch, full_branch, None)

        acc_all = _tile_eval_2d(
            eval_tile, int(xh0.shape[0]), 3, xh0, s_init, cw_all
        )

    acc0, acc1, acc2 = acc_all[0], acc_all[1], acc_all[2]

    b0 = acc0 ^ msb_r_sh
    # Notice: in b1 ^ b2, msb_r_sh XORs with itself and cancels out!
    b_check = acc1 ^ acc2
    is_p1 = jnp.asarray(party_id, dtype=jnp.int32) == 1
    msb0 = (xh0 >> jnp.uint64(nbits)) & jnp.uint64(1)
    msb1 = (xh1 >> jnp.uint64(nbits)) & jnp.uint64(1)
    msb2 = (xh2 >> jnp.uint64(nbits)) & jnp.uint64(1)
    b0 = jnp.where(is_p1, b0 ^ msb0, b0)
    b_check = jnp.where(is_p1, b_check ^ msb1 ^ msb2, b_check)

    return jnp.stack(
        [
            b0.astype(DATATYPE).reshape(orig_shape),
            b_check.astype(DATATYPE).reshape(orig_shape),
        ],
        axis=0,
    )


@_fss_jit(static_argnames=("nbits", "early_term"))
def fss_msb_eval_multi_jit(
    x_hat_i64: jnp.ndarray,
    thr_i64: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    msb_r_sh: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
    early_term: bool = True,
):
    """Evaluates M shifted comparisons against 1 DPF key and 1 opened `x_hat`.

    For each threshold `thr_m`, evaluates `1{x < thr_m}` using SIGMA Lemma 1.
    Returns binary shares of shape `(M, *x_hat.shape)`.
    """
    orig_shape = x_hat_i64.shape
    m = int(thr_i64.shape[0])
    xh0 = jax.lax.bitcast_convert_type(x_hat_i64.reshape(-1), jnp.uint64)
    thr_u = jax.lax.bitcast_convert_type(thr_i64.reshape(m, 1), jnp.uint64)
    xh_all = xh0[None, :] - thr_u  # shape (m, n)
    low_mask = _u64_mask(nbits)
    if _use_aes_fss() or _use_metal_fss() or int(nbits) == 0:
        z_all = (~xh_all) & low_mask
        lanes = _lanes(s_init, xh0)
        s_b = s_init[:, None, :] if lanes else s_init[None, :]
        cw_b = cw_all[:, :, None, :] if lanes else cw_all[:, None, :]
        acc_all = dpf_eval_lt_jit(
            z_all, s_b, cw_b, party_id, nbits, early_term=early_term
        )
    else:

        def eval_tile(xh_t, s0_lo_t, s0_hi_t, cw0_t, cw1_t):
            z_t = (~(xh_t[None, :] - thr_u)) & low_mask
            return _dpf_eval_lt_batched_soa(
                z_t,
                s0_lo_t,
                s0_hi_t,
                cw0_t,
                cw1_t,
                party_id,
                nbits,
                early_term,
            )

        acc_all = _tile_eval_2d(
            eval_tile, int(xh0.shape[0]), m, xh0, s_init, cw_all
        )
    b_all = acc_all ^ msb_r_sh[None, :]
    msb_all = (xh_all >> jnp.uint64(nbits)) & jnp.uint64(1)
    b_all = jnp.where(
        jnp.asarray(party_id, dtype=jnp.int32) == 1, b_all ^ msb_all, b_all
    )
    return b_all.astype(DATATYPE).reshape((m,) + orig_shape)


@_fss_jit(
    static_argnames=("nbits", "early_term", "prefix_spec"), eager_aes=False
)
def _fss_msb_eval_multi_prefix_jit(
    x_hat_i64: jnp.ndarray,
    thr_i64: jnp.ndarray,
    starts_u64: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    msb_r_sh: jnp.ndarray,
    party_id: int,
    nbits: int,
    early_term: bool,
    prefix_spec,
    prefix_vals,
):
    """Evaluates M shifted comparisons with a static prefix-sharing DAG."""
    orig_shape = x_hat_i64.shape
    m = int(thr_i64.shape[0])
    xh0 = jax.lax.bitcast_convert_type(x_hat_i64.reshape(-1), jnp.uint64)
    thr_u = jax.lax.bitcast_convert_type(thr_i64.reshape(m, 1), jnp.uint64)
    xh_all = xh0[None, :] - thr_u
    low_mask = _u64_mask(nbits)
    xk = (~xh0) & low_mask

    def eval_tile(xk_t, s0_lo_t, s0_hi_t, cw0_t, cw1_t):
        return _dpf_eval_lt_prefix_soa(
            xk_t,
            starts_u64,
            s0_lo_t,
            s0_hi_t,
            cw0_t,
            cw1_t,
            party_id,
            nbits,
            early_term,
            prefix_spec,
            prefix_vals,
        )

    acc_all = _tile_eval_2d(eval_tile, int(xk.shape[0]), m, xk, s_init, cw_all)
    b_all = acc_all ^ msb_r_sh[None, :]
    msb_all = (xh_all >> jnp.uint64(nbits)) & jnp.uint64(1)
    b_all = jnp.where(
        jnp.asarray(party_id, dtype=jnp.int32) == 1, b_all ^ msb_all, b_all
    )
    return b_all.astype(DATATYPE).reshape((m,) + orig_shape)


@functools.lru_cache(maxsize=64)
def _cached_multi_msb_prefix_plan(
    starts_bytes: bytes, nbits: int, early_term: bool
):
    starts_np = np.frombuffer(starts_bytes, dtype=np.uint64).copy()
    use_et = bool(early_term) and int(nbits) >= 8
    cw_lvls = int(nbits) - (7 if use_et else 0)
    return _static_prefix_plan(
        starts_np,
        int(nbits),
        cw_lvls,
        leaf_cost=1.0 if use_et else 0.0,
    )


def fss_msb_eval_multi_const(
    x_hat_i64: jnp.ndarray,
    thr_i64: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    msb_r_sh: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
    early_term: bool = True,
):
    """Evaluates M constant-threshold comparisons with prefix sharing on XLA."""
    if (
        _use_aes_fss()
        or _use_metal_fss()
        or int(nbits) == 0
        or isinstance(thr_i64, jax.core.Tracer)
    ):
        return fss_msb_eval_multi_jit(
            x_hat_i64,
            jnp.asarray(thr_i64, dtype=DATATYPE),
            s_init,
            cw_all,
            msb_r_sh,
            party_id,
            nbits,
            early_term=early_term,
        )
    from prix.encoder import cached_device_tree

    dev_ref = getattr(x_hat_i64, "sharding", None)
    thr_np = np.asarray(thr_i64, dtype=np.int64).reshape(-1)
    thr_u = thr_np.view(np.uint64)
    starts_np = ((~thr_u) + np.uint64(1)) & _np_u64_mask(nbits)
    starts_bytes = starts_np.tobytes()
    prefix_spec, prefix_vals = _cached_multi_msb_prefix_plan(
        starts_bytes, int(nbits), bool(early_term)
    )
    if prefix_spec is None:
        thr_jax = cached_device_tree(
            "msb_multi_thr",
            (thr_np.tobytes(), int(nbits)),
            thr_np,
            device=dev_ref,
        )
        return fss_msb_eval_multi_jit(
            x_hat_i64,
            thr_jax,
            s_init,
            cw_all,
            msb_r_sh,
            party_id,
            nbits,
            early_term=early_term,
        )
    v0_lo, rest_v_lo, q_rem = prefix_vals
    thr_jax, starts_jax, p_vals_jax = cached_device_tree(
        "msb_multi_prefix",
        (thr_np.tobytes(), int(nbits), bool(early_term)),
        (
            thr_np,
            starts_np,
            (
                np.asarray(v0_lo, dtype=np.uint64),
                tuple(np.asarray(v, dtype=np.uint64) for v in rest_v_lo),
                np.asarray(q_rem, dtype=np.uint64),
            ),
        ),
        device=dev_ref,
    )
    return _fss_msb_eval_multi_prefix_jit(
        x_hat_i64,
        thr_jax,
        starts_jax,
        s_init,
        cw_all,
        msb_r_sh,
        party_id,
        int(nbits),
        bool(early_term),
        prefix_spec,
        p_vals_jax,
    )


@_fss_jit(eager_aes=False)
def _b2a_combine_jit(rA_share, z, is_rank0: bool):
    res = rA_share * (jnp.int64(1) - jnp.int64(2) * z)
    return jnp.where(is_rank0, res + z, res)


@_fss_jit(eager_aes=False)
def _ltz_abs_lt_combine_jit(
    x_share, x_hat, rA_share, w_share, z_both, is_rank0: bool
):
    """Reconstructs arithmetic shares of `(ltz, check, ltz * x)`.

    Uses the single 2-bit-per-element B2A reveal `z_both = [z_ltz, z_check]`.
    """
    z0, z1 = z_both[0], z_both[1]
    rA0, rA1 = rA_share[0], rA_share[1]
    sign0 = jnp.int64(1) - jnp.int64(2) * z0
    sign1 = jnp.int64(1) - jnp.int64(2) * z1
    ltz_sh = rA0 * sign0 + jnp.where(is_rank0, z0, jnp.int64(0))
    check_sh = rA1 * sign1 + jnp.where(is_rank0, z1, jnp.int64(0))
    neg_part_sh = z0 * x_share + sign0 * (rA0 * x_hat - w_share)
    return ltz_sh, check_sh, neg_part_sh


@_fss_jit(
    static_argnames=("shape", "mode", "lanes"),
    eager_aes=False,  # fused PRG prep; AES C kernels run via pure_callback
)
def _sim_dcf_prep_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits_i32,
    mode: str,
    is_rank0: bool,
    lanes: int = 1,
):
    """Generates masks, PRZS shares, and DPF inputs in SimulatedDealer."""
    k_glob, k_przs = _dcf_mask_rows(mode, lanes)
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    glob_raw = _prg_raw(s_glob, c_glob, (k_glob, n))
    p0 = _prg_raw(s0, c0, (k_przs, n))
    p1 = _prg_raw(s1, c1, (k_przs, n))
    (alpha, k0, k1, r_in_sh, s_init, msb_r_sh, rA_sh, rB_sh, w_sh, _) = (
        _dcf_mask_shares(
            glob_raw, p0, p1, shape, nbits_i32, mode, is_rank0, lanes
        )
    )
    out = (alpha, k0, k1, r_in_sh, s_init, msb_r_sh, rA_sh, rB_sh)
    return out if w_sh is None else out + (w_sh,)


def _dcf_mode_bits(mode):
    """Returns (number of masked output bits, whether `r0 * r_in` is dealt)."""
    if mode.startswith("multi_"):
        return int(mode.split("_")[1]), False
    return {
        "ltz": (1, False),
        "relu": (1, True),
        "ltz_abs_lt_b2a": (2, False),
        "ltz_abs_lt": (2, True),
    }[mode]


def _dcf_mask_rows(mode, lanes):
    """Rows of the global stream and of the PRZS stream a DCF prep draws."""
    n_bits, has_w = _dcf_mode_bits(mode)
    m_multi = n_bits if mode.startswith("multi_") else 0
    k_glob = 3 + m_multi + 2 * (lanes - 1) if m_multi else 4 + 2 * (lanes - 1)
    return k_glob, 2 + 2 * n_bits + int(has_w)


def _dcf_mask_shares(glob_raw, p0, p1, shape, nbits_i32, mode, is_rank0, lanes):
    """Derives a DCF comparison's masks and shares from raw PRG rows.

    `glob_raw` holds the jointly known rows (at least `_dcf_mask_rows(...)[0]`)
    and `p0` / `p1` the two PRZS streams (at least `[1]` rows each). Returns
    `(alpha, k0, k1, r_in_sh, s_init, msb_r_sh, rA_sh, rB_sh, w_sh, neg_r_u)`;
    `w_sh` (a share of `r0 * r_in`) is `None` unless the mode deals it.
    """
    n_bits, has_w = _dcf_mode_bits(mode)
    is_multi = mode.startswith("multi_")
    m_multi = n_bits if is_multi else 0
    r_in = glob_raw[0]
    hi0 = hi1 = None
    if lanes == 2:  # high seed halves follow the output-bit rows
        hi = 3 + (m_multi if is_multi else 1)
        hi0, hi1 = glob_raw[hi], glob_raw[hi + 1]
    k0 = seed_from_raw(glob_raw[1], hi0)
    k1 = seed_from_raw(glob_raw[2], hi1)
    if is_multi:
        r_bits = glob_raw[3 : 3 + m_multi] & jnp.int64(1)
    else:
        r_raw = glob_raw[3]
        r_bits = jnp.stack(
            [(r_raw >> jnp.int64(i)) & jnp.int64(1) for i in range(n_bits)]
        )

    neg_r_u = jax.lax.bitcast_convert_type(-r_in, jnp.uint64)
    nb_u = jnp.asarray(nbits_i32, dtype=jnp.uint64)
    sh = jnp.minimum(nb_u, jnp.uint64(63))
    low_mask = jnp.where(
        nb_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh) - jnp.uint64(1),
    )
    alpha = neg_r_u & low_mask
    msb_r = jnp.where(
        nb_u >= jnp.uint64(64),
        jnp.uint64(0),
        (neg_r_u >> sh) & jnp.uint64(1),
    )
    s_init = jnp.where(is_rank0, k0, k1)

    # Arithmetic rows: r_in, the output bits, then r0 * r_in when dealt.
    # Binary rows: msb(r), then the output bits.
    n_a = 1 + n_bits + int(has_w)
    diff_a = p0[:n_a] - p1[:n_a]
    diff_b = (p0[n_a : n_a + 1 + n_bits] ^ p1[n_a : n_a + 1 + n_bits]) & (
        jnp.int64(1)
    )
    zero = jnp.int64(0)
    bits_shape = shape if n_bits == 1 and not is_multi else (n_bits,) + shape
    r_in_sh = (diff_a[0] + jnp.where(is_rank0, r_in, zero)).reshape(shape)
    rA_sh = (
        diff_a[1 : 1 + n_bits] + jnp.where(is_rank0, r_bits, zero)
    ).reshape(bits_shape)
    msb_r_sh = jax.lax.bitcast_convert_type(diff_b[0], jnp.uint64) ^ jnp.where(
        is_rank0, msb_r, jnp.uint64(0)
    )
    rB_sh = (diff_b[1:] ^ jnp.where(is_rank0, r_bits, zero)).reshape(bits_shape)
    w_sh = None
    if has_w:
        w = r_bits[0] * r_in
        w_sh = (diff_a[n_a - 1] + jnp.where(is_rank0, w, zero)).reshape(shape)
    return alpha, k0, k1, r_in_sh, s_init, msb_r_sh, rA_sh, rB_sh, w_sh, neg_r_u


def _sim_dcf_key_impl(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits: int,
    mode: str,
    is_rank0: bool,
    lanes: int = 1,
    early_term: bool = True,
):
    nbits_i = int(nbits)
    res = _sim_dcf_prep_jit(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        np.int32(nbits_i),
        mode,
        is_rank0,
        lanes,
    )
    alpha, k0_0, k1_0, r_in_sh, s_init, msb_r_sh, rA_sh, rB_sh = res[:8]
    cw_all = dpf_gen_jit(alpha, k0_0, k1_0, nbits_i, early_term=early_term)
    if len(res) == 9:
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, res[8]
    return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh


_sim_dcf_key_aes_jit = _fss_jit(
    _sim_dcf_key_impl,
    static_argnames=(
        "shape",
        "nbits",
        "mode",
        "lanes",
        "early_term",
    ),
    eager_aes=False,
)


def _sim_dcf_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits: int,
    mode: str,
    is_rank0: bool,
    lanes: int = 1,
    early_term: bool = True,
):
    """Generates FSS/DCF keys and B2A/DReLU masks in SimulatedDealer."""
    if _use_aes_fss():
        return _sim_dcf_key_aes_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(nbits),
            mode,
            is_rank0,
            lanes,
            early_term,
        )
    return _sim_dcf_key_impl(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        nbits,
        mode,
        is_rank0,
        lanes,
        early_term,
    )


def get_fss_nbits():
    """Returns bit-width `nbits = fss_bits - 1` for DCF prefix comparisons."""
    fss_bits = int(getattr(cfg.mpc, "fss_bits", 64))
    return max(16, min(63, fss_bits - 1))


def fss_ltz(x):
    """Evaluates 2-round FSS comparison `x < 0` (DReLU).

    - Round 1: open `x_hat = x + r_in` (8 B/elem), evaluate DPF locally.
    - Round 2: open bit-packed `z = b ^ rB` (0.125 B/elem), reconstruct `b`
      in Z_{2^64}.
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0

    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh = dealer.generate_dcf_key(
        x.size(), nbits=nbits, mode="ltz", device=x.device
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        comm.get().all_reduce(_MetaShare(x.size(), np.int64), op="sum")
        reveal_packed_bits(_MetaShare(x.size(), np.int64))
        return Array.from_shares(
            _MetaShare(x.size(), np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    x_hat = comm.get().all_reduce(x.share + r_in_sh, op="sum")
    b_sh = fss_msb_eval_jit(x_hat, s_init, cw_all, msb_r_sh, party_id, nbits)
    z = reveal_packed_bits(b_sh ^ rB_sh)
    out_share = _b2a_combine_jit(rA_sh, z, is_rank0)
    return Array.from_shares(
        out_share, precision=0, device=x.device, ptype=Ptype.arithmetic
    )


@jax.jit
def _add_jit(a, b):
    return a + b


@jax.jit
def _diff_mask_jit(x, y, r):
    return (x - y) + r


@_fss_jit(static_argnames=("nbits", "early_term"))
def _fss_msb_xor_pack_jit(
    x_hat_i64: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    msb_r_sh: jnp.ndarray,
    rB_sh: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
    early_term: bool = True,
):
    """Fuses signed MSB evaluation, XOR with `rB_sh`, and 64-bit packing."""
    x_hat_u = jax.lax.bitcast_convert_type(x_hat_i64.reshape(-1), jnp.uint64)
    z = (~x_hat_u) & _u64_mask(nbits)
    lt_sh = dpf_eval_lt_jit(
        z, s_init, cw_all, party_id, nbits, early_term=early_term
    )
    msb_xhat = (x_hat_u >> jnp.uint64(nbits)) & jnp.uint64(1)
    out_sh = lt_sh ^ msb_r_sh
    out_sh = jnp.where(
        jnp.asarray(party_id, dtype=jnp.int32) == 1,
        out_sh ^ msb_xhat,
        out_sh,
    )
    rb_u = jax.lax.bitcast_convert_type(rB_sh.reshape(-1), jnp.uint64)
    flat = (out_sh ^ rb_u) & jnp.uint64(1)
    n = flat.shape[0]
    if n == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    rem = n % 64
    if rem != 0:
        flat = jnp.pad(flat, (0, 64 - rem))
    return _pack_bits_1d_jit(flat)


@functools.partial(jax.jit, static_argnames=("shape", "return_ltz"))
def _drelu_unpack_combine_jit(
    x_share,
    x_hat,
    rA_share,
    w_share,
    packed_z,
    shape,
    return_ltz: bool,
    is_rank0: bool,
):
    """Unpacks `packed_z` and reconstructs ReLU (and optional DReLU) shares."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        empty = jnp.zeros(shape, dtype=DATATYPE)
        return (empty, empty) if return_ltz else empty
    z = _unpack_bits_1d_jit(packed_z, n).reshape(shape)
    sign = jnp.int64(1) - jnp.int64(2) * z
    bx_share = z * x_share + sign * (rA_share * x_hat - w_share)
    relu_share = x_share - bx_share
    if return_ltz:
        ltz_raw = rA_share * sign
        ltz_share = jnp.where(is_rank0, ltz_raw + z, ltz_raw)
        return relu_share, ltz_share
    return relu_share


@functools.partial(jax.jit, static_argnames=("shape",))
def _max_unpack_combine_jit(
    x_share,
    y_share,
    x_hat,
    rA_share,
    w_share,
    packed_z,
    shape,
):
    """Fused pairwise max reconstruction `x - b * (x - y)` from packed `z`."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return jnp.zeros(shape, dtype=DATATYPE)
    d_share = x_share - y_share
    z = _unpack_bits_1d_jit(packed_z, n).reshape(shape)
    bx_share = z * d_share + (jnp.int64(1) - jnp.int64(2) * z) * (
        rA_share * x_hat - w_share
    )
    return x_share - bx_share


def fss_relu(x, return_ltz: bool = False):
    """Evaluates 2-round fused FSS ReLU (`x * (x >= 0)`).

    - Round 1: open `x_hat = x + r_in` (8 B/elem), evaluate DPF locally for
      `b = 1{x < 0}`.
    - Round 2: open bit-packed `z = b ^ rB` (0.125 B/elem), locally compute
      `x - b * x` using preprocessed `w = rA * r_in` (0 extra rounds, 0 Beaver
      multiplications).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    shape = x.size()

    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh = (
        dealer.generate_dcf_key(
            shape, nbits=nbits, mode="relu", device=x.device
        )
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        n = int(x.nelement())
        comm.get().all_reduce(_MetaShare(shape, np.int64), op="sum")
        n_words = (n + 63) // 64 if n > 0 else 0
        comm.get().all_reduce(_MetaShare((n_words,), np.int64), op="bxor")
        relu_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_ltz:
            return relu_arr, Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
        return relu_arr
    x_hat = comm.get().all_reduce(_add_jit(x.share, r_in_sh), op="sum")
    packed_z_sh = _fss_msb_xor_pack_jit(
        x_hat, s_init, cw_all, msb_r_sh, rB_sh, party_id, nbits
    )
    packed_z = comm.get().all_reduce(packed_z_sh, op="bxor")
    combined = _drelu_unpack_combine_jit(
        x.share, x_hat, rA_sh, w_sh, packed_z, shape, return_ltz, party_id == 0
    )
    if return_ltz:
        out_share, ltz_share = combined
        relu_arr = Array.from_shares(
            out_share,
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        ltz_arr = Array.from_shares(
            ltz_share,
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return relu_arr, ltz_arr
    return Array.from_shares(
        combined,
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def fss_max_pairwise(x, y):
    """Evaluates 2-round pairwise maximum `max(x, y) = y + ReLU(x - y)`.

    Uses a fused 2-round kernel over `d = x - y`; costs 2 rounds and
    8.125 B/elem (vs. 9 rounds and 232 B/elem in GMW+Beaver).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    if x.size() != y.size() or x.precision != y.precision:
        return y + fss_relu(x - y)
    shape = x.size()
    if int(x.share.size) == 0:
        return x.clone()
    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh = (
        dealer.generate_dcf_key(
            shape, nbits=nbits, mode="relu", device=x.device
        )
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        n = int(x.nelement())
        comm.get().all_reduce(_MetaShare(shape, np.int64), op="sum")
        n_words = (n + 63) // 64 if n > 0 else 0
        comm.get().all_reduce(_MetaShare((n_words,), np.int64), op="bxor")
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    x_hat = comm.get().all_reduce(
        _diff_mask_jit(x.share, y.share, r_in_sh), op="sum"
    )
    packed_z_sh = _fss_msb_xor_pack_jit(
        x_hat, s_init, cw_all, msb_r_sh, rB_sh, party_id, nbits
    )
    packed_z = comm.get().all_reduce(packed_z_sh, op="bxor")
    out_share = _max_unpack_combine_jit(
        x.share, y.share, x_hat, rA_sh, w_sh, packed_z, shape
    )
    return Array.from_shares(
        out_share,
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def fss_ltz_and_abs_lt(x, width, return_neg_part=False):
    """Evaluates 2-round multi-comparison `(x < 0, |x| < width)`.

    Optionally also computes `neg_part = (x < 0) * x` using a single DPF key
    and a single opened `x_hat = x + r_in`:
      - Round 1: open `x_hat = x + r_in` (8 B/elem), evaluate DPF at `x_hat`,
        `x_hat - w`, and `x_hat + w - 1`.
      - Round 2: open 2 bit-packed B2A bits (0.25 B/elem), reconstruct `ltz`,
        `check`, and `neg_part = ltz * x`.
    """
    ringprobe.record("cmp", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0

    w_int = int(round(float(width) * (1 << x.precision)))
    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh = (
        dealer.generate_dcf_key(
            x.size(), nbits=nbits, mode="ltz_abs_lt", device=x.device
        )
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        comm.get().all_reduce(_MetaShare(x.size(), np.int64), op="sum")
        reveal_packed_bits(_MetaShare((2,) + x.size(), np.int64))
        ltz_arr = Array.from_shares(
            _MetaShare(x.size(), np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            _MetaShare(x.size(), np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_neg_part:
            return (
                ltz_arr,
                check_arr,
                Array.from_shares(
                    _MetaShare(x.size(), np.int64),
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                ),
            )
        return ltz_arr, check_arr
    x_hat = comm.get().all_reduce(x.share + r_in_sh, op="sum")
    b_both = fss_msb_eval_3way_jit(
        x_hat, w_int, s_init, cw_all, msb_r_sh, party_id, nbits
    )
    z_both = reveal_packed_bits(b_both ^ rB_sh)
    ltz_sh, check_sh, neg_part_sh = _ltz_abs_lt_combine_jit(
        x.share, x_hat, rA_sh, w_sh, z_both, is_rank0
    )
    ltz_arr = Array.from_shares(
        ltz_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
    )
    check_arr = Array.from_shares(
        check_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
    )
    if return_neg_part:
        neg_part_arr = Array.from_shares(
            neg_part_sh,
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return ltz_arr, check_arr, neg_part_arr
    return ltz_arr, check_arr


def fss_lt_multi_const(x, thresholds, thresholds_are_raw: bool = False):
    """Evaluates `x < threshold` for multiple thresholds in 2 rounds.

    Uses a SINGLE DPF key and a SINGLE opened `x_hat = x + r_in` (8 B/elem)
    for all M thresholds simultaneously:
      - Round 1: open `x_hat = x + r_in` (8 B/elem), evaluate DPF across all M
        shifted queries `x_hat - thr_m`.
      - Round 2: open M bit-packed B2A bits (M/8 B/elem), reconstruct binary
        comparisons in Z_{2^64}.
    Returns an `Array` of shape `(M, *x.shape)` with `precision=0`.
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0

    if thresholds_are_raw:
        thr_i64 = np.asarray(thresholds, dtype=np.int64)
    else:
        thr_i64 = np.asarray(
            [int(round(float(t) * (1 << x.precision))) for t in thresholds],
            dtype=np.int64,
        )
    m = int(thr_i64.shape[0])
    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh = dealer.generate_dcf_key(
        x.size(), nbits=nbits, mode=f"multi_{m}", device=x.device
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        comm.get().all_reduce(_MetaShare(x.size(), np.int64), op="sum")
        reveal_packed_bits(_MetaShare((m,) + x.size(), np.int64))
        return Array.from_shares(
            _MetaShare((m,) + x.size(), np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    x_hat = comm.get().all_reduce(x.share + r_in_sh, op="sum")
    b_all = fss_msb_eval_multi_const(
        x_hat, thr_i64, s_init, cw_all, msb_r_sh, party_id, nbits
    )
    z_all = reveal_packed_bits(b_all ^ rB_sh)
    out_share = _b2a_combine_jit(rA_sh, z_all, is_rank0)
    return Array.from_shares(
        out_share,
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def _build_radix4_tabs():
    tabs = np.zeros((3, 8, 8), dtype=np.int64)
    for c_hat in range(8):
        ch0, ch1, ch2 = (c_hat >> 0) & 1, (c_hat >> 1) & 1, (c_hat >> 2) & 1
        for m in range(8):
            b0 = ch0 ^ ((m >> 0) & 1)
            b1 = ch1 ^ ((m >> 1) & 1)
            b2 = ch2 ^ ((m >> 2) & 1)
            tabs[0, c_hat, m] = b0 & b1 & b2
            tabs[1, c_hat, m] = b0 & (1 - b1) & b2
            tabs[2, c_hat, m] = b0 & (1 - b1) & (1 - b2)
    return tabs


_RADIX4_TABS_NP = _build_radix4_tabs()


@jax.jit
def _radix4_e7_re7_jit(rB_flat_i64, r_in_3n):
    """Build `(3, 7, n)` one-hot and `r_i * one-hot` tables for 4-way max."""
    n = r_in_3n.shape[1]
    m6 = (rB_flat_i64.reshape(6, n)) & jnp.int64(1)
    trip0 = m6[0] + (m6[3] << 1) + (m6[4] << 2)
    trip1 = m6[1] + (m6[3] << 1) + (m6[5] << 2)
    trip2 = m6[2] + (m6[4] << 1) + (m6[5] << 2)
    trips = jnp.stack([trip0, trip1, trip2], axis=0)
    u7 = jnp.arange(7, dtype=DATATYPE)[None, :, None]
    e7 = (trips[:, None, :] == u7).astype(DATATYPE)
    re7 = e7 * r_in_3n[:, None, :]
    return e7, re7


@_fss_jit(static_argnames=("shape", "lanes"), eager_aes=False)
def _sim_radix4_prep_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits_i32,
    is_rank0: bool,
    lanes: int = 1,
):
    """Generate masks, PRZS shares, and 6*n DPF inputs for 4-way max."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    k_glob = 9 + 12 * lanes
    glob_raw = _prg_raw(s_glob, c_glob, (k_glob, n))
    r_in = glob_raw[0:3]
    rB_bits = (glob_raw[3:9] & jnp.int64(1)).reshape(-1)
    k0_lo = glob_raw[9:15].reshape(-1)
    k1_lo = glob_raw[15:21].reshape(-1)
    if lanes == 2:
        k0_hi = glob_raw[21:27].reshape(-1)
        k1_hi = glob_raw[27:33].reshape(-1)
        k0_0 = seed_from_raw(k0_lo, k0_hi)
        k1_0 = seed_from_raw(k1_lo, k1_hi)
    else:
        k0_0 = seed_from_raw(k0_lo)
        k1_0 = seed_from_raw(k1_lo)

    r6 = jnp.concatenate(
        [
            r_in[0],
            r_in[1],
            r_in[2],
            r_in[0] - r_in[1],
            r_in[0] - r_in[2],
            r_in[1] - r_in[2],
        ],
        axis=0,
    )
    neg_r6_u = jax.lax.bitcast_convert_type(-r6, jnp.uint64)
    nb_u = jnp.asarray(nbits_i32, dtype=jnp.uint64)
    sh = jnp.minimum(nb_u, jnp.uint64(63))
    low_mask = jnp.where(
        nb_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh) - jnp.uint64(1),
    )
    alpha = neg_r6_u & low_mask
    msb_r = jnp.where(
        nb_u >= jnp.uint64(64),
        jnp.uint64(0),
        (neg_r6_u >> sh) & jnp.uint64(1),
    )
    s_init = jnp.where(is_rank0, k0_0, k1_0)

    p0 = _prg_raw(s0, c0, (57, n))
    p1 = _prg_raw(s1, c1, (57, n))
    diff_a = p0[:45] - p1[:45]
    diff_b = (p0[45:] ^ p1[45:]) & jnp.int64(1)

    r_in_sh = (diff_a[0:3] + jnp.where(is_rank0, r_in, jnp.int64(0))).reshape(
        (3,) + shape
    )
    e7_full, re7_full = _radix4_e7_re7_jit(rB_bits, r_in)
    e7_sh = diff_a[3:24].reshape(3, 7, n) + jnp.where(
        is_rank0, e7_full, jnp.int64(0)
    )
    re7_sh = diff_a[24:45].reshape(3, 7, n) + jnp.where(
        is_rank0, re7_full, jnp.int64(0)
    )
    msb_r_sh = jax.lax.bitcast_convert_type(
        diff_b[0:6].reshape(-1), jnp.uint64
    ) ^ jnp.where(is_rank0, msb_r, jnp.uint64(0))
    rB_sh = diff_b[6:12].reshape(-1) ^ jnp.where(
        is_rank0, rB_bits, jnp.int64(0)
    )
    return alpha, k0_0, k1_0, r_in_sh, s_init, msb_r_sh, rB_sh, e7_sh, re7_sh


def _sim_radix4_max_key_impl(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits: int,
    is_rank0: bool,
    lanes: int = 1,
    early_term: bool = True,
):
    nbits_i = int(nbits)
    alpha, k0_0, k1_0, r_in_sh, s_init, msb_r_sh, rB_sh, e7_sh, re7_sh = (
        _sim_radix4_prep_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            np.int32(nbits_i),
            is_rank0,
            lanes,
        )
    )
    cw_all = dpf_gen_jit(alpha, k0_0, k1_0, nbits_i, early_term=early_term)
    return r_in_sh, s_init, cw_all, msb_r_sh, rB_sh, e7_sh, re7_sh


_sim_radix4_max_key_aes_jit = _fss_jit(
    _sim_radix4_max_key_impl,
    static_argnames=("shape", "nbits", "lanes", "early_term"),
    eager_aes=False,
)


def _sim_radix4_max_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits: int,
    is_rank0: bool,
    lanes: int = 1,
    early_term: bool = True,
):
    """Generate correlated 4-way FSS max keys in SimulatedDealer."""
    if _use_aes_fss():
        return _sim_radix4_max_key_aes_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(nbits),
            is_rank0,
            lanes,
            early_term,
        )
    return _sim_radix4_max_key_impl(
        c_glob,
        c0,
        c1,
        s_glob,
        s0,
        s1,
        shape,
        nbits,
        is_rank0,
        lanes,
        early_term,
    )


@jax.jit
def _radix4_diff_mask_jit(x0, x1, x2, x3, r_in_sh):
    f0 = x0.reshape(-1)
    d_sh = jnp.stack(
        [x1.reshape(-1) - f0, x2.reshape(-1) - f0, x3.reshape(-1) - f0], axis=0
    )
    return d_sh + r_in_sh.reshape(3, -1)


@_fss_jit(static_argnames=("nbits",))
def _radix4_r1_eval_jit(
    d_hat,
    s_init,
    cw_all,
    msb_r_sh,
    rB_sh,
    party_id: int,
    nbits: int,
):
    x6 = jnp.concatenate(
        [
            d_hat[0],
            d_hat[1],
            d_hat[2],
            d_hat[0] - d_hat[1],
            d_hat[0] - d_hat[2],
            d_hat[1] - d_hat[2],
        ],
        axis=0,
    )
    return _fss_msb_xor_pack_jit(
        x6, s_init, cw_all, msb_r_sh, rB_sh, party_id, nbits
    )


@functools.partial(jax.jit, static_argnames=("shape",))
def _radix4_r2_combine_jit(
    x0_share,
    d_hat,
    r_in_sh,
    packed_z,
    e7_sh,
    re7_sh,
    shape,
    is_rank0: bool,
):
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return jnp.zeros(shape, dtype=DATATYPE)
    f0 = x0_share.reshape(-1)
    r_in_flat = r_in_sh.reshape(3, n)
    z_ltz = _unpack_bits_1d_jit(packed_z, 6 * n).reshape(6, n)
    ch = jnp.int64(1) - z_ltz
    idx0 = ch[0] + (ch[3] << 1) + (ch[4] << 2)
    idx1 = ch[1] + (ch[3] << 1) + (ch[5] << 2)
    idx2 = ch[2] + (ch[4] << 1) + (ch[5] << 2)

    tabs = jnp.asarray(_RADIX4_TABS_NP, dtype=DATATYPE)
    t_all = jnp.stack(
        [tabs[0, idx0].T, tabs[1, idx1].T, tabs[2, idx2].T], axis=0
    )
    one_r0 = jnp.where(is_rank0, jnp.int64(1), jnp.int64(0))
    e8_last = one_r0 - jnp.sum(e7_sh, axis=1, keepdims=True)
    e_sh = jnp.concatenate([e7_sh, e8_last], axis=1)
    re8_last = r_in_flat[:, None, :] - jnp.sum(re7_sh, axis=1, keepdims=True)
    re_sh = jnp.concatenate([re7_sh, re8_last], axis=1)

    w_sh = jnp.sum(t_all * e_sh, axis=1)
    rw_sh = jnp.sum(t_all * re_sh, axis=1)
    out_flat = f0 + jnp.sum(w_sh * d_hat - rw_sh, axis=0)
    return out_flat.reshape(shape)


def fss_max_radix4(x0, x1, x2, x3):
    """Evaluate 2-round 4-way maximum `max(x0, x1, x2, x3)`."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    shape = x0.size()
    if (
        x1.size() != shape
        or x2.size() != shape
        or x3.size() != shape
        or x1.precision != x0.precision
        or x2.precision != x0.precision
        or x3.precision != x0.precision
    ):
        return fss_max_pairwise(
            fss_max_pairwise(x0, x1), fss_max_pairwise(x2, x3)
        )
    if int(x0.share.size) == 0:
        return x0.clone()

    for xi in (x0, x1, x2, x3):
        ringprobe.record("cmp", xi.share)
    dealer = get_dealer()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    r_in_sh, s_init, cw_all, msb_r_sh, rB_sh, e7_sh, re7_sh = (
        dealer.generate_radix4_max_key(shape, nbits=nbits, device=x0.device)
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        n = int(x0.nelement())
        comm.get().all_reduce(_MetaShare((3, n), np.int64), op="sum")
        n_words = (6 * n + 63) // 64 if n > 0 else 0
        comm.get().all_reduce(_MetaShare((n_words,), np.int64), op="bxor")
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x0.precision,
            device=x0.device,
            ptype=Ptype.arithmetic,
        )
    d_hat = comm.get().all_reduce(
        _radix4_diff_mask_jit(x0.share, x1.share, x2.share, x3.share, r_in_sh),
        op="sum",
    )
    packed_z_sh = _radix4_r1_eval_jit(
        d_hat, s_init, cw_all, msb_r_sh, rB_sh, party_id, nbits
    )
    packed_z = comm.get().all_reduce(packed_z_sh, op="bxor")
    out_share = _radix4_r2_combine_jit(
        x0.share,
        d_hat,
        r_in_sh,
        packed_z,
        e7_sh,
        re7_sh,
        shape,
        party_id == 0,
    )
    return Array.from_shares(
        out_share,
        precision=x0.precision,
        device=x0.device,
        ptype=Ptype.arithmetic,
    )

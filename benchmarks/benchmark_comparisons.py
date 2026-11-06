#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark comparison protocols for MPC.

Compares:
1. PriX default onehot comparison baseline (C=6, k=8, 48-bit).
2. PriX onehot with CDF step bitmasking (C=6, k=8).
3. PriX onehot V2 with DP-balanced chunk widths (C=5, (9,9,9,10,10), 47 monos).
4. PriX onehot V2 64-bit with balanced chunk widths (C=7, (9,)*7, 191 monos).
5. PriX onehot V2 3-round F2 monomial variant (136 B dealer material).
6. Malten et al. (ePrint 2023/1934, [MUV23]) P_{LessThan}^{logR, nu} over Z_2
   (nu in {1, 2, 4, 8}) + 1-round 1-bit daBit B2A.
7. Malten et al. [MUV23] P_{LessThan}^{logR, nu} over Z_{2^64}
   (nu in {1, 2, 4}).
8. GMW Kogge-Stone SPK 64-bit comparison (circuit.ltz).
9. DCF / Function Secret Sharing comparisons (fss_ltz).
10. Composite ReLU: baseline (2R cmp + 1R Beaver mul = 3R) vs. Fused V2 (2R).
"""

import argparse
import functools
import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix import fss
from prix import onehot_cmp as oc
from prix.array import Array

ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
BENCH = os.path.join(ROOT, "benchmarks")
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)

import provenance as p  # noqa: E402

DATATYPE = jnp.int64


def _rand_i64(rng: np.random.Generator, shape) -> np.ndarray:
    """Sample uniform 64-bit signed integers covering the full ring."""
    return rng.integers(0, 1 << 64, size=shape, dtype=np.uint64).view(np.int64)


# ---------------------------------------------------------------------------
# Möbius Inversion Tables (Malten et al., ePrint 2023/1934, Prop. 1 & 2)
# ---------------------------------------------------------------------------


@functools.cache
def mobius_partial_tables(nu: int) -> tuple[np.ndarray, np.ndarray]:
    """Return precomputed Möbius inversion tables (lt_tab, eq_tab).

    For chunk width nu, shape is (2**nu, 2**nu). Row c_val holds coefficients
    for all subsets s in {0, 1}^nu of the bitwise monomials of secret r.
    """
    n_sub = 1 << nu
    lt_tab = np.zeros((n_sub, n_sub), dtype=np.int64)
    eq_tab = np.zeros((n_sub, n_sub), dtype=np.int64)
    for c_val in range(n_sub):
        for s in range(n_sub):
            val_lt = 0
            val_eq = 0
            for sp in range(n_sub):
                if (sp & s) == sp:
                    w_diff = bin(s ^ sp).count("1")
                    sign = -1 if (w_diff % 2 == 1) else 1
                    val_lt += sign * (1 if c_val < sp else 0)
                    val_eq += sign * (1 if c_val == sp else 0)
            lt_tab[c_val, s] = val_lt
            eq_tab[c_val, s] = val_eq
    return lt_tab, eq_tab


def muv_analytical_summary(nbits: int = 48) -> dict:
    """Return analytical numbers from Malten et al. [MUV23] Theorems 2-4."""
    span = nbits - 1
    out = {}
    for nu in (1, 2, 3, 4, 5, 8):
        m = (span + nu - 1) // nu
        log_m = math.ceil(math.log2(m)) if m > 1 else 0
        online_mults_worst = 2 * m - log_m - 2
        offline_mults = (2**nu - 1) * m - span
        out[f"P_logR_nu_{nu}"] = {
            "m_chunks": m,
            "rounds_logR": log_m + 2,  # +1 opening, +1 B2A
            "online_mults_worst": online_mults_worst,
            "offline_mults": offline_mults,
        }
        if nu in (2, 3, 4):
            # Theorem 2 (P^{3R, nu})
            out[f"P_3R_nu_{nu}"] = {
                "rounds": 3,
                "domain": "Prime field F_p (requires 2 to be invertible)",
                "offline_mults": (2**nu - 1) * m - span + m - 1,
                "online_mults": 2 * m,
            }
    return out


# ---------------------------------------------------------------------------
# daBit 1-bit B2A Helper (1 round, 1 bit = 0.125 B/elem online)
# ---------------------------------------------------------------------------


def b2a_dabit(z_xor_share, rB_sh, rA_sh, is_rank0: bool):
    """Convert XOR share to arithmetic share in Z_{2^64} via daBit in 1 round.

    Matches PriX's FSS daBit implementation (Escudero et al., CRYPTO 2020).
    Online cost: 1 round, 0.125 B/elem.
    """
    z = fss.reveal_packed_bits(z_xor_share ^ rB_sh)
    res = rA_sh * (jnp.int64(1) - jnp.int64(2) * z)
    return (res + z) if is_rank0 else res


# ---------------------------------------------------------------------------
# Module-Level Worker Functions for PriX Benchmarks
# ---------------------------------------------------------------------------


def _eval_onehot_baseline(x_share, lay, material):
    comm = prix.comm.get()
    r_share, m_share, blk_share = material
    c = comm.all_reduce(x_share + r_share)
    c = jnp.asarray(c, dtype=DATATYPE)
    oh, g = oc.split_material(blk_share, lay)
    e = fss.reveal_packed_bits(oc.masked_bits(c, oh, m_share, lay))
    z = oc.output_share(c, e, g, lay, comm.get_rank() == 0)
    return z


def _eval_onehot_cdf(x_share, lay: oc.LayoutV2, material):
    comm = prix.comm.get()
    r_share, m_share, blk_share = material
    c = comm.all_reduce(x_share + r_share)
    c = jnp.asarray(c, dtype=DATATYPE)
    cdf, g = oc.split_v2_material(blk_share, lay)
    e = fss.reveal_packed_bits(oc.cdf_masked_bits(c, cdf, m_share, lay))
    z = oc.cdf_output_share(c, e, g, lay, comm.get_rank() == 0)
    return z


def _eval_onehot_3r(x_share, lay: oc.LayoutV2, material, dabit):
    comm = prix.comm.get()
    r_share, m_share, blk_share = material
    c = comm.all_reduce(x_share + r_share)
    c = jnp.asarray(c, dtype=DATATYPE)
    cdf, g_packed = oc.split_v2_material(blk_share, lay)
    e = fss.reveal_packed_bits(oc.cdf_masked_bits(c, cdf, m_share, lay))
    z_xor = oc.f2_output_xor_share(c, e, g_packed, lay, comm.get_rank() == 0)
    rB_sh, rA_sh = dabit
    return b2a_dabit(z_xor, rB_sh, rA_sh, comm.get_rank() == 0)


def _eval_relu_baseline(x_share, lay, material, relu_triple):
    """3-round baseline ReLU: 2-round comparison + 1-round Beaver mul."""
    comm = prix.comm.get()
    rank = comm.get_rank()
    z = _eval_onehot_baseline(x_share, lay, material)
    pos_share = (jnp.int64(1) - z) if rank == 0 else -z
    u_s, v_s, w_s = relu_triple
    d_e = comm.all_reduce(jnp.stack([pos_share - u_s, x_share - v_s], axis=1))
    d = d_e[:, 0]
    e = d_e[:, 1]
    relu_share = w_s + d * v_s + e * u_s
    if rank == 0:
        relu_share = relu_share + d * e
    return z, relu_share


def _eval_relu_fused(x_share, lay: oc.LayoutV2, material):
    """2-round fused ReLU: zero Beaver multiplications."""
    comm = prix.comm.get()
    r_share, m_share, blk_share = material
    c = comm.all_reduce(x_share + r_share)
    c = jnp.asarray(c, dtype=DATATYPE)
    cdf, g, h = oc.split_v2_material(blk_share, lay, include_fused_relu=True)
    e = fss.reveal_packed_bits(oc.cdf_masked_bits(c, cdf, m_share, lay))
    z, relu = oc.cdf_relu_output_shares(
        c, e, g, h, r_share, lay, comm.get_rank() == 0
    )
    return z, relu


def _gen_fss_dcf_material(
    rng_common: np.random.Generator,
    num_elems: int,
    nbits_dpf: int,
    rank: int,
    early_term: bool,
    mode: str = "ltz",
):
    """Generate FSS DCF keys and B2A correlations for benchmarking."""
    lanes = fss.fss_prg_lanes()
    r_in = _rand_i64(rng_common, num_elems)
    k0_0 = fss.primitives.seed_from_raw(
        jnp.asarray(_rand_i64(rng_common, num_elems)),
        jnp.asarray(_rand_i64(rng_common, num_elems)) if lanes == 2 else None,
    )
    k1_0 = fss.primitives.seed_from_raw(
        jnp.asarray(_rand_i64(rng_common, num_elems)),
        jnp.asarray(_rand_i64(rng_common, num_elems)) if lanes == 2 else None,
    )
    neg_r_u = jax.lax.bitcast_convert_type(-jnp.asarray(r_in), jnp.uint64)
    low_mask = (
        (jnp.uint64(1) << jnp.uint64(nbits_dpf)) - jnp.uint64(1)
        if nbits_dpf < 64
        else ~jnp.uint64(0)
    )
    alpha = neg_r_u & low_mask
    msb_r = (neg_r_u >> jnp.uint64(nbits_dpf)) & jnp.uint64(1)
    cw_all = fss.comparisons.dpf_gen_jit(
        alpha, k0_0, k1_0, nbits_dpf, early_term=early_term
    )
    if hasattr(cw_all, "block_until_ready"):
        cw_all.block_until_ready()
    s_init = k0_0 if rank == 0 else k1_0

    r_rin = _rand_i64(rng_common, num_elems)
    r_in_sh = jnp.asarray(r_in - r_rin if rank == 0 else r_rin, dtype=DATATYPE)

    r_msb = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
    msb_r_sh = (
        (msb_r ^ jnp.asarray(r_msb, dtype=jnp.uint64))
        if rank == 0
        else jnp.asarray(r_msb, dtype=jnp.uint64)
    )

    if mode == "ltz":
        r_bit = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        rB_1 = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        rB_0 = r_bit ^ rB_1
        rA_1 = _rand_i64(rng_common, num_elems)
        rA_0 = r_bit - rA_1
        rA_sh = jnp.asarray(rA_0 if rank == 0 else rA_1, dtype=DATATYPE)
        rB_sh = jnp.asarray(rB_0 if rank == 0 else rB_1, dtype=DATATYPE)
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh

    elif mode == "relu":
        r_bit = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        rB_1 = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        rB_0 = r_bit ^ rB_1
        rA_1 = _rand_i64(rng_common, num_elems)
        rA_0 = r_bit - rA_1
        rA_sh = jnp.asarray(rA_0 if rank == 0 else rA_1, dtype=DATATYPE)
        rB_sh = jnp.asarray(rB_0 if rank == 0 else rB_1, dtype=DATATYPE)
        w_clear = r_bit * r_in
        r_w = _rand_i64(rng_common, num_elems)
        w_sh = jnp.asarray(w_clear - r_w if rank == 0 else r_w, dtype=DATATYPE)
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh

    elif mode == "gate3":
        r_bits = rng_common.integers(0, 2, size=(2, num_elems), dtype=np.int64)
        rB_1 = rng_common.integers(0, 2, size=(2, num_elems), dtype=np.int64)
        rB_0 = r_bits ^ rB_1
        rA_1 = _rand_i64(rng_common, (2, num_elems))
        rA_0 = r_bits - rA_1
        rA_sh = jnp.asarray(rA_0 if rank == 0 else rA_1, dtype=DATATYPE)
        rB_sh = jnp.asarray(rB_0 if rank == 0 else rB_1, dtype=DATATYPE)
        w_clear = r_bits[0] * r_in
        r_w = _rand_i64(rng_common, num_elems)
        w_sh = jnp.asarray(w_clear - r_w if rank == 0 else r_w, dtype=DATATYPE)
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh


def _eval_fss_ltz_online(
    x_share, material, party_id: int, nbits_dpf: int, early_term: bool
):
    comm = prix.comm.get()
    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh = material
    x_hat = comm.all_reduce(x_share + r_in_sh)
    b_sh = fss.comparisons.fss_msb_eval_jit(
        x_hat,
        s_init,
        cw_all,
        msb_r_sh,
        party_id,
        nbits_dpf,
        early_term=early_term,
    )
    z = fss.reveal_packed_bits(b_sh ^ rB_sh)
    return fss.comparisons._b2a_combine_jit(rA_sh, z, party_id == 0)


def _eval_fss_relu_online(
    x_share, material, party_id: int, nbits_dpf: int, early_term: bool
):
    comm = prix.comm.get()
    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh = material
    x_hat = comm.all_reduce(x_share + r_in_sh)
    b_sh = fss.comparisons.fss_msb_eval_jit(
        x_hat,
        s_init,
        cw_all,
        msb_r_sh,
        party_id,
        nbits_dpf,
        early_term=early_term,
    )
    z = fss.reveal_packed_bits(b_sh ^ rB_sh)
    ltz_sh = fss.comparisons._b2a_combine_jit(rA_sh, z, party_id == 0)
    relu_sh = fss.comparisons._drelu_mul_combine_jit(
        x_share, x_hat, rA_sh, w_sh, z
    )
    return ltz_sh, relu_sh


def _eval_fss_gate3_online(
    x_share,
    w_int: int,
    material,
    party_id: int,
    nbits_dpf: int,
    early_term: bool,
):
    comm = prix.comm.get()
    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh = material
    x_hat = comm.all_reduce(x_share + r_in_sh)
    b_pair = fss.comparisons.fss_msb_eval_3way_jit(
        x_hat,
        jnp.int64(w_int),
        s_init,
        cw_all,
        msb_r_sh,
        party_id,
        nbits_dpf,
        early_term=early_term,
    )
    z_both = fss.reveal_packed_bits(b_pair ^ rB_sh)
    ltz_sh, check_sh, neg_part_sh = fss.comparisons._ltz_abs_lt_combine_jit(
        x_share, x_hat, rA_sh, w_sh, z_both, party_id == 0
    )
    return ltz_sh, check_sh, neg_part_sh


def _eval_gate3_shared_r(
    x_share, w_int: int, lay: oc.LayoutV2, material, with_neg: bool = False
):
    comm = prix.comm.get()
    rank = comm.get_rank()
    r_share, m_3_share, blk_share = material
    c = comm.all_reduce(x_share + r_share)
    c = jnp.asarray(c, dtype=DATATYPE)
    tw = lay.total_words
    cdf_share = blk_share[:, :tw]
    blk_rest_share = blk_share[:, tw:]
    e_sh_3 = oc.cdf_ltz_abs_lt_masked_bits(c, w_int, cdf_share, m_3_share, lay)
    e_stack = fss.reveal_packed_bits(e_sh_3)
    return oc.cdf_ltz_abs_lt_output_shares(
        c,
        w_int,
        e_stack,
        blk_rest_share,
        r_share,
        lay,
        rank == 0,
        with_neg=with_neg,
    )


def _eval_gate3_stack(
    x_share,
    w_int: int,
    lay,
    material_list,
    with_neg: bool = False,
    triple=None,
):
    comm = prix.comm.get()
    rank = comm.get_rank()
    w_i64 = jnp.int64(w_int)
    w_m1 = jnp.int64(w_int - 1)
    shifts = [jnp.int64(0), -w_i64, w_m1]
    x_shifts = [x_share + s if rank == 0 else x_share for s in shifts]
    c_cat = comm.all_reduce(
        jnp.stack([x_shifts[i] + material_list[i][0] for i in range(3)], axis=1)
    )
    c_list = [c_cat[:, i] for i in range(3)]

    e_sh_list = []
    oh_list, g_list = [], []
    for i in range(3):
        oh, g = oc.split_material(material_list[i][2], lay)
        oh_list.append(oh)
        g_list.append(g)
        e_sh = oc.masked_bits(c_list[i], oh, material_list[i][1], lay)
        e_sh_list.append(e_sh)
    e_all = fss.reveal_packed_bits(jnp.concatenate(e_sh_list, axis=1))
    n_vars = lay.nvars
    e_list = [e_all[:, i * n_vars : (i + 1) * n_vars] for i in range(3)]

    z0 = oc.output_share(c_list[0], e_list[0], g_list[0], lay, rank == 0)
    z1 = oc.output_share(c_list[1], e_list[1], g_list[1], lay, rank == 0)
    z2 = oc.output_share(c_list[2], e_list[2], g_list[2], lay, rank == 0)
    check = z1 - z2

    if with_neg:
        u, v, w = triple
        d_e = comm.all_reduce(jnp.stack([z0 - u, x_share - v], axis=1))
        d, e = d_e[:, 0], d_e[:, 1]
        neg_part = w + d * v + e * u
        if rank == 0:
            neg_part = neg_part + d * e
        return z0, check, neg_part
    return z0, check


# ---------------------------------------------------------------------------
# Vectorized JIT Helpers for Malten et al. [MUV23]
# ---------------------------------------------------------------------------


@functools.partial(jax.jit, static_argnames=("nu", "nbits", "is_rank0"))
def _muv_z2_leaves(c, r_monos_stack, nu: int, nbits: int, is_rank0: bool):
    """Vectorized extraction of all m chunk predicates over Z_2."""
    span = nbits - 1
    m = (span + nu - 1) // nu
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    shifts = jnp.arange(m, dtype=jnp.uint64) * jnp.uint64(nu)
    widths = [min(nu, span - i * nu) for i in range(m)]
    masks = jnp.asarray([(1 << w) - 1 for w in widths], dtype=jnp.uint64)
    c_chunks = (c_u[:, None] >> shifts[None, :]) & masks[None, :]

    lt_tab, eq_tab = mobius_partial_tables(nu)
    lt_t = jnp.asarray(lt_tab, dtype=DATATYPE)
    eq_t = jnp.asarray(eq_tab, dtype=DATATYPE)

    lt_c = lt_t[c_chunks]
    eq_c = eq_t[c_chunks]

    lt_c_sub = lt_c[:, :, 1:] & 1
    eq_c_sub = eq_c[:, :, 1:] & 1
    r_m_sub = r_monos_stack[:, :, 1:] & 1

    lt_nodes = jnp.bitwise_xor.reduce(lt_c_sub & r_m_sub, axis=-1)
    eq_nodes = jnp.bitwise_xor.reduce(eq_c_sub & r_m_sub, axis=-1)
    if is_rank0:
        lt_nodes = lt_nodes ^ (lt_c[:, :, 0] & 1)
        eq_nodes = eq_nodes ^ (eq_c[:, :, 0] & 1)
    return lt_nodes, eq_nodes


@functools.partial(jax.jit, static_argnames=("nu", "nbits", "is_rank0"))
def _muv_arith_leaves(c, r_monos_stack, nu: int, nbits: int, is_rank0: bool):
    """Vectorized extraction of all m chunk predicates over Z_{2^64}."""
    span = nbits - 1
    m = (span + nu - 1) // nu
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    shifts = jnp.arange(m, dtype=jnp.uint64) * jnp.uint64(nu)
    widths = [min(nu, span - i * nu) for i in range(m)]
    masks = jnp.asarray([(1 << w) - 1 for w in widths], dtype=jnp.uint64)
    c_chunks = (c_u[:, None] >> shifts[None, :]) & masks[None, :]

    lt_tab, eq_tab = mobius_partial_tables(nu)
    lt_t = jnp.asarray(lt_tab, dtype=DATATYPE)
    eq_t = jnp.asarray(eq_tab, dtype=DATATYPE)

    lt_c = lt_t[c_chunks]
    eq_c = eq_t[c_chunks]

    lt_nodes = jnp.sum(lt_c[:, :, 1:] * r_monos_stack[:, :, 1:], axis=-1)
    eq_nodes = jnp.sum(eq_c[:, :, 1:] * r_monos_stack[:, :, 1:], axis=-1)
    if is_rank0:
        lt_nodes = lt_nodes + lt_c[:, :, 0]
        eq_nodes = eq_nodes + eq_c[:, :, 0]
    return lt_nodes, eq_nodes


def _eval_muv_z2_ltz(x_share, nu: int, nbits: int, material, dabit):
    """Malten et al. [MUV23] logarithmic-round comparison over Z_2."""
    comm = prix.comm.get()
    rank = comm.get_rank()
    span = nbits - 1
    m = (span + nu - 1) // nu
    r_share, r_monos_share, q_share, beaver_triples = material

    # Round 1: open c = x + r
    c = comm.all_reduce(x_share + r_share)
    c = jnp.asarray(c, dtype=DATATYPE)
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)

    # Leaf layer evaluation in one vectorized XLA kernel
    lt_nodes, eq_nodes = _muv_z2_leaves(c, r_monos_share, nu, nbits, rank == 0)
    a_nodes = [lt_nodes[:, i] for i in range(m)]
    b_nodes = [None] + [eq_nodes[:, i] for i in range(1, m)]

    # Tree reduction levels
    curr_a = a_nodes
    curr_b = b_nodes
    level = 0
    while len(curr_a) > 1:
        next_a = []
        next_b = []
        left_muls_x = []
        left_muls_y = []
        for j in range(0, len(curr_a), 2):
            if j + 1 < len(curr_a):
                al, bl = curr_a[j], curr_b[j]
                ar, br = curr_a[j + 1], curr_b[j + 1]
                left_muls_x.append(br)
                left_muls_y.append(al)
                if j > 0:
                    left_muls_x.append(br)
                    left_muls_y.append(bl)

        k_muls = len(left_muls_x)
        x_stack = jnp.stack(left_muls_x, axis=1)
        y_stack = jnp.stack(left_muls_y, axis=1)
        u_lev, v_lev, w_lev = beaver_triples[level]

        # Single round: open both masked vectors together
        xy_masked = jnp.concatenate([x_stack ^ u_lev, y_stack ^ v_lev], axis=1)
        e_xy = fss.reveal_packed_bits(xy_masked)
        e_x = e_xy[:, :k_muls]
        e_y = e_xy[:, k_muls:]

        prod_stack = w_lev ^ (e_x & v_lev) ^ (e_y & u_lev)
        if rank == 0:
            prod_stack = prod_stack ^ (e_x & e_y)

        idx = 0
        for j in range(0, len(curr_a), 2):
            if j + 1 < len(curr_a):
                ar = curr_a[j + 1]
                comb_a = ar ^ prod_stack[:, idx]
                idx += 1
                next_a.append(comb_a)
                if j == 0:
                    next_b.append(None)
                else:
                    comb_b = prod_stack[:, idx]
                    idx += 1
                    next_b.append(comb_b)
            else:
                next_a.append(curr_a[j])
                next_b.append(curr_b[j])

        curr_a = next_a
        curr_b = next_b
        level += 1

    borrow = curr_a[0]
    p = ((c_u >> jnp.uint64(span)) & jnp.uint64(1)).astype(DATATYPE)
    z_xor = borrow ^ q_share
    if rank == 0:
        z_xor = z_xor ^ p

    rB_sh, rA_sh = dabit
    return b2a_dabit(z_xor, rB_sh, rA_sh, rank == 0)


def _eval_muv_arith_ltz(x_share, nu: int, nbits: int, material):
    """Malten et al. [MUV23] logarithmic-round comparison over Z_{2^64}."""
    comm = prix.comm.get()
    rank = comm.get_rank()
    span = nbits - 1
    m = (span + nu - 1) // nu
    r_share, r_monos_share, q_share, beaver_triples, q_triple = material

    c = comm.all_reduce(x_share + r_share)
    c = jnp.asarray(c, dtype=DATATYPE)
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)

    # Leaf layer evaluation in one vectorized XLA kernel
    lt_nodes, eq_nodes = _muv_arith_leaves(
        c, r_monos_share, nu, nbits, rank == 0
    )
    a_nodes = [lt_nodes[:, i] for i in range(m)]
    b_nodes = [None] + [eq_nodes[:, i] for i in range(1, m)]

    curr_a = a_nodes
    curr_b = b_nodes
    level = 0
    while len(curr_a) > 1:
        next_a = []
        next_b = []
        left_muls_x = []
        left_muls_y = []
        for j in range(0, len(curr_a), 2):
            if j + 1 < len(curr_a):
                al, bl = curr_a[j], curr_b[j]
                ar, br = curr_a[j + 1], curr_b[j + 1]
                left_muls_x.append(br)
                left_muls_y.append(al)
                if j > 0:
                    left_muls_x.append(br)
                    left_muls_y.append(bl)

        k_muls = len(left_muls_x)
        x_stack = jnp.stack(left_muls_x, axis=1)
        y_stack = jnp.stack(left_muls_y, axis=1)
        a_lev, b_lev, c_lev = beaver_triples[level]

        d_e = comm.all_reduce(
            jnp.concatenate([x_stack - a_lev, y_stack - b_lev], axis=1)
        )
        d = d_e[:, :k_muls]
        e = d_e[:, k_muls:]

        prod_stack = c_lev + d * b_lev + e * a_lev
        if rank == 0:
            prod_stack = prod_stack + d * e

        idx = 0
        for j in range(0, len(curr_a), 2):
            if j + 1 < len(curr_a):
                ar = curr_a[j + 1]
                comb_a = ar + prod_stack[:, idx]
                idx += 1
                next_a.append(comb_a)
                if j == 0:
                    next_b.append(None)
                else:
                    comb_b = prod_stack[:, idx]
                    idx += 1
                    next_b.append(comb_b)
            else:
                next_a.append(curr_a[j])
                next_b.append(curr_b[j])

        curr_a = next_a
        curr_b = next_b
        level += 1

    borrow = curr_a[0]
    # Evaluate q XOR B in Z_{2^64} via 1 Beaver multiplication
    a_q, b_q, c_q = q_triple
    d_q = comm.all_reduce(jnp.stack([q_share - a_q, borrow - b_q], axis=1))
    d = d_q[:, 0]
    e = d_q[:, 1]
    qb = c_q + d * b_q + e * a_q
    if rank == 0:
        qb = qb + d * e

    q_xor_b = q_share + borrow - 2 * qb
    p = ((c_u >> jnp.uint64(span)) & jnp.uint64(1)).astype(DATATYPE)
    z = (1 - 2 * p) * q_xor_b
    if rank == 0:
        z = z + p
    return z


# ---------------------------------------------------------------------------
# Benchmark Runner Inside Party Process
# ---------------------------------------------------------------------------


def _party_benchmark_worker(
    variant_name: str, num_elems: int, repeats: int, is_simulated: bool
):
    """Worker executing one benchmark variant inside a 2PC session."""
    comm = prix.comm.get()
    rank = comm.get_rank()

    rng_common = np.random.default_rng(12345)

    nbits_domain = (
        64
        if variant_name
        in ("onehot_opt_64", "fss_ltz_full_64", "fss_ltz_64", "gmw_spk_64")
        else 48
    )
    if variant_name.startswith("e2e_"):
        lim = 1 << 30
    elif "gate3" in variant_name:
        lim = (1 << (nbits_domain - 2)) - (8 << 16)
    else:
        lim = 1 << (nbits_domain - 2)

    edge_vals = np.array(
        [
            0,
            1,
            -1,
            255,
            256,
            -256,
            511,
            512,
            513,
            -511,
            -512,
            -513,
            1023,
            1024,
            1025,
            -1023,
            -1024,
            -1025,
            65536,
            -65536,
            lim - 1,
            -(lim - 1),
        ],
        dtype=np.int64,
    )
    x_clear = rng_common.integers(-lim, lim, size=num_elems, dtype=np.int64)
    x_clear[: len(edge_vals)] = edge_vals

    # Common random masks with full 64-bit entropy
    r_clear = _rand_i64(rng_common, num_elems)
    r_x = _rand_i64(rng_common, num_elems)
    r_r = _rand_i64(rng_common, num_elems)
    x_s = jnp.asarray(x_clear - r_x if rank == 0 else r_x, dtype=DATATYPE)
    r_s = jnp.asarray(r_clear - r_r if rank == 0 else r_r, dtype=DATATYPE)

    nbits = (
        64
        if variant_name
        in ("onehot_opt_64", "fss_ltz_full_64", "fss_ltz_64", "gmw_spk_64")
        else 48
    )
    span = nbits - 1

    # Pre-generate correlations OUTSIDE the timed loop
    t_deal_start = time.perf_counter()
    material = None
    dabit = None
    lay = None
    relu_triple = None

    if variant_name == "onehot_48_k8":
        lay = oc.layout("ltz", 48, 8)
        m_clear = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        r_m = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        m_s = jnp.asarray(m_clear ^ r_m if rank == 0 else r_m, dtype=DATATYPE)
        blk_clear = oc.dealer_material(
            jnp.asarray(r_clear), jnp.asarray(m_clear), lay
        )
        r_blk = _rand_i64(rng_common, blk_clear.shape)
        blk_p0 = oc.combine_shares(blk_clear, jnp.asarray(r_blk), lay, True)
        blk_s = blk_p0 if rank == 0 else jnp.asarray(r_blk)
        material = (r_s, m_s, blk_s)
        preproc_bytes = oc.preproc_bits(lay, 1) // 8

    elif variant_name in ("onehot_cdf_48_k8", "onehot_opt_48", "onehot_opt_64"):
        nbits_lay = 64 if variant_name == "onehot_opt_64" else 48
        max_chunk = 8 if variant_name == "onehot_cdf_48_k8" else 10
        lay = oc.balanced_layout("ltz", nbits_lay, max_chunk=max_chunk)
        m_clear = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        r_m = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        m_s = jnp.asarray(m_clear ^ r_m if rank == 0 else r_m, dtype=DATATYPE)
        blk_clear = oc.cdf_dealer_material(
            jnp.asarray(r_clear), jnp.asarray(m_clear), lay
        )
        r_blk = _rand_i64(rng_common, blk_clear.shape)
        blk_p0 = oc.combine_v2_shares(blk_clear, jnp.asarray(r_blk), lay)
        blk_s = blk_p0 if rank == 0 else jnp.asarray(r_blk)
        material = (r_s, m_s, blk_s)
        preproc_bytes = oc.v2_preproc_bits(lay, 1) // 8

    elif variant_name == "onehot_3r_48":
        lay = oc.balanced_layout("ltz", 48, max_chunk=10, f2_monos=True)
        m_clear = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        r_m = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        m_s = jnp.asarray(m_clear ^ r_m if rank == 0 else r_m, dtype=DATATYPE)
        blk_clear = oc.cdf_dealer_material(
            jnp.asarray(r_clear), jnp.asarray(m_clear), lay
        )
        r_blk = _rand_i64(rng_common, blk_clear.shape)
        blk_p0 = oc.combine_v2_shares(blk_clear, jnp.asarray(r_blk), lay)
        blk_s = blk_p0 if rank == 0 else jnp.asarray(r_blk)
        material = (r_s, m_s, blk_s)

        # daBit correlation
        dabit_clear = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        rB_1 = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        rB_0 = dabit_clear ^ rB_1
        rA_1 = _rand_i64(rng_common, num_elems)
        rA_0 = dabit_clear - rA_1
        dabit = (
            jnp.asarray(rB_0 if rank == 0 else rB_1, dtype=DATATYPE),
            jnp.asarray(rA_0 if rank == 0 else rA_1, dtype=DATATYPE),
        )
        preproc_bytes = (oc.v2_preproc_bits(lay, 1) // 8) + 8.125

    elif variant_name == "relu_baseline_48":
        lay = oc.layout("ltz", 48, 8)
        m_clear = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        r_m = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        m_s = jnp.asarray(m_clear ^ r_m if rank == 0 else r_m, dtype=DATATYPE)
        blk_clear = oc.dealer_material(
            jnp.asarray(r_clear), jnp.asarray(m_clear), lay
        )
        r_blk = _rand_i64(rng_common, blk_clear.shape)
        blk_p0 = oc.combine_shares(blk_clear, jnp.asarray(r_blk), lay, True)
        blk_s = blk_p0 if rank == 0 else jnp.asarray(r_blk)
        material = (r_s, m_s, blk_s)

        # 1 Beaver multiplication triple for pos * x
        u_rel = _rand_i64(rng_common, num_elems)
        v_rel = _rand_i64(rng_common, num_elems)
        w_rel = u_rel * v_rel
        r_u_rel = _rand_i64(rng_common, num_elems)
        r_v_rel = _rand_i64(rng_common, num_elems)
        r_w_rel = _rand_i64(rng_common, num_elems)
        relu_triple = (
            jnp.asarray(
                u_rel - r_u_rel if rank == 0 else r_u_rel, dtype=DATATYPE
            ),
            jnp.asarray(
                v_rel - r_v_rel if rank == 0 else r_v_rel, dtype=DATATYPE
            ),
            jnp.asarray(
                w_rel - r_w_rel if rank == 0 else r_w_rel, dtype=DATATYPE
            ),
        )
        preproc_bytes = (oc.preproc_bits(lay, 1) // 8) + 24

    elif variant_name == "relu_fused_v2":
        lay = oc.balanced_layout("ltz", 48, max_chunk=10)
        m_clear = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        r_m = rng_common.integers(
            0, 1 << lay.nvars, size=num_elems, dtype=np.int64
        )
        m_s = jnp.asarray(m_clear ^ r_m if rank == 0 else r_m, dtype=DATATYPE)
        blk_clear = oc.cdf_dealer_material(
            jnp.asarray(r_clear),
            jnp.asarray(m_clear),
            lay,
            include_fused_relu=True,
        )
        r_blk = _rand_i64(rng_common, blk_clear.shape)
        blk_p0 = oc.combine_v2_shares(
            blk_clear, jnp.asarray(r_blk), lay, include_fused_relu=True
        )
        blk_s = blk_p0 if rank == 0 else jnp.asarray(r_blk)
        material = (r_s, m_s, blk_s)
        preproc_bytes = oc.v2_preproc_bits(lay, 1, include_fused_relu=True) // 8

    elif variant_name.startswith("muv_z2_v"):
        nu = int(variant_name.split("_v")[1])
        m = (span + nu - 1) // nu
        r_u = r_clear.astype(np.uint64)
        q_clear = ((r_u >> np.uint64(span)) & np.uint64(1)).astype(np.int64)
        r_q = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        q_s = jnp.asarray(q_clear ^ r_q if rank == 0 else r_q, dtype=DATATYPE)

        monos_all = np.zeros((num_elems, m, 1 << nu), dtype=np.int64)
        preproc_bits = 64 + 1  # r and q
        for i in range(m):
            lo = i * nu
            w = min(nu, span - lo)
            r_c = (r_u >> np.uint64(lo)) & np.uint64((1 << w) - 1)
            monos_c = np.array(
                [
                    ((r_c & np.uint64(s)) == np.uint64(s)).astype(np.int64)
                    for s in range(1 << w)
                ]
            ).T
            monos_c[:, 0] = 0
            monos_all[:, i, : 1 << w] = monos_c
            preproc_bits += (1 << w) - 1

        r_mask = rng_common.integers(
            0, 2, size=(num_elems, m, 1 << nu), dtype=np.int64
        )
        r_mask[:, :, 0] = 0
        r_monos_share = monos_all ^ r_mask if rank == 0 else r_mask
        r_monos_s = jnp.asarray(r_monos_share, dtype=DATATYPE)

        # Tree Beaver triples
        triples = []
        curr_len = m
        total_muls = 0
        while curr_len > 1:
            pairs = curr_len // 2
            k_muls = 2 * pairs - 1
            total_muls += k_muls
            u = rng_common.integers(
                0, 2, size=(num_elems, k_muls), dtype=np.int64
            )
            v = rng_common.integers(
                0, 2, size=(num_elems, k_muls), dtype=np.int64
            )
            w = u & v
            r_u_rand = rng_common.integers(0, 2, size=u.shape, dtype=np.int64)
            r_v_rand = rng_common.integers(0, 2, size=v.shape, dtype=np.int64)
            r_w_rand = rng_common.integers(0, 2, size=w.shape, dtype=np.int64)
            u_s = u ^ r_u_rand if rank == 0 else r_u_rand
            v_s = v ^ r_v_rand if rank == 0 else r_v_rand
            w_s = w ^ r_w_rand if rank == 0 else r_w_rand
            triples.append(
                (
                    jnp.asarray(u_s, dtype=DATATYPE),
                    jnp.asarray(v_s, dtype=DATATYPE),
                    jnp.asarray(w_s, dtype=DATATYPE),
                )
            )
            curr_len = (curr_len + 1) // 2

        preproc_bits += 3 * total_muls + 65  # triples + daBit
        preproc_bytes = preproc_bits / 8.0

        dabit_clear = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        rB_1 = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        rB_0 = dabit_clear ^ rB_1
        rA_1 = _rand_i64(rng_common, num_elems)
        rA_0 = dabit_clear - rA_1
        dabit = (
            jnp.asarray(rB_0 if rank == 0 else rB_1, dtype=DATATYPE),
            jnp.asarray(rA_0 if rank == 0 else rA_1, dtype=DATATYPE),
        )
        material = (r_s, r_monos_s, q_s, triples)

    elif variant_name.startswith("muv_arith_v"):
        nu = int(variant_name.split("_v")[1])
        m = (span + nu - 1) // nu
        r_u = r_clear.astype(np.uint64)
        q_clear = ((r_u >> np.uint64(span)) & np.uint64(1)).astype(np.int64)
        r_q = _rand_i64(rng_common, num_elems)
        q_s = jnp.asarray(q_clear - r_q if rank == 0 else r_q, dtype=DATATYPE)

        monos_all = np.zeros((num_elems, m, 1 << nu), dtype=np.int64)
        mono_words = 2  # r and q
        for i in range(m):
            lo = i * nu
            w = min(nu, span - lo)
            r_c = (r_u >> np.uint64(lo)) & np.uint64((1 << w) - 1)
            monos_c = np.array(
                [
                    ((r_c & np.uint64(s)) == np.uint64(s)).astype(np.int64)
                    for s in range(1 << w)
                ]
            ).T
            monos_c[:, 0] = 0
            monos_all[:, i, : 1 << w] = monos_c
            mono_words += (1 << w) - 1

        r_mask = _rand_i64(rng_common, (num_elems, m, 1 << nu))
        r_mask[:, :, 0] = 0
        r_monos_share = monos_all - r_mask if rank == 0 else r_mask
        r_monos_s = jnp.asarray(r_monos_share, dtype=DATATYPE)

        triples = []
        curr_len = m
        total_muls = 0
        while curr_len > 1:
            pairs = curr_len // 2
            k_muls = 2 * pairs - 1
            total_muls += k_muls
            u = _rand_i64(rng_common, (num_elems, k_muls))
            v = _rand_i64(rng_common, (num_elems, k_muls))
            w = u * v
            r_u_rand = _rand_i64(rng_common, u.shape)
            r_v_rand = _rand_i64(rng_common, v.shape)
            r_w_rand = _rand_i64(rng_common, w.shape)
            u_s = u - r_u_rand if rank == 0 else r_u_rand
            v_s = v - r_v_rand if rank == 0 else r_v_rand
            w_s = w - r_w_rand if rank == 0 else r_w_rand
            triples.append(
                (
                    jnp.asarray(u_s, dtype=DATATYPE),
                    jnp.asarray(v_s, dtype=DATATYPE),
                    jnp.asarray(w_s, dtype=DATATYPE),
                )
            )
            curr_len = (curr_len + 1) // 2

        # 1 Beaver triple for qB
        u_q = rng_common.integers(0, 2, size=num_elems, dtype=np.int64)
        v_q = _rand_i64(rng_common, num_elems)
        w_q = u_q * v_q
        r_uq = _rand_i64(rng_common, num_elems)
        r_vq = _rand_i64(rng_common, num_elems)
        r_wq = _rand_i64(rng_common, num_elems)
        q_triple = (
            jnp.asarray(u_q - r_uq if rank == 0 else r_uq, dtype=DATATYPE),
            jnp.asarray(v_q - r_vq if rank == 0 else r_vq, dtype=DATATYPE),
            jnp.asarray(w_q - r_wq if rank == 0 else r_wq, dtype=DATATYPE),
        )
        preproc_bytes = 8 * (mono_words + 3 * (total_muls + 1))
        material = (r_s, r_monos_s, q_s, triples, q_triple)

    elif variant_name == "gmw_spk_64":
        arr = Array.from_shares(x_s, precision=0)
        preproc_bytes = 168  # 8 rounds GMW SPK A2B/B2A

    elif variant_name in (
        "fss_ltz_full_48",
        "fss_ltz_48",
        "fss_ltz_full_64",
        "fss_ltz_64",
    ):
        bits = 64 if "64" in variant_name else 48
        early = "full" not in variant_name
        cw_levels = fss.dpf_cw_levels(bits - 1, early_term=early)
        preproc_bytes = 16.0 + 16.0 * cw_levels + 0.25
        material = _gen_fss_dcf_material(
            rng_common, num_elems, bits - 1, rank, early, mode="ltz"
        )

    elif variant_name in ("fss_relu_full_48", "fss_relu_48"):
        early = "full" not in variant_name
        cw_levels = fss.dpf_cw_levels(47, early_term=early)
        preproc_bytes = 16.0 + 16.0 * cw_levels + 8.25
        material = _gen_fss_dcf_material(
            rng_common, num_elems, 47, rank, early, mode="relu"
        )

    elif variant_name in ("fss_gate3_full_48", "fss_gate3_48"):
        early = "full" not in variant_name
        cw_levels = fss.dpf_cw_levels(47, early_term=early)
        preproc_bytes = 16.0 + 16.0 * cw_levels + 16.375
        material = _gen_fss_dcf_material(
            rng_common, num_elems, 47, rank, early, mode="gate3"
        )

    elif variant_name in ("gate3_shared_r_48", "gate3_shared_r_neg_48"):
        with_neg = variant_name == "gate3_shared_r_neg_48"
        lay = oc.balanced_layout("ltz", 48, max_chunk=10)
        m_clear = rng_common.integers(
            0, 1 << lay.nvars, size=(num_elems, 3), dtype=np.int64
        )
        r_m = rng_common.integers(
            0, 1 << lay.nvars, size=(num_elems, 3), dtype=np.int64
        )
        m_s = jnp.asarray(m_clear ^ r_m if rank == 0 else r_m, dtype=DATATYPE)
        blk_clear = oc.cdf_ltz_abs_lt_dealer_material(
            jnp.asarray(r_clear), jnp.asarray(m_clear), lay, with_neg=with_neg
        )
        r_blk = _rand_i64(rng_common, blk_clear.shape)
        blk_p0 = oc.combine_v2_shares(blk_clear, jnp.asarray(r_blk), lay)
        blk_s = blk_p0 if rank == 0 else jnp.asarray(r_blk)
        material = (r_s, m_s, blk_s)
        preproc_bytes = (
            oc.v2_ltz_abs_lt_preproc_bits(lay, 1, with_neg=with_neg) // 8
        )

    elif variant_name in ("gate3_stack_48", "gate3_stack_neg_48"):
        with_neg = variant_name == "gate3_stack_neg_48"
        lay = oc.layout("ltz", 48, 8)
        mat_list = []
        for _ in range(3):
            r_c = _rand_i64(rng_common, num_elems)
            m_c = rng_common.integers(
                0, 1 << lay.nvars, size=num_elems, dtype=np.int64
            )
            r_rc = _rand_i64(rng_common, num_elems)
            r_mc = rng_common.integers(
                0, 1 << lay.nvars, size=num_elems, dtype=np.int64
            )
            r_sc = jnp.asarray(
                r_c - r_rc if rank == 0 else r_rc, dtype=DATATYPE
            )
            m_sc = jnp.asarray(
                m_c ^ r_mc if rank == 0 else r_mc, dtype=DATATYPE
            )
            blk_c = oc.dealer_material(jnp.asarray(r_c), jnp.asarray(m_c), lay)
            r_blkc = _rand_i64(rng_common, blk_c.shape)
            blk_p0 = oc.combine_shares(blk_c, jnp.asarray(r_blkc), lay, True)
            mat_list.append(
                (r_sc, m_sc, blk_p0 if rank == 0 else jnp.asarray(r_blkc))
            )
        material = mat_list
        if with_neg:
            u_rel = _rand_i64(rng_common, num_elems)
            v_rel = _rand_i64(rng_common, num_elems)
            w_rel = u_rel * v_rel
            r_u_rel = _rand_i64(rng_common, num_elems)
            r_v_rel = _rand_i64(rng_common, num_elems)
            r_w_rel = _rand_i64(rng_common, num_elems)
            relu_triple = (
                jnp.asarray(
                    u_rel - r_u_rel if rank == 0 else r_u_rel, dtype=DATATYPE
                ),
                jnp.asarray(
                    v_rel - r_v_rel if rank == 0 else r_v_rel, dtype=DATATYPE
                ),
                jnp.asarray(
                    w_rel - r_w_rel if rank == 0 else r_w_rel, dtype=DATATYPE
                ),
            )
        preproc_bytes = 3 * (oc.preproc_bits(lay, 1) // 8) + (
            24 if with_neg else 0
        )

    elif variant_name in (
        "e2e_default_ltz",
        "e2e_default_relu",
        "e2e_default_gate3",
        "e2e_fss_ltz",
        "e2e_fss_relu",
        "e2e_fss_gate3",
    ):
        if variant_name == "e2e_default_ltz":
            preproc_bytes = 840.0
        elif variant_name == "e2e_default_relu":
            preproc_bytes = 1216.0
        elif variant_name == "e2e_default_gate3":
            preproc_bytes = 2000.0
        elif variant_name == "e2e_fss_ltz":
            preproc_bytes = 672.25
        elif variant_name == "e2e_fss_relu":
            preproc_bytes = 680.25
        else:
            preproc_bytes = 688.375

    else:
        preproc_bytes = 1000

    dealer_gen_ms = (time.perf_counter() - t_deal_start) * 1000.0

    # Warmup and mandatory correctness check
    comm.reset_communication_stats()
    comm.set_verbosity(True)

    gate_w_int = 4 << 16
    warm_relu = None
    warm_check = None
    warm_neg = None

    if variant_name == "onehot_48_k8":
        warm_res = _eval_onehot_baseline(x_s, lay, material)
    elif variant_name in ("onehot_opt_48", "onehot_cdf_48_k8", "onehot_opt_64"):
        warm_res = _eval_onehot_cdf(x_s, lay, material)
    elif variant_name == "onehot_3r_48":
        warm_res = _eval_onehot_3r(x_s, lay, material, dabit)
    elif variant_name == "relu_baseline_48":
        warm_res, warm_relu = _eval_relu_baseline(
            x_s, lay, material, relu_triple
        )
    elif variant_name == "relu_fused_v2":
        warm_res, warm_relu = _eval_relu_fused(x_s, lay, material)
    elif variant_name.startswith("muv_z2_v"):
        warm_res = _eval_muv_z2_ltz(x_s, nu, nbits, material, dabit)
    elif variant_name.startswith("muv_arith_v"):
        warm_res = _eval_muv_arith_ltz(x_s, nu, nbits, material)
    elif variant_name == "gmw_spk_64":
        arr = Array.from_shares(x_s, precision=0)
        warm_res = arr._ltz().share
    elif variant_name in (
        "fss_ltz_full_48",
        "fss_ltz_48",
        "fss_ltz_full_64",
        "fss_ltz_64",
    ):
        bits = 63 if "64" in variant_name else 47
        early = "full" not in variant_name
        warm_res = _eval_fss_ltz_online(x_s, material, rank, bits, early)
    elif variant_name in ("fss_relu_full_48", "fss_relu_48"):
        early = "full" not in variant_name
        warm_res, warm_relu = _eval_fss_relu_online(
            x_s, material, rank, 47, early
        )
    elif variant_name in ("fss_gate3_full_48", "fss_gate3_48"):
        early = "full" not in variant_name
        warm_res, warm_check, warm_neg = _eval_fss_gate3_online(
            x_s, gate_w_int, material, rank, 47, early
        )
    elif variant_name == "gate3_shared_r_48":
        warm_res, warm_check = _eval_gate3_shared_r(
            x_s, gate_w_int, lay, material, with_neg=False
        )
    elif variant_name == "gate3_shared_r_neg_48":
        warm_res, warm_check, warm_neg = _eval_gate3_shared_r(
            x_s, gate_w_int, lay, material, with_neg=True
        )
    elif variant_name == "gate3_stack_48":
        warm_res, warm_check = _eval_gate3_stack(
            x_s, gate_w_int, lay, material, with_neg=False
        )
    elif variant_name == "gate3_stack_neg_48":
        warm_res, warm_check, warm_neg = _eval_gate3_stack(
            x_s, gate_w_int, lay, material, with_neg=True, triple=relu_triple
        )
    elif variant_name in ("e2e_default_ltz", "e2e_fss_ltz"):
        arr = Array.from_shares(x_s, precision=16)
        warm_res = arr._ltz().share
    elif variant_name in ("e2e_default_relu", "e2e_fss_relu"):
        arr = Array.from_shares(x_s, precision=16)
        warm_relu = arr.relu().share
        warm_res = None
    elif variant_name in ("e2e_default_gate3", "e2e_fss_gate3"):
        arr = Array.from_shares(x_s, precision=16)
        from prix.approximations.activations import _ltz_and_abs_lt

        ltz_arr, check_arr, neg_arr = _ltz_and_abs_lt(
            arr, 4.0, return_neg_part=True
        )
        warm_res = ltz_arr.share
        warm_check = check_arr.share
        warm_neg = neg_arr.share

    if warm_res is not None and hasattr(warm_res, "block_until_ready"):
        warm_res.block_until_ready()
    if warm_relu is not None and hasattr(warm_relu, "block_until_ready"):
        warm_relu.block_until_ready()
    if warm_check is not None and hasattr(warm_check, "block_until_ready"):
        warm_check.block_until_ready()
    if warm_neg is not None and hasattr(warm_neg, "block_until_ready"):
        warm_neg.block_until_ready()

    online_rounds = comm.comm_rounds
    online_bytes = comm.comm_bytes
    comm.set_verbosity(False)

    # Correctness check on ALL elements
    if warm_res is not None:
        reconstructed = np.asarray(comm.all_reduce(warm_res))
        expected = (x_clear < 0).astype(np.int64)
        np.testing.assert_array_equal(
            reconstructed,
            expected,
            err_msg=f"{variant_name} correctness failed",
        )
    if warm_relu is not None:
        rec_relu = np.asarray(comm.all_reduce(warm_relu))
        exp_relu = np.maximum(0, x_clear)
        np.testing.assert_array_equal(
            rec_relu,
            exp_relu,
            err_msg=f"{variant_name} relu correctness failed",
        )
    if warm_check is not None:
        rec_check = np.asarray(comm.all_reduce(warm_check))
        exp_check = (np.abs(x_clear) < gate_w_int).astype(np.int64)
        np.testing.assert_array_equal(
            rec_check,
            exp_check,
            err_msg=f"{variant_name} check correctness failed",
        )
    if warm_neg is not None:
        rec_neg = np.asarray(comm.all_reduce(warm_neg))
        exp_neg = np.where(x_clear < 0, x_clear, 0).astype(np.int64)
        np.testing.assert_array_equal(
            rec_neg,
            exp_neg,
            err_msg=f"{variant_name} neg correctness failed",
        )

    # Timed runs
    durations = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res_extra = None
        if variant_name == "onehot_48_k8":
            res = _eval_onehot_baseline(x_s, lay, material)
        elif variant_name in (
            "onehot_opt_48",
            "onehot_cdf_48_k8",
            "onehot_opt_64",
        ):
            res = _eval_onehot_cdf(x_s, lay, material)
        elif variant_name == "onehot_3r_48":
            res = _eval_onehot_3r(x_s, lay, material, dabit)
        elif variant_name == "relu_baseline_48":
            res, res_relu = _eval_relu_baseline(x_s, lay, material, relu_triple)
            res_extra = [res_relu]
        elif variant_name == "relu_fused_v2":
            res, res_relu = _eval_relu_fused(x_s, lay, material)
            res_extra = [res_relu]
        elif variant_name.startswith("muv_z2_v"):
            res = _eval_muv_z2_ltz(x_s, nu, nbits, material, dabit)
        elif variant_name.startswith("muv_arith_v"):
            res = _eval_muv_arith_ltz(x_s, nu, nbits, material)
        elif variant_name == "gmw_spk_64":
            arr = Array.from_shares(x_s, precision=0)
            res = arr._ltz().share
        elif variant_name in (
            "fss_ltz_full_48",
            "fss_ltz_48",
            "fss_ltz_full_64",
            "fss_ltz_64",
        ):
            bits = 63 if "64" in variant_name else 47
            early = "full" not in variant_name
            res = _eval_fss_ltz_online(x_s, material, rank, bits, early)
        elif variant_name in ("fss_relu_full_48", "fss_relu_48"):
            early = "full" not in variant_name
            res, res_relu = _eval_fss_relu_online(
                x_s, material, rank, 47, early
            )
            res_extra = [res_relu]
        elif variant_name in ("fss_gate3_full_48", "fss_gate3_48"):
            early = "full" not in variant_name
            res, res_check, res_neg = _eval_fss_gate3_online(
                x_s, gate_w_int, material, rank, 47, early
            )
            res_extra = [res_check, res_neg]
        elif variant_name == "gate3_shared_r_48":
            res, res_check = _eval_gate3_shared_r(
                x_s, gate_w_int, lay, material, with_neg=False
            )
            res_extra = [res_check]
        elif variant_name == "gate3_shared_r_neg_48":
            res, res_check, res_neg = _eval_gate3_shared_r(
                x_s, gate_w_int, lay, material, with_neg=True
            )
            res_extra = [res_check, res_neg]
        elif variant_name == "gate3_stack_48":
            res, res_check = _eval_gate3_stack(
                x_s, gate_w_int, lay, material, with_neg=False
            )
            res_extra = [res_check]
        elif variant_name == "gate3_stack_neg_48":
            res, res_check, res_neg = _eval_gate3_stack(
                x_s,
                gate_w_int,
                lay,
                material,
                with_neg=True,
                triple=relu_triple,
            )
            res_extra = [res_check, res_neg]
        elif variant_name in ("e2e_default_ltz", "e2e_fss_ltz"):
            arr = Array.from_shares(x_s, precision=16)
            res = arr._ltz().share
        elif variant_name in ("e2e_default_relu", "e2e_fss_relu"):
            arr = Array.from_shares(x_s, precision=16)
            res = arr.relu().share
        elif variant_name in ("e2e_default_gate3", "e2e_fss_gate3"):
            arr = Array.from_shares(x_s, precision=16)
            from prix.approximations.activations import _ltz_and_abs_lt

            ltz_arr, check_arr, neg_arr = _ltz_and_abs_lt(
                arr, 4.0, return_neg_part=True
            )
            res = ltz_arr.share
            res_extra = [check_arr.share, neg_arr.share]
        if hasattr(res, "block_until_ready"):
            res.block_until_ready()
        if res_extra:
            for extra in res_extra:
                if hasattr(extra, "block_until_ready"):
                    extra.block_until_ready()
        t1 = time.perf_counter()
        durations.append((t1 - t0) * 1000.0)

    median_ms = float(np.median(durations))
    iqr_ms = float(np.percentile(durations, 75) - np.percentile(durations, 25))
    us_per_elem = (median_ms * 1000.0) / num_elems
    bytes_per_elem = float(online_bytes) / num_elems

    env = p.variant_env({"variant": variant_name})
    return {
        "variant": variant_name,
        "num_elems": num_elems,
        "median_ms": median_ms,
        "iqr_ms": iqr_ms,
        "us_per_elem": us_per_elem,
        "online_rounds": online_rounds,
        "online_bytes_per_elem": bytes_per_elem,
        "preproc_bytes_per_elem": float(preproc_bytes),
        "dealer_gen_ms": dealer_gen_ms,
        "env": env,
    }


# ---------------------------------------------------------------------------
# CLI Argument Parser & Main Runner
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    """Parse command-line arguments for the comparison benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark comparison protocols in PriX"
    )
    parser.add_argument(
        "--variants",
        type=str,
        default=(
            "onehot_48_k8,onehot_cdf_48_k8,onehot_opt_48,onehot_opt_64,"
            "onehot_3r_48,muv_z2_v1,muv_z2_v2,muv_z2_v4,muv_z2_v8,"
            "muv_arith_v1,muv_arith_v2,muv_arith_v4,gmw_spk_64,"
            "fss_ltz_full_48,fss_ltz_48,fss_ltz_full_64,fss_ltz_64,"
            "relu_baseline_48,relu_fused_v2,fss_relu_full_48,fss_relu_48,"
            "gate3_stack_48,gate3_stack_neg_48,gate3_shared_r_48,"
            "gate3_shared_r_neg_48,fss_gate3_full_48,fss_gate3_48"
        ),
        help="Comma-separated list of variants to benchmark",
    )
    parser.add_argument(
        "--num-elems",
        type=int,
        default=65536,
        help="Number of elements per batch (default: 65536)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="Number of timed iterations (default: 7)",
    )
    parser.add_argument(
        "--real-dealer",
        action="store_true",
        help="Run with real TTP dealer instead of simulated dealer",
    )
    parser.add_argument(
        "--max-load",
        type=float,
        default=2.0,
        help="Maximum 1-min load average (default: 2.0)",
    )
    parser.add_argument(
        "--ignore-load",
        action="store_true",
        help="Ignore high load average warnings",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="/tmp/benchmark_comparisons.json",
        help="Path to save output JSON",
    )
    parser.add_argument(
        "--print-md",
        action="store_true",
        help="Print Markdown summary table to stdout",
    )
    parser.add_argument(
        "--print-latex",
        action="store_true",
        help="Print LaTeX tabular block to stdout",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Run benchmark suite across specified variants and write JSON output."""
    args = parse_args(argv)
    p.check_load(
        max_load=args.max_load,
        ignore=args.ignore_load,
        what="comparison benchmark",
    )

    old_env = os.environ.get("PRIX_SIMULATED_DEALER")
    old_prov = prix.cfg.mpc.get("provider", "TTP")
    old_sim = prix.cfg.mpc.get("simulated_dealer", False)
    try:
        base_overrides = {}
        is_simulated = not args.real_dealer
        if is_simulated:
            base_overrides.update(p.use_simulated_dealer(True))
        else:
            base_overrides["mpc.provider"] = "TTP"

        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
        results = {}

        for var in variants:
            variant_overrides = dict(base_overrides)
            if var == "gmw_spk_64":
                variant_overrides["mpc.cmp"] = "gmw"
                variant_overrides["mpc.protocol"] = "beaver"
            elif (
                var in ("fss_ltz_48", "fss_ltz_64")
                or var.startswith("fss_")
                or var.startswith("e2e_fss_")
            ):
                variant_overrides["mpc.protocol"] = "fss"
                variant_overrides["mpc.fss_bits"] = (
                    64 if (var.endswith("_64") or var == "fss_ltz_64") else 48
                )
            elif var.startswith("e2e_default_"):
                variant_overrides["mpc.cmp"] = "onehot"
                variant_overrides["mpc.protocol"] = "beaver"
                variant_overrides["mpc.cmp_bits"] = 48
                variant_overrides["mpc.cmp_chunk_bits"] = 0
            else:
                variant_overrides["mpc.cmp"] = "onehot"
                variant_overrides["mpc.protocol"] = "beaver"

            with prix.cfg.temp_override(variant_overrides):
                res_list = prix.run(
                    _party_benchmark_worker,
                    var,
                    args.num_elems,
                    args.repeats,
                    is_simulated,
                    world_size=2,
                )
            r0 = res_list[0] if isinstance(res_list, list) else res_list
            results[var] = r0

        p.assert_consistent(
            [(k, v["env"]) for k, v in results.items()], "comparison benchmark"
        )

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

        if args.print_md:
            hdr = (
                "\n| Protocol / Variant | Rounds | Online B/elem | "
                "Dealer B/elem | Latency (µs/elem) |"
            )
            print(hdr)
            print("|---|:---:|:---:|:---:|:---:|")
            for k, v in results.items():
                b_elem = v["online_bytes_per_elem"]
                d_elem = v["preproc_bytes_per_elem"]
                us = v["us_per_elem"]
                rnds = v["online_rounds"]
                print(
                    f"| `{k}` | {rnds} | {b_elem:.2f} B | "
                    f"{d_elem:.1f} B | {us:.3f} µs |"
                )

        if args.print_latex:
            print("\n% LaTeX tabular rows:")
            for k, v in results.items():
                b_elem = v["online_bytes_per_elem"]
                d_elem = v["preproc_bytes_per_elem"]
                us = v["us_per_elem"]
                rnds = v["online_rounds"]
                print(
                    f"\\texttt{{{k}}} & {rnds} & {b_elem:.2f}\\,B & "
                    f"{d_elem:.1f}\\,B & {us:.2f}\\,\\mu\\text{{s}} \\\\"
                )

        return results
    finally:
        if old_env is None:
            os.environ.pop("PRIX_SIMULATED_DEALER", None)
        else:
            os.environ["PRIX_SIMULATED_DEALER"] = old_env
        prix.cfg.mpc.provider = old_prov
        prix.cfg.mpc.simulated_dealer = old_sim
        try:
            from prix import provider

            provider.disarm_simulated_dealer_guard()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()

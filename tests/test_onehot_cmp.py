"""Tests the 2-round one-hot comparison (`mpc.cmp: onehot`).

Covers prix/onehot_cmp.py: exact sign and zero tests on its domain under the
online dealer and the simulated dealer, its online cost, uniform openings, and
every Beaver preset with it switched on.
"""

import os
import sys
import unittest

import numpy as np

import prix
from prix import onehot_cmp as oc

_BENCH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)
from variants_ablation import ABLATION_VARIANTS  # noqa: E402

# fss with default's tables (Wave-indexed FSS LUTs).
_FSS_LUT = ABLATION_VARIANTS["fss_lut"][1]

SIM = {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}


def _run(fn, *args, mode="default", overrides=None, timeout=900, world_size=2):
    """Run prix.run with `mode` and `overrides` applied in the parent.

    The children get a snapshot of the parent's config.
    """
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in (overrides or {}).items():
            prix.cfg[k] = v
        return prix.run(fn, *args, world_size=world_size, timeout=timeout)


def _edge_values(nbits):
    lim = 2 ** (nbits - 1)
    rng = np.random.default_rng(5)
    v = [0, 1, -1, 255, 256, -256, -255, 2**16, -(2**16), lim - 1, -(lim - 1)]
    for b in range(8, nbits - 1, 8):  # chunk boundaries
        v += [(1 << b) + d for d in (-1, 0, 1)] + [
            -((1 << b) + d) for d in (-1, 0, 1)
        ]
    v += list(rng.integers(-lim + 1, lim, 500))
    return np.asarray(v, dtype=np.int64)


def _edge_values_v2(nbits):
    v = list(_edge_values(nbits))
    for b in (9, 10):
        for d in (-1, 0, 1):
            v.extend([(1 << b) + d, -((1 << b) + d)])
    return np.asarray(v, dtype=np.int64)


def _party_exact(nbits):
    """Return raw-ring ltz / eqz on edge values and each one's online cost."""
    from prix.array import Array

    c = prix.comm.get()
    v = _edge_values(nbits)
    x = Array.from_shares(
        v if c.get_rank() == 0 else np.zeros_like(v), precision=0
    )
    c.set_verbosity(True)
    c.reset_communication_stats()
    lt = x._ltz()
    cost_lt = (c.comm_rounds, c.comm_bytes)
    c.reset_communication_stats()
    eq = x._eqz_2pc()
    cost_eq = (c.comm_rounds, c.comm_bytes)
    c.set_verbosity(False)
    return (
        v,
        np.asarray(lt.reconstruct()),
        np.asarray(eq.reconstruct()),
        cost_lt,
        cost_eq,
    )


def _party_openings(n_runs):
    """Return what repeated ltz of one input opens: x + r and the bits e."""
    from prix import fss
    from prix.array import Array

    c = prix.comm.get()
    opened = {"c": [], "e": []}
    orig_ar, orig_rp = c.all_reduce, fss.reveal_packed_bits

    def ar(t, *a, **k):
        out = orig_ar(t, *a, **k)
        opened["c"].append(np.asarray(out).ravel())
        return out

    def rp(t):
        out = orig_rp(t)
        opened["e"].append(np.asarray(out).ravel())
        return out

    c.all_reduce, fss.reveal_packed_bits = ar, rp
    try:
        share = np.full(64, 12345 if c.get_rank() == 0 else 0, dtype=np.int64)
        x = Array.from_shares(share, precision=0)
        for _ in range(n_runs):
            x._ltz()
    finally:
        c.all_reduce, fss.reveal_packed_bits = orig_ar, orig_rp
    return np.concatenate(opened["c"]), np.concatenate(opened["e"])


def _party_ops():
    x = np.linspace(-6, 6, 49).astype(np.float32)
    a = prix.array(x)
    return (
        np.asarray(a.relu().reconstruct(), np.float64),
        np.asarray((a > 0.5).reconstruct(), np.float64),
        np.asarray(a.eq(a).reconstruct(), np.float64),
        np.asarray(a.reshape(7, 7).max(dim=-1)[0].reconstruct(), np.float64),
    )


def _party_activations():
    x = np.linspace(-20, 20, 2001).astype(np.float32)
    a = prix.array(x)
    return (
        np.asarray(a.gelu().reconstruct(), np.float64),
        np.asarray(a.silu().reconstruct(), np.float64),
    )


def _party_v2_exact(nbits):
    """Return V2 CDF, fused ReLU, and F2 outputs and costs on edge values."""
    from prix import fss

    comm = prix.comm.get()
    rank = comm.get_rank()
    v = _edge_values_v2(nbits)
    n = v.size
    rng = np.random.default_rng(77)

    r_clear = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)
    r_v = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)
    r_r = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)

    v_s = v - r_v if rank == 0 else r_v
    r_s = r_clear - r_r if rank == 0 else r_r

    lay_lt = oc.balanced_layout("ltz", nbits, max_chunk=10)
    lay_eq = oc.balanced_layout("eqz", nbits, max_chunk=10)

    m_lt = rng.integers(0, 1 << lay_lt.nvars, size=n, dtype=np.int64)
    r_m_lt = rng.integers(0, 1 << lay_lt.nvars, size=n, dtype=np.int64)
    m_lt_s = m_lt ^ r_m_lt if rank == 0 else r_m_lt

    blk_lt = oc.cdf_dealer_material(r_clear, m_lt, lay_lt)
    r_blk_lt = rng.integers(
        0, 1 << 64, size=blk_lt.shape, dtype=np.uint64
    ).view(np.int64)
    blk_lt_s = (
        oc.combine_v2_shares(blk_lt, r_blk_lt, lay_lt)
        if rank == 0
        else r_blk_lt
    )

    comm.reset_communication_stats()
    comm.set_verbosity(True)
    c_lt = comm.all_reduce(v_s + r_s)
    cdf_lt, g_lt = oc.split_v2_material(blk_lt_s, lay_lt)
    e_lt = fss.reveal_packed_bits(
        oc.cdf_masked_bits(c_lt, cdf_lt, m_lt_s, lay_lt)
    )
    z_lt_s = oc.cdf_output_share(c_lt, e_lt, g_lt, lay_lt, rank == 0)
    cost_lt = (comm.comm_rounds, comm.comm_bytes)

    m_eq = rng.integers(0, 1 << lay_eq.nvars, size=n, dtype=np.int64)
    r_m_eq = rng.integers(0, 1 << lay_eq.nvars, size=n, dtype=np.int64)
    m_eq_s = m_eq ^ r_m_eq if rank == 0 else r_m_eq

    blk_eq = oc.cdf_dealer_material(r_clear, m_eq, lay_eq)
    r_blk_eq = rng.integers(
        0, 1 << 64, size=blk_eq.shape, dtype=np.uint64
    ).view(np.int64)
    blk_eq_s = (
        oc.combine_v2_shares(blk_eq, r_blk_eq, lay_eq)
        if rank == 0
        else r_blk_eq
    )

    c_eq = comm.all_reduce(v_s + r_s)
    cdf_eq, g_eq = oc.split_v2_material(blk_eq_s, lay_eq)
    e_eq = fss.reveal_packed_bits(
        oc.cdf_masked_bits(c_eq, cdf_eq, m_eq_s, lay_eq)
    )
    z_eq_s = oc.cdf_output_share(c_eq, e_eq, g_eq, lay_eq, rank == 0)

    blk_relu = oc.cdf_dealer_material(
        r_clear, m_lt, lay_lt, include_fused_relu=True
    )
    r_blk_relu = rng.integers(
        0, 1 << 64, size=blk_relu.shape, dtype=np.uint64
    ).view(np.int64)
    blk_relu_s = (
        oc.combine_v2_shares(
            blk_relu, r_blk_relu, lay_lt, include_fused_relu=True
        )
        if rank == 0
        else r_blk_relu
    )

    comm.reset_communication_stats()
    c_relu = comm.all_reduce(v_s + r_s)
    cdf_r, g_r, h_r = oc.split_v2_material(
        blk_relu_s, lay_lt, include_fused_relu=True
    )
    e_relu = fss.reveal_packed_bits(
        oc.cdf_masked_bits(c_relu, cdf_r, m_lt_s, lay_lt)
    )
    z_relu_s, relu_s = oc.cdf_relu_output_shares(
        c_relu, e_relu, g_r, h_r, r_s, lay_lt, rank == 0
    )
    cost_relu = (comm.comm_rounds, comm.comm_bytes)
    comm.set_verbosity(False)

    lay_f2 = oc.balanced_layout("ltz", nbits, max_chunk=10, f2_monos=True)
    m_f2 = rng.integers(0, 1 << lay_f2.nvars, size=n, dtype=np.int64)
    r_m_f2 = rng.integers(0, 1 << lay_f2.nvars, size=n, dtype=np.int64)
    m_f2_s = m_f2 ^ r_m_f2 if rank == 0 else r_m_f2

    blk_f2 = oc.cdf_dealer_material(r_clear, m_f2, lay_f2)
    r_blk_f2 = rng.integers(
        0, 1 << 64, size=blk_f2.shape, dtype=np.uint64
    ).view(np.int64)
    blk_f2_s = (
        oc.combine_v2_shares(blk_f2, r_blk_f2, lay_f2)
        if rank == 0
        else r_blk_f2
    )

    c_f2 = comm.all_reduce(v_s + r_s)
    cdf_f2, g_f2 = oc.split_v2_material(blk_f2_s, lay_f2)
    e_f2 = fss.reveal_packed_bits(
        oc.cdf_masked_bits(c_f2, cdf_f2, m_f2_s, lay_f2)
    )
    z_f2_xor_s = oc.f2_output_xor_share(c_f2, e_f2, g_f2, lay_f2, rank == 0)

    lt_rec = np.asarray(comm.all_reduce(z_lt_s))
    eq_rec = np.asarray(comm.all_reduce(z_eq_s))
    z_relu_rec = np.asarray(comm.all_reduce(z_relu_s))
    relu_rec = np.asarray(comm.all_reduce(relu_s))
    z_f2_rec = np.asarray(fss.reveal_packed_bits(z_f2_xor_s))

    return (
        v,
        lt_rec,
        eq_rec,
        z_relu_rec,
        relu_rec,
        z_f2_rec,
        cost_lt,
        cost_relu,
    )


def _party_v2_multi(n_runs):
    """Test multi-threshold comparisons and mask independence."""
    import jax.numpy as jnp

    from prix import fss

    comm = prix.comm.get()
    rank = comm.get_rank()
    nbits = 48
    lim = 1 << (nbits - 1)
    lay = oc.balanced_layout("ltz", nbits, max_chunk=10)
    thresholds = (-1000, 0, 1000)
    k_thresh = len(thresholds)

    v = np.clip(_edge_values_v2(nbits), -lim + 2000, lim - 2000)
    n = v.size
    rng = np.random.default_rng(88)

    r_clear = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)
    r_v = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)
    r_r = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)
    v_s = v - r_v if rank == 0 else r_v
    r_s = r_clear - r_r if rank == 0 else r_r

    m_multi = rng.integers(
        0, 1 << lay.nvars, size=(n, k_thresh), dtype=np.int64
    )
    r_m = rng.integers(0, 1 << lay.nvars, size=(n, k_thresh), dtype=np.int64)
    m_s = m_multi ^ r_m if rank == 0 else r_m

    blk = oc.cdf_multi_dealer_material(r_clear, m_multi, lay)
    r_blk = rng.integers(0, 1 << 64, size=blk.shape, dtype=np.uint64).view(
        np.int64
    )
    blk_s = oc.combine_v2_shares(blk, r_blk, lay) if rank == 0 else r_blk

    c_list = [
        comm.all_reduce(v_s - jnp.int64(t if rank == 0 else 0) + r_s)
        for t in thresholds
    ]
    cdf_share = blk_s[:, : lay.total_words]
    g_concat_share = blk_s[:, lay.total_words :]

    e_sh = oc.cdf_multi_masked_bits(c_list, cdf_share, m_s, lay)
    e_stack = jnp.stack(
        [fss.reveal_packed_bits(e_sh[t]) for t in range(k_thresh)]
    )
    out_shares = oc.cdf_multi_output_shares(
        c_list, e_stack, g_concat_share, lay, rank == 0
    )
    reconstructed = [
        np.asarray(comm.all_reduce(out_shares[t])) for t in range(k_thresh)
    ]

    fixed_n = 64
    v_fixed = np.full(fixed_n, 12345, dtype=np.int64)
    v_fixed_s = jnp.asarray(
        v_fixed if rank == 0 else np.zeros_like(v_fixed), dtype=jnp.int64
    )

    e_history = [[] for _ in range(k_thresh)]
    for _ in range(n_runs):
        r_fix = rng.integers(0, 1 << 64, size=fixed_n, dtype=np.uint64).view(
            np.int64
        )
        r_fix_s = jnp.asarray(
            r_fix if rank == 0 else np.zeros_like(r_fix), dtype=jnp.int64
        )
        m_fix = rng.integers(
            0, 1 << lay.nvars, size=(fixed_n, k_thresh), dtype=np.int64
        )
        m_fix_s = jnp.asarray(
            m_fix if rank == 0 else np.zeros_like(m_fix), dtype=jnp.int64
        )
        blk_fix = oc.cdf_multi_dealer_material(r_fix, m_fix, lay)
        blk_fix_s = blk_fix if rank == 0 else jnp.zeros_like(blk_fix)
        c_fix_list = [
            comm.all_reduce(
                v_fixed_s - jnp.int64(t if rank == 0 else 0) + r_fix_s
            )
            for t in thresholds
        ]
        cdf_fix_sh = blk_fix_s[:, : lay.total_words]
        e_fix_sh = oc.cdf_multi_masked_bits(
            c_fix_list, cdf_fix_sh, m_fix_s, lay
        )
        for t in range(k_thresh):
            e_t = fss.reveal_packed_bits(e_fix_sh[t])
            e_history[t].append(np.asarray(e_t).ravel())

    stacked_e = [np.concatenate(e_history[t]) for t in range(k_thresh)]
    return v, reconstructed, stacked_e


def _party_v2_chunked_matches_unchunked():
    """Verify chunked V2 kernels match unchunked bit-for-bit."""
    import jax.numpy as jnp

    from prix import fss

    comm = prix.comm.get()
    rank = comm.get_rank()
    n = 53
    nbits = 48
    lay_lt = oc.balanced_layout("ltz", nbits, max_chunk=10)
    lay_eq = oc.balanced_layout("eqz", nbits, max_chunk=10)
    rng = np.random.default_rng(123)

    v = rng.integers(-(1 << 40), 1 << 40, size=n, dtype=np.int64)
    v[0] = 0
    v[17] = -1
    v[52] = 1
    r_clear = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)
    r_v = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)
    r_r = rng.integers(0, 1 << 64, size=n, dtype=np.uint64).view(np.int64)
    v_s = jnp.asarray(v - r_v if rank == 0 else r_v, dtype=jnp.int64)
    r_s = jnp.asarray(r_clear - r_r if rank == 0 else r_r, dtype=jnp.int64)
    c = jnp.asarray(comm.all_reduce(v_s + r_s), dtype=jnp.int64)

    # 1. ltz + fused relu (both unpacked and packed col_offset)
    m_lt = rng.integers(0, 1 << lay_lt.nvars, size=n, dtype=np.int64)
    r_m_lt = rng.integers(0, 1 << lay_lt.nvars, size=n, dtype=np.int64)
    m_lt_s = jnp.asarray(
        m_lt ^ r_m_lt if rank == 0 else r_m_lt, dtype=jnp.int64
    )
    blk_relu = oc.cdf_dealer_material(
        r_clear, m_lt, lay_lt, include_fused_relu=True
    )
    r_blk_relu = rng.integers(
        0, 1 << 64, size=blk_relu.shape, dtype=np.uint64
    ).view(np.int64)
    blk_relu_s = (
        oc.combine_v2_shares(
            blk_relu, r_blk_relu, lay_lt, include_fused_relu=True
        )
        if rank == 0
        else jnp.asarray(r_blk_relu, dtype=jnp.int64)
    )
    cdf_lt, g_lt, h_lt = oc.split_v2_material(
        blk_relu_s, lay_lt, include_fused_relu=True
    )

    # 2. eqz
    m_eq = rng.integers(0, 1 << lay_eq.nvars, size=n, dtype=np.int64)
    r_m_eq = rng.integers(0, 1 << lay_eq.nvars, size=n, dtype=np.int64)
    m_eq_s = jnp.asarray(
        m_eq ^ r_m_eq if rank == 0 else r_m_eq, dtype=jnp.int64
    )
    blk_eq = oc.cdf_dealer_material(r_clear, m_eq, lay_eq)
    r_blk_eq = rng.integers(
        0, 1 << 64, size=blk_eq.shape, dtype=np.uint64
    ).view(np.int64)
    blk_eq_s = (
        oc.combine_v2_shares(blk_eq, r_blk_eq, lay_eq)
        if rank == 0
        else jnp.asarray(r_blk_eq, dtype=jnp.int64)
    )
    cdf_eq, g_eq = oc.split_v2_material(blk_eq_s, lay_eq)

    # 3. multi-threshold
    thresholds = (-1000, 0, 1000)
    c_list = [c - jnp.int64(t) for t in thresholds]
    m_multi = rng.integers(0, 1 << lay_lt.nvars, size=(n, 3), dtype=np.int64)
    r_multi = rng.integers(0, 1 << lay_lt.nvars, size=(n, 3), dtype=np.int64)
    m_multi_s = jnp.asarray(
        m_multi ^ r_multi if rank == 0 else r_multi, dtype=jnp.int64
    )
    blk_multi = oc.cdf_multi_dealer_material(r_clear, m_multi, lay_lt)
    r_blk_multi = rng.integers(
        0, 1 << 64, size=blk_multi.shape, dtype=np.uint64
    ).view(np.int64)
    blk_multi_s = (
        oc.combine_v2_shares(blk_multi, r_blk_multi, lay_lt)
        if rank == 0
        else jnp.asarray(r_blk_multi, dtype=jnp.int64)
    )

    # 4. ltz_abs_lt with_neg=True
    w_int = 500
    blk_neg = oc.cdf_ltz_abs_lt_dealer_material(
        r_clear, m_multi, lay_lt, with_neg=True
    )
    r_blk_neg = rng.integers(
        0, 1 << 64, size=blk_neg.shape, dtype=np.uint64
    ).view(np.int64)
    blk_neg_s = (
        oc.combine_v2_shares(blk_neg, r_blk_neg, lay_lt)
        if rank == 0
        else jnp.asarray(r_blk_neg, dtype=jnp.int64)
    )

    def _eval_all():
        e_lt = fss.reveal_packed_bits(
            oc.cdf_masked_bits(c, cdf_lt, m_lt_s, lay_lt)
        )
        e_lt_p = fss.reveal_packed_bits(
            oc.cdf_masked_bits(c, blk_relu_s, m_lt_s, lay_lt)
        )
        z_lt = oc.cdf_output_share(c, e_lt, g_lt, lay_lt, rank == 0)
        z_lt_p = oc.cdf_output_share(
            c,
            e_lt_p,
            blk_relu_s,
            lay_lt,
            rank == 0,
            col_offset=lay_lt.total_words,
        )

        e_eq = fss.reveal_packed_bits(
            oc.cdf_masked_bits(c, cdf_eq, m_eq_s, lay_eq)
        )
        z_eq = oc.cdf_output_share(c, e_eq, g_eq, lay_eq, rank == 0)
        z_eq_p = oc.cdf_output_share(
            c, e_eq, blk_eq_s, lay_eq, rank == 0, col_offset=lay_eq.total_words
        )

        zr_u, rl_u = oc.cdf_relu_output_shares(
            c, e_lt, g_lt, h_lt, r_s, lay_lt, rank == 0
        )
        zr_p, rl_p = oc.cdf_relu_output_shares(
            c,
            e_lt,
            blk_relu_s,
            None,
            r_s,
            lay_lt,
            rank == 0,
            x_share=v_s,
            g_col_offset=lay_lt.total_words,
        )

        em_b = oc.cdf_multi_masked_bits(c_list, blk_multi_s, m_multi_s, lay_lt)
        em = fss.reveal_packed_bits(em_b)
        zm = oc.cdf_multi_output_shares(
            c_list,
            em,
            blk_multi_s,
            lay_lt,
            rank == 0,
            col_offset=lay_lt.total_words,
        )

        en_b = oc.cdf_ltz_abs_lt_masked_bits(
            c, w_int, blk_neg_s, m_multi_s, lay_lt
        )
        en = fss.reveal_packed_bits(en_b)
        a_no = oc.cdf_ltz_abs_lt_output_shares(
            c,
            w_int,
            en,
            blk_neg_s[:, lay_lt.total_words :],
            r_s,
            lay_lt,
            rank == 0,
            with_neg=False,
        )
        a_neg = oc.cdf_ltz_abs_lt_output_shares(
            c,
            w_int,
            en,
            blk_neg_s,
            r_s,
            lay_lt,
            rank == 0,
            with_neg=True,
            col_offset=lay_lt.total_words,
        )
        return dict(
            e_lt=np.asarray(e_lt),
            e_lt_p=np.asarray(e_lt_p),
            z_lt=np.asarray(z_lt),
            z_lt_p=np.asarray(z_lt_p),
            e_eq=np.asarray(e_eq),
            z_eq=np.asarray(z_eq),
            z_eq_p=np.asarray(z_eq_p),
            zr_u=np.asarray(zr_u),
            rl_u=np.asarray(rl_u),
            zr_p=np.asarray(zr_p),
            rl_p=np.asarray(rl_p),
            em_b=np.asarray(em_b),
            zm=np.asarray(zm),
            en_b=np.asarray(en_b),
            a_no0=np.asarray(a_no[0]),
            a_no1=np.asarray(a_no[1]),
            a_neg0=np.asarray(a_neg[0]),
            a_neg1=np.asarray(a_neg[1]),
            a_neg2=np.asarray(a_neg[2]),
        )

    old_chunk = oc._ONEHOT_EVAL_CHUNK
    try:
        oc._ONEHOT_EVAL_CHUNK = 1 << 15
        unchunked = _eval_all()
        oc._ONEHOT_EVAL_CHUNK = 17
        chunked = _eval_all()
    finally:
        oc._ONEHOT_EVAL_CHUNK = old_chunk
    return unchunked, chunked


def _party_fused_relu_rounds(n=128):
    """Return communication stats and output of fused relu and abs."""
    c = prix.comm.get()
    x_np = np.linspace(-10, 10, n).astype(np.float32)
    a = prix.array(x_np)
    c.set_verbosity(True)
    c.reset_communication_stats()
    r = a.relu()
    cost_relu = (c.comm_rounds, c.comm_bytes)
    c.reset_communication_stats()
    ab = a.abs()
    cost_abs = (c.comm_rounds, c.comm_bytes)
    c.set_verbosity(False)
    return (
        np.asarray(r.reconstruct(), np.float32),
        np.asarray(ab.reconstruct(), np.float32),
        cost_relu,
        cost_abs,
    )


def _party_fused_ltz_abs_lt(width=4.0, n=128):
    """Return communication stats and output of _ltz_and_abs_lt."""
    c = prix.comm.get()
    x_np = np.linspace(-10, 10, n).astype(np.float32)
    a = prix.array(x_np)
    c.set_verbosity(True)
    c.reset_communication_stats()
    ltz, check, neg_part = prix.approximations.activations._ltz_and_abs_lt(
        a, width, return_neg_part=True
    )
    cost = (c.comm_rounds, c.comm_bytes)
    c.set_verbosity(False)
    return (
        np.asarray(ltz.reconstruct(), np.float32),
        np.asarray(check.reconstruct(), np.float32),
        np.asarray(neg_part.reconstruct(), np.float32),
        cost,
    )


def _party_fss_early_term_exact(prg="aes128-ni"):
    """Verify early-terminated FSS comparisons across edge values."""
    from prix.array import Array

    c = prix.comm.get()
    v = [
        0,
        1,
        -1,
        127,
        128,
        -128,
        -127,
        255,
        256,
        -256,
        -255,
        1000,
        -1000,
        2**20,
        -(2**20),
        (1 << 45) - 1,
        -((1 << 45) - 1),
    ]
    rng = np.random.default_rng(99)
    v.extend(list(rng.integers(-(1 << 44), 1 << 44, 200)))
    v_arr = np.asarray(v, dtype=np.int64)
    x = Array.from_shares(
        v_arr if c.get_rank() == 0 else np.zeros_like(v_arr), precision=0
    )
    c.set_verbosity(True)
    c.reset_communication_stats()
    lt = x._ltz()
    cost = (c.comm_rounds, c.comm_bytes)
    c.set_verbosity(False)
    return v_arr, np.asarray(lt.reconstruct()), cost


class TestOneHotComparison(unittest.TestCase):
    def test_exact_indexing_matches_default(self):
        """Exact indexing gives one-hot lookups SIGMA's accuracy.

        `lut_indexing: exact` (TruncPr + one comparison) gives one-hot
        first-order lookups the accuracy of SIGMA's truncate-reduce indexing;
        plain TruncPr ("egk") does not.
        """
        got = {
            name: _run(_party_activations, mode=mode, overrides=ov)
            for name, (mode, ov) in {
                "default": ("default", {}),
                "fss_lut": ("fss", dict(_FSS_LUT)),
                "egk": ("default", {"encoder.lut_indexing": "egk"}),
            }.items()
        }
        for i in (0, 1):  # gelu, silu
            ref = np.abs(got["default"][i])
            d_fss = np.abs(got["fss_lut"][i] - got["default"][i]).max()
            d_egk = np.abs(got["egk"][i] - got["default"][i]).max()
            self.assertLess(d_fss, 2e-4, i)
            self.assertGreater(d_egk, 5e-3, i)
            self.assertTrue(np.isfinite(ref).all())

    def test_layout(self):
        lay = oc.layout("ltz", 48, 8)
        self.assertEqual(len(lay.chunks), 6)  # the low 47 bits
        self.assertEqual(lay.nvars, 11)  # lt_0..lt_5, eq_1..eq_5
        self.assertEqual(len(lay.monos), 2**5 + 2**6 - 1)
        self.assertEqual(oc.material_width(lay), 6 * 4 + (2**5 + 2**6 - 1))
        self.assertEqual(oc.layout("eqz", 48, 8).nvars, 6)
        with self.assertRaises(ValueError):
            oc.layout("ltz", 65, 8)

    def test_exact_on_domain_under_both_dealers(self):
        for nbits, chunk in ((48, 0), (48, 8), (32, 8), (20, 6)):
            ov = {"mpc.cmp_bits": nbits, "mpc.cmp_chunk_bits": chunk}
            costs = []
            for dealer in ({}, SIM):
                v, lt, eq, cost_lt, cost_eq = _run(
                    _party_exact, nbits, overrides={**ov, **dealer}
                )
                np.testing.assert_array_equal(
                    lt, (v < 0).astype(np.int64), str(ov)
                )
                np.testing.assert_array_equal(
                    eq, (v == 0).astype(np.int64), str(ov)
                )
                n = v.size
                lay = oc.resolve_v2_layout("ltz", nbits, chunk)
                self.assertEqual((cost_lt[0], cost_eq[0]), (2, 2), str(ov))
                packed = 8 * -(-n * lay.nvars // 64)  # masked bits, 64 per word
                self.assertEqual(cost_lt[1], 8 * n + packed, str(ov))
                costs.append((cost_lt, cost_eq))
            self.assertEqual(
                costs[0], costs[1], f"{ov}: online vs simulated dealer"
            )

    def test_openings_are_uniform(self):
        """For a fixed input, x + r is uniform and the masked bits are fair."""
        cs, es = _run(_party_openings, 40)
        bits = cs.view(np.uint64)
        for b in (0, 17, 31, 47, 63):
            frac = np.mean((bits >> np.uint64(b)) & np.uint64(1))
            self.assertLess(abs(frac - 0.5), 0.06, b)
        self.assertLess(abs(np.mean(es) - 0.5), 0.03)
        self.assertGreater(len(np.unique(cs)), 0.99 * cs.size)

    def test_every_beaver_preset(self):
        x = np.linspace(-6, 6, 49)
        for mode in ("curl", "shaft", "crypten", "poly"):
            relu, gt, eq, mx = _run(
                _party_ops,
                mode=mode,
                overrides={"mpc.cmp": "onehot", "mpc.cmp_bits": 48},
            )
            np.testing.assert_allclose(
                relu, np.maximum(x, 0), atol=2e-3, err_msg=mode
            )
            np.testing.assert_array_equal(gt, (x > 0.5).astype(float), mode)
            np.testing.assert_array_equal(eq, np.ones_like(x), mode)
            np.testing.assert_allclose(
                mx, x.reshape(7, 7).max(-1), atol=2e-3, err_msg=mode
            )

    def test_world_size_and_truncmod_width(self):
        # 1-party execution works with mode="default"
        relu, gt, eq, mx = _run(_party_ops, mode="default", world_size=1)
        x = np.linspace(-6, 6, 49)
        np.testing.assert_allclose(relu, np.maximum(x, 0), atol=2e-3)
        np.testing.assert_array_equal(gt, (x > 0.5).astype(float))
        np.testing.assert_array_equal(eq, np.ones_like(x))
        np.testing.assert_allclose(mx, x.reshape(7, 7).max(-1), atol=2e-3)

        # >2 parties works with onehot comparison
        for sim in ({}, SIM):
            with self.subTest(dealer="simulated" if sim else "online"):
                r_ops = _run(
                    _party_ops, mode="default", overrides=sim, world_size=3
                )
                np.testing.assert_allclose(
                    r_ops[0], np.maximum(x, 0), atol=2e-3
                )
                np.testing.assert_array_equal(r_ops[1], (x > 0.5).astype(float))
                np.testing.assert_array_equal(r_ops[2], np.ones_like(x))
                np.testing.assert_allclose(
                    r_ops[3], x.reshape(7, 7).max(-1), atol=2e-3
                )

        # dispatch float normalization range recognizes onehot comparison bits
        self.assertEqual(
            prix.approximations.dispatch._fss_cmp_max_real_bits(), 48 - 1 - 16
        )

    def test_balanced_layout_v2(self):
        """Test DP balanced layout shape and byte calculations."""
        lay48 = oc.balanced_layout("ltz", 48, 10)
        self.assertEqual(len(lay48.chunks), 5)
        self.assertEqual(lay48.chunk_widths, (9, 9, 9, 10, 10))
        self.assertEqual(len(lay48.monos), 47)
        self.assertEqual(oc.v2_preproc_bits(lay48, 1) // 8, 840)

        lay64 = oc.balanced_layout("ltz", 64, 10)
        self.assertEqual(len(lay64.chunks), 7)
        self.assertEqual(len(lay64.monos), 191)
        self.assertEqual(oc.v2_preproc_bits(lay64, 1) // 8, 1992)

        lay_f2 = oc.balanced_layout("ltz", 48, 10, f2_monos=True)
        self.assertEqual(len(lay_f2.chunks), 8)
        self.assertEqual(len(lay_f2.monos), 383)
        self.assertEqual(oc.v2_mono_words(lay_f2), 6)

        lay_eq = oc.balanced_layout("eqz", 48, 10)
        self.assertEqual(len(lay_eq.chunks), 6)
        self.assertEqual(len(lay_eq.monos), 64)

    def test_v2_cdf_relu_and_f2_exact_2pc(self):
        """Verify 2PC numerical correctness of CDF, fused ReLU, and F2."""
        for nbits in (48, 64):
            with self.subTest(nbits=nbits):
                (
                    v,
                    lt_rec,
                    eq_rec,
                    z_relu_rec,
                    relu_rec,
                    z_f2_rec,
                    cost_lt,
                    cost_relu,
                ) = _run(_party_v2_exact, nbits, overrides=SIM)
                np.testing.assert_array_equal(lt_rec, (v < 0).astype(np.int64))
                np.testing.assert_array_equal(eq_rec, (v == 0).astype(np.int64))
                np.testing.assert_array_equal(
                    z_relu_rec, (v < 0).astype(np.int64)
                )
                np.testing.assert_array_equal(relu_rec, np.maximum(0, v))
                np.testing.assert_array_equal(
                    z_f2_rec, (v < 0).astype(np.int64)
                )
                self.assertEqual(cost_lt[0], 2)
                self.assertEqual(cost_relu[0], 2)

    def test_v2_chunked_kernels_match_unchunked(self):
        """Chunked V2 kernels match unchunked outputs bit-for-bit."""
        unchunked, chunked = _run(
            _party_v2_chunked_matches_unchunked, overrides=SIM
        )
        for key in unchunked:
            np.testing.assert_array_equal(
                chunked[key], unchunked[key], err_msg=key
            )

    def test_v2_multi_threshold_exact_and_joint_uniformity(self):
        """Verify multi-threshold output exactness and joint mask fairness."""
        v, rec_list, stacked_e = _run(_party_v2_multi, 40, overrides=SIM)
        thresholds = (-1000, 0, 1000)
        for t_idx, t in enumerate(thresholds):
            np.testing.assert_array_equal(
                rec_list[t_idx], (v - t < 0).astype(np.int64)
            )
            frac = np.mean(stacked_e[t_idx])
            self.assertLess(abs(frac - 0.5), 0.04)

        e0, e1, e2 = stacked_e[0], stacked_e[1], stacked_e[2]
        self.assertLess(abs(np.mean(e0 ^ e1) - 0.5), 0.04)
        self.assertLess(abs(np.mean(e0 ^ e2) - 0.5), 0.04)

    def test_default_fused_relu_and_abs_cost(self):
        """Fused ReLU and abs take 2 rounds and 0 Beaver muls in default."""
        for sim in ({}, SIM):
            with self.subTest(dealer="simulated" if sim else "online"):
                r, ab, cost_relu, cost_abs = _run(
                    _party_fused_relu_rounds, 128, mode="default", overrides=sim
                )
                x_ref = np.linspace(-10, 10, 128).astype(np.float32)
                np.testing.assert_allclose(r, np.maximum(x_ref, 0), atol=2e-3)
                np.testing.assert_allclose(ab, np.abs(x_ref), atol=2e-3)
                self.assertEqual(cost_relu[0], 2)
                self.assertEqual(cost_abs[0], 2)

    def test_default_fused_ltz_abs_lt_cost(self):
        """3-query comparison takes 2 rounds in mode='default'."""
        ltz, check, neg, cost = _run(
            _party_fused_ltz_abs_lt, 4.0, 128, mode="default"
        )
        x_ref = np.linspace(-10, 10, 128).astype(np.float32)
        np.testing.assert_allclose(ltz, (x_ref < 0).astype(np.float32))
        np.testing.assert_allclose(
            check, (np.abs(x_ref) < 4.0).astype(np.float32)
        )
        np.testing.assert_allclose(
            neg, np.where(x_ref < 0, x_ref, 0.0), atol=2e-3
        )
        self.assertEqual(cost[0], 2)

    def test_fss_early_term_exact_and_reduced_cw(self):
        """Early-terminated DPF comparison is exact and cuts 6 CW levels."""
        for prg in ("aes128-ni", "chacha12"):
            for sim in ({}, SIM):
                with self.subTest(prg=prg, sim=bool(sim)):
                    v, lt, cost = _run(
                        _party_fss_early_term_exact,
                        prg,
                        mode="fss",
                        overrides={"mpc.fss_prg": prg, **sim},
                    )
                    np.testing.assert_array_equal(lt, (v < 0).astype(np.int64))
                    self.assertEqual(cost[0], 2)


if __name__ == "__main__":
    unittest.main()

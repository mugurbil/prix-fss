#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""N-party edaBit and Malten et al. chunked baselines for comparison/ReLU/trunc.

Implements two dishonest-majority baselines over Z_{2^64} for any N >= 2 using
PriX's correlation and comparison plugin registries, so both work under all four
dealer modes (online, offline, files, simulated) and bundle record/replay with
exact bit-packed communication and accounting:

1. `edabit` (Escudero et al., CRYPTO 2020; Makri et al., FC 2021):
   - Sign (`edabit_ltz`, n = 48): 8 rounds (open c + 6-level 86-AND borrow tree
     + daBit B2A), 29.625 * (N - 1) B online, 56.375 B storage per party.
   - ReLU (`edabit_relu`, n = 48): 9 rounds (`edabit_ltz` + 1 Beaver mul),
     45.625 * (N - 1) B online, 80.375 B storage per party.
   - Faithful truncation (`edabit_trunc`, s = 16): 6 rounds (open c + 4-level
     26-AND borrow tree + daBit B2A), 14.625 * (N - 1) B online, 43.875 B
     storage per party.

2. `malten4` (Malten et al., ePrint 2023/1934, P^{logR, nu=4} over Z_2 + daBit):
   - Sign (`malten4_ltz`, n = 48): 12 chunks of widths (3, 4^11), 6 rounds
     (open c + 4-level 18-AND borrow tree + daBit B2A), 12.625 * (N - 1) B
     online, 44.5 B storage per party (172 Mobius bits + q + 18 ANDs + daBit).
   - ReLU (`malten4_relu`, n = 48): 7 rounds (`malten4_ltz` + 1 Beaver mul),
     28.625 * (N - 1) B online, 68.5 B storage per party.
   - Faithful truncation (`malten4_trunc`, s = 16): 4 chunks of width 4,
     4 rounds (open c + 2-level 4-AND borrow tree + daBit B2A),
     9.125 * (N - 1) B online, 41.125 B storage per party.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.array import Array
from prix.array import Ptype
import prix.communicator as comm
from prix.communicator.bits import reveal_packed_bits
from prix.config import cfg
from prix.dealer import get_dealer
from prix.encoder import DATATYPE
from prix.encoder import to_jax


def _tree_schedule(n_bits: int):
    """Return `(levels, total_ands)` for the binary prefix-borrow tree.

    Each entry in `levels` is `(k, m, has_odd, and_offset, n_ands)` where:
      - `k` is the number of active nodes at the start of the level,
      - `m = k // 2` is the number of adjacent pairs `(2t, 2t + 1)`,
      - `has_odd = k % 2` (if 1, node `k - 1` passes through unchanged),
      - `n_ands = 2 * m - 1` (all `m` pairs compute `p_{2t+1} & g_{2t}`, and
        pairs `1..m-1` compute `p_{2t+1} & p_{2t}`; pair 0 never needs `p'_0`).
    """
    levels = []
    k = int(n_bits)
    offset = 0
    while k > 1:
        m = k // 2
        has_odd = k % 2
        n_ands = 2 * m - 1
        levels.append((k, m, has_odd, offset, n_ands))
        offset += n_ands
        k = m + has_odd
    return tuple(levels), offset


def _cmp_key_bits(_world_size, n, nbits):
    """Exact storage bits per party for one edaBit comparison (Appendix A)."""
    _, total_ands = _tree_schedule(int(nbits) - 1)
    # edaBit (2 * 64 bits) + 3 * total_ands AND triple bits + daBit (65 bits).
    return int(n) * (128 + 3 * total_ands + 65)


def _trunc_key_bits(_world_size, n, shift):
    """Exact storage bits per party for one edaBit faithful truncation."""
    s = int(shift)
    _, total_ands = _tree_schedule(s)
    # r, r_hi, r_msb (3 * 64 bits) + r_lo bits (s) + 3 * total_ands + daBit (65)
    return int(n) * (192 + s + 3 * total_ands + 65)


@prix.dealer.register_correlation(
    "generate_edabit_cmp", key_bits=_cmp_key_bits, overwrite=True
)
def _gen_edabit_cmp(_world_size, rng, n, nbits):
    n = int(n)
    _, total_ands = _tree_schedule(int(nbits) - 1)
    n_words = max(1, (total_ands + 63) // 64)
    r = rng.ring((n,))
    a_w = rng.bits((n, n_words), bitlength=64)
    b_w = rng.bits((n, n_words), bitlength=64)
    c_w = a_w & b_w
    d = rng.bits((n,), bitlength=1)
    return rng.share_bundle(
        (r, "arithmetic"),
        (r, "binary", 64),
        (a_w, "binary", 64),
        (b_w, "binary", 64),
        (c_w, "binary", 64),
        (d, "arithmetic"),
        (d, "binary", 1),
    )


@prix.dealer.register_correlation(
    "generate_edabit_trunc", key_bits=_trunc_key_bits, overwrite=True
)
def _gen_edabit_trunc(_world_size, rng, n, shift):
    n = int(n)
    s = int(shift)
    _, total_ands = _tree_schedule(s)
    n_words = max(1, (total_ands + 63) // 64)
    r = rng.ring((n,))
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    r_hi = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(s), DATATYPE)
    r_msb = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(63), DATATYPE)
    lo_mask = (jnp.uint64(1) << jnp.uint64(s)) - jnp.uint64(1)
    r_lo = jax.lax.bitcast_convert_type(r_u & lo_mask, DATATYPE)
    a_w = rng.bits((n, n_words), bitlength=64)
    b_w = rng.bits((n, n_words), bitlength=64)
    c_w = a_w & b_w
    d = rng.bits((n,), bitlength=1)
    return rng.share_bundle(
        (r, "arithmetic"),
        (r_hi, "arithmetic"),
        (r_msb, "arithmetic"),
        (r_lo, "binary", s),
        (a_w, "binary", 64),
        (b_w, "binary", 64),
        (c_w, "binary", 64),
        (d, "arithmetic"),
        (d, "binary", 1),
    )


@functools.partial(jax.jit, static_argnames=("n_bits", "is_rank0"))
def _leaf_gp(c, r_bin, n_bits: int, is_rank0: bool):
    """Compute leaf `(g_i, p_i)` for `i in [0, n_bits)` of `c < r`."""
    shifts = jnp.arange(n_bits, dtype=jnp.uint64)[None, :]
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)[:, None]
    r_u = jax.lax.bitcast_convert_type(r_bin, jnp.uint64)[:, None]
    c_bits = ((c_u >> shifts) & jnp.uint64(1)).astype(DATATYPE)
    r_bits = ((r_u >> shifts) & jnp.uint64(1)).astype(DATATYPE)
    # g_i = (1 - c_i) * r_i; p_i = (1 ^ c_i)_{P0} ^ r_i
    g = (1 - c_bits) * r_bits
    p = (r_bits ^ (1 - c_bits)) if is_rank0 else r_bits
    return g, p


@functools.partial(jax.jit, static_argnames=("offset", "n_ands"))
def _unpack_triple_slice(words, offset: int, n_ands: int):
    """Extract `n_ands` bits starting at `offset` from `(n, n_words)` words."""
    idx = jnp.arange(offset, offset + n_ands, dtype=jnp.int32)
    word_idx = idx >> 6
    bit_idx = (idx & 63).astype(jnp.uint64)
    w_u = jax.lax.bitcast_convert_type(words, jnp.uint64)
    sel = w_u[:, word_idx]
    return ((sel >> bit_idx[None, :]) & jnp.uint64(1)).astype(DATATYPE)


@functools.partial(jax.jit, static_argnames=("m", "offset", "n_ands"))
def _level_pre_mask(g, p, a_w, b_w, m: int, offset: int, n_ands: int):
    """Mask the `2 * m - 1` AND inputs `(u, v)` for one tree level."""
    # Pair t in 0..m-1: u_g = p_{2t+1}, v_g = g_{2t}
    p_hi = p[:, 1 : 2 * m : 2]
    g_lo = g[:, 0 : 2 * m : 2]
    if m > 1:
        # Pair t in 1..m-1: u_p = p_{2t+1}, v_p = p_{2t}
        u = jnp.concatenate([p_hi, p_hi[:, 1:]], axis=1)
        v = jnp.concatenate([g_lo, p[:, 2 : 2 * m : 2]], axis=1)
    else:
        u = p_hi
        v = g_lo
    a = _unpack_triple_slice(a_w, offset, n_ands)
    b = _unpack_triple_slice(b_w, offset, n_ands)
    return jnp.concatenate([u ^ a, v ^ b], axis=1), a, b


@functools.partial(
    jax.jit, static_argnames=("m", "has_odd", "offset", "n_ands", "is_rank0")
)
def _level_post_combine(
    g,
    p,
    ef,
    a,
    b,
    c_w,
    m: int,
    has_odd: int,
    offset: int,
    n_ands: int,
    is_rank0: bool,
):
    """Finish Beaver ANDs for one tree level and form next-level `(g, p)`."""
    eps = ef[:, :n_ands]
    delta = ef[:, n_ands:]
    c = _unpack_triple_slice(c_w, offset, n_ands)
    b_eff = (b ^ delta) if is_rank0 else b
    prod = c ^ (b_eff & eps) ^ (a & delta)

    g_hi = g[:, 1 : 2 * m : 2]
    g_next = g_hi ^ prod[:, :m]
    if m > 1:
        p0 = jnp.zeros((g.shape[0], 1), dtype=DATATYPE)
        p_next = jnp.concatenate([p0, prod[:, m:]], axis=1)
    else:
        p_next = jnp.zeros((g.shape[0], 1), dtype=DATATYPE)
    if has_odd:
        g_next = jnp.concatenate([g_next, g[:, -1:]], axis=1)
        p_next = jnp.concatenate([p_next, p[:, -1:]], axis=1)
    return g_next, p_next


@functools.partial(jax.jit, static_argnames=("nbits", "is_rank0"))
def _cmp_b2a_pre(c, r_bin, borrow_bit, d_bin, nbits: int, is_rank0: bool):
    """Form masked sign bit `(p ^ q ^ borrow) ^ d` for Round-8 B2A."""
    shift = jnp.uint64(nbits - 1)
    p_bit = (
        (jax.lax.bitcast_convert_type(c, jnp.uint64) >> shift) & jnp.uint64(1)
    ).astype(DATATYPE)
    q_bit = (
        (jax.lax.bitcast_convert_type(r_bin, jnp.uint64) >> shift)
        & jnp.uint64(1)
    ).astype(DATATYPE)
    z_bin = (p_bit ^ q_bit ^ borrow_bit) if is_rank0 else (q_bit ^ borrow_bit)
    return z_bin ^ d_bin


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _b2a_finish(u, d_arith, is_rank0: bool):
    """Finish daBit B2A: `(u)_{P0} + (1 - 2u) * d`."""
    res = d_arith * (jnp.int64(1) - jnp.int64(2) * u)
    return (res + u) if is_rank0 else res


@functools.partial(jax.jit, static_argnames=("shift", "is_rank0"))
def _trunc_finish(c, r_hi, r_msb, b_lo, shift: int, is_rank0: bool):
    """Assemble exact right shift from `c`, `r_hi`, `r_msb`, and `b_lo`."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    c_hi = jax.lax.bitcast_convert_type(c_u >> jnp.uint64(shift), DATATYPE)
    c_msb = jax.lax.bitcast_convert_type(c_u >> jnp.uint64(63), DATATYPE)
    wrap_scale = jax.lax.bitcast_convert_type(
        jnp.uint64(1) << jnp.uint64(64 - shift), DATATYPE
    )
    bias_hi = jnp.int64(1 << (62 - shift))
    out = -r_hi + (jnp.int64(1) - c_msb) * wrap_scale * r_msb - b_lo
    if is_rank0:
        out = out + (c_hi - bias_hi)
    return out


def _eval_borrow_tree(c, r_bin, a_w, b_w, c_w, n_bits: int, is_rank0: bool):
    """Run the `ceil(log2(n_bits))`-round binary borrow tree for `c < r`."""
    levels, _ = _tree_schedule(n_bits)
    g, p = _leaf_gp(c, r_bin, n_bits, is_rank0)
    for _k, m, has_odd, offset, n_ands in levels:
        ef_share, a, b = _level_pre_mask(g, p, a_w, b_w, m, offset, n_ands)
        ef = reveal_packed_bits(ef_share)
        g, p = _level_post_combine(
            g, p, ef, a, b, c_w, m, has_odd, offset, n_ands, is_rank0
        )
    return g[:, 0]


def edabit_ltz(x, nbits=None, widen: bool = False):
    """Compute `1{x < 0}` via edaBit + binary prefix-borrow tree + daBit."""
    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    if nbits is None:
        eff_bits = cfg_bits
    elif widen:
        eff_bits = min(64, int(nbits))
    else:
        eff_bits = min(cfg_bits, int(nbits))
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    dealer = get_dealer()
    rA, rB, a_w, b_w, c_w, dA, dB = dealer.generate_edabit_cmp(
        n, eff_bits, device=x.device
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    # Round 1: open c = (x + r) mod 2^64.
    c = to_jax(comm.get().all_reduce(x_flat + rA.share), dtype=DATATYPE)
    # Rounds 2 .. ceil(log2(eff_bits - 1)) + 1: binary borrow tree.
    borrow = _eval_borrow_tree(
        c, rB.share, a_w.share, b_w.share, c_w.share, eff_bits - 1, is_rank0
    )
    # Final round: daBit B2A.
    u = reveal_packed_bits(
        _cmp_b2a_pre(c, rB.share, borrow, dB.share, eff_bits, is_rank0)
    )
    z = _b2a_finish(u, dA.share, is_rank0)
    return Array.from_shares(
        z.reshape(shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def edabit_relu(x, return_ltz: bool = False):
    """Compute `max(x, 0)` (and `x < 0`) via edaBit ltz + Beaver mul."""
    is_neg = edabit_ltz(x)
    out = x - x * is_neg
    return (out, is_neg) if return_ltz else out


def edabit_max_pairwise(x, y):
    """Compute elementwise `max(x, y) = y + ReLU(x - y)` via edaBit ReLU."""
    return y + edabit_relu(x - y)


def edabit_ltz_and_abs_lt(x, width, return_neg_part: bool = False):
    """Compute `(x < 0, |x| < width[, x * (x < 0)])` in one batched ltz."""
    ltz_all = edabit_ltz(prix.stack([x, x - width, -x - width]))
    is_neg, check = ltz_all[0], ltz_all[1] + ltz_all[2] - 1
    if return_neg_part:
        return is_neg, check, x * is_neg
    return is_neg, check


def edabit_trunc(x, shift: int, round_nearest: bool = True):
    """Compute faithful deterministic right shift via edaBit carry tree."""
    s = int(shift)
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=max(0, int(x.precision) - s),
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    dealer = get_dealer()
    rA, r_hi, r_msb, r_lo_B, a_w, b_w, c_w, dA, dB = (
        dealer.generate_edabit_trunc(n, s, device=x.device)
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    bias = jnp.int64((1 << 62) + ((1 << (s - 1)) if round_nearest else 0))
    c_sh = (x_flat + bias + rA.share) if is_rank0 else (x_flat + rA.share)
    # Round 1: open c = (x + 2^62 + delta_rnd + r) mod 2^64.
    c = to_jax(comm.get().all_reduce(c_sh), dtype=DATATYPE)
    # Rounds 2 .. ceil(log2(s)) + 1: s-bit borrow tree.
    b_lo_bin = _eval_borrow_tree(
        c, r_lo_B.share, a_w.share, b_w.share, c_w.share, s, is_rank0
    )
    # Final round: daBit B2A for b_lo.
    u = reveal_packed_bits(b_lo_bin ^ dB.share)
    b_lo = _b2a_finish(u, dA.share, is_rank0)
    out = _trunc_finish(c, r_hi.share, r_msb.share, b_lo, s, is_rank0)
    return Array.from_shares(
        out.reshape(shape),
        precision=max(0, int(x.precision) - s),
        device=x.device,
        ptype=Ptype.arithmetic,
    )


prix.register_comparison(
    "edabit",
    ltz=edabit_ltz,
    relu=edabit_relu,
    max_pairwise=edabit_max_pairwise,
    ltz_and_abs_lt=edabit_ltz_and_abs_lt,
    overwrite=True,
)


# ---------------------------------------------------------------------------
# Malten et al. (ePrint 2023/1934) P^{logR, nu=4} chunked Mobius baseline
# ---------------------------------------------------------------------------

MALTEN_NU = 4


def _malten_chunks(span: int, nu: int = MALTEN_NU):
    """Return chunk widths (LSB first) covering `span` bits with width <= nu."""
    span = int(span)
    nu = int(nu)
    rem = span % nu
    n_full = span // nu
    return ((rem,) if rem else ()) + (nu,) * n_full


@functools.lru_cache(maxsize=8)
def _mobius_tables(w: int):
    """Precompute F_2 ANF (Mobius) coefficient masks for a `w`-bit chunk.

    For each public `c in [0, 2^w)`, returns:
      - `lt_const[c]`, `eq_const[c]` in {0, 1}: constant term f_c(0),
      - `lt_mask[c]`, `eq_mask[c]` (bit S - 1 for 1 <= S < 2^w): coefficient
        of the nonempty product `mu_S(r) = 1{(r & S) == S}`.
    """
    n_vals = 1 << w
    lt_const = np.zeros(n_vals, dtype=np.int64)
    eq_const = np.zeros(n_vals, dtype=np.int64)
    lt_mask = np.zeros(n_vals, dtype=np.uint32)
    eq_mask = np.zeros(n_vals, dtype=np.uint32)
    for c in range(n_vals):
        # Truth tables over r in [0, 2^w), then fast Mobius transform over F_2.
        lt_anf = np.array([1 if c < r else 0 for r in range(n_vals)], np.int64)
        eq_anf = np.array([1 if c == r else 0 for r in range(n_vals)], np.int64)
        for bit in range(w):
            step = 1 << bit
            for s in range(n_vals):
                if s & step:
                    lt_anf[s] ^= lt_anf[s ^ step]
                    eq_anf[s] ^= eq_anf[s ^ step]
        lt_const[c] = lt_anf[0]
        eq_const[c] = eq_anf[0]
        m_lt = 0
        m_eq = 0
        for s in range(1, n_vals):
            if lt_anf[s]:
                m_lt |= 1 << (s - 1)
            if eq_anf[s]:
                m_eq |= 1 << (s - 1)
        lt_mask[c] = m_lt
        eq_mask[c] = m_eq
    return lt_const, eq_const, lt_mask, eq_mask


def _malten_cmp_key_bits(_world_size, n, nbits):
    """Exact storage bits per party for P^{logR, nu=4} sign (Appendix A)."""
    widths = _malten_chunks(int(nbits) - 1, MALTEN_NU)
    _, total_ands = _tree_schedule(len(widths))
    mobius_bits = sum((1 << w) - 1 for w in widths)
    # r (64) + Mobius bits + q (1) + 3 * total_ands + daBit (65).
    return int(n) * (64 + mobius_bits + 1 + 3 * total_ands + 65)


def _malten_trunc_key_bits(_world_size, n, shift):
    """Exact storage bits per party for P^{logR, nu=4} truncation."""
    widths = _malten_chunks(int(shift), MALTEN_NU)
    _, total_ands = _tree_schedule(len(widths))
    mobius_bits = sum((1 << w) - 1 for w in widths)
    # r, r_hi, r_msb (192) + Mobius bits + 3 * total_ands + daBit (65).
    return int(n) * (192 + mobius_bits + 3 * total_ands + 65)


def _build_mobius_chunks(r_u, widths):
    """Compute packed nonempty Mobius bitmasks `(n, C)` for chunks of `r_u`."""
    cols = []
    bit_pos = 0
    for w in widths:
        mask = jnp.uint64((1 << w) - 1)
        r_c = ((r_u >> jnp.uint64(bit_pos)) & mask).astype(jnp.uint32)
        s_idx = jnp.arange(1, 1 << w, dtype=jnp.uint32)[None, :]
        # mu_S(r_c) = 1{(r_c & S) == S}, packed into bit (S - 1).
        hits = ((r_c[:, None] & s_idx) == s_idx).astype(jnp.uint32)
        shifts = jnp.arange(0, (1 << w) - 1, dtype=jnp.uint32)[None, :]
        packed = jnp.sum(hits << shifts, axis=1, dtype=jnp.uint32)
        cols.append(packed.astype(DATATYPE))
        bit_pos += w
    return jnp.stack(cols, axis=1)


@prix.dealer.register_correlation(
    "generate_malten4_cmp", key_bits=_malten_cmp_key_bits, overwrite=True
)
def _gen_malten4_cmp(_world_size, rng, n, nbits):
    n = int(n)
    nbits = int(nbits)
    widths = _malten_chunks(nbits - 1, MALTEN_NU)
    _, total_ands = _tree_schedule(len(widths))
    n_words = max(1, (total_ands + 63) // 64)
    r = rng.ring((n,))
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    q = ((r_u >> jnp.uint64(nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)
    mu = _build_mobius_chunks(r_u, widths)
    a_w = rng.bits((n, n_words), bitlength=64)
    b_w = rng.bits((n, n_words), bitlength=64)
    c_w = a_w & b_w
    d = rng.bits((n,), bitlength=1)
    max_mb = (1 << max(widths)) - 1
    return rng.share_bundle(
        (r, "arithmetic"),
        (mu, "binary", max_mb),
        (q, "binary", 1),
        (a_w, "binary", 64),
        (b_w, "binary", 64),
        (c_w, "binary", 64),
        (d, "arithmetic"),
        (d, "binary", 1),
    )


@prix.dealer.register_correlation(
    "generate_malten4_trunc", key_bits=_malten_trunc_key_bits, overwrite=True
)
def _gen_malten4_trunc(_world_size, rng, n, shift):
    n = int(n)
    s = int(shift)
    widths = _malten_chunks(s, MALTEN_NU)
    _, total_ands = _tree_schedule(len(widths))
    n_words = max(1, (total_ands + 63) // 64)
    r = rng.ring((n,))
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    r_hi = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(s), DATATYPE)
    r_msb = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(63), DATATYPE)
    mu = _build_mobius_chunks(r_u, widths)
    a_w = rng.bits((n, n_words), bitlength=64)
    b_w = rng.bits((n, n_words), bitlength=64)
    c_w = a_w & b_w
    d = rng.bits((n,), bitlength=1)
    max_mb = (1 << max(widths)) - 1
    return rng.share_bundle(
        (r, "arithmetic"),
        (r_hi, "arithmetic"),
        (r_msb, "arithmetic"),
        (mu, "binary", max_mb),
        (a_w, "binary", 64),
        (b_w, "binary", 64),
        (c_w, "binary", 64),
        (d, "arithmetic"),
        (d, "binary", 1),
    )


@functools.partial(jax.jit, static_argnames=("widths", "is_rank0"))
def _malten_leaf_gp(c, mu_chunks, widths, is_rank0: bool):
    """Evaluate per-chunk `(lt_i, eq_i)` via Mobius F_2 inner products."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    g_cols = []
    p_cols = []
    bit_pos = 0
    for idx, w in enumerate(widths):
        lt_c, eq_c, lt_m, eq_m = _mobius_tables(w)
        mask = jnp.uint64((1 << w) - 1)
        c_i = ((c_u >> jnp.uint64(bit_pos)) & mask).astype(jnp.int32)
        mu_i = mu_chunks[:, idx].astype(jnp.uint32)
        lm = jnp.asarray(lt_m)[c_i]
        em = jnp.asarray(eq_m)[c_i]
        g_i = (jax.lax.population_count(mu_i & lm) & jnp.uint32(1)).astype(
            DATATYPE
        )
        p_i = (jax.lax.population_count(mu_i & em) & jnp.uint32(1)).astype(
            DATATYPE
        )
        if is_rank0:
            g_i = g_i ^ jnp.asarray(lt_c)[c_i]
            p_i = p_i ^ jnp.asarray(eq_c)[c_i]
        g_cols.append(g_i)
        p_cols.append(p_i)
        bit_pos += w
    return jnp.stack(g_cols, axis=1), jnp.stack(p_cols, axis=1)


def _eval_chunk_borrow_tree(
    c, mu_chunks, a_w, b_w, c_w, widths, is_rank0: bool
):
    """Run the `ceil(log2(C))`-round binary borrow tree over chunk bits."""
    levels, _ = _tree_schedule(len(widths))
    g, p = _malten_leaf_gp(c, mu_chunks, widths, is_rank0)
    for _k, m, has_odd, offset, n_ands in levels:
        ef_share, a, b = _level_pre_mask(g, p, a_w, b_w, m, offset, n_ands)
        ef = reveal_packed_bits(ef_share)
        g, p = _level_post_combine(
            g, p, ef, a, b, c_w, m, has_odd, offset, n_ands, is_rank0
        )
    return g[:, 0]


@functools.partial(jax.jit, static_argnames=("nbits", "is_rank0"))
def _malten_b2a_pre(c, q_bin, borrow_bit, d_bin, nbits: int, is_rank0: bool):
    """Form masked sign bit `(p ^ q ^ borrow) ^ d` for final daBit B2A."""
    shift = jnp.uint64(nbits - 1)
    p_bit = (
        (jax.lax.bitcast_convert_type(c, jnp.uint64) >> shift) & jnp.uint64(1)
    ).astype(DATATYPE)
    z_bin = (p_bit ^ q_bin ^ borrow_bit) if is_rank0 else (q_bin ^ borrow_bit)
    return z_bin ^ d_bin


def malten4_ltz(x, nbits=None, widen: bool = False):
    """Compute `1{x < 0}` via Malten et al. P^{logR, nu=4} (F_2 + daBit)."""
    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    if nbits is None:
        eff_bits = cfg_bits
    elif widen:
        eff_bits = min(64, int(nbits))
    else:
        eff_bits = min(cfg_bits, int(nbits))
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    widths = _malten_chunks(eff_bits - 1, MALTEN_NU)
    dealer = get_dealer()
    rA, mu, qB, a_w, b_w, c_w, dA, dB = dealer.generate_malten4_cmp(
        n, eff_bits, device=x.device
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + rA.share), dtype=DATATYPE)
    borrow = _eval_chunk_borrow_tree(
        c, mu.share, a_w.share, b_w.share, c_w.share, widths, is_rank0
    )
    u = reveal_packed_bits(
        _malten_b2a_pre(c, qB.share, borrow, dB.share, eff_bits, is_rank0)
    )
    z = _b2a_finish(u, dA.share, is_rank0)
    return Array.from_shares(
        z.reshape(shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def malten4_relu(x, return_ltz: bool = False):
    """Compute `max(x, 0)` (and `x < 0`) via malten4 ltz + Beaver mul."""
    is_neg = malten4_ltz(x)
    out = x - x * is_neg
    return (out, is_neg) if return_ltz else out


def malten4_max_pairwise(x, y):
    """Compute elementwise `max(x, y) = y + ReLU(x - y)` via malten4 ReLU."""
    return y + malten4_relu(x - y)


def malten4_ltz_and_abs_lt(x, width, return_neg_part: bool = False):
    """Compute `(x < 0, |x| < width[, x * (x < 0)])` in one batched ltz."""
    ltz_all = malten4_ltz(prix.stack([x, x - width, -x - width]))
    is_neg, check = ltz_all[0], ltz_all[1] + ltz_all[2] - 1
    if return_neg_part:
        return is_neg, check, x * is_neg
    return is_neg, check


def malten4_trunc(x, shift: int, round_nearest: bool = True):
    """Compute faithful deterministic right shift via P^{logR, nu=4}."""
    s = int(shift)
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=max(0, int(x.precision) - s),
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    widths = _malten_chunks(s, MALTEN_NU)
    dealer = get_dealer()
    rA, r_hi, r_msb, mu, a_w, b_w, c_w, dA, dB = dealer.generate_malten4_trunc(
        n, s, device=x.device
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    bias = jnp.int64((1 << 62) + ((1 << (s - 1)) if round_nearest else 0))
    c_sh = (x_flat + bias + rA.share) if is_rank0 else (x_flat + rA.share)
    c = to_jax(comm.get().all_reduce(c_sh), dtype=DATATYPE)
    b_lo_bin = _eval_chunk_borrow_tree(
        c, mu.share, a_w.share, b_w.share, c_w.share, widths, is_rank0
    )
    u = reveal_packed_bits(b_lo_bin ^ dB.share)
    b_lo = _b2a_finish(u, dA.share, is_rank0)
    out = _trunc_finish(c, r_hi.share, r_msb.share, b_lo, s, is_rank0)
    return Array.from_shares(
        out.reshape(shape),
        precision=max(0, int(x.precision) - s),
        device=x.device,
        ptype=Ptype.arithmetic,
    )


prix.register_comparison(
    "malten4",
    ltz=malten4_ltz,
    relu=malten4_relu,
    max_pairwise=malten4_max_pairwise,
    ltz_and_abs_lt=malten4_ltz_and_abs_lt,
    overwrite=True,
)


# ---------------------------------------------------------------------------
# 4-round chunked (nu = 4) + fan-in-4 multi-input AND tree + daBit baseline
# (ABY2.0-style multi-input AND gates over Malten et al. nu = 4 Mobius chunks)
# ---------------------------------------------------------------------------

FANIN4_MAX = 4


def _fanin4_schedule(n_chunks: int):
    """Return `(levels, total_masks, total_prods)` for a fan-in-4 borrow tree.

    Each level is a tuple of `(start, k, need_eq, m_off, n_masks, p_off,
    n_prods)` for its contiguous blocks of size `k <= 4`. Block 0 (LSB) never
    outputs `eq` (`need_eq=False`); upper blocks output `(lt, eq)`.
    """
    levels = []
    cur = int(n_chunks)
    m_off = 0
    p_off = 0
    while cur > 1:
        blocks = []
        pos = 0
        blk_idx = 0
        while pos < cur:
            k = min(FANIN4_MAX, cur - pos)
            need_eq = blk_idx > 0
            if k == 1:
                n_m, n_p = 0, 0
            else:
                n_m = 2 * k if need_eq else 2 * k - 1
                n_p = (3 * (1 << (k - 1)) - 2 * k - 1) + (
                    ((1 << (k - 1)) - 1) if need_eq else 0
                )
            blocks.append((pos, k, need_eq, m_off, n_m, p_off, n_p))
            m_off += n_m
            p_off += n_p
            pos += k
            blk_idx += 1
        levels.append(tuple(blocks))
        cur = len(blocks)
    return tuple(levels), m_off, p_off


@functools.lru_cache(maxsize=16)
def _fanin4_block_spec(k: int, need_eq: bool):
    """Precompute deg>=2 mask-product bitmasks and F_2 eval tables for a block.

    Variable layout for `k` children:
      - `0 .. k-1`: `lt_0 .. lt_{k-1}`
      - `k .. k+n_eq-1`: `eq_0..eq_{k-1}` if `need_eq`, else `eq_1..eq_{k-1}`
    All `n_vars + n_prods <= 30` bits fit in one `uint32` word.
    """
    n_vars = 2 * k if need_eq else 2 * k - 1

    def eq_bit(j: int) -> int:
        return (k + j) if need_eq else (k + j - 1)

    lt_terms = []
    for i in range(k):
        s_mask = 1 << i
        for j in range(i + 1, k):
            s_mask |= 1 << eq_bit(j)
        lt_terms.append(s_mask)
    eq_term = 0
    if need_eq:
        for j in range(k):
            eq_term |= 1 << eq_bit(j)

    deg2_set = set()
    for s_mask in lt_terms + ([eq_term] if need_eq else []):
        sub = s_mask
        while sub:
            if sub.bit_count() >= 2:
                deg2_set.add(sub)
            sub = (sub - 1) & s_mask
    deg2_masks = tuple(sorted(deg2_set))
    mask_to_pos = {1 << v: v for v in range(n_vars)}
    for idx, t_mask in enumerate(deg2_masks):
        mask_to_pos[t_mask] = n_vars + idx

    n_e = 1 << n_vars
    lt_const = np.zeros(n_e, dtype=np.int64)
    lt_w = np.zeros(n_e, dtype=np.uint32)
    eq_const = np.zeros(n_e, dtype=np.int64)
    eq_w = np.zeros(n_e, dtype=np.uint32)
    for e_val in range(n_e):
        lc = 0
        lw = 0
        for s_mask in lt_terms:
            # Subset T of S contributes iff all bits in S \ T are 1 in e_val.
            sub = s_mask
            while True:
                comp = s_mask ^ sub
                if (e_val & comp) == comp:
                    if sub == 0:
                        lc ^= 1
                    else:
                        lw ^= 1 << mask_to_pos[sub]
                if sub == 0:
                    break
                sub = (sub - 1) & s_mask
        lt_const[e_val] = lc
        lt_w[e_val] = lw
        if need_eq:
            ec = 0
            ew = 0
            sub = eq_term
            while True:
                comp = eq_term ^ sub
                if (e_val & comp) == comp:
                    if sub == 0:
                        ec ^= 1
                    else:
                        ew ^= 1 << mask_to_pos[sub]
                if sub == 0:
                    break
                sub = (sub - 1) & eq_term
            eq_const[e_val] = ec
            eq_w[e_val] = ew
    return deg2_masks, lt_const, lt_w, eq_const, eq_w


def _malten4_4in_cmp_key_bits(_world_size, n, nbits):
    """Exact storage bits per party for 4-round chunked + 4-in AND sign."""
    widths = _malten_chunks(int(nbits) - 1, MALTEN_NU)
    _, n_masks, n_prods = _fanin4_schedule(len(widths))
    mobius_bits = sum((1 << w) - 1 for w in widths)
    # r (64) + Mobius + q (1) + tree masks + deg>=2 products + daBit (65).
    return int(n) * (64 + mobius_bits + 1 + n_masks + n_prods + 65)


def _malten4_4in_trunc_key_bits(_world_size, n, shift):
    """Exact storage bits per party for 3-round chunked + 4-in AND trunc."""
    widths = _malten_chunks(int(shift), MALTEN_NU)
    _, n_masks, n_prods = _fanin4_schedule(len(widths))
    mobius_bits = sum((1 << w) - 1 for w in widths)
    # r, r_hi, r_msb (192) + Mobius + tree masks + deg>=2 products + daBit (65).
    return int(n) * (192 + mobius_bits + n_masks + n_prods + 65)


@functools.partial(jax.jit, static_argnames=("levels", "total_prods"))
def _gen_fanin4_prods(m_w, levels, total_prods: int):
    """Compute packed degree>=2 mask products `(n, p_words)` from `m_w`."""
    n = m_w.shape[0]
    p_words = max(1, (total_prods + 63) // 64)
    p_acc = jnp.zeros((n, p_words), dtype=jnp.uint64)
    m_u = jax.lax.bitcast_convert_type(m_w, jnp.uint64)
    for blocks in levels:
        for _pos, k, need_eq, m_off, n_m, p_off, n_p in blocks:
            if k <= 1:
                continue
            deg2_masks, *_ = _fanin4_block_spec(k, need_eq)
            # Pack block's n_m mask bits into a single uint32 per element.
            m_idx = jnp.arange(m_off, m_off + n_m, dtype=jnp.int32)
            m_bits = (
                (m_u[:, m_idx >> 6] >> (m_idx & 63).astype(jnp.uint64))
                & jnp.uint64(1)
            ).astype(jnp.uint32)
            m_shifts = jnp.arange(n_m, dtype=jnp.uint32)[None, :]
            m_packed = jnp.sum(m_bits << m_shifts, axis=1, dtype=jnp.uint32)
            t_arr = jnp.asarray(deg2_masks, dtype=jnp.uint32)[None, :]
            # Product over T equals 1 iff (m_packed & T) == T.
            prods = ((m_packed[:, None] & t_arr) == t_arr).astype(jnp.uint64)
            bit_pos = np.arange(p_off, p_off + n_p, dtype=np.int32)
            for w_idx in sorted(set(bit_pos >> 6)):
                sel = np.where((bit_pos >> 6) == w_idx)[0]
                sh = jnp.asarray(bit_pos[sel] & 63, dtype=jnp.uint64)[None, :]
                word = jnp.sum(prods[:, sel] << sh, axis=1, dtype=jnp.uint64)
                p_acc = p_acc.at[:, int(w_idx)].set(p_acc[:, int(w_idx)] | word)
    return jax.lax.bitcast_convert_type(p_acc, DATATYPE)


@prix.dealer.register_correlation(
    "generate_malten4_4in_cmp",
    key_bits=_malten4_4in_cmp_key_bits,
    overwrite=True,
)
def _gen_malten4_4in_cmp(_world_size, rng, n, nbits):
    n = int(n)
    nbits = int(nbits)
    widths = _malten_chunks(nbits - 1, MALTEN_NU)
    levels, n_masks, n_prods = _fanin4_schedule(len(widths))
    m_words = max(1, (n_masks + 63) // 64)
    r = rng.ring((n,))
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    q = ((r_u >> jnp.uint64(nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)
    mu = _build_mobius_chunks(r_u, widths)
    m_w = rng.bits((n, m_words), bitlength=64)
    p_w = _gen_fanin4_prods(m_w, levels, n_prods)
    d = rng.bits((n,), bitlength=1)
    max_mb = (1 << max(widths)) - 1
    return rng.share_bundle(
        (r, "arithmetic"),
        (mu, "binary", max_mb),
        (q, "binary", 1),
        (m_w, "binary", 64),
        (p_w, "binary", 64),
        (d, "arithmetic"),
        (d, "binary", 1),
    )


@prix.dealer.register_correlation(
    "generate_malten4_4in_trunc",
    key_bits=_malten4_4in_trunc_key_bits,
    overwrite=True,
)
def _gen_malten4_4in_trunc(_world_size, rng, n, shift):
    n = int(n)
    s = int(shift)
    widths = _malten_chunks(s, MALTEN_NU)
    levels, n_masks, n_prods = _fanin4_schedule(len(widths))
    m_words = max(1, (n_masks + 63) // 64)
    r = rng.ring((n,))
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    r_hi = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(s), DATATYPE)
    r_msb = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(63), DATATYPE)
    mu = _build_mobius_chunks(r_u, widths)
    m_w = rng.bits((n, m_words), bitlength=64)
    p_w = _gen_fanin4_prods(m_w, levels, n_prods)
    d = rng.bits((n,), bitlength=1)
    max_mb = (1 << max(widths)) - 1
    return rng.share_bundle(
        (r, "arithmetic"),
        (r_hi, "arithmetic"),
        (r_msb, "arithmetic"),
        (mu, "binary", max_mb),
        (m_w, "binary", 64),
        (p_w, "binary", 64),
        (d, "arithmetic"),
        (d, "binary", 1),
    )


@functools.partial(jax.jit, static_argnames=("blocks",))
def _fanin4_level_pre(g, p, m_w, blocks):
    """Mask all active block inputs for one fan-in-4 tree level."""
    parts = []
    for pos, k, need_eq, m_off, n_m, _p_off, _n_p in blocks:
        if k <= 1:
            continue
        eq_slice = p[:, pos : pos + k] if need_eq else p[:, pos + 1 : pos + k]
        y_blk = jnp.concatenate([g[:, pos : pos + k], eq_slice], axis=1)
        m_blk = _unpack_triple_slice(m_w, m_off, n_m)
        parts.append(y_blk ^ m_blk)
    return jnp.concatenate(parts, axis=1)


@functools.partial(jax.jit, static_argnames=("blocks", "is_rank0"))
def _fanin4_level_post(g, p, e_lvl, m_w, p_w, blocks, is_rank0: bool):
    """Reconstruct next-level `(g, p)` locally from opened `e_lvl`."""
    n = g.shape[0]
    g_next = []
    p_next = []
    e_off = 0
    for pos, k, need_eq, m_off, n_m, p_off, n_p in blocks:
        if k == 1:
            g_next.append(g[:, pos])
            p_next.append(p[:, pos])
            continue
        _, lt_c, lt_w, eq_c, eq_w = _fanin4_block_spec(k, need_eq)
        e_blk = e_lvl[:, e_off : e_off + n_m].astype(jnp.int32)
        e_off += n_m
        e_shifts = jnp.arange(n_m, dtype=jnp.int32)[None, :]
        e_idx = jnp.sum(e_blk << e_shifts, axis=1)

        m_blk = _unpack_triple_slice(m_w, m_off, n_m).astype(jnp.uint32)
        p_blk = _unpack_triple_slice(p_w, p_off, n_p).astype(jnp.uint32)
        mp = jnp.concatenate([m_blk, p_blk], axis=1)
        mp_shifts = jnp.arange(n_m + n_p, dtype=jnp.uint32)[None, :]
        mp_packed = jnp.sum(mp << mp_shifts, axis=1, dtype=jnp.uint32)

        lw = jnp.asarray(lt_w)[e_idx]
        g_b = (jax.lax.population_count(mp_packed & lw) & jnp.uint32(1)).astype(
            DATATYPE
        )
        if is_rank0:
            g_b = g_b ^ jnp.asarray(lt_c)[e_idx]
        g_next.append(g_b)
        if need_eq:
            ew = jnp.asarray(eq_w)[e_idx]
            p_b = (
                jax.lax.population_count(mp_packed & ew) & jnp.uint32(1)
            ).astype(DATATYPE)
            if is_rank0:
                p_b = p_b ^ jnp.asarray(eq_c)[e_idx]
            p_next.append(p_b)
        else:
            p_next.append(jnp.zeros((n,), dtype=DATATYPE))
    return jnp.stack(g_next, axis=1), jnp.stack(p_next, axis=1)


def _eval_fanin4_borrow_tree(c, mu_chunks, m_w, p_w, widths, is_rank0: bool):
    """Run the fan-in-4 multi-input AND borrow tree over `widths` chunks."""
    levels, _, _ = _fanin4_schedule(len(widths))
    g, p = _malten_leaf_gp(c, mu_chunks, widths, is_rank0)
    for blocks in levels:
        e_share = _fanin4_level_pre(g, p, m_w, blocks)
        e_lvl = reveal_packed_bits(e_share)
        g, p = _fanin4_level_post(g, p, e_lvl, m_w, p_w, blocks, is_rank0)
    return g[:, 0]


def malten4_4in_ltz(x, nbits=None, widen: bool = False):
    """Compute `1{x < 0}` via nu=4 Mobius chunks + 4-input AND tree + daBit."""
    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    if nbits is None:
        eff_bits = cfg_bits
    elif widen:
        eff_bits = min(64, int(nbits))
    else:
        eff_bits = min(cfg_bits, int(nbits))
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    widths = _malten_chunks(eff_bits - 1, MALTEN_NU)
    dealer = get_dealer()
    rA, mu, qB, m_w, p_w, dA, dB = dealer.generate_malten4_4in_cmp(
        n, eff_bits, device=x.device
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + rA.share), dtype=DATATYPE)
    borrow = _eval_fanin4_borrow_tree(
        c, mu.share, m_w.share, p_w.share, widths, is_rank0
    )
    u = reveal_packed_bits(
        _malten_b2a_pre(c, qB.share, borrow, dB.share, eff_bits, is_rank0)
    )
    z = _b2a_finish(u, dA.share, is_rank0)
    return Array.from_shares(
        z.reshape(shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def malten4_4in_relu(x, return_ltz: bool = False):
    """Compute `max(x, 0)` (and `x < 0`) via 4-round ltz + Beaver mul."""
    is_neg = malten4_4in_ltz(x)
    out = x - x * is_neg
    return (out, is_neg) if return_ltz else out


def malten4_4in_max_pairwise(x, y):
    """Compute elementwise `max(x, y) = y + ReLU(x - y)` via 4-in AND ReLU."""
    return y + malten4_4in_relu(x - y)


def malten4_4in_ltz_and_abs_lt(x, width, return_neg_part: bool = False):
    """Compute `(x < 0, |x| < width[, x * (x < 0)])` in one batched ltz."""
    ltz_all = malten4_4in_ltz(prix.stack([x, x - width, -x - width]))
    is_neg, check = ltz_all[0], ltz_all[1] + ltz_all[2] - 1
    if return_neg_part:
        return is_neg, check, x * is_neg
    return is_neg, check


def malten4_4in_trunc(x, shift: int, round_nearest: bool = True):
    """Compute faithful deterministic right shift via nu=4 + 4-in AND."""
    s = int(shift)
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=max(0, int(x.precision) - s),
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    widths = _malten_chunks(s, MALTEN_NU)
    dealer = get_dealer()
    rA, r_hi, r_msb, mu, m_w, p_w, dA, dB = dealer.generate_malten4_4in_trunc(
        n, s, device=x.device
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    bias = jnp.int64((1 << 62) + ((1 << (s - 1)) if round_nearest else 0))
    c_sh = (x_flat + bias + rA.share) if is_rank0 else (x_flat + rA.share)
    c = to_jax(comm.get().all_reduce(c_sh), dtype=DATATYPE)
    b_lo_bin = _eval_fanin4_borrow_tree(
        c, mu.share, m_w.share, p_w.share, widths, is_rank0
    )
    u = reveal_packed_bits(b_lo_bin ^ dB.share)
    b_lo = _b2a_finish(u, dA.share, is_rank0)
    out = _trunc_finish(c, r_hi.share, r_msb.share, b_lo, s, is_rank0)
    return Array.from_shares(
        out.reshape(shape),
        precision=max(0, int(x.precision) - s),
        device=x.device,
        ptype=Ptype.arithmetic,
    )


prix.register_comparison(
    "malten4_4in",
    ltz=malten4_4in_ltz,
    relu=malten4_4in_relu,
    max_pairwise=malten4_4in_max_pairwise,
    ltz_and_abs_lt=malten4_4in_ltz_and_abs_lt,
    overwrite=True,
)

"""Dealer-assisted 2-round comparison and equality without FSS.

Selected with `mpc.cmp: onehot`. Computes the sign (`ltz`) or zero test
(`eqz`) of an arithmetic share x with |x| < 2^(n-1), n = `mpc.cmp_bits`, in two
rounds, with the output in arithmetic shares (no B2A).

Dealer material (input-independent, single use), per element:
  r       arithmetic shares of a uniform r in Z_2^64 (only r mod 2^n matters)
  oh      XOR shares of onehot(r_i) for every `chunk_bits`-bit chunk r_i of r,
          bit-packed
  m       XOR shares of fresh uniform mask bits m_k, one per variable y_k below
  G       arithmetic shares of the monomials:
          - eqz: M_T = prod_{k in T} m_k
          - ltz: G_0 = q and G_T = (1 - 2q) prod_{k in T} m_k for T != 0
            (q = MSB_n(r)), folding q into G so G needs only |monos| words

Round 1 opens x + r (uniform). With c = (x + r) mod 2^n, c_i its chunks, the
parties get locally XOR shares of eq_i = [c_i = r_i] = onehot(r_i)[c_i] and
lt_i = [c_i < r_i] = XOR_{v > c_i} onehot(r_i)[v].
Round 2 opens e_k = y_k XOR m_k (uniform, bit-packed). Since
y_k = e_k + (1 - 2 e_k) m_k is affine in m_k with public coefficients, every
multilinear polynomial in the y_k is a public linear combination of the
monomials M_T, so its arithmetic shares are local:
  ltz: x < 0  <=>  MSB_n(x) = MSB_n(c) XOR q XOR B,
       B = [c mod 2^(n-1) < r mod 2^(n-1)]
       B = sum_i lt_i prod_{j > i} eq_j   (chunks of the low n-1 bits; the
       terms are mutually exclusive, so the sum is exact). With
       p = MSB_n(c) and
       q XOR B = alpha_0 + (1 - 2 alpha_0) q + sum_{T!=0} alpha_T (1 - 2q) M_T:
       z = p + (1 - 2p) (q XOR B).
  eqz: x == 0 <=> c = r mod 2^n <=> prod_i eq_i  (chunks of all n bits).

Security (semi-honest, non-colluding dealer): x + r and every e_k are uniform
and independent of x, and the dealer receives nothing, so a simulator samples
every opening uniformly.
Correctness: exact for |x| < 2^(n-1) (ltz) or for x != 0 mod 2^n unless x == 0
(eqz); outside that range the result is wrong but nothing leaks.

Costs per element: 2 rounds, 8 B + V/8 B online (V = 2C - 1 bits for ltz, C
for eqz, C = number of chunks); dealer material
8 (1 + |G|) + C 2^chunk_bits / 8 + 8 B.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

DATATYPE = jnp.int64


class Layout(NamedTuple):
    """Static shape of one comparison: chunks, variables and monomials."""

    kind: str  # "ltz" | "eqz"
    nbits: int
    chunk_bits: int
    chunks: tuple  # ((lo, width), ...) from least significant
    words: int  # 64-bit words per packed one-hot chunk
    nvars: int
    lt_var: tuple  # variable index of lt_i (ltz), per chunk
    eq_var: tuple  # variable index of eq_i, per chunk (-1 when unused)
    monos: tuple  # monomial bitmasks T over the variables, in G order


@functools.cache
def layout(kind, nbits, chunk_bits):
    """The `Layout` of an `ltz` or `eqz` comparison of width `nbits`."""
    nbits, chunk_bits = int(nbits), int(chunk_bits)
    if kind not in ("ltz", "eqz"):
        raise ValueError(
            f"onehot comparison kind must be ltz or eqz, got {kind!r}"
        )
    if not 2 <= nbits <= 64:
        raise ValueError(f"mpc.cmp_bits must be in [2, 64], got {nbits}")
    if not 1 <= chunk_bits <= 16:
        raise ValueError(
            f"mpc.cmp_chunk_bits must be in [1, 16], got {chunk_bits}"
        )
    span = nbits - 1 if kind == "ltz" else nbits
    chunks = tuple(
        (lo, min(chunk_bits, span - lo)) for lo in range(0, span, chunk_bits)
    )
    n_c = len(chunks)
    words = max(1, (1 << chunk_bits) // 64)
    if kind == "ltz":
        lt_var = tuple(range(n_c))
        eq_var = (-1,) + tuple(n_c + i - 1 for i in range(1, n_c))
        nvars = 2 * n_c - 1
        # B = lt_{C-1} + eq_{C-1} (lt_{C-2} + eq_{C-2} (... + eq_1 lt_0)),
        # each y = a + b m. Built in Horner order (monos[0] == 0) so _coeffs
        # evaluates blocks without dictionary lookups.
        monos = [0, 1 << lt_var[0]]
        for i in range(1, n_c):
            eq_bit = 1 << eq_var[i]
            monos = monos + [t | eq_bit for t in monos] + [1 << lt_var[i]]
    else:
        lt_var = ()
        eq_var = tuple(range(n_c))
        nvars = n_c
        monos = [0]
        for i in range(n_c):
            eq_bit = 1 << eq_var[i]
            monos = monos + [t | eq_bit for t in monos]
    if nvars > 63:
        raise ValueError("too many comparison chunks; raise mpc.cmp_chunk_bits")
    return Layout(
        kind,
        nbits,
        chunk_bits,
        chunks,
        words,
        nvars,
        lt_var,
        eq_var,
        tuple(monos),
    )


def material_width(lay):
    """Columns per element of the packed (oh | G) block."""
    return len(lay.chunks) * lay.words + len(lay.monos)


def preproc_bits(lay, n):
    """Dealer bits per party for n elements: r, m, oh and G words."""
    return 64 * n * (2 + material_width(lay))


def _chunk_vals(v_u64, lay):
    return jnp.stack(
        [
            (v_u64 >> jnp.uint64(lo)) & jnp.uint64((1 << w) - 1)
            for lo, w in lay.chunks
        ],
        axis=-1,
    )  # (N, C) uint64


@functools.partial(jax.jit, static_argnames=("lay",))
def dealer_material(r, m, lay):
    """Return the cleartext (oh, G) block for masks r and mask bits m.

    r and m are int64 of shape (N,). The result is one (N, material_width)
    int64 block: oh words then G. For ltz, q is folded directly into G
    (G_0 = q, G_T = (1 - 2q) M_T for T != 0).
    """
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    rv = _chunk_vals(r_u, lay)  # (N, C)
    word = (rv >> jnp.uint64(6)).astype(jnp.int32)
    bit = jnp.uint64(1) << (rv & jnp.uint64(63))
    widx = jnp.arange(lay.words, dtype=jnp.int32)
    oh = jnp.where(
        word[..., None] == widx, bit[..., None], jnp.uint64(0)
    )  # (N, C, W)
    oh = jax.lax.bitcast_convert_type(oh, DATATYPE).reshape(r.shape[0], -1)
    monos = jnp.asarray(np.asarray(lay.monos, dtype=np.int64))
    g = ((m[:, None] & monos[None, :]) == monos[None, :]).astype(
        DATATYPE
    )  # (N, M)
    if lay.kind == "ltz":
        q = ((r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        g = g * (1 - 2 * q)[:, None]
        g = g.at[:, 0].set(q)
    return jnp.concatenate([oh, g], axis=1)


def split_material(packed, lay):
    """(oh (N, C, W), G (N, |G|)) views of a packed share block."""
    n = packed.shape[0]
    cw = len(lay.chunks) * lay.words
    oh = packed[:, :cw].reshape(n, len(lay.chunks), lay.words)
    return oh, packed[:, cw:]


def combine_shares(value, rand, lay, is_rank0):
    """Return party 0's share of the packed block (`value` less `rand`).

    oh words are XOR-shared and G words additively shared with party 1's
    `rand`.
    """
    cw = len(lay.chunks) * lay.words
    oh = value[:, :cw] ^ rand[:, :cw]
    g = value[:, cw:] - rand[:, cw:]
    return jnp.concatenate([oh, g], axis=1)


@functools.partial(jax.jit, static_argnames=("lay",))
def masked_bits(c, oh_share, m_share, lay):
    """Local round-1 step: this party's XOR shares of e_k = y_k ^ m_k.

    Returned as (N, V) int64 bits.
    """
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    cv = _chunk_vals(c_u, lay)  # (N, C) public
    oh_u = jax.lax.bitcast_convert_type(oh_share, jnp.uint64)  # (N, C, W)
    widx = jnp.arange(lay.words, dtype=jnp.uint64)
    cw = (cv >> jnp.uint64(6))[..., None]  # word of c_i
    cb = (cv & jnp.uint64(63))[..., None]  # bit of c_i
    eq = ((oh_u >> cb) & jnp.uint64(1)) * (widx == cw)
    eq = jnp.sum(eq, axis=-1)  # (N, C): bit c_i of the one-hot share
    cols = [None] * lay.nvars
    for i, v in enumerate(lay.eq_var):
        if v >= 0:
            cols[v] = eq[:, i]
    if lay.kind == "ltz":
        # bits strictly above c_i: whole words above c_i's word, and in it
        # bits > cb
        hi_in_word = jnp.where(
            cb == jnp.uint64(63),
            jnp.uint64(0),
            ~((jnp.uint64(2) << cb) - jnp.uint64(1)),
        )
        mask = jnp.where(
            widx > cw,
            ~jnp.uint64(0),
            jnp.where(widx == cw, hi_in_word, jnp.uint64(0)),
        )
        par = jax.lax.population_count(oh_u & mask) & jnp.uint64(1)
        lt = jnp.bitwise_xor.reduce(par, axis=-1)  # (N, C)
        for i, v in enumerate(lay.lt_var):
            cols[v] = lt[:, i]
    y = jnp.stack(cols, axis=-1).astype(DATATYPE)  # (N, V)
    shifts = jnp.arange(lay.nvars, dtype=DATATYPE)
    mb = (m_share[:, None] >> shifts[None, :]) & jnp.int64(1)
    return y ^ mb


def _coeffs(e, lay):
    """Return the output's public coefficients alpha_T, (N, |monos|)."""
    a = e  # y_k = a_k + b_k m_k
    b = 1 - 2 * e
    if lay.kind == "ltz":
        k0 = lay.lt_var[0]
        c = jnp.stack([a[:, k0], b[:, k0]], axis=1)
        for i in range(1, len(lay.chunks)):
            ke, kl = lay.eq_var[i], lay.lt_var[i]
            c = jnp.concatenate(
                [
                    c * a[:, ke : ke + 1],
                    c * b[:, ke : ke + 1],
                    b[:, kl : kl + 1],
                ],
                axis=1,
            )
            c = c.at[:, 0].add(a[:, kl])
        return c
    c = jnp.ones((e.shape[0], 1), dtype=DATATYPE)
    for ke in lay.eq_var:
        c = jnp.concatenate(
            [c * a[:, ke : ke + 1], c * b[:, ke : ke + 1]], axis=1
        )
    return c


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def output_share(c, e, g_share, lay, is_rank0):
    """Local round-2 step: arithmetic share of [x < 0] or [x == 0]."""
    alpha = _coeffs(e, lay)  # (N, M), lay.monos[0] == 0
    if lay.kind == "eqz":
        return jnp.sum(alpha * g_share, axis=1)
    a0 = alpha[:, 0]
    alpha = alpha.at[:, 0].set(1 - 2 * a0)
    zp = jnp.sum(alpha * g_share, axis=1)  # (q XOR B) - a0
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)
    z = (1 - 2 * p) * zp
    return z + p + (1 - 2 * p) * a0 if is_rank0 else z

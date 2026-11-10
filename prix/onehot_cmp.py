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
_ONEHOT_EVAL_CHUNK = 1 << 15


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


# ---------------------------------------------------------------------------
# Prototype Improvements (V2): Balanced Chunks, CDF Step Bitmasking,
# Fused ReLU / Max, and Shared-r Multi-Threshold Comparisons
# ---------------------------------------------------------------------------


class LayoutV2(NamedTuple):
    """Static shape of optimized comparison: DP-balanced chunks and CDF."""

    kind: str  # "ltz" | "eqz"
    nbits: int
    chunk_widths: tuple  # (w_0, w_1, ..., w_{C-1}) from least significant
    chunks: tuple  # ((lo, width), ...) from least significant
    chunk_words: tuple  # words per chunk
    total_words: int
    nvars: int
    lt_var: tuple
    eq_var: tuple
    monos: tuple  # monomial bitmasks in Horner order
    f2_monos: bool = False


@functools.cache
def balanced_layout(
    kind: str = "ltz",
    nbits: int = 48,
    max_chunk: int = 10,
    f2_monos: bool = False,
) -> LayoutV2:
    """Find the optimal chunk layout minimizing dealer preprocessing bytes."""
    nbits = int(nbits)
    max_chunk = int(max_chunk)
    if kind not in ("ltz", "eqz"):
        raise ValueError(f"kind must be 'ltz' or 'eqz', got {kind!r}")
    if not 2 <= nbits <= 64:
        raise ValueError(f"nbits must be in [2, 64], got {nbits}")
    if not 2 <= max_chunk <= 16:
        raise ValueError(f"max_chunk must be in [2, 16], got {max_chunk}")
    span = nbits - 1 if kind == "ltz" else nbits
    min_c = (span + max_chunk - 1) // max_chunk
    best_cost = None
    best_widths = None
    for c in range(min_c, span + 1):
        q = span // c
        rem = span % c
        if q + (1 if rem > 0 else 0) > max_chunk:
            continue
        widths = (q,) * (c - rem) + (q + 1,) * rem
        lut_words = sum(max(1, (1 << w) // 64) for w in widths)
        if kind == "ltz":
            n_monos = 3 * (1 << (c - 1)) - 1 if c >= 2 else 2
        else:
            n_monos = 1 << c
        mono_words = (n_monos + 63) // 64 if f2_monos else n_monos
        cost = (lut_words + mono_words, c)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_widths = widths

    if best_widths is None:
        raise ValueError(
            f"No valid partition found for {nbits} bits, max {max_chunk}"
        )

    n_c = len(best_widths)
    chunks = []
    curr = 0
    for w in best_widths:
        chunks.append((curr, w))
        curr += w
    chunks = tuple(chunks)
    chunk_words = tuple(max(1, (1 << w) // 64) for w in best_widths)
    total_words = sum(chunk_words)

    if kind == "ltz":
        lt_var = tuple(range(n_c))
        eq_var = (-1,) + tuple(n_c + i - 1 for i in range(1, n_c))
        nvars = 2 * n_c - 1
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

    return LayoutV2(
        kind=kind,
        nbits=nbits,
        chunk_widths=best_widths,
        chunks=chunks,
        chunk_words=chunk_words,
        total_words=total_words,
        nvars=nvars,
        lt_var=lt_var,
        eq_var=eq_var,
        monos=tuple(monos),
        f2_monos=f2_monos,
    )


@functools.cache
def fixed_v2_layout(
    kind: str = "ltz",
    nbits: int = 48,
    chunk_bits: int = 8,
    f2_monos: bool = False,
) -> LayoutV2:
    """Fixed-width chunk layout for ablation studies."""
    nbits = int(nbits)
    chunk_bits = int(chunk_bits)
    if kind not in ("ltz", "eqz"):
        raise ValueError(f"kind must be 'ltz' or 'eqz', got {kind!r}")
    if not 2 <= nbits <= 64:
        raise ValueError(f"nbits must be in [2, 64], got {nbits}")
    if not 1 <= chunk_bits <= 16:
        raise ValueError(f"chunk_bits must be in [1, 16], got {chunk_bits}")
    span = nbits - 1 if kind == "ltz" else nbits
    chunks = tuple(
        (lo, min(chunk_bits, span - lo)) for lo in range(0, span, chunk_bits)
    )
    widths = tuple(w for _, w in chunks)
    n_c = len(chunks)
    chunk_words = tuple(max(1, (1 << w) // 64) for w in widths)
    total_words = sum(chunk_words)

    if kind == "ltz":
        lt_var = tuple(range(n_c))
        eq_var = (-1,) + tuple(n_c + i - 1 for i in range(1, n_c))
        nvars = 2 * n_c - 1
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

    return LayoutV2(
        kind=kind,
        nbits=nbits,
        chunk_widths=widths,
        chunks=chunks,
        chunk_words=chunk_words,
        total_words=total_words,
        nvars=nvars,
        lt_var=lt_var,
        eq_var=eq_var,
        monos=tuple(monos),
        f2_monos=f2_monos,
    )


def resolve_v2_layout(
    kind: str = "ltz",
    nbits: int = 48,
    chunk_bits: int = 0,
    f2_monos: bool = False,
) -> LayoutV2:
    """Resolve layout: chunk_bits=0 picks DP-balanced layout; >0 fixed width."""
    chunk_bits = int(chunk_bits)
    if chunk_bits == 0:
        return balanced_layout(
            kind=kind, nbits=nbits, max_chunk=10, f2_monos=f2_monos
        )
    return fixed_v2_layout(
        kind=kind, nbits=nbits, chunk_bits=chunk_bits, f2_monos=f2_monos
    )


def v2_mono_words(lay: LayoutV2) -> int:
    """Number of words for monomials G (bit-packed if f2_monos)."""
    if lay.f2_monos:
        return (len(lay.monos) + 63) // 64
    return len(lay.monos)


def v2_material_width(lay: LayoutV2, include_fused_relu: bool = False) -> int:
    """Columns per element of the packed material block."""
    if lay.f2_monos and include_fused_relu:
        raise ValueError(
            "include_fused_relu requires arithmetic monomials (f2_monos=False)"
        )
    factor = 2 if include_fused_relu else 1
    return lay.total_words + factor * v2_mono_words(lay)


def v2_preproc_bits(
    lay: LayoutV2, n: int, include_fused_relu: bool = False
) -> int:
    """Dealer bits per party for n elements."""
    return 64 * n * (2 + v2_material_width(lay, include_fused_relu))


def v2_multi_preproc_bits(lay: LayoutV2, n: int, k_thresholds: int) -> int:
    """Dealer bits per party for n elements across k thresholds."""
    return (
        64
        * n
        * (1 + k_thresholds + lay.total_words + k_thresholds * len(lay.monos))
    )


def _v2_chunk_vals(v_u64, lay: LayoutV2):
    return jnp.stack(
        [
            (v_u64 >> jnp.uint64(lo)) & jnp.uint64((1 << w) - 1)
            for lo, w in lay.chunks
        ],
        axis=-1,
    )


@functools.partial(jax.jit, static_argnames=("lay", "include_fused_relu"))
def cdf_dealer_material(r, m, lay: LayoutV2, include_fused_relu: bool = False):
    """Return the cleartext (cdf, G[, H]) block using CDF step representation.

    r and m are int64 of shape (N,).
    """
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    rv = _v2_chunk_vals(r_u, lay)
    cdf_parts = []
    for i, (_, _) in enumerate(lay.chunks):
        words_i = lay.chunk_words[i]
        r_val = rv[:, i]
        widx = jnp.arange(words_i, dtype=jnp.uint64)
        lo = widx[None, :] * jnp.uint64(64)
        diff = jnp.clip(
            jnp.where(
                r_val[:, None] >= lo,
                r_val[:, None] - lo,
                jnp.uint64(0),
            ),
            0,
            64,
        )
        part = jnp.where(
            diff == 64,
            jnp.uint64(0xFFFFFFFFFFFFFFFF),
            (jnp.uint64(1) << (diff & jnp.uint64(63))) - jnp.uint64(1),
        )
        cdf_parts.append(part)
    cdf_u = jnp.concatenate(cdf_parts, axis=1)
    cdf = jax.lax.bitcast_convert_type(cdf_u, DATATYPE)

    monos = jnp.asarray(np.asarray(lay.monos, dtype=np.int64))
    if lay.f2_monos:
        g_bits = ((m[:, None] & monos[None, :]) == monos[None, :]).astype(
            jnp.uint64
        )
        if lay.kind == "ltz":
            q = (r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)
            g_bits = g_bits.at[:, 0].set(q)
        mw = v2_mono_words(lay)
        pad_len = mw * 64 - len(lay.monos)
        if pad_len > 0:
            g_bits = jnp.pad(g_bits, ((0, 0), (0, pad_len)))
        shifts = jnp.arange(64, dtype=jnp.uint64)
        g_packed_u = jnp.bitwise_or.reduce(
            g_bits.reshape(r.shape[0], mw, 64) << shifts[None, None, :],
            axis=-1,
        )
        g_packed = jax.lax.bitcast_convert_type(g_packed_u, DATATYPE)
        return jnp.concatenate([cdf, g_packed], axis=1)

    g = ((m[:, None] & monos[None, :]) == monos[None, :]).astype(DATATYPE)
    if lay.kind == "ltz":
        q = ((r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        g = g * (1 - 2 * q)[:, None]
        g = g.at[:, 0].set(q)

    if include_fused_relu:
        h = g * r[:, None]
        return jnp.concatenate([cdf, g, h], axis=1)
    return jnp.concatenate([cdf, g], axis=1)


def split_v2_material(packed, lay: LayoutV2, include_fused_relu: bool = False):
    """(cdf, G[, H]) views of a packed share block."""
    cdf = packed[:, : lay.total_words]
    mw = v2_mono_words(lay)
    g = packed[:, lay.total_words : lay.total_words + mw]
    if include_fused_relu:
        h = packed[:, lay.total_words + mw :]
        return cdf, g, h
    return cdf, g


def combine_v2_shares(
    value, rand, lay: LayoutV2, include_fused_relu: bool = False
):
    """Return party 0's share of the packed block."""
    if lay.f2_monos:
        return value ^ rand
    tw = lay.total_words
    cdf = value[:, :tw] ^ rand[:, :tw]
    arith = value[:, tw:] - rand[:, tw:]
    return jnp.concatenate([cdf, arith], axis=1)


@functools.partial(jax.jit, static_argnames=("lay",))
def cdf_dealer_material_single_g(r, m_single, lay: LayoutV2):
    """Compute arithmetic G for one mask m_single and mask r."""
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    monos = jnp.asarray(np.asarray(lay.monos, dtype=np.int64))
    g = ((m_single[:, None] & monos[None, :]) == monos[None, :]).astype(
        DATATYPE
    )
    if lay.kind == "ltz":
        q = ((r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        g = g * (1 - 2 * q)[:, None]
        g = g.at[:, 0].set(q)
    return g


@functools.partial(jax.jit, static_argnames=("lay",))
def cdf_multi_dealer_material(r, m_multi, lay: LayoutV2):
    """Return (cdf, G_0, ..., G_{K-1}) sharing r and cdf across K thresholds."""
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    rv = _v2_chunk_vals(r_u, lay)
    cdf_parts = []
    for i, (_, _) in enumerate(lay.chunks):
        words_i = lay.chunk_words[i]
        r_val = rv[:, i]
        widx = jnp.arange(words_i, dtype=jnp.uint64)
        lo = widx[None, :] * jnp.uint64(64)
        diff = jnp.clip(
            jnp.where(
                r_val[:, None] >= lo,
                r_val[:, None] - lo,
                jnp.uint64(0),
            ),
            0,
            64,
        )
        part = jnp.where(
            diff == 64,
            jnp.uint64(0xFFFFFFFFFFFFFFFF),
            (jnp.uint64(1) << (diff & jnp.uint64(63))) - jnp.uint64(1),
        )
        cdf_parts.append(part)
    cdf_u = jnp.concatenate(cdf_parts, axis=1)
    cdf = jax.lax.bitcast_convert_type(cdf_u, DATATYPE)

    k_thresh = m_multi.shape[1]
    g_list = [
        cdf_dealer_material_single_g(r, m_multi[:, t], lay)
        for t in range(k_thresh)
    ]
    return jnp.concatenate([cdf] + g_list, axis=1)


@functools.partial(jax.jit, static_argnames=("lay",))
def _cdf_masked_bits_block(c, cdf_share, m_share, lay: LayoutV2):
    """Local round-1 block: XOR shares of e_k = y_k ^ m_k using CDF."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    cv = _v2_chunk_vals(c_u, lay)
    cdf_u = jax.lax.bitcast_convert_type(cdf_share, jnp.uint64)

    cols = [None] * lay.nvars
    offset = 0
    for i, (_, _) in enumerate(lay.chunks):
        w_i = lay.chunk_words[i]
        chunk_words = cdf_u[:, offset : offset + w_i]
        offset += w_i

        c_val = cv[:, i]
        w_idx = (c_val >> jnp.uint64(6))[:, None]
        b_idx = c_val & jnp.uint64(63)
        sel = jnp.take_along_axis(chunk_words, w_idx, axis=1)[:, 0]
        lt = (sel >> b_idx) & jnp.uint64(1)

        prev_idx = jnp.where(c_val > 0, c_val - jnp.uint64(1), jnp.uint64(0))
        w_prev_idx = (prev_idx >> jnp.uint64(6))[:, None]
        b_prev_idx = prev_idx & jnp.uint64(63)
        sel_prev = jnp.take_along_axis(chunk_words, w_prev_idx, axis=1)[:, 0]
        prev_bit = (sel_prev >> b_prev_idx) & jnp.uint64(1)
        prev_bit = jnp.where(c_val == 0, jnp.uint64(0), prev_bit)
        eq = prev_bit ^ lt

        v_eq = lay.eq_var[i]
        if v_eq >= 0:
            cols[v_eq] = eq
        if lay.kind == "ltz":
            v_lt = lay.lt_var[i]
            cols[v_lt] = lt

    y = jnp.stack(cols, axis=-1).astype(DATATYPE)
    shifts = jnp.arange(lay.nvars, dtype=DATATYPE)
    mb = (m_share[:, None] >> shifts[None, :]) & jnp.int64(1)
    return y ^ mb


@functools.partial(jax.jit, static_argnames=("lay", "chunk_size"))
def _cdf_masked_bits_chunked(
    c, cdf_share, m_share, lay: LayoutV2, chunk_size: int
):
    n = c.shape[0]
    n_full = n // chunk_size
    tail = n % chunk_size
    out = jnp.zeros((n, lay.nvars), dtype=DATATYPE)

    def body(i, acc):
        start = i * chunk_size
        cb = jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0)
        cdf_b = jax.lax.dynamic_slice(
            cdf_share, (start, 0), (chunk_size, lay.total_words)
        )
        mb = jax.lax.dynamic_slice_in_dim(m_share, start, chunk_size, axis=0)
        res = _cdf_masked_bits_block(cb, cdf_b, mb, lay)
        return jax.lax.dynamic_update_slice_in_dim(acc, res, start, axis=0)

    if n_full > 0:
        out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        start = n_full * chunk_size
        res = _cdf_masked_bits_block(
            c[start:],
            cdf_share[start:, : lay.total_words],
            m_share[start:],
            lay,
        )
        out = out.at[start:].set(res)
    return out


def cdf_masked_bits(c, cdf_share, m_share, lay: LayoutV2):
    """Local round-1 step: XOR shares of e_k = y_k ^ m_k using CDF."""
    chunk_size = int(_ONEHOT_EVAL_CHUNK)
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _cdf_masked_bits_block(c, cdf_share, m_share, lay)
    return _cdf_masked_bits_chunked(c, cdf_share, m_share, lay, chunk_size)


def _adjust_cdf_e(c, e, lay: LayoutV2):
    """Adjust opened e for chunks where c_i == 0 on equality variables."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    cv = _v2_chunk_vals(c_u, lay)
    e_adj = e
    for i, v in enumerate(lay.eq_var):
        if v >= 0:
            is_zero = (cv[:, i] == jnp.uint64(0)).astype(DATATYPE)
            e_adj = e_adj.at[:, v].set(e_adj[:, v] ^ is_zero)
    return e_adj


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _cdf_output_share_block(
    c, e, g_share, lay: LayoutV2, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 block: arithmetic share of [x < 0] or [x == 0]."""
    m_len = len(lay.monos)
    g_blk = (
        g_share
        if col_offset == 0 and g_share.shape[1] == m_len
        else g_share[:, col_offset : col_offset + m_len]
    )
    e_adj = _adjust_cdf_e(c, e, lay)
    alpha = _coeffs(e_adj, lay)
    if lay.kind == "eqz":
        return jnp.sum(alpha * g_blk, axis=1)
    a0 = alpha[:, 0]
    alpha = alpha.at[:, 0].set(1 - 2 * a0)
    zp = jnp.sum(alpha * g_blk, axis=1)
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)
    z = (1 - 2 * p) * zp
    return z + p + (1 - 2 * p) * a0 if is_rank0 else z


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "col_offset", "chunk_size")
)
def _cdf_output_share_chunked(
    c,
    e,
    g_share,
    lay: LayoutV2,
    is_rank0: bool,
    col_offset: int,
    chunk_size: int,
):
    n = c.shape[0]
    m_len = len(lay.monos)
    n_full = n // chunk_size
    tail = n % chunk_size
    out = jnp.zeros((n,), dtype=DATATYPE)

    def body(i, acc):
        start = i * chunk_size
        cb = jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0)
        eb = jax.lax.dynamic_slice_in_dim(e, start, chunk_size, axis=0)
        gb = jax.lax.dynamic_slice(
            g_share, (start, col_offset), (chunk_size, m_len)
        )
        res = _cdf_output_share_block(cb, eb, gb, lay, is_rank0, col_offset=0)
        return jax.lax.dynamic_update_slice_in_dim(acc, res, start, axis=0)

    if n_full > 0:
        out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        start = n_full * chunk_size
        res = _cdf_output_share_block(
            c[start:],
            e[start:],
            g_share[start:, col_offset : col_offset + m_len],
            lay,
            is_rank0,
            col_offset=0,
        )
        out = out.at[start:].set(res)
    return out


def cdf_output_share(
    c, e, g_share, lay: LayoutV2, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 step: arithmetic share of [x < 0] or [x == 0]."""
    chunk_size = int(_ONEHOT_EVAL_CHUNK)
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _cdf_output_share_block(
            c, e, g_share, lay, is_rank0, col_offset=col_offset
        )
    return _cdf_output_share_chunked(
        c, e, g_share, lay, is_rank0, col_offset, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "g_col_offset"))
def _cdf_relu_output_block(
    c,
    e,
    g_share,
    h_share,
    r_share,
    lay: LayoutV2,
    is_rank0: bool,
    x_share=None,
    g_col_offset: int = 0,
):
    """Local round-2 block for fused 2-round ReLU without Beaver mul."""
    m_len = len(lay.monos)
    g_blk = (
        g_share
        if g_col_offset == 0 and g_share.shape[1] == m_len
        else g_share[:, g_col_offset : g_col_offset + m_len]
    )
    h_blk = (
        g_share[:, g_col_offset + m_len : g_col_offset + 2 * m_len]
        if h_share is None
        else h_share
    )

    e_adj = _adjust_cdf_e(c, e, lay)
    alpha = _coeffs(e_adj, lay)
    a0 = alpha[:, 0]
    alpha_prime = alpha.at[:, 0].set(1 - 2 * a0)

    zp = jnp.sum(alpha_prime * g_blk, axis=1)
    zh = jnp.sum(alpha_prime * h_blk, axis=1)

    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)

    # z = [x < 0]
    z = (1 - 2 * p) * zp
    if is_rank0:
        z = z + p + (1 - 2 * p) * a0

    # r * (q XOR B)
    cross = a0 * r_share + zh
    # r * z
    rz = p * r_share + (1 - 2 * p) * cross

    # x * z = c * z - r * z
    xz = c * z - rz

    base_x = (
        x_share
        if x_share is not None
        else ((c if is_rank0 else jnp.zeros_like(c)) - r_share)
    )
    relu_share = base_x - xz
    return z, relu_share


@functools.partial(
    jax.jit,
    static_argnames=("lay", "is_rank0", "g_col_offset", "chunk_size"),
)
def _cdf_relu_output_chunked(
    c,
    e,
    g_share,
    h_share,
    r_share,
    lay: LayoutV2,
    is_rank0: bool,
    x_share,
    g_col_offset: int,
    chunk_size: int,
):
    n = c.shape[0]
    m_len = len(lay.monos)
    n_full = n // chunk_size
    tail = n % chunk_size
    z_out = jnp.zeros((n,), dtype=DATATYPE)
    r_out = jnp.zeros((n,), dtype=DATATYPE)
    cols_needed = 2 * m_len if h_share is None else m_len

    def body(i, acc):
        z_acc, r_acc = acc
        start = i * chunk_size
        cb = jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0)
        eb = jax.lax.dynamic_slice_in_dim(e, start, chunk_size, axis=0)
        gb = jax.lax.dynamic_slice(
            g_share, (start, g_col_offset), (chunk_size, cols_needed)
        )
        hb = (
            None
            if h_share is None
            else jax.lax.dynamic_slice_in_dim(
                h_share, start, chunk_size, axis=0
            )
        )
        rb = jax.lax.dynamic_slice_in_dim(r_share, start, chunk_size, axis=0)
        xb = (
            None
            if x_share is None
            else jax.lax.dynamic_slice_in_dim(
                x_share, start, chunk_size, axis=0
            )
        )
        zb, relu_b = _cdf_relu_output_block(
            cb,
            eb,
            gb,
            hb,
            rb,
            lay,
            is_rank0,
            x_share=xb,
            g_col_offset=0,
        )
        return (
            jax.lax.dynamic_update_slice_in_dim(z_acc, zb, start, axis=0),
            jax.lax.dynamic_update_slice_in_dim(r_acc, relu_b, start, axis=0),
        )

    if n_full > 0:
        z_out, r_out = jax.lax.fori_loop(0, n_full, body, (z_out, r_out))
    if tail > 0:
        start = n_full * chunk_size
        zb, relu_b = _cdf_relu_output_block(
            c[start:],
            e[start:],
            g_share[start:, g_col_offset : g_col_offset + cols_needed],
            None if h_share is None else h_share[start:],
            r_share[start:],
            lay,
            is_rank0,
            x_share=None if x_share is None else x_share[start:],
            g_col_offset=0,
        )
        z_out = z_out.at[start:].set(zb)
        r_out = r_out.at[start:].set(relu_b)
    return z_out, r_out


def cdf_relu_output_shares(
    c,
    e,
    g_share,
    h_share,
    r_share,
    lay: LayoutV2,
    is_rank0: bool,
    x_share=None,
    g_col_offset: int = 0,
):
    """Local round-2 step for fused 2-round ReLU without Beaver multiplication.

    Returns:
        (z_share, relu_share): arithmetic shares of [x < 0] and max(0, x).
    """
    chunk_size = int(_ONEHOT_EVAL_CHUNK)
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _cdf_relu_output_block(
            c,
            e,
            g_share,
            h_share,
            r_share,
            lay,
            is_rank0,
            x_share=x_share,
            g_col_offset=g_col_offset,
        )
    return _cdf_relu_output_chunked(
        c,
        e,
        g_share,
        h_share,
        r_share,
        lay,
        is_rank0,
        x_share,
        g_col_offset,
        chunk_size,
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def f2_output_xor_share(c, e, g_packed_share, lay: LayoutV2, is_rank0: bool):
    """Local round-2 step for 3-round F2 variant: XOR share of [x < 0]."""
    e_adj = _adjust_cdf_e(c, e, lay)
    a = e_adj & jnp.int64(1)
    b = jnp.ones_like(a)

    if lay.kind == "ltz":
        k0 = lay.lt_var[0]
        c_poly = jnp.stack([a[:, k0], b[:, k0]], axis=1)
        for i in range(1, len(lay.chunks)):
            ke, kl = lay.eq_var[i], lay.lt_var[i]
            c_poly = jnp.concatenate(
                [
                    c_poly & a[:, ke : ke + 1],
                    c_poly,
                    b[:, kl : kl + 1],
                ],
                axis=1,
            ) & jnp.int64(1)
            c_poly = c_poly.at[:, 0].set(c_poly[:, 0] ^ a[:, kl])
        b0 = c_poly[:, 0]
        coeff_bits = c_poly.at[:, 0].set(jnp.int64(1))
    else:
        c_poly = jnp.ones((e_adj.shape[0], 1), dtype=DATATYPE)
        for ke in lay.eq_var:
            c_poly = jnp.concatenate(
                [c_poly & a[:, ke : ke + 1], c_poly], axis=1
            ) & jnp.int64(1)
        b0 = c_poly[:, 0]
        coeff_bits = c_poly.at[:, 0].set(jnp.int64(0))

    mw = v2_mono_words(lay)
    pad_len = mw * 64 - len(lay.monos)
    c_bits = coeff_bits.astype(jnp.uint64)
    if pad_len > 0:
        c_bits = jnp.pad(c_bits, ((0, 0), (0, pad_len)))
    shifts = jnp.arange(64, dtype=jnp.uint64)
    packed_coeff = jnp.bitwise_or.reduce(
        c_bits.reshape(c.shape[0], mw, 64) << shifts[None, None, :],
        axis=-1,
    )

    g_u = jax.lax.bitcast_convert_type(g_packed_share, jnp.uint64)
    cnt = jax.lax.population_count(packed_coeff & g_u) & jnp.uint64(1)
    dot_f2 = jnp.bitwise_xor.reduce(cnt, axis=-1).astype(DATATYPE)

    if lay.kind == "ltz":
        c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
        p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        return dot_f2 ^ p ^ b0 if is_rank0 else dot_f2
    return dot_f2 ^ b0 if is_rank0 else dot_f2


@functools.partial(jax.jit, static_argnames=("lay",))
def _cdf_multi_masked_bits_block(
    c_list, cdf_share, m_multi_share, lay: LayoutV2
):
    return jnp.stack(
        [
            _cdf_masked_bits_block(
                c_list[t], cdf_share, m_multi_share[:, t], lay
            )
            for t in range(len(c_list))
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("lay", "chunk_size"))
def _cdf_multi_masked_bits_chunked(
    c_list, cdf_share, m_multi_share, lay: LayoutV2, chunk_size: int
):
    k_thresh = len(c_list)
    n = c_list[0].shape[0]
    n_full = n // chunk_size
    tail = n % chunk_size
    out = jnp.zeros((k_thresh, n, lay.nvars), dtype=DATATYPE)

    def body(i, acc):
        start = i * chunk_size
        cb_list = [
            jax.lax.dynamic_slice_in_dim(ct, start, chunk_size, axis=0)
            for ct in c_list
        ]
        cdf_b = jax.lax.dynamic_slice(
            cdf_share, (start, 0), (chunk_size, lay.total_words)
        )
        mb = jax.lax.dynamic_slice_in_dim(
            m_multi_share, start, chunk_size, axis=0
        )
        res = _cdf_multi_masked_bits_block(cb_list, cdf_b, mb, lay)
        return jax.lax.dynamic_update_slice_in_dim(acc, res, start, axis=1)

    if n_full > 0:
        out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        start = n_full * chunk_size
        res = _cdf_multi_masked_bits_block(
            [ct[start:] for ct in c_list],
            cdf_share[start:, : lay.total_words],
            m_multi_share[start:],
            lay,
        )
        out = out.at[:, start:, :].set(res)
    return out


def cdf_multi_masked_bits(c_list, cdf_share, m_multi_share, lay: LayoutV2):
    """Shared-r round-1 step with independent masks per threshold."""
    if not c_list:
        return jnp.zeros((0, cdf_share.shape[0], lay.nvars), dtype=DATATYPE)
    chunk_size = int(_ONEHOT_EVAL_CHUNK)
    if chunk_size <= 0 or c_list[0].shape[0] <= chunk_size:
        return _cdf_multi_masked_bits_block(
            c_list, cdf_share, m_multi_share, lay
        )
    return _cdf_multi_masked_bits_chunked(
        c_list, cdf_share, m_multi_share, lay, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _cdf_multi_output_block(
    c_list,
    e_stack,
    g_concat_share,
    lay: LayoutV2,
    is_rank0: bool,
    col_offset: int = 0,
):
    m_len = len(lay.monos)
    return jnp.stack(
        [
            _cdf_output_share_block(
                c_list[t],
                e_stack[t],
                g_concat_share,
                lay,
                is_rank0,
                col_offset=col_offset + t * m_len,
            )
            for t in range(len(c_list))
        ],
        axis=0,
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "col_offset", "chunk_size")
)
def _cdf_multi_output_chunked(
    c_list,
    e_stack,
    g_concat_share,
    lay: LayoutV2,
    is_rank0: bool,
    col_offset: int,
    chunk_size: int,
):
    k_thresh = len(c_list)
    n = c_list[0].shape[0]
    m_len = len(lay.monos)
    n_full = n // chunk_size
    tail = n % chunk_size
    out = jnp.zeros((k_thresh, n), dtype=DATATYPE)

    def body(i, acc):
        start = i * chunk_size
        cb_list = [
            jax.lax.dynamic_slice_in_dim(ct, start, chunk_size, axis=0)
            for ct in c_list
        ]
        eb = jax.lax.dynamic_slice_in_dim(e_stack, start, chunk_size, axis=1)
        gb = jax.lax.dynamic_slice(
            g_concat_share,
            (start, col_offset),
            (chunk_size, k_thresh * m_len),
        )
        res = _cdf_multi_output_block(
            cb_list, eb, gb, lay, is_rank0, col_offset=0
        )
        return jax.lax.dynamic_update_slice_in_dim(acc, res, start, axis=1)

    if n_full > 0:
        out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        start = n_full * chunk_size
        res = _cdf_multi_output_block(
            [ct[start:] for ct in c_list],
            e_stack[:, start:, :],
            g_concat_share[start:, col_offset : col_offset + k_thresh * m_len],
            lay,
            is_rank0,
            col_offset=0,
        )
        out = out.at[:, start:].set(res)
    return out


def cdf_multi_output_shares(
    c_list,
    e_stack,
    g_concat_share,
    lay: LayoutV2,
    is_rank0: bool,
    col_offset: int = 0,
):
    """Evaluate output shares for K thresholds sharing r and cdf."""
    if not c_list:
        return jnp.zeros((0, g_concat_share.shape[0]), dtype=DATATYPE)
    chunk_size = int(_ONEHOT_EVAL_CHUNK)
    if chunk_size <= 0 or c_list[0].shape[0] <= chunk_size:
        return _cdf_multi_output_block(
            c_list,
            e_stack,
            g_concat_share,
            lay,
            is_rank0,
            col_offset=col_offset,
        )
    return _cdf_multi_output_chunked(
        c_list,
        e_stack,
        g_concat_share,
        lay,
        is_rank0,
        col_offset,
        chunk_size,
    )


def v2_ltz_abs_lt_width(lay: LayoutV2, with_neg: bool = False) -> int:
    """Columns per element of the packed 3-query material block."""
    factor = 4 if with_neg else 3
    return lay.total_words + factor * len(lay.monos)


def v2_ltz_abs_lt_preproc_bits(
    lay: LayoutV2, n: int, with_neg: bool = False
) -> int:
    """Dealer bits per party for n elements for fused (ltz, abs_lt[, neg])."""
    return 64 * int(n) * (4 + v2_ltz_abs_lt_width(lay, with_neg))


@functools.partial(jax.jit, static_argnames=("lay", "with_neg"))
def cdf_ltz_abs_lt_dealer_material(
    r, m_3, lay: LayoutV2, with_neg: bool = False
):
    """Return packed material block for 3-query multi-comparison."""
    base = cdf_multi_dealer_material(r, m_3, lay)
    if with_neg:
        m_len = len(lay.monos)
        g0 = base[:, lay.total_words : lay.total_words + m_len]
        h0 = g0 * r[:, None]
        return jnp.concatenate([base, h0], axis=1)
    return base


@functools.partial(jax.jit, static_argnames=("lay",))
def _cdf_ltz_abs_lt_masked_bits_block(
    c, w_int, cdf_share, m_3_share, lay: LayoutV2
):
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
    c_list = [c, c - w_i64, c + w_m1]
    return _cdf_multi_masked_bits_block(c_list, cdf_share, m_3_share, lay)


@functools.partial(jax.jit, static_argnames=("lay", "chunk_size"))
def _cdf_ltz_abs_lt_masked_bits_chunked(
    c, w_int, cdf_share, m_3_share, lay: LayoutV2, chunk_size: int
):
    n = c.shape[0]
    n_full = n // chunk_size
    tail = n % chunk_size
    out = jnp.zeros((3, n, lay.nvars), dtype=DATATYPE)
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)

    def body(i, acc):
        start = i * chunk_size
        cb = jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0)
        cdf_b = jax.lax.dynamic_slice(
            cdf_share, (start, 0), (chunk_size, lay.total_words)
        )
        mb = jax.lax.dynamic_slice_in_dim(m_3_share, start, chunk_size, axis=0)
        res = _cdf_multi_masked_bits_block(
            [cb, cb - w_i64, cb + w_m1], cdf_b, mb, lay
        )
        return jax.lax.dynamic_update_slice_in_dim(acc, res, start, axis=1)

    if n_full > 0:
        out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        start = n_full * chunk_size
        ct = c[start:]
        res = _cdf_multi_masked_bits_block(
            [ct, ct - w_i64, ct + w_m1],
            cdf_share[start:, : lay.total_words],
            m_3_share[start:],
            lay,
        )
        out = out.at[:, start:, :].set(res)
    return out


def cdf_ltz_abs_lt_masked_bits(c, w_int, cdf_share, m_3_share, lay: LayoutV2):
    """Evaluate masked bits for (x < 0, x < w, x <= -w) in 1 round."""
    chunk_size = int(_ONEHOT_EVAL_CHUNK)
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _cdf_ltz_abs_lt_masked_bits_block(
            c, w_int, cdf_share, m_3_share, lay
        )
    return _cdf_ltz_abs_lt_masked_bits_chunked(
        c, w_int, cdf_share, m_3_share, lay, chunk_size
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "with_neg", "col_offset")
)
def _cdf_ltz_abs_lt_output_block(
    c,
    w_int,
    e_3,
    blk_rest_share,
    r_share,
    lay: LayoutV2,
    is_rank0: bool,
    with_neg: bool = False,
    col_offset: int = 0,
):
    """Reconstruct output shares for (ltz, check[, neg_part])."""
    m_len = len(lay.monos)
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)

    z1 = _cdf_output_share_block(
        c - w_i64,
        e_3[1],
        blk_rest_share,
        lay,
        is_rank0,
        col_offset=col_offset + m_len,
    )
    z2 = _cdf_output_share_block(
        c + w_m1,
        e_3[2],
        blk_rest_share,
        lay,
        is_rank0,
        col_offset=col_offset + 2 * m_len,
    )
    check = z1 - z2

    if with_neg:
        g0 = blk_rest_share[:, col_offset : col_offset + m_len]
        h0 = blk_rest_share[:, col_offset + 3 * m_len : col_offset + 4 * m_len]
        e_adj = _adjust_cdf_e(c, e_3[0], lay)
        alpha = _coeffs(e_adj, lay)
        a0 = alpha[:, 0]
        alpha_p = alpha.at[:, 0].set(1 - 2 * a0)
        zp = jnp.sum(alpha_p * g0, axis=1)
        zh = jnp.sum(alpha_p * h0, axis=1)
        c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
        p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        z0 = (1 - 2 * p) * zp
        if is_rank0:
            z0 = z0 + p + (1 - 2 * p) * a0
        cross = a0 * r_share + zh
        rz = p * r_share + (1 - 2 * p) * cross
        neg_part = c * z0 - rz
        return z0, check, neg_part

    z0 = _cdf_output_share_block(
        c, e_3[0], blk_rest_share, lay, is_rank0, col_offset=col_offset
    )
    return z0, check


@functools.partial(
    jax.jit,
    static_argnames=(
        "lay",
        "is_rank0",
        "with_neg",
        "col_offset",
        "chunk_size",
    ),
)
def _cdf_ltz_abs_lt_output_chunked(
    c,
    w_int,
    e_3,
    blk_rest_share,
    r_share,
    lay: LayoutV2,
    is_rank0: bool,
    with_neg: bool,
    col_offset: int,
    chunk_size: int,
):
    n = c.shape[0]
    m_len = len(lay.monos)
    cols_needed = (4 if with_neg else 3) * m_len
    n_full = n // chunk_size
    tail = n % chunk_size
    z0_out = jnp.zeros((n,), dtype=DATATYPE)
    chk_out = jnp.zeros((n,), dtype=DATATYPE)
    neg_out = jnp.zeros((n,), dtype=DATATYPE) if with_neg else None

    def body(i, acc):
        start = i * chunk_size
        cb = jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0)
        eb = jax.lax.dynamic_slice_in_dim(e_3, start, chunk_size, axis=1)
        bb = jax.lax.dynamic_slice(
            blk_rest_share, (start, col_offset), (chunk_size, cols_needed)
        )
        rb = jax.lax.dynamic_slice_in_dim(r_share, start, chunk_size, axis=0)
        res = _cdf_ltz_abs_lt_output_block(
            cb,
            w_int,
            eb,
            bb,
            rb,
            lay,
            is_rank0,
            with_neg=with_neg,
            col_offset=0,
        )
        if with_neg:
            z_acc, c_acc, n_acc = acc
            return (
                jax.lax.dynamic_update_slice_in_dim(
                    z_acc, res[0], start, axis=0
                ),
                jax.lax.dynamic_update_slice_in_dim(
                    c_acc, res[1], start, axis=0
                ),
                jax.lax.dynamic_update_slice_in_dim(
                    n_acc, res[2], start, axis=0
                ),
            )
        z_acc, c_acc = acc
        return (
            jax.lax.dynamic_update_slice_in_dim(z_acc, res[0], start, axis=0),
            jax.lax.dynamic_update_slice_in_dim(c_acc, res[1], start, axis=0),
        )

    if with_neg:
        carry = (z0_out, chk_out, neg_out)
        if n_full > 0:
            carry = jax.lax.fori_loop(0, n_full, body, carry)
        z0_out, chk_out, neg_out = carry
        if tail > 0:
            start = n_full * chunk_size
            zb, cb_res, nb = _cdf_ltz_abs_lt_output_block(
                c[start:],
                w_int,
                e_3[:, start:, :],
                blk_rest_share[start:, col_offset : col_offset + cols_needed],
                r_share[start:],
                lay,
                is_rank0,
                with_neg=True,
                col_offset=0,
            )
            z0_out = z0_out.at[start:].set(zb)
            chk_out = chk_out.at[start:].set(cb_res)
            neg_out = neg_out.at[start:].set(nb)
        return z0_out, chk_out, neg_out

    carry = (z0_out, chk_out)
    if n_full > 0:
        carry = jax.lax.fori_loop(0, n_full, body, carry)
    z0_out, chk_out = carry
    if tail > 0:
        start = n_full * chunk_size
        zb, cb_res = _cdf_ltz_abs_lt_output_block(
            c[start:],
            w_int,
            e_3[:, start:, :],
            blk_rest_share[start:, col_offset : col_offset + cols_needed],
            r_share[start:],
            lay,
            is_rank0,
            with_neg=False,
            col_offset=0,
        )
        z0_out = z0_out.at[start:].set(zb)
        chk_out = chk_out.at[start:].set(cb_res)
    return z0_out, chk_out


def cdf_ltz_abs_lt_output_shares(
    c,
    w_int,
    e_3,
    blk_rest_share,
    r_share,
    lay: LayoutV2,
    is_rank0: bool,
    with_neg: bool = False,
    col_offset: int = 0,
):
    """Reconstruct output shares for (ltz, check[, neg_part])."""
    chunk_size = int(_ONEHOT_EVAL_CHUNK)
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _cdf_ltz_abs_lt_output_block(
            c,
            w_int,
            e_3,
            blk_rest_share,
            r_share,
            lay,
            is_rank0,
            with_neg=with_neg,
            col_offset=col_offset,
        )
    return _cdf_ltz_abs_lt_output_chunked(
        c,
        w_int,
        e_3,
        blk_rest_share,
        r_share,
        lay,
        is_rank0,
        with_neg,
        col_offset,
        chunk_size,
    )

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Dealer-assisted 2- and 3-round N-party Step kernels over Z_{2^64}.

Implements Pi_Cmp (2-round Z_{2^64} monomials: `mpc.cmp: "step_2r"`, and
narrow <32-bit gates under `mpc.cmp: "step_auto"`) and Pi_Cmp^(3) (compact-key
3-round F_2+daBit: `mpc.cmp: "step_3r"`) from
"Two-Round Dishonest-Majority Comparisons over Z_{2^l} in the Preprocessing
Model" (Ugurbil, 2026), together with Beaver-free fused ReLU, shared-r
multi-threshold gating, and fused faithful deterministic truncation
(Pi_Trunc / Pi_Trunc^(3)) for any N >= 2 computing parties.

Packed dealer block layout (`blk`, shape `(n, width)`):
  - 2-round (`f2_monos=False`):
      XOR prefix (`n_xor = total_words`):           [cdf]
      Arithmetic suffix:                            [G_0, ..., G_{K-1}[, H_0]]
        (for `mode="ars"`: `[G, r_hi, r_msb]` with non-empty unsigned `G`)
  - 3-round (`f2_monos=True`):
      XOR prefix (`n_xor = total_words + K * mw`):  [cdf, G^{F2}_0..K-1]
        (each `G^{F2}` packs the 2^C - 1 merged values of the paper's
        Theorem "The borrow over F_2": the Horner monomials whose F_2
        coefficients coincide are XORed into one bit, with `q` folded into
        the constant-coefficient group; see `Layout.f2_slot`, `Layout.f2_reps`)
      Arithmetic suffix:                            [d_0, ..., d_{D-1}[, r*d_0]]
        (with `D = mode_dabits(mode)`; for `mode="ars"`: `[d, r_hi, r_msb]`)
    where each daBit bit `d_t` is bit 63 of the corresponding 64-bit binary
    mask `m_t` (bits 0..nvars-1 mask Round-2 predicates; bit 63 is an
    independent uniform XOR-shared bit used only in Round 3).
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

DATATYPE = jnp.int64
_STEP_EVAL_CHUNK = 1 << 15
_STEP_EVAL_CHUNK_GPU = 1 << 18
_STEP_EVAL_CHUNK_TPU = 1 << 16


def _step_eval_chunk() -> int:
    """Chunk size for Step kernels (tuned for GPU SMs and TPU 32 MB VMEM)."""
    backend = jax.default_backend()
    if backend == "tpu":
        return int(_STEP_EVAL_CHUNK_TPU)
    if backend != "cpu":
        return int(_STEP_EVAL_CHUNK_GPU)
    return int(_STEP_EVAL_CHUNK)


class Layout(NamedTuple):
    """Static shape of one comparison: chunks, variables, and monomials."""

    kind: str  # "ltz" | "eqz" | "ars"
    nbits: int
    chunk_widths: tuple  # (w_0, ..., w_{C-1}) from least significant
    chunks: tuple  # ((lo, width), ...) from least significant
    chunk_words: tuple  # 64-bit words per chunk
    total_words: int
    nvars: int
    lt_var: tuple
    eq_var: tuple
    monos: tuple  # monomial bitmasks T in Horner order (non-empty for "ars")
    f2_monos: bool = False
    # F_2 merge: slot of each monomial in `monos`, and the representative
    # monomial index of each slot (its F_2 coefficient is the slot's).
    f2_slot: tuple = ()
    f2_reps: tuple = ()


def _build_layout(
    kind: str, nbits: int, widths: tuple, f2_monos: bool
) -> Layout:
    n_c = len(widths)
    chunks = []
    curr = 0
    for w in widths:
        chunks.append((curr, w))
        curr += w
    chunk_words = tuple(max(1, (1 << w) // 64) for w in widths)
    total_words = sum(chunk_words)
    max_vars = 62 if f2_monos else 63
    nvars = (2 * n_c - 1) if kind in ("ltz", "ars") else n_c
    if nvars > max_vars or n_c > 20:
        raise ValueError("too many comparison chunks; raise mpc.cmp_chunk_bits")
    if kind in ("ltz", "ars"):
        lt_var = tuple(range(n_c))
        eq_var = (-1,) + tuple(n_c + i - 1 for i in range(1, n_c))
        monos = [0, 1 << lt_var[0]]
        for i in range(1, n_c):
            eq_bit = 1 << eq_var[i]
            monos = monos + [t | eq_bit for t in monos] + [1 << lt_var[i]]
        if kind == "ars":
            # Unsigned borrow has no q-folding; the constant term is public.
            monos = monos[1:]
    else:
        lt_var = ()
        eq_var = tuple(range(n_c))
        monos = [0]
        for i in range(n_c):
            eq_bit = 1 << eq_var[i]
            monos = monos + [t | eq_bit for t in monos]
    f2_slot, f2_reps = _f2_merge(kind, n_c, eq_var, monos)
    return Layout(
        kind=kind,
        nbits=nbits,
        chunk_widths=widths,
        chunks=tuple(chunks),
        chunk_words=chunk_words,
        total_words=total_words,
        nvars=nvars,
        lt_var=lt_var,
        eq_var=eq_var,
        monos=tuple(monos),
        f2_monos=f2_monos,
        f2_slot=f2_slot,
        f2_reps=f2_reps,
    )


def _f2_merge(kind: str, n_c: int, eq_var: tuple, monos: list):
    """Group Horner monomials whose F_2 coefficients agree.

    Over F_2 the coefficient of `m_{lt_i} m^U` (U in eq_{>i}) is
    `e^W` with `W = eq_{>i} - U`, so all lt-monomials sharing `W` merge into
    one preshared bit `Gamma_W`; eq-only monomials `m^U` stay alone, and the
    constant slot (`q` for "ltz") joins the `W = {}` group. This gives
    `2^C - 1` values for "ltz" and "ars" instead of `3 * 2^(C-1) - 1` (resp.
    `- 2`), which is optimal over F_2. "eqz" is already optimal and is kept
    one slot per monomial.
    """
    keys = []
    for t in monos:
        if kind == "eqz":
            keys.append(("T", t))
            continue
        lts = [i for i in range(n_c) if (t >> i) & 1]
        eqs = {i for i in range(1, n_c) if (t >> eq_var[i]) & 1}
        if lts:
            (i,) = lts
            keys.append(("W", frozenset(range(i + 1, n_c)) - eqs))
        elif t == 0:
            keys.append(("W", frozenset()))
        else:
            keys.append(("U", t))
    slot_of_key = {}
    reps = []
    slots = []
    for idx, key in enumerate(keys):
        if key not in slot_of_key:
            slot_of_key[key] = len(reps)
            reps.append(idx)
        slots.append(slot_of_key[key])
    return tuple(slots), tuple(reps)


@functools.cache
def balanced_layout(
    kind: str = "ltz",
    nbits: int = 48,
    max_chunk: int = 10,
    f2_monos: bool = False,
) -> Layout:
    """Find the balanced chunk layout minimizing offline storage."""
    nbits = int(nbits)
    max_chunk = int(max_chunk)
    f2_monos = bool(f2_monos)
    if kind not in ("ltz", "eqz", "ars"):
        raise ValueError(f"kind must be 'ltz', 'eqz', or 'ars', got {kind!r}")
    min_bits = 1 if kind == "ars" else 2
    max_bits = 62 if kind == "ars" else 64
    if not min_bits <= nbits <= max_bits:
        raise ValueError(
            f"nbits must be in [{min_bits}, {max_bits}] for {kind!r}, "
            f"got {nbits}"
        )
    if not 2 <= max_chunk <= 16:
        raise ValueError(f"max_chunk must be in [2, 16], got {max_chunk}")
    span = nbits - 1 if kind == "ltz" else nbits
    min_c = (span + max_chunk - 1) // max_chunk
    best_cost = None
    best_widths = None
    for c in range(min_c, span + 1):
        w_lo = span // c
        rem = span % c
        if w_lo + (1 if rem > 0 else 0) > max_chunk:
            continue
        widths = (w_lo,) * (c - rem) + (w_lo + 1,) * rem
        lut_words = sum(max(1, (1 << w) // 64) for w in widths)
        if kind == "eqz":
            n_monos = 1 << c
        elif f2_monos:
            # Merged F_2 values (optimal over F_2).
            n_monos = (1 << c) - 1
        elif kind == "ltz":
            n_monos = 3 * (1 << (c - 1)) - 1 if c >= 2 else 2
        else:
            n_monos = 3 * (1 << (c - 1)) - 2 if c >= 2 else 1
        mono_words = (n_monos + 63) // 64 if f2_monos else n_monos
        cost = (lut_words + mono_words, c)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_widths = widths
    if best_widths is None:
        raise ValueError(
            f"No valid partition found for {nbits} bits, max {max_chunk}"
        )
    return _build_layout(kind, nbits, best_widths, f2_monos)


@functools.cache
def fixed_layout(
    kind: str = "ltz",
    nbits: int = 48,
    chunk_bits: int = 8,
    f2_monos: bool = False,
) -> Layout:
    """Fixed-width chunk layout."""
    nbits = int(nbits)
    chunk_bits = int(chunk_bits)
    f2_monos = bool(f2_monos)
    if kind not in ("ltz", "eqz", "ars"):
        raise ValueError(f"kind must be 'ltz', 'eqz', or 'ars', got {kind!r}")
    min_bits = 1 if kind == "ars" else 2
    max_bits = 62 if kind == "ars" else 64
    if not min_bits <= nbits <= max_bits:
        raise ValueError(
            f"nbits must be in [{min_bits}, {max_bits}] for {kind!r}, "
            f"got {nbits}"
        )
    if not 1 <= chunk_bits <= 16:
        raise ValueError(f"chunk_bits must be in [1, 16], got {chunk_bits}")
    span = nbits - 1 if kind == "ltz" else nbits
    widths = tuple(
        min(chunk_bits, span - lo) for lo in range(0, span, chunk_bits)
    )
    return _build_layout(kind, nbits, widths, f2_monos)


def resolve_layout(
    kind: str = "ltz",
    nbits: int = 48,
    chunk_bits: int = 0,
    f2_monos: bool = True,
) -> Layout:
    """Resolve layout: chunk_bits=0 picks optimal balanced layout."""
    chunk_bits = int(chunk_bits)
    if chunk_bits == 0:
        return balanced_layout(
            kind=kind, nbits=nbits, max_chunk=16, f2_monos=bool(f2_monos)
        )
    return fixed_layout(
        kind=kind, nbits=nbits, chunk_bits=chunk_bits, f2_monos=bool(f2_monos)
    )


def mono_words(lay: Layout) -> int:
    """Number of 64-bit words for monomials G (bit-packed when f2_monos)."""
    if lay.f2_monos:
        return (len(lay.f2_reps) + 63) // 64
    return len(lay.monos)


def mode_k_and_neg(mode: str) -> tuple[int, bool]:
    """Return `(k_masks, with_neg)` for dealer comparison `mode`."""
    mode_s = str(mode)
    if mode_s in ("cmp", "ars"):
        return 1, False
    if mode_s == "relu":
        return 1, True
    if mode_s == "ltz_abs_lt":
        return 3, False
    if mode_s == "ltz_abs_lt_neg":
        return 3, True
    if mode_s.startswith("multi_"):
        k = int(mode_s[6:])
        if k < 1:
            raise ValueError(f"Unknown step mode: {mode!r}")
        return k, False
    raise ValueError(f"Unknown step mode: {mode!r}")


def mode_dabits(mode: str) -> int:
    """Number of daBits needed in 3-round (`f2_monos=True`) mode.

    For `ltz_abs_lt*`, the two threshold comparisons for `1{|x| < w}` are
    XORed locally over F_2 before B2A, so only 2 daBits are needed for the
    3 masked queries (`1{x < 0}` and `1{|x| < w}`).
    """
    mode_s = str(mode)
    if mode_s in ("ltz_abs_lt", "ltz_abs_lt_neg"):
        return 2
    k_masks, _ = mode_k_and_neg(mode_s)
    return k_masks


def block_xor_words(lay: Layout, mode: str) -> int:
    """Number of leading XOR-shared words in `blk` for `(lay, mode)`."""
    k_masks, _ = mode_k_and_neg(mode)
    if lay.f2_monos:
        return lay.total_words + k_masks * mono_words(lay)
    return lay.total_words


def block_width(lay: Layout, mode: str) -> int:
    """Total 64-bit columns per element in `blk` for `(lay, mode)`."""
    k_masks, with_neg = mode_k_and_neg(mode)
    k_dabits = mode_dabits(mode)
    mw = mono_words(lay)
    ars_extra = 2 if str(mode) == "ars" else 0
    if lay.f2_monos:
        return (
            lay.total_words
            + k_masks * mw
            + k_dabits
            + int(with_neg)
            + ars_extra
        )
    return lay.total_words + (k_masks + int(with_neg)) * mw + ars_extra


def preproc_bits(lay: Layout, n: int, mode: str) -> int:
    """Dealer bits per party for `n` elements of `(lay, mode)`."""
    k_masks, _ = mode_k_and_neg(mode)
    # r (1 word) + m (k_masks words) + blk (width words) + k_dabits daBit bits.
    dabit_bits = mode_dabits(mode) if lay.f2_monos else 0
    return int(n) * (64 * (1 + k_masks + block_width(lay, mode)) + dabit_bits)


def _chunk_vals(v_u64, lay: Layout):
    """Extract unsigned chunk indices `(N, C)` from uint64 vector `v_u64`."""
    return jnp.stack(
        [
            (v_u64 >> jnp.uint64(lo)) & jnp.uint64((1 << w) - 1)
            for lo, w in lay.chunks
        ],
        axis=1,
    )


def _build_cdf_words(r_u, lay: Layout):
    """Build packed CDF step bitmasks `(N, total_words)` from uint64 `r_u`."""
    rv = _chunk_vals(r_u, lay)
    cdf_parts = []
    for i in range(len(lay.chunks)):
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
    return jax.lax.bitcast_convert_type(cdf_u, DATATYPE)


def _build_single_g_arith(r_u, m_single, lay: Layout):
    """Compute arithmetic signed monomials `G` for one mask `m_single`."""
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


def _build_single_g_f2(r_u, m_single, lay: Layout):
    """Compute bit-packed F_2 monomials `G^{F2}` for one mask `m_single`."""
    monos = jnp.asarray(np.asarray(lay.monos, dtype=np.int64))
    g_bits = ((m_single[:, None] & monos[None, :]) == monos[None, :]).astype(
        jnp.uint64
    )
    if lay.kind == "ltz":
        q = (r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)
        g_bits = g_bits.at[:, 0].set(q)
    # XOR each group of monomials with equal F_2 coefficients into one bit.
    n_slots = len(lay.f2_reps)
    g_bits = jax.ops.segment_sum(
        g_bits.T,
        jnp.asarray(np.asarray(lay.f2_slot, dtype=np.int32)),
        num_segments=n_slots,
    ).T & jnp.uint64(1)
    mw = mono_words(lay)
    pad_len = mw * 64 - n_slots
    if pad_len > 0:
        g_bits = jnp.pad(g_bits, ((0, 0), (0, pad_len)))
    shifts = jnp.arange(64, dtype=jnp.uint64)
    g_packed_u = jnp.bitwise_or.reduce(
        g_bits.reshape(r_u.shape[0], mw, 64) << shifts[None, None, :],
        axis=-1,
    )
    return jax.lax.bitcast_convert_type(g_packed_u, DATATYPE)


def extract_dabit_bit(m_share):
    """Extract XOR-shared daBit bit `d` stored in bit 63 of binary mask `m`."""
    m_u = jax.lax.bitcast_convert_type(m_share, jnp.uint64)
    return ((m_u >> jnp.uint64(63)) & jnp.uint64(1)).astype(DATATYPE)


@functools.partial(jax.jit, static_argnames=("lay", "mode"))
def dealer_material(r, m, lay: Layout, mode: str = "cmp"):
    """Compute cleartext packed block `blk` for `(r, m, lay, mode)`."""
    k_masks, with_neg = mode_k_and_neg(mode)
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    cdf = _build_cdf_words(r_u, lay)
    m_cols = (
        [m]
        if k_masks == 1 and m.ndim == 1
        else [m[:, t] for t in range(k_masks)]
    )

    if lay.f2_monos:
        k_dabits = mode_dabits(mode)
        g_list = [_build_single_g_f2(r_u, mt, lay) for mt in m_cols]
        d_list = [extract_dabit_bit(mt)[:, None] for mt in m_cols[:k_dabits]]
        parts = [cdf] + g_list + d_list
        if with_neg:
            rd0 = (r * d_list[0][:, 0])[:, None]
            parts.append(rd0)
    else:
        g_list = [_build_single_g_arith(r_u, mt, lay) for mt in m_cols]
        parts = [cdf] + g_list
        if with_neg:
            parts.append(g_list[0] * r[:, None])
    if str(mode) == "ars":
        r_hi = (r_u >> jnp.uint64(lay.nbits)).astype(DATATYPE)[:, None]
        r_msb = (r_u >> jnp.uint64(63)).astype(DATATYPE)[:, None]
        parts.extend([r_hi, r_msb])
    return jnp.concatenate(parts, axis=1)


# ------------------------------------------------------------------------------
# Round-1 local bit extraction (shared by 2-round and 3-round variants)
# ------------------------------------------------------------------------------


@functools.partial(jax.jit, static_argnames=("lay",))
def _cdf_masked_bits_block(c, cdf_share, m_share, lay: Layout):
    """Local round-1 block: XOR shares of e_k = y_k ^ m_k using CDF."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    cv = _chunk_vals(c_u, lay)
    cdf_u = jax.lax.bitcast_convert_type(cdf_share, jnp.uint64)

    cols = [None] * lay.nvars
    offset = 0
    for i in range(len(lay.chunks)):
        w_i = lay.chunk_words[i]
        chunk_words = cdf_u[:, offset : offset + w_i]
        offset += w_i

        c_val = cv[:, i]
        w_idx = (c_val >> jnp.uint64(6)).astype(jnp.int32)[:, None]
        b_idx = c_val & jnp.uint64(63)
        sel = jnp.take_along_axis(chunk_words, w_idx, axis=1)[:, 0]
        lt = (sel >> b_idx) & jnp.uint64(1)

        prev_idx = jnp.where(c_val > 0, c_val - jnp.uint64(1), jnp.uint64(0))
        w_prev_idx = (prev_idx >> jnp.uint64(6)).astype(jnp.int32)[:, None]
        b_prev_idx = prev_idx & jnp.uint64(63)
        sel_prev = jnp.take_along_axis(chunk_words, w_prev_idx, axis=1)[:, 0]
        prev_bit = (sel_prev >> b_prev_idx) & jnp.uint64(1)
        prev_bit = jnp.where(c_val == 0, jnp.uint64(0), prev_bit)
        eq = prev_bit ^ lt

        v_eq = lay.eq_var[i]
        if v_eq >= 0:
            cols[v_eq] = eq
        if lay.kind in ("ltz", "ars"):
            cols[lay.lt_var[i]] = lt

    y = jnp.stack(cols, axis=-1).astype(DATATYPE)
    shifts = jnp.arange(lay.nvars, dtype=DATATYPE)
    mb = (m_share[:, None] >> shifts[None, :]) & jnp.int64(1)
    return y ^ mb


@functools.partial(jax.jit, static_argnames=("lay", "chunk_size"))
def _cdf_masked_bits_chunked(
    c, cdf_share, m_share, lay: Layout, chunk_size: int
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


def cdf_masked_bits(c, cdf_share, m_share, lay: Layout):
    """Local round-1 step: XOR shares of e_k = y_k ^ m_k using CDF."""
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _cdf_masked_bits_block(c, cdf_share, m_share, lay)
    return _cdf_masked_bits_chunked(c, cdf_share, m_share, lay, chunk_size)


@functools.partial(jax.jit, static_argnames=("lay",))
def _cdf_multi_masked_bits_block(c_list, cdf_share, m_multi_share, lay: Layout):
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
    c_list, cdf_share, m_multi_share, lay: Layout, chunk_size: int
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


def cdf_multi_masked_bits(c_list, cdf_share, m_multi_share, lay: Layout):
    """Shared-r round-1 step with independent masks per threshold."""
    if not c_list:
        return jnp.zeros((0, cdf_share.shape[0], lay.nvars), dtype=DATATYPE)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c_list[0].shape[0] <= chunk_size:
        return _cdf_multi_masked_bits_block(
            c_list, cdf_share, m_multi_share, lay
        )
    return _cdf_multi_masked_bits_chunked(
        c_list, cdf_share, m_multi_share, lay, chunk_size
    )


def cdf_ltz_abs_lt_masked_bits(c, w_int, cdf_share, m_3_share, lay: Layout):
    """Evaluate masked bits for (x < 0, x < w, x <= -w) in 1 round."""
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
    return cdf_multi_masked_bits(
        [c, c - w_i64, c + w_m1], cdf_share, m_3_share, lay
    )


def _adjust_cdf_e(c, e, lay: Layout):
    """Adjust opened e for chunks where c_i == 0 on equality variables."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    cv = _chunk_vals(c_u, lay)
    e_adj = e
    for i, v in enumerate(lay.eq_var):
        if v >= 0:
            is_zero = (cv[:, i] == jnp.uint64(0)).astype(DATATYPE)
            e_adj = e_adj.at[:, v].set(e_adj[:, v] ^ is_zero)
    return e_adj


def _coeffs_arith(e, lay: Layout):
    """Horner expansion of public polynomial coefficients in Z_{2^64}."""
    a = (e & jnp.int64(1)).astype(jnp.int32)
    b = jnp.int32(1) - jnp.int32(2) * a
    if lay.kind in ("ltz", "ars"):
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
        return c.astype(DATATYPE)
    c = jnp.ones((e.shape[0], 1), dtype=jnp.int32)
    for ke in lay.eq_var:
        c = jnp.concatenate([c * a[:, ke : ke + 1], c * b[:, ke : ke + 1]], 1)
    return c.astype(DATATYPE)


# ------------------------------------------------------------------------------
# 3-round F_2 + daBit local evaluation (Pi_Cmp^(3))
# ------------------------------------------------------------------------------


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _f2_output_xor_block(
    c, e, blk_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 block for 3-round F_2 variant: XOR share of predicate."""
    mw = mono_words(lay)
    g_packed = blk_share[:, col_offset : col_offset + mw]
    e_adj = _adjust_cdf_e(c, e, lay)
    a = e_adj & jnp.int64(1)
    b = jnp.ones_like(a)

    if lay.kind in ("ltz", "ars"):
        k0 = lay.lt_var[0]
        c_poly = jnp.stack([a[:, k0], b[:, k0]], axis=1)
        for i in range(1, len(lay.chunks)):
            ke, kl = lay.eq_var[i], lay.lt_var[i]
            c_poly = jnp.concatenate(
                [c_poly & a[:, ke : ke + 1], c_poly, b[:, kl : kl + 1]],
                axis=1,
            ) & jnp.int64(1)
            c_poly = c_poly.at[:, 0].set(c_poly[:, 0] ^ a[:, kl])
        b0 = c_poly[:, 0]
        if lay.kind == "ars":
            coeff_bits = c_poly[:, 1:]
        else:
            coeff_bits = c_poly.at[:, 0].set(jnp.int64(1))
    else:
        c_poly = jnp.ones((e_adj.shape[0], 1), dtype=DATATYPE)
        for ke in lay.eq_var:
            c_poly = jnp.concatenate(
                [c_poly & a[:, ke : ke + 1], c_poly], axis=1
            ) & jnp.int64(1)
        b0 = c_poly[:, 0]
        coeff_bits = c_poly.at[:, 0].set(jnp.int64(0))

    # Coefficient of each merged slot = coefficient of its representative.
    coeff_bits = coeff_bits[:, np.asarray(lay.f2_reps, dtype=np.int32)]
    pad_len = mw * 64 - len(lay.f2_reps)
    c_bits = coeff_bits.astype(jnp.uint64)
    if pad_len > 0:
        c_bits = jnp.pad(c_bits, ((0, 0), (0, pad_len)))
    shifts = jnp.arange(64, dtype=jnp.uint64)
    packed_coeff = jnp.bitwise_or.reduce(
        c_bits.reshape(c.shape[0], mw, 64) << shifts[None, None, :],
        axis=-1,
    )

    g_u = jax.lax.bitcast_convert_type(g_packed, jnp.uint64)
    cnt = jax.lax.population_count(packed_coeff & g_u) & jnp.uint64(1)
    dot_f2 = jnp.bitwise_xor.reduce(cnt, axis=-1).astype(DATATYPE)

    if lay.kind == "ltz":
        c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
        p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        return dot_f2 ^ p ^ b0 if is_rank0 else dot_f2
    return dot_f2 ^ b0 if is_rank0 else dot_f2


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "col_offset", "chunk_size")
)
def _f2_output_xor_chunked(
    c,
    e,
    blk_share,
    lay: Layout,
    is_rank0: bool,
    col_offset: int,
    chunk_size: int,
):
    n = c.shape[0]
    mw = mono_words(lay)
    n_full = n // chunk_size
    tail = n % chunk_size
    out = jnp.zeros((n,), dtype=DATATYPE)

    def body(i, acc):
        start = i * chunk_size
        cb = jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0)
        eb = jax.lax.dynamic_slice_in_dim(e, start, chunk_size, axis=0)
        gb = jax.lax.dynamic_slice(
            blk_share, (start, col_offset), (chunk_size, mw)
        )
        res = _f2_output_xor_block(cb, eb, gb, lay, is_rank0, col_offset=0)
        return jax.lax.dynamic_update_slice_in_dim(acc, res, start, axis=0)

    if n_full > 0:
        out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        start = n_full * chunk_size
        res = _f2_output_xor_block(
            c[start:],
            e[start:],
            blk_share[start:, col_offset : col_offset + mw],
            lay,
            is_rank0,
            col_offset=0,
        )
        out = out.at[start:].set(res)
    return out


def f2_output_xor_share(
    c, e, blk_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 step for 3-round F_2 variant: XOR share of [x<0]/[x==0]."""
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _f2_output_xor_block(
            c, e, blk_share, lay, is_rank0, col_offset=col_offset
        )
    return _f2_output_xor_chunked(
        c, e, blk_share, lay, is_rank0, col_offset, chunk_size
    )


def f2_multi_output_xor_shares(
    c_list, e_stack, blk_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Evaluate K XOR output shares for 3-round multi-threshold gating."""
    if not c_list:
        return jnp.zeros((0, blk_share.shape[0]), dtype=DATATYPE)
    mw = mono_words(lay)
    return jnp.stack(
        [
            f2_output_xor_share(
                c_list[t],
                e_stack[t],
                blk_share,
                lay,
                is_rank0,
                col_offset=col_offset + t * mw,
            )
            for t in range(len(c_list))
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def f2_b2a_finish(u, d_arith_share, is_rank0: bool):
    """Round-3 daBit B2A: arithmetic share of z = u + (1 - 2u) * d."""
    z = (1 - 2 * u) * d_arith_share
    return z + u if is_rank0 else z


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def f2_relu_finish(c, u, r_share, d_arith_share, rd_share, x_share, is_rank0):
    """Round-3 Beaver-free ReLU: `(z, x - x*z)` from opened `u = z ^ d`."""
    z = (1 - 2 * u) * d_arith_share
    if is_rank0:
        z = z + u
    rz = u * r_share + (1 - 2 * u) * rd_share
    xz = c * z - rz
    return z, x_share - xz, xz


@functools.partial(jax.jit, static_argnames=("shift", "is_rank0"))
def ars_finish(
    c, b_lo_share, r_hi_share, r_msb_share, shift: int, is_rank0: bool
):
    """Assemble exact ARS share from opened `c` and unsigned borrow `b_lo`.

    Computes `floor((x + 2^62 [+ 2^(m-1)]) / 2^m) - 2^(62-m)` from
    `c = (x + 2^62 [+ 2^(m-1)] + r) mod 2^64` and `b_lo = 1{(c mod 2^m) <
    (r mod 2^m)}`, exact for `x + offset in [-2^62, 2^62)`.
    """
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    c_hi = (c_u >> jnp.uint64(shift)).astype(DATATYPE)
    not_msb = (jnp.uint64(1) - (c_u >> jnp.uint64(63))).astype(DATATYPE)
    w_scale = jax.lax.bitcast_convert_type(
        jnp.uint64(1) << jnp.uint64(64 - shift), DATATYPE
    )
    y = -r_hi_share + w_scale * not_msb * r_msb_share - b_lo_share
    if is_rank0:
        y = y + c_hi - jnp.int64(1 << (62 - shift))
    return y


# ------------------------------------------------------------------------------
# 2-round Z_{2^64} monomial local evaluation (Pi_Cmp, default)
# ------------------------------------------------------------------------------


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _cdf_output_share_block(
    c, e, g_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 block: arithmetic share of [x < 0], [x == 0], or borrow."""
    m_len = len(lay.monos)
    g_blk = (
        g_share
        if col_offset == 0 and g_share.shape[1] == m_len
        else g_share[:, col_offset : col_offset + m_len]
    )
    e_adj = _adjust_cdf_e(c, e, lay)
    alpha = _coeffs_arith(e_adj, lay)
    if lay.kind == "eqz":
        return jnp.sum(alpha * g_blk, axis=1)
    if lay.kind == "ars":
        a0 = alpha[:, 0]
        b = jnp.sum(alpha[:, 1:] * g_blk, axis=1)
        return b + a0 if is_rank0 else b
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
    c, e, g_share, lay: Layout, is_rank0: bool, col_offset: int, chunk_size: int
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
    c, e, g_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 step: arithmetic share of [x < 0] or [x == 0]."""
    chunk_size = _step_eval_chunk()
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
    lay: Layout,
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
    alpha = _coeffs_arith(e_adj, lay)
    a0 = alpha[:, 0]
    alpha_prime = alpha.at[:, 0].set(1 - 2 * a0)

    zp = jnp.sum(alpha_prime * g_blk, axis=1)
    zh = jnp.sum(alpha_prime * h_blk, axis=1)

    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)

    z = (1 - 2 * p) * zp
    if is_rank0:
        z = z + p + (1 - 2 * p) * a0

    cross = a0 * r_share + zh
    rz = p * r_share + (1 - 2 * p) * cross
    xz = c * z - rz

    base_x = (
        x_share
        if x_share is not None
        else ((c if is_rank0 else jnp.zeros_like(c)) - r_share)
    )
    return z, base_x - xz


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
    lay: Layout,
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
            cb, eb, gb, hb, rb, lay, is_rank0, x_share=xb, g_col_offset=0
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
    lay: Layout,
    is_rank0: bool,
    x_share=None,
    g_col_offset: int = 0,
):
    """Local round-2 step for fused 2-round ReLU without Beaver mul."""
    chunk_size = _step_eval_chunk()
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


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _cdf_multi_output_block(
    c_list,
    e_stack,
    g_concat_share,
    lay: Layout,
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
    lay: Layout,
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
    lay: Layout,
    is_rank0: bool,
    col_offset: int = 0,
):
    """Evaluate 2-round arithmetic output shares for K thresholds."""
    if not c_list:
        return jnp.zeros((0, g_concat_share.shape[0]), dtype=DATATYPE)
    chunk_size = _step_eval_chunk()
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


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "with_neg", "col_offset")
)
def _cdf_ltz_abs_lt_output_block(
    c,
    w_int,
    e_3,
    blk_rest_share,
    r_share,
    lay: Layout,
    is_rank0: bool,
    with_neg: bool = False,
    col_offset: int = 0,
):
    """Reconstruct 2-round output shares for (ltz, check[, neg_part])."""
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
        alpha = _coeffs_arith(e_adj, lay)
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
    lay: Layout,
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
    lay: Layout,
    is_rank0: bool,
    with_neg: bool = False,
    col_offset: int = 0,
):
    """Reconstruct 2-round output shares for (ltz, check[, neg_part])."""
    chunk_size = _step_eval_chunk()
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

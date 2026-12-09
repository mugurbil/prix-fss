#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Dealer-assisted 2- and 3-round N-party Step kernels over Z_{2^64}.

Implements Pi_Cmp (2-round Z_{2^64} monomials: `mpc.cmp: "step_2r"`) and
Pi_Cmp^(3) (compact-key 3-round F_2+daBit: `mpc.cmp: "step_3r"`) from
"Two-Round Dishonest-Majority Comparisons over Z_{2^l} in the Preprocessing
Model" (Ugurbil, 2026), together with Beaver-free fused ReLU, shared-r
multi-threshold gating, and fused faithful deterministic truncation
(Pi_Trunc / Pi_Trunc^(3)) for any N >= 2 computing parties.

Packed dealer block layout (`blk`, SoA shape `(width, n)` so element axis `n`
is minor for TPU 128-lane tiling, GPU coalescing, and XLA:CPU SIMD):
  - 2-round (`f2_monos=False`):
      XOR prefix (`n_xor = total_words`):           [cdf]
      Arithmetic suffix:                            [G_0, ..., G_{K-1}[, H_0]]
        (for `mode="ars"`: `[G, r_hi, r_msb]` with non-empty unsigned `G`)
  - 3-round (`f2_monos=True`):
      XOR prefix (`n_xor = total_words + K * mw`):  [cdf, G^{F2}_0..K-1]
        (each `G^{F2}` packs the 2^C - 1 merged values of the paper's
        Theorem "The borrow over F_2" in bit-parallel half-packed order, with
        `q` folded into the constant-coefficient group; see `Layout.f2_reps`)
      Arithmetic suffix:                            [d_0, ..., d_{D-1}[, r*d_0]]
        (with `D = mode_dabits(mode)`; for `mode="ars"`: `[d, r_hi, r_msb]`)
    where each daBit bit `d_t` is bit 63 of the corresponding 64-bit binary
    mask `m_t` (`m` has shape `(n,)` for `K == 1`, `(K, n)` for `K > 1`).
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from prix.communicator.bits import _pack_row_words_u64_block

DATATYPE = jnp.int64
# Avoid jax.lax.scan + swapaxes on CPU up to 1M elements (XLA:CPU serializes
# scan loop bodies across cores), while preserving GPU/TPU chunk caps.
_STEP_EVAL_CHUNK = 1 << 20
_STEP_EVAL_CHUNK_GPU = 1 << 19
# 32K divides 98304, 196608, 393216, 131072, 524288 (tail == 0 on transformers)
# and keeps VMEM working sets compact inside TPU 32 MiB VMEM.
_STEP_EVAL_CHUNK_TPU = 1 << 15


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
    # Representative monomial index of each F_2 merged slot (count = 2^C - 1
    # for ltz/ars, 2^C for eqz).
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
    f2_reps = _f2_merge_reps(kind, n_c, eq_var, monos)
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
        f2_reps=f2_reps,
    )


def _f2_merge_reps(kind: str, n_c: int, eq_var: tuple, monos: list):
    """Return representative indices of F_2-merged Horner monomial groups."""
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
    seen = set()
    reps = []
    for idx, key in enumerate(keys):
        if key not in seen:
            seen.add(key)
            reps.append(idx)
    return tuple(reps)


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
            n_monos = (1 << c) - 1
        elif kind == "ltz":
            n_monos = 3 * (1 << (c - 1)) - 1 if c >= 2 else 2
        else:
            n_monos = 3 * (1 << (c - 1)) - 2 if c >= 2 else 1
        mono_words_c = (n_monos + 63) // 64 if f2_monos else n_monos
        cost = (lut_words + mono_words_c, c)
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
    """Number of daBits needed in 3-round (`f2_monos=True`) mode."""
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
    """Total 64-bit rows per element in SoA `blk` `(width, n)`."""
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
    dabit_bits = mode_dabits(mode) if lay.f2_monos else 0
    return int(n) * (64 * (1 + k_masks + block_width(lay, mode)) + dabit_bits)


def _extract_chunk_u32(v_lo, v_hi, lo: int, w: int):
    """Extract `w`-bit (`w <= 16`) chunk at bit `lo` from `(v_lo, v_hi)` u32."""
    mask = jnp.uint32((1 << w) - 1)
    if lo + w <= 32:
        val = (v_lo >> jnp.uint32(lo)) if lo else v_lo
        return val & mask
    if lo >= 32:
        sh = lo - 32
        val = (v_hi >> jnp.uint32(sh)) if sh else v_hi
        return val & mask
    return ((v_lo >> jnp.uint32(lo)) | (v_hi << jnp.uint32(32 - lo))) & mask


def _build_cdf_words(r_u, lay: Layout):
    """Build packed CDF step bitmasks SoA `(total_words, N)` from `r_u`."""
    r_lo = r_u.astype(jnp.uint32)
    r_hi = (r_u >> jnp.uint64(32)).astype(jnp.uint32)
    cdf_rows = []
    for i, (lo, w) in enumerate(lay.chunks):
        words_i = lay.chunk_words[i]
        r_val = _extract_chunk_u32(r_lo, r_hi, lo, w)
        if words_i == 1:
            # r_val <= 63, so (1 << r_val) - 1 fits in uint64 without overflow.
            cdf_rows.append(
                (jnp.uint64(1) << r_val.astype(jnp.uint64)) - jnp.uint64(1)
            )
        else:
            r_val_u64 = r_val.astype(jnp.uint64)
            widx = jnp.arange(words_i, dtype=jnp.uint64)
            lo_w = widx[:, None] * jnp.uint64(64)
            diff = jnp.clip(
                jnp.where(
                    r_val_u64[None, :] >= lo_w,
                    r_val_u64[None, :] - lo_w,
                    jnp.uint64(0),
                ),
                0,
                64,
            )
            part = jnp.where(
                diff == jnp.uint64(64),
                jnp.uint64(0xFFFFFFFFFFFFFFFF),
                (jnp.uint64(1) << (diff & jnp.uint64(63))) - jnp.uint64(1),
            )
            cdf_rows.append(part)
    parts = [p[None, :] if p.ndim == 1 else p for p in cdf_rows]
    cdf_u = jnp.concatenate(parts, axis=0)
    return jax.lax.bitcast_convert_type(cdf_u, DATATYPE)


def _build_single_g_arith(r_u, m_single, lay: Layout):
    """Compute arithmetic signed monomials SoA `(len(monos), N)`."""
    monos = jnp.asarray(np.asarray(lay.monos, dtype=np.int64))
    g = ((m_single[None, :] & monos[:, None]) == monos[:, None]).astype(
        DATATYPE
    )
    if lay.kind == "ltz":
        q = ((r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        g_rest = g[1:, :] * (jnp.int64(1) - jnp.int64(2) * q)[None, :]
        g = jnp.concatenate([q[None, :], g_rest], axis=0)
    return g


def _f2_subsets_words(bits_list):
    """All 2^K subset products of K binary uint64 vectors packed as uint64s."""
    n = bits_list[0].shape[0]
    words = [jnp.ones((n,), dtype=jnp.uint64)]
    for i, b in enumerate(bits_list):
        mask = -b
        step = 1 << i
        if step < 64:
            words[0] = words[0] | ((words[0] & mask) << jnp.uint64(step))
        else:
            words = words + [w & mask for w in words]
    return words


def _f2_subsets_complement_words(bits_list):
    """Bit S = prod_{j not in S} bits_list[j] for S in 0..2^K-1."""
    n = bits_list[0].shape[0]
    words = [jnp.ones((n,), dtype=jnp.uint64)]
    for i, b in enumerate(bits_list):
        mask = -b
        step = 1 << i
        if step < 64:
            words[0] = (words[0] & mask) | (words[0] << jnp.uint64(step))
        else:
            words = [w & mask for w in words] + list(words)
    return words


def _f2_gamma_words(lt_bits, eq_bits):
    """Bit-parallel F_2 merged W-groups (bit pos `C-2-j` = chunk `j+1`)."""
    c = len(lt_bits)
    n = lt_bits[0].shape[0]
    n_words = max(1, (1 << (c - 1)) // 64)
    acc = [jnp.zeros((n,), dtype=jnp.uint64) for _ in range(n_words)]
    prod = [jnp.ones((n,), dtype=jnp.uint64)]
    acc[0] = acc[0] ^ (prod[0] & (-lt_bits[c - 1]))
    for s, i in enumerate(range(c - 2, -1, -1)):
        m_eq = -eq_bits[i]
        step = 1 << s
        if step < 64:
            prod[0] = (prod[0] & m_eq) | (prod[0] << jnp.uint64(step))
        else:
            prod = [w & m_eq for w in prod] + list(prod)
        m_lt = -lt_bits[i]
        for w_i, pw in enumerate(prod):
            acc[w_i] = acc[w_i] ^ (pw & m_lt)
    return acc


def _f2_pack_two_halves(first_words, second_words, half_bits: int):
    """Pack `first_words` (`half_bits` bits) and `second_words >> 1`."""
    n_hw = len(second_words)
    sec_sh = []
    for i in range(n_hw):
        w = second_words[i] >> jnp.uint64(1)
        if i + 1 < n_hw:
            w = w | (second_words[i + 1] << jnp.uint64(63))
        sec_sh.append(w)
    if half_bits < 64:
        return [first_words[0] | (sec_sh[0] << jnp.uint64(half_bits))]
    return list(first_words) + sec_sh


def _build_single_g_f2(r_u, m_single, lay: Layout):
    """Compute bit-packed F_2 monomials `G^{F2}` SoA `(mw, N)`."""
    m_u = jax.lax.bitcast_convert_type(m_single, jnp.uint64)
    if lay.kind == "eqz":
        m_eq = [(m_u >> jnp.uint64(v)) & jnp.uint64(1) for v in lay.eq_var]
        g_words = _f2_subsets_words(m_eq)
    else:
        c_len = len(lay.chunks)
        m_lt = [(m_u >> jnp.uint64(v)) & jnp.uint64(1) for v in lay.lt_var]
        m_eq = [(m_u >> jnp.uint64(v)) & jnp.uint64(1) for v in lay.eq_var[1:]]
        m_sub = (
            _f2_subsets_words(list(reversed(m_eq)))
            if m_eq
            else [jnp.ones((r_u.shape[0],), dtype=jnp.uint64)]
        )
        m_gam = _f2_gamma_words(m_lt, m_eq)
        if lay.kind == "ltz":
            q = (r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)
            m_gam[0] = m_gam[0] ^ q
        g_words = _f2_pack_two_halves(m_gam, m_sub, 1 << (c_len - 1))
    g_packed_u = jnp.stack(g_words, axis=0)
    return jax.lax.bitcast_convert_type(g_packed_u, DATATYPE)


def extract_dabit_bit(m_share):
    """Extract XOR-shared daBit bit `d` stored in bit 63 of binary mask `m`."""
    m_u = jax.lax.bitcast_convert_type(m_share, jnp.uint64)
    return ((m_u >> jnp.uint64(63)) & jnp.uint64(1)).astype(DATATYPE)


@functools.partial(jax.jit, static_argnames=("lay", "mode"))
def dealer_material(r, m, lay: Layout, mode: str = "cmp"):
    """Compute cleartext packed SoA block `blk` `(width, n)`."""
    k_masks, with_neg = mode_k_and_neg(mode)
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    cdf = _build_cdf_words(r_u, lay)
    m_rows = (
        [m] if k_masks == 1 and m.ndim == 1 else [m[t] for t in range(k_masks)]
    )

    if lay.f2_monos:
        k_dabits = mode_dabits(mode)
        g_list = [_build_single_g_f2(r_u, mt, lay) for mt in m_rows]
        d_list = [extract_dabit_bit(mt)[None, :] for mt in m_rows[:k_dabits]]
        parts = [cdf] + g_list + d_list
        if with_neg:
            rd0 = (r * d_list[0][0])[None, :]
            parts.append(rd0)
    else:
        g_list = [_build_single_g_arith(r_u, mt, lay) for mt in m_rows]
        parts = [cdf] + g_list
        if with_neg:
            parts.append(g_list[0] * r[None, :])
    if str(mode) == "ars":
        r_hi = (r_u >> jnp.uint64(lay.nbits)).astype(DATATYPE)[None, :]
        r_msb = (r_u >> jnp.uint64(63)).astype(DATATYPE)[None, :]
        parts.extend([r_hi, r_msb])
    return jnp.concatenate(parts, axis=0)


# ------------------------------------------------------------------------------
# Round-1 local bit extraction (native 32-bit, SoA, shared by 2R and 3R)
# ------------------------------------------------------------------------------


def _select_cdf_u32_soa(words32, w_idx, n_u32: int):
    """Select one uint32 word per element from SoA `(n_u32, n)`."""
    if n_u32 == 1:
        return words32[0]
    if n_u32 == 2:
        return jnp.where((w_idx & jnp.int32(1)) != 0, words32[1], words32[0])
    if n_u32 == 4:
        b0 = (w_idx & jnp.int32(1)) != 0
        lo = jnp.where(b0, words32[1], words32[0])
        hi = jnp.where(b0, words32[3], words32[2])
        return jnp.where((w_idx & jnp.int32(2)) != 0, hi, lo)
    if n_u32 == 8:
        b0 = (w_idx & jnp.int32(1)) != 0
        b1 = (w_idx & jnp.int32(2)) != 0
        p0 = jnp.where(b0, words32[1], words32[0])
        p1 = jnp.where(b0, words32[3], words32[2])
        p2 = jnp.where(b0, words32[5], words32[4])
        p3 = jnp.where(b0, words32[7], words32[6])
        lo = jnp.where(b1, p1, p0)
        hi = jnp.where(b1, p3, p2)
        return jnp.where((w_idx & jnp.int32(4)) != 0, hi, lo)
    return jnp.take_along_axis(words32, w_idx[None, :], axis=0)[0]


def _cdf_u64_to_u32_list(chunk_u64, w_i: int):
    """Split SoA `(w_i, n)` uint64 into list of `2 * w_i` uint32 `(n,)`."""
    out = []
    for j in range(w_i):
        w = chunk_u64[j]
        out.append(w.astype(jnp.uint32))
        out.append((w >> jnp.uint64(32)).astype(jnp.uint32))
    return out


def _cdf_masked_bits_packed_core(c, cdf_share, m_share, lay: Layout):
    """Unjitted Round-1 core: `(n,)` `nvars`-bit uint32 (or uint64) shares."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    c_lo = c_u.astype(jnp.uint32)
    c_hi = (c_u >> jnp.uint64(32)).astype(jnp.uint32)
    cdf_u = jax.lax.bitcast_convert_type(
        cdf_share[: lay.total_words], jnp.uint64
    )
    m_u = jax.lax.bitcast_convert_type(m_share, jnp.uint64)

    use_u32 = lay.nvars <= 32
    y_packed = jnp.zeros(
        (c.shape[0],), dtype=jnp.uint32 if use_u32 else jnp.uint64
    )
    offset = 0
    for i, (lo, w) in enumerate(lay.chunks):
        w_i = lay.chunk_words[i]
        chunk_u64 = cdf_u[offset : offset + w_i]
        offset += w_i

        c_val = _extract_chunk_u32(c_lo, c_hi, lo, w)
        b_idx = c_val & jnp.uint32(31)
        v_eq = lay.eq_var[i]

        if w <= 5:
            # All 2^w <= 32 bits reside in the low uint32 half of word 0.
            sel = chunk_u64[0].astype(jnp.uint32)
            lt = (sel >> b_idx) & jnp.uint32(1)
            if v_eq >= 0:
                prev_bit = ((sel << jnp.uint32(1)) >> b_idx) & jnp.uint32(1)
                eq = prev_bit ^ lt
        elif w == 6:
            w0 = chunk_u64[0].astype(jnp.uint32)
            w1 = (chunk_u64[0] >> jnp.uint64(32)).astype(jnp.uint32)
            hi_sel = (c_val & jnp.uint32(32)) != jnp.uint32(0)
            sel = jnp.where(hi_sel, w1, w0)
            lt = (sel >> b_idx) & jnp.uint32(1)
            if v_eq >= 0:
                prev_w0 = w0 << jnp.uint32(1)
                prev_w1 = (w1 << jnp.uint32(1)) | (w0 >> jnp.uint32(31))
                sel_prev = jnp.where(hi_sel, prev_w1, prev_w0)
                prev_bit = (sel_prev >> b_idx) & jnp.uint32(1)
                eq = prev_bit ^ lt
        else:
            words32_list = _cdf_u64_to_u32_list(chunk_u64, w_i)
            n_u32 = 2 * w_i
            w_idx = (c_val >> jnp.uint32(5)).astype(jnp.int32)
            if n_u32 <= 8:
                sel = _select_cdf_u32_soa(words32_list, w_idx, n_u32)
                lt = (sel >> b_idx) & jnp.uint32(1)
                if v_eq >= 0:
                    prev_list = [words32_list[0] << jnp.uint32(1)] + [
                        (words32_list[j] << jnp.uint32(1))
                        | (words32_list[j - 1] >> jnp.uint32(31))
                        for j in range(1, n_u32)
                    ]
                    sel_prev = _select_cdf_u32_soa(prev_list, w_idx, n_u32)
                    prev_bit = (sel_prev >> b_idx) & jnp.uint32(1)
                    eq = prev_bit ^ lt
            else:
                words32 = jnp.stack(words32_list, axis=0)
                sel = _select_cdf_u32_soa(words32, w_idx, n_u32)
                lt = (sel >> b_idx) & jnp.uint32(1)
                if v_eq >= 0:
                    prev_idx = jnp.where(
                        c_val > jnp.uint32(0),
                        c_val - jnp.uint32(1),
                        jnp.uint32(0),
                    )
                    w_prev = (prev_idx >> jnp.uint32(5)).astype(jnp.int32)
                    b_prev = prev_idx & jnp.uint32(31)
                    sel_prev = _select_cdf_u32_soa(words32, w_prev, n_u32)
                    prev_bit = (sel_prev >> b_prev) & jnp.uint32(1)
                    prev_bit = jnp.where(
                        c_val == jnp.uint32(0), jnp.uint32(0), prev_bit
                    )
                    eq = prev_bit ^ lt

        if use_u32:
            if v_eq >= 0:
                y_packed = y_packed | (eq << jnp.uint32(v_eq))
            if lay.kind in ("ltz", "ars"):
                y_packed = y_packed | (lt << jnp.uint32(lay.lt_var[i]))
        else:
            if v_eq >= 0:
                y_packed = y_packed | (
                    eq.astype(jnp.uint64) << jnp.uint64(v_eq)
                )
            if lay.kind in ("ltz", "ars"):
                y_packed = y_packed | (
                    lt.astype(jnp.uint64) << jnp.uint64(lay.lt_var[i])
                )

    if use_u32:
        mask = (
            jnp.uint32((1 << lay.nvars) - 1)
            if lay.nvars < 32
            else jnp.uint32(0xFFFFFFFF)
        )
        return y_packed ^ (m_u.astype(jnp.uint32) & mask)
    mask64 = jnp.uint64((1 << lay.nvars) - 1)
    return y_packed ^ (m_u & mask64)


@functools.partial(jax.jit, static_argnames=("lay",))
def _cdf_masked_bits_packed_block(c, cdf_share, m_share, lay: Layout):
    """Local round-1 block: packed `nvars`-bit uint32/uint64 shares."""
    return _cdf_masked_bits_packed_core(c, cdf_share, m_share, lay)


@functools.partial(jax.jit, static_argnames=("lay", "chunk_size"))
def _cdf_masked_bits_packed_chunked(
    c, cdf_share, m_share, lay: Layout, chunk_size: int
):
    n = c.shape[0]
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    out_dt = jnp.uint32 if lay.nvars <= 32 else jnp.uint64
    if n_full > 0:
        tb_in = (
            cdf_share[: lay.total_words, :n_main]
            .reshape((lay.total_words, n_full, chunk_size))
            .swapaxes(0, 1)
        )
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            tb_in,
            m_share[:n_main].reshape((n_full, chunk_size)),
        )

        def step(_carry, item):
            cb, tb, mb = item
            return None, _cdf_masked_bits_packed_core(cb, tb, mb, lay)

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.reshape((n_main,))
    else:
        out = jnp.zeros((0,), dtype=out_dt)
    if tail > 0:
        res = _cdf_masked_bits_packed_core(
            c[n_main:],
            cdf_share[: lay.total_words, n_main:],
            m_share[n_main:],
            lay,
        )
        out = jnp.concatenate([out, res], axis=0) if n_full > 0 else res
    return out


def cdf_masked_bits_packed(c, cdf_share, m_share, lay: Layout):
    """Local round-1 step returning compact `(n,)` `nvars`-bit shares."""
    out_dt = jnp.uint32 if lay.nvars <= 32 else jnp.uint64
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=out_dt)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _cdf_masked_bits_packed_block(c, cdf_share, m_share, lay)
    return _cdf_masked_bits_packed_chunked(
        c, cdf_share, m_share, lay, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "chunk_size"))
def _cdf_masked_bits_wire_jit(
    c, cdf_share, m_share, lay: Layout, chunk_size: int
):
    """Fused Round-1 eval + wire bit-packing directly into 1D int64 words."""
    n = c.shape[0]
    if chunk_size <= 0 or n <= chunk_size:
        e_sh = _cdf_masked_bits_packed_core(c, cdf_share, m_share, lay)
        return _pack_row_words_u64_block(e_sh, lay.nvars)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    tb_in = (
        cdf_share[: lay.total_words, :n_main]
        .reshape((lay.total_words, n_full, chunk_size))
        .swapaxes(0, 1)
    )
    xs = (
        c[:n_main].reshape((n_full, chunk_size)),
        tb_in,
        m_share[:n_main].reshape((n_full, chunk_size)),
    )

    def step(_carry, item):
        cb, tb, mb = item
        e_b = _cdf_masked_bits_packed_core(cb, tb, mb, lay)
        return None, _pack_row_words_u64_block(e_b, lay.nvars)

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.reshape((-1,))
    if tail > 0:
        e_t = _cdf_masked_bits_packed_core(
            c[n_main:],
            cdf_share[: lay.total_words, n_main:],
            m_share[n_main:],
            lay,
        )
        out = jnp.concatenate(
            [out, _pack_row_words_u64_block(e_t, lay.nvars)], axis=0
        )
    return out


def cdf_masked_bits_wire(c, cdf_share, m_share, lay: Layout):
    """Fused Round-1 eval + bit-packing into 1D int64 wire words."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    return _cdf_masked_bits_wire_jit(
        c, cdf_share, m_share, lay, _step_eval_chunk()
    )


@functools.partial(jax.jit, static_argnames=("nvars",))
def _unpack_nvars_u64(e_packed, nvars: int):
    e_u = e_packed.astype(jnp.uint64)
    shifts = jnp.arange(nvars, dtype=jnp.uint64)
    return ((e_u[..., None] >> shifts) & jnp.uint64(1)).astype(DATATYPE)


def _cdf_multi_masked_bits_core(c_stack, cdf_share, m_multi_share, lay: Layout):
    return jnp.stack(
        [
            _cdf_masked_bits_packed_core(
                c_stack[t], cdf_share, m_multi_share[t], lay
            )
            for t in range(c_stack.shape[0])
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("lay",))
def _cdf_multi_masked_bits_packed_block(
    c_stack, cdf_share, m_multi_share, lay: Layout
):
    return _cdf_multi_masked_bits_core(c_stack, cdf_share, m_multi_share, lay)


@functools.partial(jax.jit, static_argnames=("lay", "chunk_size"))
def _cdf_multi_masked_bits_packed_chunked(
    c_stack, cdf_share, m_multi_share, lay: Layout, chunk_size: int
):
    k_thresh, n = c_stack.shape
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    out_dt = jnp.uint32 if lay.nvars <= 32 else jnp.uint64
    if n_full > 0:
        tb_in = (
            cdf_share[: lay.total_words, :n_main]
            .reshape((lay.total_words, n_full, chunk_size))
            .swapaxes(0, 1)
        )
        xs = (
            c_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size))
            .swapaxes(0, 1),
            tb_in,
            m_multi_share[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size))
            .swapaxes(0, 1),
        )

        def step(_carry, item):
            cb, tb, mb = item
            return None, _cdf_multi_masked_bits_core(cb, tb, mb, lay)

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.swapaxes(0, 1).reshape((k_thresh, n_main))
    else:
        out = jnp.zeros((k_thresh, 0), dtype=out_dt)
    if tail > 0:
        res = _cdf_multi_masked_bits_core(
            c_stack[:, n_main:],
            cdf_share[: lay.total_words, n_main:],
            m_multi_share[:, n_main:],
            lay,
        )
        out = jnp.concatenate([out, res], axis=1) if n_full > 0 else res
    return out


def cdf_multi_masked_bits_packed(c_list, cdf_share, m_multi_share, lay: Layout):
    """Shared-r round-1 step returning compact `(K, n)` packed shares."""
    out_dt = jnp.uint32 if lay.nvars <= 32 else jnp.uint64
    if not c_list:
        return jnp.zeros((0, cdf_share.shape[1]), dtype=out_dt)
    n = c_list[0].shape[0]
    if n == 0:
        return jnp.zeros((len(c_list), 0), dtype=out_dt)
    c_stack = jnp.stack(c_list, axis=0)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or n <= chunk_size:
        return _cdf_multi_masked_bits_packed_block(
            c_stack, cdf_share, m_multi_share, lay
        )
    return _cdf_multi_masked_bits_packed_chunked(
        c_stack, cdf_share, m_multi_share, lay, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "chunk_size"))
def _cdf_multi_masked_bits_wire_jit(
    c, offsets_i64, cdf_share, m_multi_share, lay: Layout, chunk_size: int
):
    """Fused multi-threshold Round-1 eval + wire packing from `(c, offsets)`."""
    k_thresh = offsets_i64.shape[0]
    n = c.shape[0]
    if chunk_size <= 0 or n <= chunk_size:
        c_stack = c[None, :] - offsets_i64[:, None]
        e_k = _cdf_multi_masked_bits_core(
            c_stack, cdf_share, m_multi_share, lay
        )
        return _pack_row_words_u64_block(e_k.reshape(-1), lay.nvars)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    tb_in = (
        cdf_share[: lay.total_words, :n_main]
        .reshape((lay.total_words, n_full, chunk_size))
        .swapaxes(0, 1)
    )
    xs = (
        c[:n_main].reshape((n_full, chunk_size)),
        tb_in,
        m_multi_share[:, :n_main]
        .reshape((k_thresh, n_full, chunk_size))
        .swapaxes(0, 1),
    )

    def step(_carry, item):
        cb, tb, mb = item
        c_st = cb[None, :] - offsets_i64[:, None]
        return None, _cdf_multi_masked_bits_core(c_st, tb, mb, lay)

    _, ys = jax.lax.scan(step, None, xs)
    e_k = ys.swapaxes(0, 1).reshape((k_thresh, n_main))
    if tail > 0:
        c_st_t = c[n_main:][None, :] - offsets_i64[:, None]
        res = _cdf_multi_masked_bits_core(
            c_st_t,
            cdf_share[: lay.total_words, n_main:],
            m_multi_share[:, n_main:],
            lay,
        )
        e_k = jnp.concatenate([e_k, res], axis=1)
    flat = e_k.reshape(-1)
    # Chunk wire packing along flat to stay VMEM-safe.
    m_tot = flat.shape[0]
    if m_tot <= chunk_size:
        return _pack_row_words_u64_block(flat, lay.nvars)
    nf_p = m_tot // chunk_size
    t_p = m_tot % chunk_size
    nm_p = nf_p * chunk_size
    _, wp = jax.lax.scan(
        lambda _, b: (None, _pack_row_words_u64_block(b, lay.nvars)),
        None,
        flat[:nm_p].reshape((nf_p, chunk_size)),
    )
    out = wp.reshape((-1,))
    if t_p > 0:
        out = jnp.concatenate(
            [out, _pack_row_words_u64_block(flat[nm_p:], lay.nvars)], axis=0
        )
    return out


def cdf_multi_masked_bits_wire(
    c, offsets_i64, cdf_share, m_multi_share, lay: Layout
):
    """Fused multi-threshold Round-1 eval + wire packing into 1D int64s."""
    if offsets_i64.shape[0] == 0 or c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    return _cdf_multi_masked_bits_wire_jit(
        c, offsets_i64, cdf_share, m_multi_share, lay, _step_eval_chunk()
    )


def cdf_ltz_abs_lt_masked_bits_packed(
    c, w_int, cdf_share, m_3_share, lay: Layout
):
    """Evaluate compact packed masked bits for (x < 0, x < w, x <= -w)."""
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
    return cdf_multi_masked_bits_packed(
        [c, c - w_i64, c + w_m1], cdf_share, m_3_share, lay
    )


def cdf_ltz_abs_lt_masked_bits_wire(
    c, w_int, cdf_share, m_3_share, lay: Layout
):
    """Fused Round-1 + wire pack for `(x < 0, x - w < 0, x + w - 1 < 0)`."""
    offsets = jnp.asarray([0, int(w_int), -(int(w_int) - 1)], dtype=DATATYPE)
    return cdf_multi_masked_bits_wire(c, offsets, cdf_share, m_3_share, lay)


def _adjust_cdf_e(c, e, lay: Layout):
    """Adjust opened `e` (`(n,)` u32/u64 or `(n, nvars)` i64) for `c_i == 0`."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    c_lo = c_u.astype(jnp.uint32)
    c_hi = (c_u >> jnp.uint64(32)).astype(jnp.uint32)
    if e.ndim == 1:
        if e.dtype == jnp.uint32:
            flip = jnp.zeros_like(e)
            for i, v in enumerate(lay.eq_var):
                if v >= 0:
                    lo, w = lay.chunks[i]
                    c_val = _extract_chunk_u32(c_lo, c_hi, lo, w)
                    is_zero = (c_val == jnp.uint32(0)).astype(jnp.uint32)
                    flip = flip | (is_zero << jnp.uint32(v))
            return e ^ flip
        e_u = (
            e
            if e.dtype == jnp.uint64
            else jax.lax.bitcast_convert_type(e, jnp.uint64)
        )
        flip = jnp.zeros_like(e_u)
        for i, v in enumerate(lay.eq_var):
            if v >= 0:
                lo, w = lay.chunks[i]
                c_val = _extract_chunk_u32(c_lo, c_hi, lo, w)
                is_zero = (c_val == jnp.uint32(0)).astype(jnp.uint64)
                flip = flip | (is_zero << jnp.uint64(v))
        return e_u ^ flip
    e_adj = e
    for i, v in enumerate(lay.eq_var):
        if v >= 0:
            lo, w = lay.chunks[i]
            c_val = _extract_chunk_u32(c_lo, c_hi, lo, w)
            is_zero = (c_val == jnp.uint32(0)).astype(DATATYPE)
            e_adj = e_adj.at[:, v].set(e_adj[:, v] ^ is_zero)
    return e_adj


def _e_bit_u64(e_adj, v: int):
    """Extract bit `v` as uint64 `{0, 1}` from packed `(n,)` or `(n, nvars)`."""
    if e_adj.ndim == 1:
        if e_adj.dtype == jnp.uint32:
            return ((e_adj >> jnp.uint32(v)) & jnp.uint32(1)).astype(jnp.uint64)
        return (e_adj >> jnp.uint64(v)) & jnp.uint64(1)
    return (e_adj[:, v] & jnp.int64(1)).astype(jnp.uint64)


def _e_bit_bool(e_adj, v: int):
    """Extract bit `v` as bool `(n,)` from packed `(n,)` or `(n, nvars)`."""
    if e_adj.ndim == 1:
        if e_adj.dtype == jnp.uint32:
            return ((e_adj >> jnp.uint32(v)) & jnp.uint32(1)) != jnp.uint32(0)
        return ((e_adj >> jnp.uint64(v)) & jnp.uint64(1)) != jnp.uint64(0)
    return (e_adj[:, v] & jnp.int64(1)) != jnp.int64(0)


def _horner_dot_adjoint(e_adj, g_blk, lay: Layout, *, zero_col0: bool = False):
    """Evaluate `dot(alpha, g_blk)` on SoA `(m_len, n)` via reverse-Horner."""
    n = e_adj.shape[0]
    if lay.kind == "eqz":
        v = g_blk
        for ke in reversed(lay.eq_var):
            half = v.shape[0] // 2
            va, vb = v[:half], v[half:]
            ae = _e_bit_bool(e_adj, ke)[None, :]
            v = jnp.where(ae, va - vb, vb)
        return None, v[0]

    n_c = len(lay.chunks)
    if n_c == 1:
        al0 = _e_bit_bool(e_adj, lay.lt_var[0])
        a0 = al0.astype(DATATYPE)
        if lay.kind == "ars":
            return a0, jnp.where(al0, -g_blk[0], g_blk[0])
        g1 = g_blk[1]
        if zero_col0:
            return a0, jnp.where(al0, -g1, g1)
        return a0, jnp.where(al0, g_blk[0] - g1, g1)

    if lay.kind == "ars":
        v = jnp.concatenate([jnp.zeros((1, n), dtype=DATATYPE), g_blk], axis=0)
    else:
        v = g_blk

    acc = jnp.zeros((n,), dtype=DATATYPE)
    first_step = True
    for i in range(n_c - 1, 0, -1):
        ke, kl = lay.eq_var[i], lay.lt_var[i]
        half = (v.shape[0] - 1) // 2
        va = v[:half]
        vb = v[half : 2 * half]
        v_last = v[2 * half]
        ae = _e_bit_bool(e_adj, ke)
        al = _e_bit_bool(e_adj, kl)
        if first_step and zero_col0:
            acc = acc + jnp.where(al, -v_last, v_last)
            v0 = jnp.where(ae, -vb[0], vb[0])
            if half > 1:
                v_rest = jnp.where(ae[None, :], va[1:] - vb[1:], vb[1:])
                v = jnp.concatenate([v0[None, :], v_rest], axis=0)
            else:
                v = v0[None, :]
            first_step = False
        else:
            acc = acc + jnp.where(al, va[0] - v_last, v_last)
            v = jnp.where(ae[None, :], va - vb, vb)
            first_step = False
    al0 = _e_bit_bool(e_adj, lay.lt_var[0])
    acc = acc + jnp.where(al0, v[0] - v[1], v[1])

    a0 = _e_bit_bool(e_adj, lay.lt_var[0]).astype(DATATYPE)
    for i in range(1, n_c):
        ke, kl = lay.eq_var[i], lay.lt_var[i]
        a0 = jnp.where(_e_bit_bool(e_adj, ke), a0, jnp.int64(0)) + _e_bit_bool(
            e_adj, kl
        ).astype(DATATYPE)
    return a0, acc


# ------------------------------------------------------------------------------
# 3-round F_2 + daBit local evaluation (Pi_Cmp^(3))
# ------------------------------------------------------------------------------


def _f2_output_xor_core(
    c, e, blk_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Unjitted Round-2 core for 3-round F_2 variant on SoA `(width, n)`."""
    mw = mono_words(lay)
    g_packed = blk_share[col_offset : col_offset + mw]
    e_adj = _adjust_cdf_e(c, e, lay)

    if lay.kind == "eqz":
        e_eq = [_e_bit_u64(e_adj, v) for v in lay.eq_var]
        c_words = _f2_subsets_complement_words(e_eq)
        b0 = (c_words[0] & jnp.uint64(1)).astype(DATATYPE)
        c_words[0] = c_words[0] & ~jnp.uint64(1)
    else:
        c_len = len(lay.chunks)
        e_lt = [_e_bit_u64(e_adj, v) for v in lay.lt_var]
        e_eq = [_e_bit_u64(e_adj, v) for v in lay.eq_var[1:]]
        e_sub = (
            _f2_subsets_words(list(reversed(e_eq)))
            if e_eq
            else [jnp.ones((c.shape[0],), dtype=jnp.uint64)]
        )
        e_gam = _f2_gamma_words(e_lt, e_eq)
        b0 = (e_gam[0] & jnp.uint64(1)).astype(DATATYPE)
        c_words = _f2_pack_two_halves(e_sub, e_gam, 1 << (c_len - 1))

    packed_coeff = jnp.stack(c_words, axis=0)
    g_u = jax.lax.bitcast_convert_type(g_packed, jnp.uint64)
    cnt = jax.lax.population_count(packed_coeff & g_u) & jnp.uint64(1)
    dot_f2 = jnp.bitwise_xor.reduce(cnt, axis=0).astype(DATATYPE)

    if lay.kind == "ltz":
        c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
        p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        return dot_f2 ^ p ^ b0 if is_rank0 else dot_f2
    return dot_f2 ^ b0 if is_rank0 else dot_f2


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _f2_output_xor_block(
    c, e, blk_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 block for 3-round F_2 variant: XOR share of predicate."""
    return _f2_output_xor_core(c, e, blk_share, lay, is_rank0, col_offset)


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
    n_main = n_full * chunk_size
    if n_full > 0:
        e_main = (
            e[:n_main].reshape((n_full, chunk_size))
            if e.ndim == 1
            else e[:n_main].reshape((n_full, chunk_size, -1))
        )
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            e_main,
            blk_share[col_offset : col_offset + mw, :n_main]
            .reshape((mw, n_full, chunk_size))
            .swapaxes(0, 1),
        )

        def step(_carry, item):
            cb, eb, gb = item
            return None, _f2_output_xor_core(
                cb, eb, gb, lay, is_rank0, col_offset=0
            )

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.reshape((n_main,))
    else:
        out = jnp.zeros((0,), dtype=DATATYPE)
    if tail > 0:
        res = _f2_output_xor_core(
            c[n_main:],
            e[n_main:],
            blk_share[col_offset : col_offset + mw, n_main:],
            lay,
            is_rank0,
            col_offset=0,
        )
        out = jnp.concatenate([out, res], axis=0) if n_full > 0 else res
    return out


def f2_output_xor_share(
    c, e, blk_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 step for 3-round F_2 variant: XOR share of [x<0]/[x==0]."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _f2_output_xor_block(
            c, e, blk_share, lay, is_rank0, col_offset=col_offset
        )
    return _f2_output_xor_chunked(
        c, e, blk_share, lay, is_rank0, col_offset, chunk_size
    )


def _f2_multi_output_xor_core(
    c_stack, e_stack, blk_share, lay: Layout, is_rank0: bool, col_offset: int
):
    mw = mono_words(lay)
    return jnp.stack(
        [
            _f2_output_xor_core(
                c_stack[t],
                e_stack[t],
                blk_share,
                lay,
                is_rank0,
                col_offset=col_offset + t * mw,
            )
            for t in range(c_stack.shape[0])
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _f2_multi_output_xor_block(
    c_stack, e_stack, blk_share, lay: Layout, is_rank0: bool, col_offset: int
):
    return _f2_multi_output_xor_core(
        c_stack, e_stack, blk_share, lay, is_rank0, col_offset
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "col_offset", "chunk_size")
)
def _f2_multi_output_xor_chunked(
    c_stack,
    e_stack,
    blk_share,
    lay: Layout,
    is_rank0: bool,
    col_offset: int,
    chunk_size: int,
):
    k_thresh, n = c_stack.shape
    mw = mono_words(lay)
    total_w = k_thresh * mw
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    if n_full > 0:
        e_main = (
            e_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size))
            .swapaxes(0, 1)
            if e_stack.ndim == 2
            else e_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size, -1))
            .swapaxes(0, 1)
        )
        xs = (
            c_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size))
            .swapaxes(0, 1),
            e_main,
            blk_share[col_offset : col_offset + total_w, :n_main]
            .reshape((total_w, n_full, chunk_size))
            .swapaxes(0, 1),
        )

        def step(_carry, item):
            cb, eb, gb = item
            return None, _f2_multi_output_xor_core(
                cb, eb, gb, lay, is_rank0, col_offset=0
            )

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.swapaxes(0, 1).reshape((k_thresh, n_main))
    else:
        out = jnp.zeros((k_thresh, 0), dtype=DATATYPE)
    if tail > 0:
        res = _f2_multi_output_xor_core(
            c_stack[:, n_main:],
            e_stack[:, n_main:],
            blk_share[col_offset : col_offset + total_w, n_main:],
            lay,
            is_rank0,
            col_offset=0,
        )
        out = jnp.concatenate([out, res], axis=1) if n_full > 0 else res
    return out


def f2_multi_output_xor_shares(
    c_list, e_stack, blk_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Evaluate K XOR output shares for 3-round multi-threshold gating."""
    if not c_list:
        return jnp.zeros((0, blk_share.shape[1]), dtype=DATATYPE)
    n = c_list[0].shape[0]
    if n == 0:
        return jnp.zeros((len(c_list), 0), dtype=DATATYPE)
    c_stack = jnp.stack(c_list, axis=0)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or n <= chunk_size:
        return _f2_multi_output_xor_block(
            c_stack, e_stack, blk_share, lay, is_rank0, col_offset
        )
    return _f2_multi_output_xor_chunked(
        c_stack, e_stack, blk_share, lay, is_rank0, col_offset, chunk_size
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


def _ars_finish_core(
    c, b_lo_share, r_hi_share, r_msb_share, shift, is_rank0: bool
):
    """Unjitted exact ARS assembly with dynamic `shift` scalar."""
    sh_u64 = jnp.asarray(shift, dtype=jnp.uint64)
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    c_hi = (c_u >> sh_u64).astype(DATATYPE)
    not_msb = (jnp.uint64(1) - (c_u >> jnp.uint64(63))).astype(DATATYPE)
    w_scale = jax.lax.bitcast_convert_type(
        jnp.uint64(1) << (jnp.uint64(64) - sh_u64), DATATYPE
    )
    y = -r_hi_share + w_scale * not_msb * r_msb_share - b_lo_share
    if is_rank0:
        bias = jax.lax.bitcast_convert_type(
            jnp.uint64(1) << (jnp.uint64(62) - sh_u64), DATATYPE
        )
        y = y + c_hi - bias
    return y


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def ars_finish(c, b_lo_share, r_hi_share, r_msb_share, shift, is_rank0: bool):
    """Assemble exact ARS share from opened `c` and unsigned borrow `b_lo`.

    `shift` is traced dynamically (1..62) so distinct truncation depths share
    a single XLA compilation per shape.
    """
    return _ars_finish_core(
        c, b_lo_share, r_hi_share, r_msb_share, shift, is_rank0
    )


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def f2_b2a_ars_finish(
    c, u, d_arith_share, r_hi_share, r_msb_share, shift, is_rank0: bool
):
    """Fused Round-3 daBit B2A + exact ARS finish."""
    b_lo = (1 - 2 * u) * d_arith_share
    if is_rank0:
        b_lo = b_lo + u
    return _ars_finish_core(c, b_lo, r_hi_share, r_msb_share, shift, is_rank0)


# ------------------------------------------------------------------------------
# 2-round Z_{2^64} monomial local evaluation (Pi_Cmp, default)
# ------------------------------------------------------------------------------


def _cdf_output_share_core(
    c, e, g_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Unjitted Round-2 core on SoA `(width, n)`."""
    m_len = len(lay.monos)
    g_blk = (
        g_share
        if col_offset == 0 and g_share.shape[0] == m_len
        else g_share[col_offset : col_offset + m_len]
    )
    e_adj = _adjust_cdf_e(c, e, lay)
    if lay.kind == "eqz":
        _, res = _horner_dot_adjoint(e_adj, g_blk, lay)
        return res
    if lay.kind == "ars":
        a0, b = _horner_dot_adjoint(e_adj, g_blk, lay)
        return b + a0 if is_rank0 else b
    a0, rest = _horner_dot_adjoint(e_adj, g_blk, lay, zero_col0=True)
    zp = (jnp.int64(1) - jnp.int64(2) * a0) * g_blk[0] + rest
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)
    z = (jnp.int64(1) - jnp.int64(2) * p) * zp
    return z + p + (jnp.int64(1) - jnp.int64(2) * p) * a0 if is_rank0 else z


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _cdf_output_share_block(
    c, e, g_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 block: arithmetic share of [x < 0], [x == 0], or borrow."""
    return _cdf_output_share_core(c, e, g_share, lay, is_rank0, col_offset)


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
    n_main = n_full * chunk_size
    if n_full > 0:
        e_main = (
            e[:n_main].reshape((n_full, chunk_size))
            if e.ndim == 1
            else e[:n_main].reshape((n_full, chunk_size, -1))
        )
        gb_in = (
            g_share[col_offset : col_offset + m_len, :n_main]
            .reshape((m_len, n_full, chunk_size))
            .swapaxes(0, 1)
        )
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            e_main,
            gb_in,
        )

        def step(_carry, item):
            cb, eb, gb = item
            return None, _cdf_output_share_core(
                cb, eb, gb, lay, is_rank0, col_offset=0
            )

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.reshape((n_main,))
    else:
        out = jnp.zeros((0,), dtype=DATATYPE)
    if tail > 0:
        res = _cdf_output_share_core(
            c[n_main:],
            e[n_main:],
            g_share[col_offset : col_offset + m_len, n_main:],
            lay,
            is_rank0,
            col_offset=0,
        )
        out = jnp.concatenate([out, res], axis=0) if n_full > 0 else res
    return out


def cdf_output_share(
    c, e, g_share, lay: Layout, is_rank0: bool, col_offset: int = 0
):
    """Local round-2 step: arithmetic share of [x < 0] or [x == 0]."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _cdf_output_share_block(
            c, e, g_share, lay, is_rank0, col_offset=col_offset
        )
    return _cdf_output_share_chunked(
        c, e, g_share, lay, is_rank0, col_offset, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _cdf_ars_output_jit(
    c, e, blk_share, lay: Layout, shift, is_rank0: bool, chunk_size: int
):
    """Fused Round-2 borrow + exact ARS finish on SoA `blk_share`."""
    n = c.shape[0]
    m_len = len(lay.monos)
    g_off = lay.total_words
    cols_needed = m_len + 2  # [G, r_hi, r_msb]

    def _one(cb, eb, sub):
        b_lo = _cdf_output_share_core(
            cb, eb, sub[:m_len], lay, is_rank0, col_offset=0
        )
        return _ars_finish_core(
            cb, b_lo, sub[m_len], sub[m_len + 1], shift, is_rank0
        )

    sub_all = blk_share[g_off : g_off + cols_needed]
    if chunk_size <= 0 or n <= chunk_size:
        return _one(c, e, sub_all)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    e_main = (
        e[:n_main].reshape((n_full, chunk_size))
        if e.ndim == 1
        else e[:n_main].reshape((n_full, chunk_size, -1))
    )
    xs = (
        c[:n_main].reshape((n_full, chunk_size)),
        e_main,
        sub_all[:, :n_main]
        .reshape((cols_needed, n_full, chunk_size))
        .swapaxes(0, 1),
    )
    _, ys = jax.lax.scan(lambda _, it: (None, _one(*it)), None, xs)
    out = ys.reshape((n_main,))
    if tail > 0:
        res = _one(c[n_main:], e[n_main:], sub_all[:, n_main:])
        out = jnp.concatenate([out, res], axis=0)
    return out


def cdf_ars_output_share(c, e, blk_share, lay: Layout, shift, is_rank0: bool):
    """Fused 2-round Step-ARS Round-2 borrow evaluation + ARS assembly."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    return _cdf_ars_output_jit(
        c, e, blk_share, lay, shift, is_rank0, _step_eval_chunk()
    )


def _cdf_relu_output_core(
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
    """Unjitted Round-2 core for fused 2-round ReLU on SoA `(width, n)`."""
    m_len = len(lay.monos)
    g_blk = (
        g_share
        if g_col_offset == 0 and g_share.shape[0] == m_len
        else g_share[g_col_offset : g_col_offset + m_len]
    )
    h_blk = (
        g_share[g_col_offset + m_len : g_col_offset + 2 * m_len]
        if h_share is None
        else h_share
    )

    e_adj = _adjust_cdf_e(c, e, lay)
    a0, zp_rest = _horner_dot_adjoint(e_adj, g_blk, lay, zero_col0=True)
    _, zh_rest = _horner_dot_adjoint(e_adj, h_blk, lay, zero_col0=True)
    c0 = jnp.int64(1) - jnp.int64(2) * a0
    zp = c0 * g_blk[0] + zp_rest
    zh = c0 * h_blk[0] + zh_rest

    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)

    z = (jnp.int64(1) - jnp.int64(2) * p) * zp
    if is_rank0:
        z = z + p + (jnp.int64(1) - jnp.int64(2) * p) * a0

    cross = a0 * r_share + zh
    rz = p * r_share + (jnp.int64(1) - jnp.int64(2) * p) * cross
    xz = c * z - rz

    base_x = (
        x_share
        if x_share is not None
        else ((c if is_rank0 else jnp.zeros_like(c)) - r_share)
    )
    return z, base_x - xz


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
    return _cdf_relu_output_core(
        c, e, g_share, h_share, r_share, lay, is_rank0, x_share, g_col_offset
    )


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
    n_main = n_full * chunk_size
    cols_needed = 2 * m_len if h_share is None else m_len
    if n_full > 0:
        e_main = (
            e[:n_main].reshape((n_full, chunk_size))
            if e.ndim == 1
            else e[:n_main].reshape((n_full, chunk_size, -1))
        )
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            e_main,
            g_share[g_col_offset : g_col_offset + cols_needed, :n_main]
            .reshape((cols_needed, n_full, chunk_size))
            .swapaxes(0, 1),
            None
            if h_share is None
            else h_share[:, :n_main]
            .reshape((m_len, n_full, chunk_size))
            .swapaxes(0, 1),
            r_share[:n_main].reshape((n_full, chunk_size)),
            None
            if x_share is None
            else x_share[:n_main].reshape((n_full, chunk_size)),
        )

        def step(_carry, item):
            cb, eb, gb, hb, rb, xb = item
            return None, _cdf_relu_output_core(
                cb, eb, gb, hb, rb, lay, is_rank0, x_share=xb, g_col_offset=0
            )

        _, (zs, rs) = jax.lax.scan(step, None, xs)
        z_out = zs.reshape((n_main,))
        r_out = rs.reshape((n_main,))
    else:
        z_out = jnp.zeros((0,), dtype=DATATYPE)
        r_out = jnp.zeros((0,), dtype=DATATYPE)
    if tail > 0:
        zb, relu_b = _cdf_relu_output_core(
            c[n_main:],
            e[n_main:],
            g_share[g_col_offset : g_col_offset + cols_needed, n_main:],
            None if h_share is None else h_share[:, n_main:],
            r_share[n_main:],
            lay,
            is_rank0,
            x_share=None if x_share is None else x_share[n_main:],
            g_col_offset=0,
        )
        if n_full > 0:
            z_out = jnp.concatenate([z_out, zb], axis=0)
            r_out = jnp.concatenate([r_out, relu_b], axis=0)
        else:
            z_out, r_out = zb, relu_b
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
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE), jnp.zeros((0,), dtype=DATATYPE)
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


def _cdf_multi_output_core(
    c_stack,
    e_stack,
    g_concat_share,
    lay: Layout,
    is_rank0: bool,
    col_offset: int = 0,
):
    m_len = len(lay.monos)
    return jnp.stack(
        [
            _cdf_output_share_core(
                c_stack[t],
                e_stack[t],
                g_concat_share,
                lay,
                is_rank0,
                col_offset=col_offset + t * m_len,
            )
            for t in range(c_stack.shape[0])
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "col_offset"))
def _cdf_multi_output_block(
    c_stack,
    e_stack,
    g_concat_share,
    lay: Layout,
    is_rank0: bool,
    col_offset: int = 0,
):
    return _cdf_multi_output_core(
        c_stack, e_stack, g_concat_share, lay, is_rank0, col_offset
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "col_offset", "chunk_size")
)
def _cdf_multi_output_chunked(
    c_stack,
    e_stack,
    g_concat_share,
    lay: Layout,
    is_rank0: bool,
    col_offset: int,
    chunk_size: int,
):
    k_thresh, n = c_stack.shape
    m_len = len(lay.monos)
    total_w = k_thresh * m_len
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    if n_full > 0:
        e_main = (
            e_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size))
            .swapaxes(0, 1)
            if e_stack.ndim == 2
            else e_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size, -1))
            .swapaxes(0, 1)
        )
        gb_in = (
            g_concat_share[col_offset : col_offset + total_w, :n_main]
            .reshape((total_w, n_full, chunk_size))
            .swapaxes(0, 1)
        )
        xs = (
            c_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size))
            .swapaxes(0, 1),
            e_main,
            gb_in,
        )

        def step(_carry, item):
            cb, eb, gb = item
            return None, _cdf_multi_output_core(
                cb, eb, gb, lay, is_rank0, col_offset=0
            )

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.swapaxes(0, 1).reshape((k_thresh, n_main))
    else:
        out = jnp.zeros((k_thresh, 0), dtype=DATATYPE)
    if tail > 0:
        res = _cdf_multi_output_core(
            c_stack[:, n_main:],
            e_stack[:, n_main:],
            g_concat_share[col_offset : col_offset + total_w, n_main:],
            lay,
            is_rank0,
            col_offset=0,
        )
        out = jnp.concatenate([out, res], axis=1) if n_full > 0 else res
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
        return jnp.zeros((0, g_concat_share.shape[1]), dtype=DATATYPE)
    n = c_list[0].shape[0]
    if n == 0:
        return jnp.zeros((len(c_list), 0), dtype=DATATYPE)
    c_stack = jnp.stack(c_list, axis=0)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or n <= chunk_size:
        return _cdf_multi_output_block(
            c_stack,
            e_stack,
            g_concat_share,
            lay,
            is_rank0,
            col_offset=col_offset,
        )
    return _cdf_multi_output_chunked(
        c_stack,
        e_stack,
        g_concat_share,
        lay,
        is_rank0,
        col_offset,
        chunk_size,
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "col_offset", "chunk_size")
)
def _cdf_multi_output_from_offsets_jit(
    c,
    offsets_i64,
    e_stack,
    g_concat_share,
    lay: Layout,
    is_rank0: bool,
    col_offset: int,
    chunk_size: int,
):
    """Fused Round-2 multi-threshold eval computing `c - offsets` in-kernel."""
    k_thresh = offsets_i64.shape[0]
    n = c.shape[0]
    m_len = len(lay.monos)
    total_w = k_thresh * m_len
    g_sub = g_concat_share[col_offset : col_offset + total_w]
    if chunk_size <= 0 or n <= chunk_size:
        c_stack = c[None, :] - offsets_i64[:, None]
        return _cdf_multi_output_core(
            c_stack, e_stack, g_sub, lay, is_rank0, col_offset=0
        )
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    e_main = (
        e_stack[:, :n_main]
        .reshape((k_thresh, n_full, chunk_size))
        .swapaxes(0, 1)
        if e_stack.ndim == 2
        else e_stack[:, :n_main]
        .reshape((k_thresh, n_full, chunk_size, -1))
        .swapaxes(0, 1)
    )
    xs = (
        c[:n_main].reshape((n_full, chunk_size)),
        e_main,
        g_sub[:, :n_main].reshape((total_w, n_full, chunk_size)).swapaxes(0, 1),
    )

    def step(_carry, item):
        cb, eb, gb = item
        c_st = cb[None, :] - offsets_i64[:, None]
        return None, _cdf_multi_output_core(
            c_st, eb, gb, lay, is_rank0, col_offset=0
        )

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.swapaxes(0, 1).reshape((k_thresh, n_main))
    if tail > 0:
        c_st_t = c[n_main:][None, :] - offsets_i64[:, None]
        res = _cdf_multi_output_core(
            c_st_t, e_stack[:, n_main:], g_sub[:, n_main:], lay, is_rank0, 0
        )
        out = jnp.concatenate([out, res], axis=1)
    return out


def cdf_multi_output_shares_from_offsets(
    c,
    offsets_i64,
    e_stack,
    g_concat_share,
    lay: Layout,
    is_rank0: bool,
    col_offset: int = 0,
):
    """Evaluate 2-round arithmetic shares for K thresholds without eager c-t."""
    if offsets_i64.shape[0] == 0 or c.shape[0] == 0:
        return jnp.zeros((offsets_i64.shape[0], c.shape[0]), dtype=DATATYPE)
    return _cdf_multi_output_from_offsets_jit(
        c,
        offsets_i64,
        e_stack,
        g_concat_share,
        lay,
        is_rank0,
        col_offset,
        _step_eval_chunk(),
    )


def _cdf_ltz_abs_lt_output_core(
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
    """Unjitted Round-2 core for `(ltz, check[, neg_part])` on SoA."""
    m_len = len(lay.monos)
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)

    z1 = _cdf_output_share_core(
        c - w_i64,
        e_3[1],
        blk_rest_share,
        lay,
        is_rank0,
        col_offset=col_offset + m_len,
    )
    z2 = _cdf_output_share_core(
        c + w_m1,
        e_3[2],
        blk_rest_share,
        lay,
        is_rank0,
        col_offset=col_offset + 2 * m_len,
    )
    check = z1 - z2

    if with_neg:
        g0 = blk_rest_share[col_offset : col_offset + m_len]
        h0 = blk_rest_share[col_offset + 3 * m_len : col_offset + 4 * m_len]
        e_adj = _adjust_cdf_e(c, e_3[0], lay)
        a0, zp_rest = _horner_dot_adjoint(e_adj, g0, lay, zero_col0=True)
        _, zh_rest = _horner_dot_adjoint(e_adj, h0, lay, zero_col0=True)
        c0 = jnp.int64(1) - jnp.int64(2) * a0
        zp = c0 * g0[0] + zp_rest
        zh = c0 * h0[0] + zh_rest
        c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
        p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        z0 = (jnp.int64(1) - jnp.int64(2) * p) * zp
        if is_rank0:
            z0 = z0 + p + (jnp.int64(1) - jnp.int64(2) * p) * a0
        cross = a0 * r_share + zh
        rz = p * r_share + (jnp.int64(1) - jnp.int64(2) * p) * cross
        neg_part = c * z0 - rz
        return z0, check, neg_part

    z0 = _cdf_output_share_core(
        c, e_3[0], blk_rest_share, lay, is_rank0, col_offset=col_offset
    )
    return z0, check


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
    return _cdf_ltz_abs_lt_output_core(
        c,
        w_int,
        e_3,
        blk_rest_share,
        r_share,
        lay,
        is_rank0,
        with_neg,
        col_offset,
    )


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
    n_main = n_full * chunk_size
    n_out = 3 if with_neg else 2
    if n_full > 0:
        e_main = (
            e_3[:, :n_main].reshape((3, n_full, chunk_size)).swapaxes(0, 1)
            if e_3.ndim == 2
            else e_3[:, :n_main]
            .reshape((3, n_full, chunk_size, -1))
            .swapaxes(0, 1)
        )
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            e_main,
            blk_rest_share[col_offset : col_offset + cols_needed, :n_main]
            .reshape((cols_needed, n_full, chunk_size))
            .swapaxes(0, 1),
            r_share[:n_main].reshape((n_full, chunk_size)),
        )

        def step(_carry, item):
            cb, eb, bb, rb = item
            return None, _cdf_ltz_abs_lt_output_core(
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

        _, ys = jax.lax.scan(step, None, xs)
        out = tuple(y.reshape((n_main,)) for y in ys)
    else:
        out = tuple(jnp.zeros((0,), dtype=DATATYPE) for _ in range(n_out))
    if tail > 0:
        res = _cdf_ltz_abs_lt_output_core(
            c[n_main:],
            w_int,
            e_3[:, n_main:],
            blk_rest_share[col_offset : col_offset + cols_needed, n_main:],
            r_share[n_main:],
            lay,
            is_rank0,
            with_neg=with_neg,
            col_offset=0,
        )
        out = (
            tuple(
                jnp.concatenate([a, b], axis=0)
                for a, b in zip(out, res, strict=True)
            )
            if n_full > 0
            else res
        )
    return out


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
    if c.shape[0] == 0:
        z = jnp.zeros((0,), dtype=DATATYPE)
        return (z, z, z) if with_neg else (z, z)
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

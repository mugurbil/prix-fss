#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Weighted chunk-sum 2-round Step kernels over Z_{2^64} (Pi^sum).

Combines monotonic step tables over Z_{2^{L_max}} (packed into L_max
64-entry uint64 bit-planes in SoA `(n_blocks, l_max, n)` layout) with
radix-weighted contiguous block sums (Z_{2^{L_k}}) and omitted-zero folded
threshold LUTs over Z_{2^64}. All tensors place element axis `n` last (SoA)
for TPU 128-lane tiling, GPU coalescing, and XLA:CPU SIMD.
"""

from dataclasses import dataclass
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from prix.communicator.bits import _pack_mod_soa_block
from prix.step.kernels import DATATYPE
from prix.step.kernels import _ars_finish_core
from prix.step.kernels import _extract_chunk_u32
from prix.step.kernels import _step_eval_chunk
from prix.step.kernels import ars_finish
from prix.step.kernels import mode_k_and_neg

__all__ = [
    "SumLayout",
    "add_planes_mod2l_jax",
    "add_planes_mod2l_np",
    "arith_words",
    "ars_finish",
    "balanced_sum_layout",
    "block_width",
    "dealer_material",
    "dealer_material_parts",
    "fixed_sum_layout",
    "half_add_plane0_mod2l_jax",
    "pack_rho_jax",
    "preproc_bits",
    "resolve_sum_layout",
    "sub_planes_mod2l_jax",
    "sub_planes_mod2l_np",
    "sum_ars_output_share",
    "sum_ltz_abs_lt_masked_sums",
    "sum_ltz_abs_lt_masked_sums_wire",
    "sum_ltz_abs_lt_output_shares",
    "sum_masked_sums",
    "sum_masked_sums_wire",
    "sum_multi_masked_sums",
    "sum_multi_masked_sums_wire",
    "sum_multi_output_shares",
    "sum_multi_output_shares_from_offsets",
    "sum_output_share",
    "sum_relu_output_shares",
    "unpack_rho_jax",
    "unpack_rho_np",
]


@dataclass(frozen=True)
class SumLayout:
    """Layout parameters for weighted chunk-sum Step protocols."""

    kind: str
    nbits: int
    span: int
    chunks: tuple[int, ...]
    blocks: tuple[int, ...]
    u_ks: tuple[int, ...]
    a_ks: tuple[int, ...]
    b_ks: tuple[int, ...]
    theta_ks: tuple[int, ...]
    l_ks: tuple[int, ...]
    d_ks: tuple[int, ...]
    l_max: int
    r2_bits: int
    rho_words: int
    rho_slots: tuple[tuple[int, int, int], ...]
    chunk_shifts: tuple[int, ...]
    chunk_offsets: tuple[int, ...]
    total_entries: int
    n_blocks: int
    cdf_words: int
    lut_words: int


def _sum_block_params(blocks: tuple[int, ...], kind: str):
    """Return per-block parameters ``(u_k, a_k, b_k, theta_k, l_k, d_k)``."""
    c_chunks = sum(blocks)
    if kind == "eqz":
        if blocks != (c_chunks,):
            raise ValueError(f"eqz expects single block, got {blocks!r}")
        l0 = math.ceil(math.log2(c_chunks + 1))
        return ((0, 0, c_chunks - 1, c_chunks, l0, 1),)
    out = []
    u_k = 0
    for tk in blocks:
        b_k = c_chunks - 1 - u_k
        a_k = b_k - tk + 1
        lk = tk - 1 + math.ceil(math.log2(u_k + 2))
        theta_k = (1 << (tk - 1)) * (u_k + 1)
        dk = (1 << lk) - theta_k
        out.append((u_k, a_k, b_k, theta_k, lk, dk))
        u_k += tk
    return tuple(out)


def _pack_rho_slots(
    l_ks: tuple[int, ...],
) -> tuple[int, tuple[tuple[int, int, int], ...]]:
    """Pack per-block ``rho_k`` masks into 64-bit words without straddling."""
    slots = []
    w_idx = 0
    bit_off = 0
    for lk in l_ks:
        if lk < 1 or lk > 63:
            raise ValueError(f"Invalid block bitwidth L_k={lk}")
        if bit_off + lk > 64:
            w_idx += 1
            bit_off = 0
        slots.append((w_idx, bit_off, lk))
        bit_off += lk
    rho_words = w_idx + 1 if l_ks else 0
    return rho_words, tuple(slots)


def _make_sum_layout(
    kind: str, nbits: int, chunks: tuple[int, ...], blocks: tuple[int, ...]
) -> SumLayout:
    """Construct validated `SumLayout` for `(kind, nbits, chunks, blocks)`."""
    if kind not in ("ltz", "eqz", "ars"):
        raise ValueError(f"Unsupported sum step kind: {kind!r}")
    span = nbits - 1 if kind == "ltz" else nbits
    if span < 1 or nbits > 64:
        raise ValueError(f"Unsupported bitwidth nbits={nbits} for {kind!r}")
    if any(w < 1 or w > 24 for w in chunks) or sum(chunks) != span:
        raise ValueError(
            f"Chunks {chunks!r} must be in [1, 24] and sum to span={span}"
        )
    c_chunks = len(chunks)
    if sum(blocks) != c_chunks or any(t < 1 for t in blocks):
        raise ValueError(f"Blocks {blocks!r} must partition {c_chunks} chunks")

    bparams = _sum_block_params(blocks, kind)
    u_ks = tuple(bp[0] for bp in bparams)
    a_ks = tuple(bp[1] for bp in bparams)
    b_ks = tuple(bp[2] for bp in bparams)
    theta_ks = tuple(bp[3] for bp in bparams)
    l_ks = tuple(bp[4] for bp in bparams)
    d_ks = tuple(bp[5] for bp in bparams)
    l_max = max(l_ks)
    r2_bits = sum(l_ks)
    rho_words, rho_slots = _pack_rho_slots(l_ks)

    shifts = []
    offsets = []
    bit_pos = 0
    off = 0
    for w in chunks:
        shifts.append(bit_pos)
        offsets.append(off)
        off += 1 if w == 1 else (1 << w)
        bit_pos += w

    total_entries = off
    n_blocks = (total_entries + 63) // 64
    cdf_words = n_blocks * l_max
    lut_words = sum((1 << lk) - 1 for lk in l_ks)

    return SumLayout(
        kind=kind,
        nbits=nbits,
        span=span,
        chunks=tuple(chunks),
        blocks=tuple(blocks),
        u_ks=u_ks,
        a_ks=a_ks,
        b_ks=b_ks,
        theta_ks=theta_ks,
        l_ks=l_ks,
        d_ks=d_ks,
        l_max=l_max,
        r2_bits=r2_bits,
        rho_words=rho_words,
        rho_slots=rho_slots,
        chunk_shifts=tuple(shifts),
        chunk_offsets=tuple(offsets),
        total_entries=total_entries,
        n_blocks=n_blocks,
        cdf_words=cdf_words,
        lut_words=lut_words,
    )


def _best_blocks_for_chunks(
    chunks: tuple[int, ...], kind: str
) -> tuple[tuple[int, ...], int, int, int, int]:
    """Find minimum-storage block partition for fixed chunk widths."""
    c_chunks = len(chunks)
    total_entries = sum(1 if w == 1 else (1 << w) for w in chunks)
    n_blocks = (total_entries + 63) // 64
    if kind == "eqz":
        l0 = math.ceil(math.log2(c_chunks + 1))
        cdf_w = n_blocks * l0
        lut_w = (1 << l0) - 1
        stor_bits = (1 + cdf_w + lut_w) * 64 + l0
        return (c_chunks,), l0, cdf_w, lut_w, stor_bits

    best = None
    best_key = None
    for l_cap in range(1, c_chunks + 2):
        dp: dict[int, tuple[int, tuple[int, ...]]] = {0: (0, ())}
        for u in range(c_chunks):
            if u not in dp:
                continue
            cost_u, tu = dp[u]
            base_l = math.ceil(math.log2(u + 2))
            for tk in range(1, c_chunks - u + 1):
                lk = tk - 1 + base_l
                if lk > l_cap:
                    continue
                c_step = lk + ((1 << lk) - 1) * 64
                nu = u + tk
                cand = (cost_u + c_step, tu + (tk,))
                if nu not in dp or cand < dp[nu]:
                    dp[nu] = cand
        if c_chunks not in dp:
            continue
        _, blocks = dp[c_chunks]
        bparams = _sum_block_params(blocks, kind)
        l_ks = [bp[4] for bp in bparams]
        l_max = max(l_ks)
        cdf_w = n_blocks * l_max
        lut_w = sum((1 << lk) - 1 for lk in l_ks)
        r2_bits = sum(l_ks)
        base_words = 2 if kind == "ltz" else 3
        stor_bits = (base_words + cdf_w + lut_w) * 64 + r2_bits
        key = (stor_bits, r2_bits, c_chunks, len(blocks))
        if best_key is None or key < best_key:
            best_key = key
            best = (blocks, l_max, cdf_w, lut_w, stor_bits)
    assert best is not None
    return best


@functools.cache
def balanced_sum_layout(nbits: int, kind: str = "ltz") -> SumLayout:
    """Return DP-optimal balanced chunk/block layout for `(nbits, kind)`."""
    if kind not in ("ltz", "eqz", "ars"):
        raise ValueError(f"Unsupported sum step kind: {kind!r}")
    span = nbits - 1 if kind == "ltz" else nbits
    if span < 1 or nbits > 64:
        raise ValueError(f"Unsupported bitwidth nbits={nbits} for {kind!r}")

    best_chunks = None
    best_blocks = None
    best_key = None
    max_c = min(span, 24)
    for c_chunks in range(1, max_c + 1):
        w_lo, rem = divmod(span, c_chunks)
        chunks = (w_lo,) * (c_chunks - rem) + (w_lo + 1,) * rem
        blocks, l_max, _cdf_w, _lut_w, stor_bits = _best_blocks_for_chunks(
            chunks, kind
        )
        r2_bits = (
            l_max
            if kind == "eqz"
            else sum(bp[4] for bp in _sum_block_params(blocks, kind))
        )
        key = (stor_bits, r2_bits, c_chunks, len(blocks))
        if best_key is None or key < best_key:
            best_key = key
            best_chunks = chunks
            best_blocks = blocks
    assert best_chunks is not None and best_blocks is not None
    return _make_sum_layout(kind, nbits, best_chunks, best_blocks)


@functools.cache
def fixed_sum_layout(
    nbits: int, chunk_bits: int, kind: str = "ltz"
) -> SumLayout:
    """Return fixed-chunk layout for ``(nbits, chunk_bits, kind)``."""
    if kind not in ("ltz", "eqz", "ars"):
        raise ValueError(f"Unsupported sum step kind: {kind!r}")
    span = nbits - 1 if kind == "ltz" else nbits
    if span < 1 or nbits > 64:
        raise ValueError(f"Unsupported bitwidth nbits={nbits} for {kind!r}")
    if chunk_bits < 1 or chunk_bits > 24:
        raise ValueError(f"chunk_bits must be in [1, 24], got {chunk_bits}")
    n_full, rem = divmod(span, chunk_bits)
    chunks = (chunk_bits,) * n_full + ((rem,) if rem else ())
    blocks, _, _, _, _ = _best_blocks_for_chunks(chunks, kind)
    return _make_sum_layout(kind, nbits, chunks, blocks)


@functools.cache
def resolve_sum_layout(
    nbits: int, chunk_bits: int = 0, kind: str = "ltz"
) -> SumLayout:
    """Resolve optimal balanced or fixed-width `SumLayout`."""
    if chunk_bits == 0:
        return balanced_sum_layout(nbits, kind=kind)
    return fixed_sum_layout(nbits, chunk_bits, kind=kind)


def arith_words(lay: SumLayout, mode: str) -> int:
    """Number of Z_{2^64} arithmetic words in `blk` after `cdf_words`."""
    k_masks, with_neg = mode_k_and_neg(mode)
    if lay.kind == "ltz":
        if str(mode) == "ars":
            raise ValueError("kind='ltz' cannot use mode='ars'")
        extra = (1 + lay.lut_words) if with_neg else 0
        return 1 + k_masks * lay.lut_words + extra
    if lay.kind == "eqz":
        if with_neg or str(mode) == "ars":
            raise ValueError(f"Mode {mode!r} incompatible with kind='eqz'")
        return k_masks * lay.lut_words
    if str(mode) != "ars":
        raise ValueError(f"kind='ars' only supports mode='ars', got {mode!r}")
    return lay.lut_words + 2


def block_width(lay: SumLayout, mode: str) -> int:
    """Total 64-bit rows per element in SoA `blk` `(width, n)`."""
    return lay.cdf_words + arith_words(lay, mode)


def preproc_bits(lay: SumLayout, n: int, mode: str) -> int:
    """Dealer/storage preprocessing bits per party for `n` elements."""
    k_masks, _ = mode_k_and_neg(mode)
    return int(n) * (64 * (1 + block_width(lay, mode)) + k_masks * lay.r2_bits)


# ------------------------------------------------------------------------------
# Bit-plane arithmetic on SoA `(..., l_max, n)` arrays (element axis last)
# ------------------------------------------------------------------------------


def add_planes_mod2l_jax(a_u64, b_u64, l_max: int):
    """Bit-parallel ``(a + b) mod 2^{l_max}`` across `(..., l_max, n)`."""
    if l_max == 1:
        return (a_u64 ^ b_u64)[..., :1, :]
    carry = jnp.zeros_like(a_u64[..., 0, :])
    out = []
    for p in range(l_max):
        ap = a_u64[..., p, :]
        bp = b_u64[..., p, :]
        out.append(ap ^ bp ^ carry)
        if p + 1 < l_max:
            carry = (ap & bp) | ((ap | bp) & carry)
    return jnp.stack(out, axis=-2)


def half_add_plane0_mod2l_jax(a_u64, plane0_u64, l_max: int):
    """Bit-parallel ``(a + plane0) mod 2^{l_max}`` on `(..., l_max, n)`."""
    if l_max == 1:
        return (a_u64[..., 0, :] ^ plane0_u64)[..., None, :]
    out = [a_u64[..., 0, :] ^ plane0_u64]
    carry = a_u64[..., 0, :] & plane0_u64
    for p in range(1, l_max):
        ap = a_u64[..., p, :]
        out.append(ap ^ carry)
        if p + 1 < l_max:
            carry = ap & carry
    return jnp.stack(out, axis=-2)


def sub_planes_mod2l_jax(a_u64, b_u64, l_max: int):
    """Bit-parallel ``(a - b) mod 2^{l_max}`` across `(..., l_max, n)`."""
    if l_max == 1:
        return (a_u64 ^ b_u64)[..., :1, :]
    borrow = jnp.zeros_like(a_u64[..., 0, :])
    out = []
    for p in range(l_max):
        ap = a_u64[..., p, :]
        bp = b_u64[..., p, :]
        out.append(ap ^ bp ^ borrow)
        if p + 1 < l_max:
            borrow = (~ap & (bp | borrow)) | (bp & borrow)
    return jnp.stack(out, axis=-2)


def add_planes_mod2l_np(a_u64, b_u64, l_max: int):
    """NumPy bit-parallel ``(a + b) mod 2^{l_max}`` on `(..., l_max, n)`."""
    if l_max == 1:
        return (a_u64 ^ b_u64)[..., :1, :]
    out = np.empty_like(a_u64)
    carry = np.zeros(a_u64.shape[:-2] + (a_u64.shape[-1],), dtype=np.uint64)
    for p in range(l_max):
        ap = a_u64[..., p, :]
        bp = b_u64[..., p, :]
        out[..., p, :] = ap ^ bp ^ carry
        if p + 1 < l_max:
            carry = (ap & bp) | ((ap | bp) & carry)
    return out


def sub_planes_mod2l_np(a_u64, b_u64, l_max: int):
    """NumPy bit-parallel ``(a - b) mod 2^{l_max}`` on `(..., l_max, n)`."""
    if l_max == 1:
        return (a_u64 ^ b_u64)[..., :1, :]
    out = np.empty_like(a_u64)
    borrow = np.zeros(a_u64.shape[:-2] + (a_u64.shape[-1],), dtype=np.uint64)
    for p in range(l_max):
        ap = a_u64[..., p, :]
        bp = b_u64[..., p, :]
        out[..., p, :] = ap ^ bp ^ borrow
        if p + 1 < l_max:
            borrow = (~ap & (bp | borrow)) | (bp & borrow)
    return out


# ------------------------------------------------------------------------------
# SoA rho packing/unpacking: `(..., rho_words, n)` <-> `(..., len(l_ks), n)`
# ------------------------------------------------------------------------------


def unpack_rho_jax(rho_i64, lay: SumLayout):
    """Unpack SoA `(..., rho_words, n)` words into `(..., len(l_ks), n)` u64."""
    rho_u = jax.lax.bitcast_convert_type(rho_i64, jnp.uint64)
    rows = []
    for w_idx, bit_off, lk in lay.rho_slots:
        mask = jnp.uint64((1 << lk) - 1)
        rows.append((rho_u[..., w_idx, :] >> jnp.uint64(bit_off)) & mask)
    return jnp.stack(rows, axis=-2)


def unpack_rho_np(rho_i64, lay: SumLayout):
    """NumPy unpack of SoA `(..., rho_words, n)` into `(..., len(l_ks), n)`."""
    rho_u = np.asarray(rho_i64, dtype=np.int64).view(np.uint64)
    rows = []
    for w_idx, bit_off, lk in lay.rho_slots:
        mask = np.uint64((1 << lk) - 1)
        rows.append((rho_u[..., w_idx, :] >> np.uint64(bit_off)) & mask)
    return np.stack(rows, axis=-2)


def pack_rho_jax(slots_u64, lay: SumLayout):
    """Pack SoA `(..., len(l_ks), n)` slots into `(..., rho_words, n)` i64."""
    lead_and_n = slots_u64.shape[:-2] + (slots_u64.shape[-1],)
    out_words = [
        jnp.zeros(lead_and_n, dtype=jnp.uint64) for _ in range(lay.rho_words)
    ]
    for k, (w_idx, bit_off, lk) in enumerate(lay.rho_slots):
        mask = jnp.uint64((1 << lk) - 1)
        part = (slots_u64[..., k, :] & mask) << jnp.uint64(bit_off)
        out_words[w_idx] = out_words[w_idx] | part
    stacked = jnp.stack(out_words, axis=-2)
    return jax.lax.bitcast_convert_type(stacked, DATATYPE)


# ------------------------------------------------------------------------------
# Dealer material generation (SoA `(width, n)`)
# ------------------------------------------------------------------------------


def _build_lut_rows(rho_k_u64, lk: int, theta_k: int, is_eq: bool, scale=None):
    """Build omitted-zero LUT rows SoA `(2^{lk} - 1, n)` in Z_{2^64}."""
    mk = 1 << lk
    z = jnp.arange(1, mk, dtype=jnp.uint64)[:, None]
    diff = (z - rho_k_u64[None, :]) & jnp.uint64(mk - 1)
    cond = (
        (diff == jnp.uint64(theta_k))
        if is_eq
        else (diff >= jnp.uint64(theta_k))
    )
    tbl = cond.astype(DATATYPE)
    if scale is not None:
        tbl = tbl * scale[None, :]
    return tbl


def _build_plane0_words(r_u, lay: SumLayout):
    """Build packed CDF plane-0 bitmasks SoA `(n_blocks, n)` word-by-word."""
    n = r_u.shape[0]
    words = [jnp.zeros((n,), dtype=jnp.uint64) for _ in range(lay.n_blocks)]
    for h, w in enumerate(lay.chunks):
        r_h = (r_u >> jnp.uint64(lay.chunk_shifts[h])) & jnp.uint64(
            (1 << w) - 1
        )
        off = lay.chunk_offsets[h]
        if w == 1:
            blk = off >> 6
            bo = off & 63
            words[blk] = words[blk] | (r_h << jnp.uint64(bo))
            continue
        sz = 1 << w
        n_w = max(1, sz // 64)
        if lay.kind == "eqz":
            if n_w == 1:
                chunk_words = [jnp.uint64(1) << r_h]
            else:
                target_w = r_h >> jnp.uint64(6)
                bit_in_w = jnp.uint64(1) << (r_h & jnp.uint64(63))
                chunk_words = [
                    jnp.where(
                        target_w == jnp.uint64(j), bit_in_w, jnp.uint64(0)
                    )
                    for j in range(n_w)
                ]
        else:
            if n_w == 1:
                chunk_words = [(jnp.uint64(1) << r_h) - jnp.uint64(1)]
            else:
                chunk_words = []
                for j in range(n_w):
                    lo = jnp.uint64(j * 64)
                    diff = jnp.clip(
                        jnp.where(r_h >= lo, r_h - lo, jnp.uint64(0)),
                        0,
                        64,
                    )
                    chunk_words.append(
                        jnp.where(
                            diff == jnp.uint64(64),
                            jnp.uint64(0xFFFFFFFFFFFFFFFF),
                            (jnp.uint64(1) << (diff & jnp.uint64(63)))
                            - jnp.uint64(1),
                        )
                    )
        bits_per_word = min(sz, 64)
        for j, cw in enumerate(chunk_words):
            pos = off + j * 64
            blk = pos >> 6
            bo = pos & 63
            if bo == 0:
                words[blk] = words[blk] | cw
            else:
                words[blk] = words[blk] | (cw << jnp.uint64(bo))
                if bo + bits_per_word > 64:
                    words[blk + 1] = words[blk + 1] | (
                        cw >> jnp.uint64(64 - bo)
                    )
    return jnp.stack(words, axis=0)


def _dealer_arith_rows(r, r_u, rho, lay: SumLayout, mode: str):
    """Build Z_{2^64} arithmetic rows SoA `(arith_words, n)` after cdf."""
    k_masks, with_neg = mode_k_and_neg(mode)
    rho_slots = unpack_rho_jax(rho, lay)  # (k_masks, len(l_ks), n)
    rows = []
    if lay.kind == "ltz":
        q = ((r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        sign_q = 1 - 2 * q
        rows.append(q[None, :])
        tau_0 = None
        for t in range(k_masks):
            t_rows = []
            for k, (lk, theta_k) in enumerate(
                zip(lay.l_ks, lay.theta_ks, strict=True)
            ):
                t_rows.append(
                    _build_lut_rows(
                        rho_slots[t, k], lk, theta_k, False, scale=sign_q
                    )
                )
            tau_t = jnp.concatenate(t_rows, axis=0)
            if t == 0:
                tau_0 = tau_t
            rows.append(tau_t)
        if with_neg:
            rows.append((r * q)[None, :])
            rows.append(tau_0 * r[None, :])
    elif lay.kind == "eqz":
        for t in range(k_masks):
            rows.append(
                _build_lut_rows(
                    rho_slots[t, 0], lay.l_ks[0], lay.theta_ks[0], True
                )
            )
    else:
        for k, (lk, theta_k) in enumerate(
            zip(lay.l_ks, lay.theta_ks, strict=True)
        ):
            rows.append(_build_lut_rows(rho_slots[0, k], lk, theta_k, False))
        r_hi = (
            jnp.zeros_like(r)
            if lay.span == 64
            else (r_u >> jnp.uint64(lay.span)).astype(DATATYPE)
        )
        r_msb = (r_u >> jnp.uint64(63)).astype(DATATYPE)
        rows.append(r_hi[None, :])
        rows.append(r_msb[None, :])
    return jnp.concatenate(rows, axis=0)


@functools.partial(jax.jit, static_argnames=("lay", "mode"))
def dealer_material_parts(r, rho, lay: SumLayout, mode: str = "cmp"):
    """Compute SoA `(plane0_u64: (n_blocks, n), arith_i64: (arith_w, n))`."""
    arith_words(lay, mode)
    n = r.shape[0]
    if n == 0:
        return (
            jnp.zeros((lay.n_blocks, 0), dtype=jnp.uint64),
            jnp.zeros((arith_words(lay, mode), 0), dtype=DATATYPE),
        )
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    plane0 = _build_plane0_words(r_u, lay)
    arith = _dealer_arith_rows(r, r_u, rho, lay, mode)
    return plane0, arith


@functools.partial(jax.jit, static_argnames=("lay", "mode"))
def dealer_material(r, rho, lay: SumLayout, mode: str = "cmp"):
    """Compute cleartext SoA dealer table `blk` of shape `(block_width, n)`."""
    arith_words(lay, mode)
    n = r.shape[0]
    if n == 0:
        return jnp.zeros((block_width(lay, mode), 0), dtype=DATATYPE)

    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    plane0 = _build_plane0_words(r_u, lay)
    cdf_planes = (
        jnp.zeros((lay.n_blocks, lay.l_max, n), dtype=jnp.uint64)
        .at[:, 0, :]
        .set(plane0)
    )
    cdf_rows = jax.lax.bitcast_convert_type(
        cdf_planes.reshape(lay.cdf_words, n), DATATYPE
    )
    arith_rows = _dealer_arith_rows(r, r_u, rho, lay, mode)
    return jnp.concatenate([cdf_rows, arith_rows], axis=0)


# ------------------------------------------------------------------------------
# Round-1 masked block sums (native 32-bit, carry-shifted prev, SoA `(M, n)`)
# ------------------------------------------------------------------------------


def _cdf_planes_to_u32(cdf_planes_u64, lay: SumLayout):
    """Split `(n_blocks, l_max, n)` u64 into `(2 * n_blocks, l_max, n)` u32."""
    n = cdf_planes_u64.shape[2]
    lo = cdf_planes_u64.astype(jnp.uint32)
    hi = (cdf_planes_u64 >> jnp.uint64(32)).astype(jnp.uint32)
    return jnp.stack([lo, hi], axis=1).reshape(2 * lay.n_blocks, lay.l_max, n)


def _select_plane_u32(span_list, rel_idx, n_span: int):
    """Select `(l_max, n)` uint32 words for `rel_idx in [0, n_span)`."""
    if n_span == 1:
        return span_list[0]
    if n_span == 2:
        return jnp.where(
            (rel_idx & jnp.int32(1))[None, :] != 0, span_list[1], span_list[0]
        )
    if n_span <= 4:
        b0 = (rel_idx & jnp.int32(1))[None, :] != 0
        b1 = (rel_idx & jnp.int32(2))[None, :] != 0
        s0 = span_list[0]
        s1 = span_list[1]
        s2 = span_list[2]
        s3 = span_list[n_span - 1]
        lo = jnp.where(b0, s1, s0)
        hi = jnp.where(b0, s3, s2)
        return jnp.where(b1, hi, lo)
    if n_span <= 8:
        b0 = (rel_idx & jnp.int32(1))[None, :] != 0
        b1 = (rel_idx & jnp.int32(2))[None, :] != 0
        b2 = (rel_idx & jnp.int32(4))[None, :] != 0
        s = [span_list[min(j, n_span - 1)] for j in range(8)]
        p0 = jnp.where(b0, s[1], s[0])
        p1 = jnp.where(b0, s[3], s[2])
        p2 = jnp.where(b0, s[5], s[4])
        p3 = jnp.where(b0, s[7], s[6])
        lo = jnp.where(b1, p1, p0)
        hi = jnp.where(b1, p3, p2)
        return jnp.where(b2, hi, lo)
    return jnp.take_along_axis(span_list, rel_idx[None, None, :], axis=0)[0]


def _extract_plane_val_u32(words_u32, bit_off_u32, l_max: int):
    """Extract `l_max`-bit unsigned value `(n,)` from `(l_max, n)` u32."""
    val = (words_u32[0] >> bit_off_u32) & jnp.uint32(1)
    for p in range(1, l_max):
        bit_p = (words_u32[p] >> bit_off_u32) & jnp.uint32(1)
        val = val | (bit_p << jnp.uint32(p))
    return val


def _sum_masked_sums_from_planes_u32(
    c, planes_u32, rho_2d, lay: SumLayout, is_rank0: bool
):
    """Compute Round-1 masked block sums SoA `(M, n)` uint32 from u32 planes."""
    n = c.shape[0]
    rho_slots = unpack_rho_jax(rho_2d, lay).astype(jnp.uint32)  # (M, n)
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    c_lo = c_u.astype(jnp.uint32)
    c_hi = (c_u >> jnp.uint64(32)).astype(jnp.uint32)
    c_chunks = [
        _extract_chunk_u32(c_lo, c_hi, lay.chunk_shifts[h], w)
        for h, w in enumerate(lay.chunks)
    ]
    c_chunks_n = len(lay.chunks)
    r0 = jnp.uint32(1 if is_rank0 else 0)
    l_max = lay.l_max

    if lay.kind == "eqz":
        mask_0 = jnp.uint32((1 << lay.l_ks[0]) - 1)
        w0 = jnp.zeros((n,), dtype=jnp.uint32)
        for h, w in enumerate(lay.chunks):
            off = lay.chunk_offsets[h]
            if w == 1:
                v = _extract_plane_val_u32(
                    planes_u32[off >> 5], jnp.uint32(off & 31), l_max
                )
                eq_h = jnp.where(c_chunks[h] == jnp.uint32(0), r0 - v, v)
            else:
                b_lo = off >> 5
                b_hi = (off + (1 << w) - 1) >> 5
                n_span = b_hi - b_lo + 1
                idx = jnp.uint32(off) + c_chunks[h]
                rel = (idx >> jnp.uint32(5)).astype(jnp.int32) - jnp.int32(b_lo)
                bo = idx & jnp.uint32(31)
                span_src = (
                    [planes_u32[b] for b in range(b_lo, b_hi + 1)]
                    if n_span <= 8
                    else planes_u32[b_lo : b_hi + 1]
                )
                words = _select_plane_u32(span_src, rel, n_span)
                eq_h = _extract_plane_val_u32(words, bo, l_max)
            w0 = w0 + eq_h
        s0 = (w0 + rho_slots[0]) & mask_0
        return s0[None, :]

    mask_max = jnp.uint32((1 << l_max) - 1)
    lts = []
    eqs = [jnp.zeros((n,), dtype=jnp.uint32)]
    for h, w in enumerate(lay.chunks):
        off = lay.chunk_offsets[h]
        ch = c_chunks[h]
        if w == 1:
            v = _extract_plane_val_u32(
                planes_u32[off >> 5], jnp.uint32(off & 31), l_max
            )
            lt_h = jnp.where(ch == jnp.uint32(0), v, jnp.uint32(0))
            lts.append(lt_h)
            if h >= 1:
                eq_h = jnp.where(ch == jnp.uint32(0), r0 - v, v)
                eqs.append(eq_h & mask_max)
            continue

        b_lo = off >> 5
        b_hi = (off + (1 << w) - 1) >> 5
        n_span = b_hi - b_lo + 1
        idx = jnp.uint32(off) + ch
        rel = (idx >> jnp.uint32(5)).astype(jnp.int32) - jnp.int32(b_lo)
        bo = idx & jnp.uint32(31)
        if n_span <= 8:
            span_list = [planes_u32[b] for b in range(b_lo, b_hi + 1)]
            words = _select_plane_u32(span_list, rel, n_span)
            v = _extract_plane_val_u32(words, bo, l_max)
            lts.append(v)
            if h >= 1:
                prev_list = [span_list[0] << jnp.uint32(1)] + [
                    (span_list[j] << jnp.uint32(1))
                    | (span_list[j - 1] >> jnp.uint32(31))
                    for j in range(1, n_span)
                ]
                prev_words = _select_plane_u32(prev_list, rel, n_span)
                pv = _extract_plane_val_u32(prev_words, bo, l_max)
                eq_h = jnp.where(ch > jnp.uint32(0), pv - v, r0 - v)
                eqs.append(eq_h & mask_max)
        else:
            span_arr = planes_u32[b_lo : b_hi + 1]
            words = _select_plane_u32(span_arr, rel, n_span)
            v = _extract_plane_val_u32(words, bo, l_max)
            lts.append(v)
            if h >= 1:
                prev_ch = jnp.where(
                    ch > jnp.uint32(0), ch - jnp.uint32(1), jnp.uint32(0)
                )
                prev_idx = jnp.uint32(off) + prev_ch
                prev_rel = (prev_idx >> jnp.uint32(5)).astype(
                    jnp.int32
                ) - jnp.int32(b_lo)
                prev_bo = prev_idx & jnp.uint32(31)
                prev_words = _select_plane_u32(span_arr, prev_rel, n_span)
                pv = _extract_plane_val_u32(prev_words, prev_bo, l_max)
                eq_h = jnp.where(ch > jnp.uint32(0), pv - v, r0 - v)
                eqs.append(eq_h & mask_max)

    # Single O(C) reverse suffix sum for external equalities.
    suffix_eq = [None] * c_chunks_n
    acc_eq = jnp.zeros((n,), dtype=jnp.uint32)
    for j in range(c_chunks_n - 1, -1, -1):
        suffix_eq[j] = acc_eq
        if j > 0:
            acc_eq = acc_eq + eqs[j]

    sks = []
    for k, (a_k, b_k, lk) in enumerate(
        zip(lay.a_ks, lay.b_ks, lay.l_ks, strict=True)
    ):
        wk = suffix_eq[b_k] << jnp.uint32(b_k - a_k)
        for m in range(b_k - a_k + 1):
            wk = wk + (lts[a_k + m] << jnp.uint32(m))
        for m in range(1, b_k - a_k + 1):
            wk = wk + (eqs[a_k + m] << jnp.uint32(m - 1))
        mask_k = jnp.uint32((1 << lk) - 1)
        sks.append((wk + rho_slots[k]) & mask_k)

    return jnp.stack(sks, axis=0)


def _sum_masked_sums_core(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool
):
    n = c.shape[0]
    rho_2d = rho_share if rho_share.ndim == 2 else rho_share[0]
    cdf_planes = jax.lax.bitcast_convert_type(
        cdf_share[: lay.cdf_words], jnp.uint64
    ).reshape(lay.n_blocks, lay.l_max, n)
    planes_u32 = _cdf_planes_to_u32(cdf_planes, lay)
    return _sum_masked_sums_from_planes_u32(
        c, planes_u32, rho_2d, lay, is_rank0
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _sum_masked_sums_block(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool
):
    """Compute Round-1 masked block sums SoA `(M, n)` uint32."""
    return _sum_masked_sums_core(c, cdf_share, rho_share, lay, is_rank0)


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _sum_masked_sums_chunked(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool, chunk_size: int
):
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    rho_2d = rho_share if rho_share.ndim == 2 else rho_share[0]
    if n_full > 0:
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            cdf_share[: lay.cdf_words, :n_main]
            .reshape((lay.cdf_words, n_full, chunk_size))
            .swapaxes(0, 1),
            rho_2d[:, :n_main]
            .reshape((lay.rho_words, n_full, chunk_size))
            .swapaxes(0, 1),
        )

        def step(_carry, item):
            cb, tb, rb = item
            return None, _sum_masked_sums_core(cb, tb, rb, lay, is_rank0)

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.swapaxes(0, 1).reshape((m_blocks, n_main))
    else:
        out = jnp.zeros((m_blocks, 0), dtype=jnp.uint32)
    if tail > 0:
        res = _sum_masked_sums_core(
            c[n_main:],
            cdf_share[: lay.cdf_words, n_main:],
            rho_2d[:, n_main:],
            lay,
            is_rank0,
        )
        out = jnp.concatenate([out, res], axis=1) if n_full > 0 else res
    return out


def sum_masked_sums(c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool):
    """Local Round-1 step: SoA `(M, n)` uint32 shares of `(W_k + rho_k)`."""
    if c.shape[0] == 0:
        return jnp.zeros((len(lay.l_ks), 0), dtype=jnp.uint32)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _sum_masked_sums_block(c, cdf_share, rho_share, lay, is_rank0)
    return _sum_masked_sums_chunked(
        c, cdf_share, rho_share, lay, is_rank0, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _sum_masked_sums_wire_jit(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool, chunk_size: int
):
    """Fused Round-1 eval + mod wire packing directly into 1D int64 words."""
    n = c.shape[0]
    rho_2d = rho_share if rho_share.ndim == 2 else rho_share[0]
    if chunk_size <= 0 or n <= chunk_size:
        s_soa = _sum_masked_sums_core(c, cdf_share, rho_2d, lay, is_rank0)
        return _pack_mod_soa_block(s_soa, lay.l_ks)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        c[:n_main].reshape((n_full, chunk_size)),
        cdf_share[: lay.cdf_words, :n_main]
        .reshape((lay.cdf_words, n_full, chunk_size))
        .swapaxes(0, 1),
        rho_2d[:, :n_main]
        .reshape((lay.rho_words, n_full, chunk_size))
        .swapaxes(0, 1),
    )

    def step(_carry, item):
        cb, tb, rb = item
        s_b = _sum_masked_sums_core(cb, tb, rb, lay, is_rank0)
        return None, _pack_mod_soa_block(s_b, lay.l_ks)

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.reshape((-1,))
    if tail > 0:
        s_t = _sum_masked_sums_core(
            c[n_main:],
            cdf_share[: lay.cdf_words, n_main:],
            rho_2d[:, n_main:],
            lay,
            is_rank0,
        )
        out = jnp.concatenate([out, _pack_mod_soa_block(s_t, lay.l_ks)], axis=0)
    return out


def sum_masked_sums_wire(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool
):
    """Fused Round-1 masked sums + wire packing into 1D int64 words."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    return _sum_masked_sums_wire_jit(
        c, cdf_share, rho_share, lay, is_rank0, _step_eval_chunk()
    )


def _sum_multi_masked_sums_core(
    c_stack, cdf_share, rho_multi_share, lay: SumLayout, is_rank0: bool
):
    """Fused Round-1 `(K, M, n)` uint32 shares reading `cdf_share` once."""
    n = c_stack.shape[1]
    k_thresh = c_stack.shape[0]
    cdf_planes = jax.lax.bitcast_convert_type(
        cdf_share[: lay.cdf_words], jnp.uint64
    ).reshape(lay.n_blocks, lay.l_max, n)
    planes_u32 = _cdf_planes_to_u32(cdf_planes, lay)
    return jnp.stack(
        [
            _sum_masked_sums_from_planes_u32(
                c_stack[t], planes_u32, rho_multi_share[t], lay, is_rank0
            )
            for t in range(k_thresh)
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _sum_multi_masked_sums_block(
    c_stack, cdf_share, rho_multi_share, lay: SumLayout, is_rank0: bool
):
    return _sum_multi_masked_sums_core(
        c_stack, cdf_share, rho_multi_share, lay, is_rank0
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _sum_multi_masked_sums_chunked(
    c_stack,
    cdf_share,
    rho_multi_share,
    lay: SumLayout,
    is_rank0: bool,
    chunk_size: int,
):
    k_thresh, n = c_stack.shape
    m_blocks = len(lay.l_ks)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    if n_full > 0:
        xs = (
            c_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size))
            .swapaxes(0, 1),
            cdf_share[: lay.cdf_words, :n_main]
            .reshape((lay.cdf_words, n_full, chunk_size))
            .swapaxes(0, 1),
            rho_multi_share[:, :, :n_main]
            .reshape((k_thresh, lay.rho_words, n_full, chunk_size))
            .transpose(2, 0, 1, 3),
        )

        def step(_carry, item):
            cb, tb, rb = item
            return None, _sum_multi_masked_sums_core(cb, tb, rb, lay, is_rank0)

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.transpose(1, 2, 0, 3).reshape((k_thresh, m_blocks, n_main))
    else:
        out = jnp.zeros((k_thresh, m_blocks, 0), dtype=jnp.uint32)
    if tail > 0:
        res = _sum_multi_masked_sums_core(
            c_stack[:, n_main:],
            cdf_share[: lay.cdf_words, n_main:],
            rho_multi_share[:, :, n_main:],
            lay,
            is_rank0,
        )
        out = jnp.concatenate([out, res], axis=2) if n_full > 0 else res
    return out


def sum_multi_masked_sums(
    c_list, cdf_share, rho_multi_share, lay: SumLayout, is_rank0: bool
):
    """Compute Round-1 ``(K, M, n)`` uint32 shares sharing ``cdf_share``."""
    if not c_list:
        return jnp.zeros(
            (0, len(lay.l_ks), cdf_share.shape[1]), dtype=jnp.uint32
        )
    n = c_list[0].shape[0]
    if n == 0:
        return jnp.zeros((len(c_list), len(lay.l_ks), 0), dtype=jnp.uint32)
    c_stack = jnp.stack(c_list, axis=0)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or n <= chunk_size:
        return _sum_multi_masked_sums_block(
            c_stack, cdf_share, rho_multi_share, lay, is_rank0
        )
    return _sum_multi_masked_sums_chunked(
        c_stack, cdf_share, rho_multi_share, lay, is_rank0, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _sum_multi_masked_sums_wire_jit(
    c,
    offsets_i64,
    cdf_share,
    rho_multi_share,
    lay: SumLayout,
    is_rank0: bool,
    chunk_size: int,
):
    """Fused multi-threshold Round-1 eval + wire pack from `(c, offsets)`."""
    k_thresh = offsets_i64.shape[0]
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    if chunk_size <= 0 or n <= chunk_size:
        c_stack = c[None, :] - offsets_i64[:, None]
        s_k = _sum_multi_masked_sums_core(
            c_stack, cdf_share, rho_multi_share, lay, is_rank0
        )
        s_2d = jnp.moveaxis(s_k, 1, 0).reshape((m_blocks, k_thresh * n))
        return _pack_mod_soa_block(s_2d, lay.l_ks)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        c[:n_main].reshape((n_full, chunk_size)),
        cdf_share[: lay.cdf_words, :n_main]
        .reshape((lay.cdf_words, n_full, chunk_size))
        .swapaxes(0, 1),
        rho_multi_share[:, :, :n_main]
        .reshape((k_thresh, lay.rho_words, n_full, chunk_size))
        .transpose(2, 0, 1, 3),
    )

    def step(_carry, item):
        cb, tb, rb = item
        c_st = cb[None, :] - offsets_i64[:, None]
        return None, _sum_multi_masked_sums_core(c_st, tb, rb, lay, is_rank0)

    _, ys = jax.lax.scan(step, None, xs)
    s_k = ys.transpose(1, 2, 0, 3).reshape((k_thresh, m_blocks, n_main))
    if tail > 0:
        c_st_t = c[n_main:][None, :] - offsets_i64[:, None]
        res = _sum_multi_masked_sums_core(
            c_st_t,
            cdf_share[: lay.cdf_words, n_main:],
            rho_multi_share[:, :, n_main:],
            lay,
            is_rank0,
        )
        s_k = jnp.concatenate([s_k, res], axis=2)
    s_2d = jnp.moveaxis(s_k, 1, 0).reshape((m_blocks, k_thresh * n))
    m_tot = k_thresh * n
    if m_tot <= chunk_size:
        return _pack_mod_soa_block(s_2d, lay.l_ks)
    nf_p = m_tot // chunk_size
    t_p = m_tot % chunk_size
    nm_p = nf_p * chunk_size
    _, wp = jax.lax.scan(
        lambda _, b: (None, _pack_mod_soa_block(b, lay.l_ks)),
        None,
        s_2d[:, :nm_p].reshape((m_blocks, nf_p, chunk_size)).swapaxes(0, 1),
    )
    out = wp.reshape((-1,))
    if t_p > 0:
        out = jnp.concatenate(
            [out, _pack_mod_soa_block(s_2d[:, nm_p:], lay.l_ks)], axis=0
        )
    return out


def sum_multi_masked_sums_wire(
    c, offsets_i64, cdf_share, rho_multi_share, lay: SumLayout, is_rank0: bool
):
    """Fused multi-threshold Round-1 + wire pack into 1D int64 words."""
    if offsets_i64.shape[0] == 0 or c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    return _sum_multi_masked_sums_wire_jit(
        c,
        offsets_i64,
        cdf_share,
        rho_multi_share,
        lay,
        is_rank0,
        _step_eval_chunk(),
    )


def sum_ltz_abs_lt_masked_sums(
    c, w_int: int, cdf_share, rho_3_share, lay: SumLayout, is_rank0: bool
):
    """Compute Round-1 shares for `(x < 0, x - w < 0, x + w - 1 < 0)`."""
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
    return sum_multi_masked_sums(
        [c, c - w_i64, c + w_m1], cdf_share, rho_3_share, lay, is_rank0
    )


def sum_ltz_abs_lt_masked_sums_wire(
    c, w_int: int, cdf_share, rho_3_share, lay: SumLayout, is_rank0: bool
):
    """Fused Round-1 + wire pack for `(x < 0, x - w < 0, x + w - 1 < 0)`."""
    offsets = jnp.asarray([0, int(w_int), -(int(w_int) - 1)], dtype=DATATYPE)
    return sum_multi_masked_sums_wire(
        c, offsets, cdf_share, rho_3_share, lay, is_rank0
    )


# ------------------------------------------------------------------------------
# Round-2 LUT evaluation (gather-free mux on GPU & TPU, SoA `(width, n)`)
# ------------------------------------------------------------------------------


def _eval_lut_sum(s, blk_share, lay: SumLayout, lut_offset: int, zero_terms):
    """Reconstruct omitted-0 LUT lookup sum from SoA `s (M, n)` & `blk`."""
    # Gather-free binary mux tree on both GPU and TPU (coalesced SoA reads).
    use_mux = jax.default_backend() != "cpu"
    acc = jnp.zeros((s.shape[1],), dtype=DATATYPE)
    off = lut_offset
    for k, lk in enumerate(lay.l_ks):
        width_k = (1 << lk) - 1
        tbl_k = blk_share[off : off + width_k]  # (width_k, n)
        sk = s[k].astype(jnp.int32)
        val_0 = zero_terms[k] - jnp.sum(tbl_k, axis=0)
        if use_mux and lk <= 4:
            nodes = [val_0] + [tbl_k[j] for j in range(width_k)]
            for bit in range(lk):
                sel = (sk & jnp.int32(1 << bit)) != 0
                nodes = [
                    jnp.where(sel, nodes[j + 1], nodes[j])
                    for j in range(0, len(nodes), 2)
                ]
            acc = acc + nodes[0]
        else:
            idx = jnp.maximum(sk - jnp.int32(1), jnp.int32(0))[None, :]
            val_nz = jnp.take_along_axis(tbl_k, idx, axis=0)[0]
            acc = acc + jnp.where(sk == jnp.int32(0), val_0, val_nz)
        off += width_k
    return acc


def _sum_output_share_core(
    c,
    s,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    lut_offset: int | None = None,
    q_share=None,
):
    """Unjitted Round-2 core on SoA `s (M, n)` and `blk_share (W, n)`."""
    n = c.shape[0]
    if lay.kind == "ltz":
        q = blk_share[lay.cdf_words] if q_share is None else q_share
        off = (lay.cdf_words + 1) if lut_offset is None else lut_offset
        q_coeff = (jnp.int64(1) if is_rank0 else jnp.int64(0)) - 2 * q
        z_terms = [dk * q_coeff for dk in lay.d_ks]
        qb = q + _eval_lut_sum(s, blk_share, lay, off, z_terms)
        c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
        p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        z = (1 - 2 * p) * qb
        return z + p if is_rank0 else z

    off = lay.cdf_words if lut_offset is None else lut_offset
    r0 = jnp.int64(1) if is_rank0 else jnp.int64(0)
    z_terms = [
        jnp.full((n,), r0 * jnp.int64(dk), dtype=DATATYPE) for dk in lay.d_ks
    ]
    return _eval_lut_sum(s, blk_share, lay, off, z_terms)


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "lut_offset"))
def _sum_output_share_block(
    c,
    s,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    lut_offset: int | None = None,
    q_share=None,
):
    """Local Round-2 block: share of `[x < 0]`, `[x == 0]`, or borrow."""
    return _sum_output_share_core(
        c, s, blk_share, lay, is_rank0, lut_offset=lut_offset, q_share=q_share
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "lut_offset", "chunk_size")
)
def _sum_output_share_chunked(
    c,
    s,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    lut_offset: int,
    q_share,
    chunk_size: int,
):
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    if n_full > 0:
        lut_blk = blk_share[lut_offset : lut_offset + lay.lut_words, :n_main]
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            s[:, :n_main]
            .reshape((m_blocks, n_full, chunk_size))
            .swapaxes(0, 1),
            lut_blk.reshape((lay.lut_words, n_full, chunk_size)).swapaxes(0, 1),
            None
            if q_share is None
            else q_share[:n_main].reshape((n_full, chunk_size)),
        )

        def step(_carry, item):
            cb, sb, lb, qb = item
            return None, _sum_output_share_core(
                cb, sb, lb, lay, is_rank0, lut_offset=0, q_share=qb
            )

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.reshape((n_main,))
    else:
        out = jnp.zeros((0,), dtype=DATATYPE)
    if tail > 0:
        res = _sum_output_share_core(
            c[n_main:],
            s[:, n_main:],
            blk_share[lut_offset : lut_offset + lay.lut_words, n_main:],
            lay,
            is_rank0,
            lut_offset=0,
            q_share=None if q_share is None else q_share[n_main:],
        )
        out = jnp.concatenate([out, res], axis=0) if n_full > 0 else res
    return out


def sum_output_share(
    c,
    s,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    lut_offset: int | None = None,
    q_share=None,
):
    """Local Round-2 step: share of `[x < 0]`, `[x == 0]`, or borrow."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if lay.kind == "ltz":
        q = blk_share[lay.cdf_words] if q_share is None else q_share
        off = (lay.cdf_words + 1) if lut_offset is None else lut_offset
    else:
        q = q_share
        off = lay.cdf_words if lut_offset is None else lut_offset
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _sum_output_share_block(
            c, s, blk_share, lay, is_rank0, lut_offset=off, q_share=q
        )
    return _sum_output_share_chunked(
        c, s, blk_share, lay, is_rank0, off, q, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _sum_ars_output_jit(
    c, s, blk_share, lay: SumLayout, shift, is_rank0: bool, chunk_size: int
):
    """Fused Pi^sum Round-2 borrow + exact ARS finish on SoA `blk_share`."""
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    off = lay.cdf_words
    cols_needed = lay.lut_words + 2  # [tau_nz, r_hi, r_msb]
    sub_all = blk_share[off : off + cols_needed]

    def _one(cb, sb, sub):
        b_lo = _sum_output_share_core(
            cb, sb, sub[: lay.lut_words], lay, is_rank0, lut_offset=0
        )
        return _ars_finish_core(
            cb,
            b_lo,
            sub[lay.lut_words],
            sub[lay.lut_words + 1],
            shift,
            is_rank0,
        )

    if chunk_size <= 0 or n <= chunk_size:
        return _one(c, s, sub_all)
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        c[:n_main].reshape((n_full, chunk_size)),
        s[:, :n_main].reshape((m_blocks, n_full, chunk_size)).swapaxes(0, 1),
        sub_all[:, :n_main]
        .reshape((cols_needed, n_full, chunk_size))
        .swapaxes(0, 1),
    )
    _, ys = jax.lax.scan(lambda _, it: (None, _one(*it)), None, xs)
    out = ys.reshape((n_main,))
    if tail > 0:
        res = _one(c[n_main:], s[:, n_main:], sub_all[:, n_main:])
        out = jnp.concatenate([out, res], axis=0)
    return out


def sum_ars_output_share(
    c, s, blk_share, lay: SumLayout, shift, is_rank0: bool
):
    """Fused Pi^sum ARS Round-2 borrow evaluation + ARS assembly."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    return _sum_ars_output_jit(
        c, s, blk_share, lay, shift, is_rank0, _step_eval_chunk()
    )


def _sum_relu_output_core(
    c,
    s,
    blk_share,
    r_share,
    lay: SumLayout,
    is_rank0: bool,
    x_share=None,
    arith_offset: int | None = None,
):
    """Unjitted Round-2 core for Beaver-free weighted-sum ReLU on SoA."""
    off = lay.cdf_words if arith_offset is None else arith_offset
    q = blk_share[off]
    tau_off = off + 1
    hq = blk_share[off + 1 + lay.lut_words]
    h_off = off + 2 + lay.lut_words

    q_coeff = (jnp.int64(1) if is_rank0 else jnp.int64(0)) - 2 * q
    hq_coeff = r_share - 2 * hq
    qb = q + _eval_lut_sum(
        s, blk_share, lay, tau_off, [dk * q_coeff for dk in lay.d_ks]
    )
    rqb = hq + _eval_lut_sum(
        s, blk_share, lay, h_off, [dk * hq_coeff for dk in lay.d_ks]
    )

    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)
    z = (1 - 2 * p) * qb
    if is_rank0:
        z = z + p
    rz = p * r_share + (1 - 2 * p) * rqb
    xz = c * z - rz
    base_x = (
        x_share
        if x_share is not None
        else ((c if is_rank0 else jnp.zeros_like(c)) - r_share)
    )
    return z, base_x - xz


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _sum_relu_output_block(
    c,
    s,
    blk_share,
    r_share,
    lay: SumLayout,
    is_rank0: bool,
    x_share=None,
):
    """Local Round-2 block for Beaver-free weighted-sum ReLU."""
    return _sum_relu_output_core(
        c, s, blk_share, r_share, lay, is_rank0, x_share=x_share
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "chunk_size", "has_x")
)
def _sum_relu_output_chunked(
    c,
    s,
    blk_share,
    r_share,
    x_share,
    lay: SumLayout,
    is_rank0: bool,
    chunk_size: int,
    has_x: bool,
):
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    arith_w = 2 + 2 * lay.lut_words
    arith_blk = blk_share[lay.cdf_words : lay.cdf_words + arith_w]
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    if n_full > 0:
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            s[:, :n_main]
            .reshape((m_blocks, n_full, chunk_size))
            .swapaxes(0, 1),
            arith_blk[:, :n_main]
            .reshape((arith_w, n_full, chunk_size))
            .swapaxes(0, 1),
            r_share[:n_main].reshape((n_full, chunk_size)),
            x_share[:n_main].reshape((n_full, chunk_size)) if has_x else None,
        )

        def step(_carry, item):
            cb, sb, bb, rb, xb = item
            return None, _sum_relu_output_core(
                cb, sb, bb, rb, lay, is_rank0, x_share=xb, arith_offset=0
            )

        _, (zs, rs) = jax.lax.scan(step, None, xs)
        z_out = zs.reshape((n_main,))
        r_out = rs.reshape((n_main,))
    else:
        z_out = jnp.zeros((0,), dtype=DATATYPE)
        r_out = jnp.zeros((0,), dtype=DATATYPE)
    if tail > 0:
        xb = x_share[n_main:] if has_x else None
        zb, rb = _sum_relu_output_core(
            c[n_main:],
            s[:, n_main:],
            arith_blk[:, n_main:],
            r_share[n_main:],
            lay,
            is_rank0,
            x_share=xb,
            arith_offset=0,
        )
        if n_full > 0:
            z_out = jnp.concatenate([z_out, zb], axis=0)
            r_out = jnp.concatenate([r_out, rb], axis=0)
        else:
            z_out, r_out = zb, rb
    return z_out, r_out


def sum_relu_output_shares(
    c,
    s,
    blk_share,
    r_share,
    lay: SumLayout,
    is_rank0: bool,
    x_share=None,
):
    """Local Round-2 Beaver-free ReLU `(z, x - x*z)` for `Pi^sum_ReLU`."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE), jnp.zeros((0,), dtype=DATATYPE)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _sum_relu_output_block(
            c, s, blk_share, r_share, lay, is_rank0, x_share=x_share
        )
    has_x = x_share is not None
    x_arg = x_share if has_x else c
    return _sum_relu_output_chunked(
        c, s, blk_share, r_share, x_arg, lay, is_rank0, chunk_size, has_x
    )


def _sum_multi_output_core(
    c_stack,
    s_stack,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    lut_base: int,
    q_share=None,
):
    k_thresh = c_stack.shape[0]
    q = (
        (blk_share[lay.cdf_words] if q_share is None else q_share)
        if lay.kind == "ltz"
        else None
    )
    return jnp.stack(
        [
            _sum_output_share_core(
                c_stack[t],
                s_stack[t],
                blk_share,
                lay,
                is_rank0,
                lut_offset=lut_base + t * lay.lut_words,
                q_share=q,
            )
            for t in range(k_thresh)
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "lut_base"))
def _sum_multi_output_block(
    c_stack,
    s_stack,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    lut_base: int,
    q_share=None,
):
    """Fused Round-2 `(K, n)` shares for multi-threshold weighted sums."""
    return _sum_multi_output_core(
        c_stack, s_stack, blk_share, lay, is_rank0, lut_base, q_share=q_share
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "lut_base", "chunk_size")
)
def _sum_multi_output_chunked(
    c_stack,
    s_stack,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    lut_base: int,
    q_share,
    chunk_size: int,
):
    k_thresh, n = c_stack.shape
    m_blocks = len(lay.l_ks)
    total_lut_w = k_thresh * lay.lut_words
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    if n_full > 0:
        lut_blk = blk_share[lut_base : lut_base + total_lut_w, :n_main]
        xs = (
            c_stack[:, :n_main]
            .reshape((k_thresh, n_full, chunk_size))
            .swapaxes(0, 1),
            s_stack[:, :, :n_main]
            .reshape((k_thresh, m_blocks, n_full, chunk_size))
            .transpose(2, 0, 1, 3),
            lut_blk.reshape((total_lut_w, n_full, chunk_size)).swapaxes(0, 1),
            None
            if q_share is None
            else q_share[:n_main].reshape((n_full, chunk_size)),
        )

        def step(_carry, item):
            cb, sb, lb, qb = item
            return None, _sum_multi_output_core(
                cb, sb, lb, lay, is_rank0, lut_base=0, q_share=qb
            )

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.swapaxes(0, 1).reshape((k_thresh, n_main))
    else:
        out = jnp.zeros((k_thresh, 0), dtype=DATATYPE)
    if tail > 0:
        res = _sum_multi_output_core(
            c_stack[:, n_main:],
            s_stack[:, :, n_main:],
            blk_share[lut_base : lut_base + total_lut_w, n_main:],
            lay,
            is_rank0,
            lut_base=0,
            q_share=None if q_share is None else q_share[n_main:],
        )
        out = jnp.concatenate([out, res], axis=1) if n_full > 0 else res
    return out


def sum_multi_output_shares(
    c_list, s_stack, blk_share, lay: SumLayout, is_rank0: bool
):
    """Local Round-2 `(K, n)` shares for multi-threshold weighted sums."""
    if not c_list:
        return jnp.zeros((0, blk_share.shape[1]), dtype=DATATYPE)
    n = c_list[0].shape[0]
    if n == 0:
        return jnp.zeros((len(c_list), 0), dtype=DATATYPE)
    c_stack = jnp.stack(c_list, axis=0)
    q = blk_share[lay.cdf_words] if lay.kind == "ltz" else None
    lut_base = lay.cdf_words + (1 if lay.kind == "ltz" else 0)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or n <= chunk_size:
        return _sum_multi_output_block(
            c_stack, s_stack, blk_share, lay, is_rank0, lut_base, q_share=q
        )
    return _sum_multi_output_chunked(
        c_stack, s_stack, blk_share, lay, is_rank0, lut_base, q, chunk_size
    )


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _sum_multi_output_from_offsets_jit(
    c,
    offsets_i64,
    s_stack,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    chunk_size: int,
):
    """Fused Round-2 multi-threshold eval computing `c - offsets` in-kernel."""
    k_thresh = offsets_i64.shape[0]
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    q = blk_share[lay.cdf_words] if lay.kind == "ltz" else None
    lut_base = lay.cdf_words + (1 if lay.kind == "ltz" else 0)
    total_lut_w = k_thresh * lay.lut_words
    lut_all = blk_share[lut_base : lut_base + total_lut_w]
    if chunk_size <= 0 or n <= chunk_size:
        c_stack = c[None, :] - offsets_i64[:, None]
        return _sum_multi_output_core(
            c_stack, s_stack, lut_all, lay, is_rank0, lut_base=0, q_share=q
        )
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        c[:n_main].reshape((n_full, chunk_size)),
        s_stack[:, :, :n_main]
        .reshape((k_thresh, m_blocks, n_full, chunk_size))
        .transpose(2, 0, 1, 3),
        lut_all[:, :n_main]
        .reshape((total_lut_w, n_full, chunk_size))
        .swapaxes(0, 1),
        None if q is None else q[:n_main].reshape((n_full, chunk_size)),
    )

    def step(_carry, item):
        cb, sb, lb, qb = item
        c_st = cb[None, :] - offsets_i64[:, None]
        return None, _sum_multi_output_core(
            c_st, sb, lb, lay, is_rank0, lut_base=0, q_share=qb
        )

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.swapaxes(0, 1).reshape((k_thresh, n_main))
    if tail > 0:
        c_st_t = c[n_main:][None, :] - offsets_i64[:, None]
        res = _sum_multi_output_core(
            c_st_t,
            s_stack[:, :, n_main:],
            lut_all[:, n_main:],
            lay,
            is_rank0,
            lut_base=0,
            q_share=None if q is None else q[n_main:],
        )
        out = jnp.concatenate([out, res], axis=1)
    return out


def sum_multi_output_shares_from_offsets(
    c, offsets_i64, s_stack, blk_share, lay: SumLayout, is_rank0: bool
):
    """Evaluate Round-2 `(K, n)` shares without eager Python `c - t` list."""
    if offsets_i64.shape[0] == 0 or c.shape[0] == 0:
        return jnp.zeros((offsets_i64.shape[0], c.shape[0]), dtype=DATATYPE)
    return _sum_multi_output_from_offsets_jit(
        c, offsets_i64, s_stack, blk_share, lay, is_rank0, _step_eval_chunk()
    )


def _sum_ltz_abs_lt_output_core(
    c,
    w_int,
    s_3,
    blk_share,
    r_share,
    lay: SumLayout,
    is_rank0: bool,
    with_neg: bool = False,
    arith_offset: int | None = None,
):
    """Unjitted Round-2 fused `(z0, check[, neg_part])` under `Pi^sum_Gate`."""
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
    off = lay.cdf_words if arith_offset is None else arith_offset
    q = blk_share[off]
    tau_base = off + 1

    z1 = _sum_output_share_core(
        c - w_i64,
        s_3[1],
        blk_share,
        lay,
        is_rank0,
        lut_offset=tau_base + lay.lut_words,
        q_share=q,
    )
    z2 = _sum_output_share_core(
        c + w_m1,
        s_3[2],
        blk_share,
        lay,
        is_rank0,
        lut_offset=tau_base + 2 * lay.lut_words,
        q_share=q,
    )
    check = z1 - z2

    z0 = _sum_output_share_core(
        c, s_3[0], blk_share, lay, is_rank0, lut_offset=tau_base, q_share=q
    )
    if not with_neg:
        return z0, check

    hq_col = tau_base + 3 * lay.lut_words
    hq = blk_share[hq_col]
    h_off = hq_col + 1
    hq_coeff = r_share - 2 * hq
    rqb0 = hq + _eval_lut_sum(
        s_3[0], blk_share, lay, h_off, [dk * hq_coeff for dk in lay.d_ks]
    )
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    p = ((c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(DATATYPE)
    rz0 = p * r_share + (1 - 2 * p) * rqb0
    neg_part = c * z0 - rz0
    return z0, check, neg_part


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "with_neg"))
def _sum_ltz_abs_lt_output_block(
    c,
    w_int,
    s_3,
    blk_share,
    r_share,
    lay: SumLayout,
    is_rank0: bool,
    with_neg: bool = False,
):
    """Local Round-2 fused `(z0, check[, neg_part])` under `Pi^sum_Gate`."""
    return _sum_ltz_abs_lt_output_core(
        c, w_int, s_3, blk_share, r_share, lay, is_rank0, with_neg=with_neg
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "with_neg", "chunk_size")
)
def _sum_ltz_abs_lt_output_chunked(
    c,
    w_int,
    s_3,
    blk_share,
    r_share,
    lay: SumLayout,
    is_rank0: bool,
    with_neg: bool,
    chunk_size: int,
):
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    arith_w = (2 + 4 * lay.lut_words) if with_neg else (1 + 3 * lay.lut_words)
    arith_blk = blk_share[lay.cdf_words : lay.cdf_words + arith_w]
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    n_out = 3 if with_neg else 2
    if n_full > 0:
        xs = (
            c[:n_main].reshape((n_full, chunk_size)),
            s_3[:, :, :n_main]
            .reshape((3, m_blocks, n_full, chunk_size))
            .transpose(2, 0, 1, 3),
            arith_blk[:, :n_main]
            .reshape((arith_w, n_full, chunk_size))
            .swapaxes(0, 1),
            r_share[:n_main].reshape((n_full, chunk_size)),
        )

        def step(_carry, item):
            cb, sb, bb, rb = item
            return None, _sum_ltz_abs_lt_output_core(
                cb,
                w_int,
                sb,
                bb,
                rb,
                lay,
                is_rank0,
                with_neg=with_neg,
                arith_offset=0,
            )

        _, ys = jax.lax.scan(step, None, xs)
        out = tuple(y.reshape((n_main,)) for y in ys)
    else:
        out = tuple(jnp.zeros((0,), dtype=DATATYPE) for _ in range(n_out))
    if tail > 0:
        res = _sum_ltz_abs_lt_output_core(
            c[n_main:],
            w_int,
            s_3[:, :, n_main:],
            arith_blk[:, n_main:],
            r_share[n_main:],
            lay,
            is_rank0,
            with_neg=with_neg,
            arith_offset=0,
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


def sum_ltz_abs_lt_output_shares(
    c,
    w_int: int,
    s_3,
    blk_share,
    r_share,
    lay: SumLayout,
    is_rank0: bool,
    with_neg: bool = False,
):
    """Local Round-2 `(ltz, |x| < w[, x * ltz])` shares for `Pi^sum_Gate`."""
    if c.shape[0] == 0:
        z = jnp.zeros((0,), dtype=DATATYPE)
        return (z, z, z) if with_neg else (z, z)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _sum_ltz_abs_lt_output_block(
            c, w_int, s_3, blk_share, r_share, lay, is_rank0, with_neg
        )
    return _sum_ltz_abs_lt_output_chunked(
        c, w_int, s_3, blk_share, r_share, lay, is_rank0, with_neg, chunk_size
    )

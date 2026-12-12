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

import ctypes
from dataclasses import dataclass
import functools
import math
import sys

import jax
import jax.numpy as jnp
import numpy as np

from prix.communicator.bits import _pack_mod_soa_block
from prix.communicator.bits import _pack_row_words_u32_block
from prix.runtime.csrc_loader import _get_aes_lib
from prix.runtime.csrc_loader import check_aes_rc
from prix.runtime.csrc_loader import ensure_step_sum_ffi
from prix.runtime.csrc_loader import step_c_enabled
from prix.step.kernels import DATATYPE
from prix.step.kernels import _ars_finish_core
from prix.step.kernels import _extract_chunk_u32
from prix.step.kernels import _step_eval_chunk
from prix.step.kernels import ars_finish
from prix.step.kernels import mode_k_and_neg

__all__ = [
    "SumLayout",
    "add_blocks_mod2l_jax",
    "add_blocks_mod2l_np",
    "add_planes_mod2l_jax",
    "add_planes_mod2l_np",
    "arith_words",
    "ars_finish",
    "balanced_sum_layout",
    "block_width",
    "dealer_f2_lut_words_from_slots",
    "dealer_material",
    "dealer_material_parts",
    "dealer_material_parts_from_slots",
    "f2_lut_bits",
    "f2_lut_words",
    "fixed_sum_layout",
    "half_add_plane0_blocks_mod2l_jax",
    "half_add_plane0_mod2l_jax",
    "pack_rho_jax",
    "preproc_bits",
    "resolve_sum_f2_layout",
    "resolve_sum_layout",
    "resolve_sum_layout_custom",
    "rho_packed_len",
    "sub_blocks_mod2l_jax",
    "sub_blocks_mod2l_np",
    "sub_planes_mod2l_jax",
    "sub_planes_mod2l_np",
    "sum_ars_output_share",
    "sum_f2_output_xor_bits_packed",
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
    rho_lane_bits: int
    rho_lanes: int
    chunk_shifts: tuple[int, ...]
    chunk_offsets: tuple[int, ...]
    chunk_ls: tuple[int, ...]
    block_ls: tuple[int, ...]
    block_plane_offsets: tuple[int, ...]
    width_groups: tuple[tuple[int, int, int, int], ...]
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


def _chunk_bitwidths(blocks: tuple[int, ...], kind: str) -> tuple[int, ...]:
    """Return exact minimal CDF modulus bitwidth ``L_h`` for each chunk."""
    c_chunks = sum(blocks)
    bparams = _sum_block_params(blocks, kind)
    if kind == "eqz":
        return (bparams[0][4],) * c_chunks
    cls = [0] * c_chunks
    for _u_k, a_k, b_k, _theta_k, lk, _dk in bparams:
        tk = b_k - a_k + 1
        ext_l = lk - (tk - 1)
        for m in range(tk):
            h = a_k + m
            cls[h] = max(cls[h], lk - m)
            if m >= 1:
                cls[h] = max(cls[h], lk - (m - 1))
        for h in range(b_k + 1, c_chunks):
            cls[h] = max(cls[h], ext_l)
    return tuple(cls)


def _pack_chunks_by_width(
    chunks: tuple[int, ...], chunk_ls: tuple[int, ...]
) -> tuple[
    tuple[int, ...],
    int,
    int,
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, int, int, int], ...],
    int,
]:
    """Pack chunks grouped by ascending ``L_h`` into 64-entry blocks."""
    by_l: dict[int, list[int]] = {}
    for h, lh in enumerate(chunk_ls):
        by_l.setdefault(lh, []).append(h)

    chunk_offsets = [0] * len(chunks)
    block_ls: list[int] = []
    block_plane_offsets: list[int] = []
    width_groups: list[tuple[int, int, int, int]] = []
    blk_cursor = 0
    plane_cursor = 0

    for lh in sorted(by_l):
        blk_start = blk_cursor
        plane_start = plane_cursor
        local_off = 0
        for h in sorted(by_l[lh], key=lambda idx: (-chunks[idx], idx)):
            chunk_offsets[h] = blk_start * 64 + local_off
            w = chunks[h]
            local_off += 1 if w == 1 else (1 << w)
        blk_count = (local_off + 63) // 64
        for j in range(blk_count):
            block_ls.append(lh)
            block_plane_offsets.append(plane_cursor + j * lh)
        width_groups.append((lh, blk_start, blk_count, plane_start))
        blk_cursor += blk_count
        plane_cursor += blk_count * lh

    return (
        tuple(chunk_offsets),
        blk_cursor * 64,
        blk_cursor,
        tuple(block_ls),
        tuple(block_plane_offsets),
        tuple(width_groups),
        plane_cursor,
    )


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
    if rho_words == 1:
        if r2_bits <= 8:
            rho_lane_bits = 8
        elif r2_bits <= 16:
            rho_lane_bits = 16
        elif r2_bits <= 32:
            rho_lane_bits = 32
        else:
            rho_lane_bits = 64
    else:
        rho_lane_bits = 64
    rho_lanes = 64 // rho_lane_bits

    shifts = []
    bit_pos = 0
    for w in chunks:
        shifts.append(bit_pos)
        bit_pos += w

    chunk_ls = _chunk_bitwidths(blocks, kind)
    (
        offsets,
        total_entries,
        n_blocks,
        block_ls,
        block_plane_offsets,
        width_groups,
        cdf_words,
    ) = _pack_chunks_by_width(tuple(chunks), chunk_ls)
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
        rho_lane_bits=rho_lane_bits,
        rho_lanes=rho_lanes,
        chunk_shifts=tuple(shifts),
        chunk_offsets=offsets,
        chunk_ls=chunk_ls,
        block_ls=block_ls,
        block_plane_offsets=block_plane_offsets,
        width_groups=width_groups,
        total_entries=total_entries,
        n_blocks=n_blocks,
        cdf_words=cdf_words,
        lut_words=lut_words,
    )


def _mode_layout_weights(kind: str, mode: str | None) -> tuple[int, int, int]:
    """Return ``(k_masks, k_lut, base_words)`` for storage-optimal layout."""
    eff_mode = (
        ("ars" if kind == "ars" else "cmp") if mode is None else str(mode)
    )
    if kind == "ars":
        return 1, 1, 3
    k_masks, with_neg = mode_k_and_neg(eff_mode)
    if kind == "eqz":
        return k_masks, k_masks, 1
    k_lut = k_masks + (1 if with_neg else 0)
    base_words = 2 + (1 if with_neg else 0)
    return k_masks, k_lut, base_words


def _best_blocks_for_chunks(
    chunks: tuple[int, ...],
    kind: str,
    k_masks: int = 1,
    k_lut: int = 1,
    base_words: int = 2,
) -> tuple[tuple[int, ...], int, int, int, int]:
    """Find minimum-storage block partition for fixed chunk widths."""
    c_chunks = len(chunks)
    if kind == "eqz":
        l0 = math.ceil(math.log2(c_chunks + 1))
        total_entries = sum(1 if w == 1 else (1 << w) for w in chunks)
        n_blocks = (total_entries + 63) // 64
        cdf_w = n_blocks * l0
        lut_w = (1 << l0) - 1
        stor_bits = (1 + k_lut * lut_w + cdf_w) * 64 + k_masks * l0
        return (c_chunks,), l0, cdf_w, lut_w, stor_bits

    best = None
    best_key = None

    def _consider(blocks: tuple[int, ...]):
        nonlocal best, best_key
        bparams = _sum_block_params(blocks, kind)
        l_ks = [bp[4] for bp in bparams]
        l_max = max(l_ks)
        cls = _chunk_bitwidths(blocks, kind)
        cdf_w = _pack_chunks_by_width(chunks, cls)[-1]
        lut_w = sum((1 << lk) - 1 for lk in l_ks)
        r2_bits = sum(l_ks)
        stor_bits = (
            base_words + cdf_w + k_lut * lut_w
        ) * 64 + k_masks * r2_bits
        key = (stor_bits, k_masks * r2_bits, c_chunks, len(blocks))
        if best_key is None or key < best_key:
            best_key = key
            best = (blocks, l_max, cdf_w, lut_w, stor_bits)

    if c_chunks <= 12:
        cur: list[int] = []

        def _dfs(u: int):
            if u == c_chunks:
                _consider(tuple(cur))
                return
            base_l = math.ceil(math.log2(u + 2))
            max_tk = min(c_chunks - u, max(1, 5 - base_l + 1))
            for tk in range(1, max_tk + 1):
                cur.append(tk)
                _dfs(u + tk)
                cur.pop()

        _dfs(0)
    if best is not None:
        return best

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
                c_step = k_masks * lk + k_lut * ((1 << lk) - 1) * 64
                nu = u + tk
                cand = (cost_u + c_step, tu + (tk,))
                if nu not in dp or cand < dp[nu]:
                    dp[nu] = cand
        if c_chunks not in dp:
            continue
        _consider(dp[c_chunks][1])
    assert best is not None
    return best


@functools.cache
def _balanced_sum_layout_cached(
    nbits: int, kind: str, k_masks: int, k_lut: int, base_words: int
) -> SumLayout:
    best_chunks = None
    best_blocks = None
    best_key = None
    span = nbits - 1 if kind == "ltz" else nbits
    max_c = min(span, 24)
    for c_chunks in range(1, max_c + 1):
        w_lo, rem = divmod(span, c_chunks)
        chunks = (w_lo,) * (c_chunks - rem) + (w_lo + 1,) * rem
        if max(chunks) > 24:
            continue
        blocks, l_max, _cdf_w, _lut_w, stor_bits = _best_blocks_for_chunks(
            chunks, kind, k_masks=k_masks, k_lut=k_lut, base_words=base_words
        )
        r2_bits = (
            l_max
            if kind == "eqz"
            else sum(bp[4] for bp in _sum_block_params(blocks, kind))
        )
        key = (stor_bits, k_masks * r2_bits, c_chunks, len(blocks))
        if best_key is None or key < best_key:
            best_key = key
            best_chunks = chunks
            best_blocks = blocks
    assert best_chunks is not None and best_blocks is not None
    return _make_sum_layout(kind, nbits, best_chunks, best_blocks)


def balanced_sum_layout(
    nbits: int, kind: str = "ltz", mode: str | None = None
) -> SumLayout:
    """Return balanced chunk/block layout for ``(nbits, kind, mode)``."""
    if kind not in ("ltz", "eqz", "ars"):
        raise ValueError(f"Unsupported sum step kind: {kind!r}")
    span = nbits - 1 if kind == "ltz" else nbits
    if span < 1 or nbits > 64:
        raise ValueError(f"Unsupported bitwidth nbits={nbits} for {kind!r}")
    k_masks, k_lut, base_words = _mode_layout_weights(kind, mode)
    return _balanced_sum_layout_cached(nbits, kind, k_masks, k_lut, base_words)


@functools.cache
def _fixed_sum_layout_cached(
    nbits: int,
    chunk_bits: int,
    kind: str,
    k_masks: int,
    k_lut: int,
    base_words: int,
) -> SumLayout:
    span = nbits - 1 if kind == "ltz" else nbits
    n_full, rem = divmod(span, chunk_bits)
    chunks = (chunk_bits,) * n_full + ((rem,) if rem else ())
    blocks, _, _, _, _ = _best_blocks_for_chunks(
        chunks, kind, k_masks=k_masks, k_lut=k_lut, base_words=base_words
    )
    return _make_sum_layout(kind, nbits, chunks, blocks)


def fixed_sum_layout(
    nbits: int,
    chunk_bits: int,
    kind: str = "ltz",
    mode: str | None = None,
) -> SumLayout:
    """Return fixed-chunk layout for ``(nbits, chunk_bits, kind, mode)``."""
    if kind not in ("ltz", "eqz", "ars"):
        raise ValueError(f"Unsupported sum step kind: {kind!r}")
    span = nbits - 1 if kind == "ltz" else nbits
    if span < 1 or nbits > 64:
        raise ValueError(f"Unsupported bitwidth nbits={nbits} for {kind!r}")
    if chunk_bits < 1 or chunk_bits > 24:
        raise ValueError(f"chunk_bits must be in [1, 24], got {chunk_bits}")
    k_masks, k_lut, base_words = _mode_layout_weights(kind, mode)
    return _fixed_sum_layout_cached(
        nbits, chunk_bits, kind, k_masks, k_lut, base_words
    )


def resolve_sum_layout(
    nbits: int,
    chunk_bits: int = 0,
    kind: str = "ltz",
    mode: str | None = None,
) -> SumLayout:
    """Resolve optimal balanced or fixed-width `SumLayout`."""
    if chunk_bits == 0:
        return balanced_sum_layout(nbits, kind=kind, mode=mode)
    return fixed_sum_layout(nbits, chunk_bits, kind=kind, mode=mode)


def resolve_sum_layout_custom(
    nbits: int,
    kind: str,
    k_masks: int,
    k_lut: int,
    base_words: int,
    chunk_bits: int = 0,
) -> SumLayout:
    """Resolve optimal balanced or fixed-width `SumLayout` for weights."""
    nb = int(nbits)
    if chunk_bits == 0:
        return _balanced_sum_layout_cached(
            nb, kind, int(k_masks), int(k_lut), int(base_words)
        )
    return _fixed_sum_layout_cached(
        nb, int(chunk_bits), kind, int(k_masks), int(k_lut), int(base_words)
    )


def f2_lut_bits(lay: SumLayout) -> int:
    """Total 1-bit F2 LUT entries summed across all blocks of `lay`."""
    return sum(1 << lk for lk in lay.l_ks)


def f2_lut_words(lay: SumLayout) -> int:
    """Number of 64-bit XOR-shared F2 LUT words per element for `lay`."""
    return (f2_lut_bits(lay) + 63) // 64


def _best_f2_blocks_for_chunks(chunks: tuple[int, ...], bit_cap: int):
    c_chunks = len(chunks)
    best = None
    best_key = None

    def _consider(blocks: tuple[int, ...]):
        nonlocal best, best_key
        bparams = _sum_block_params(blocks, "ltz")
        l_ks = [bp[4] for bp in bparams]
        flb = sum(1 << lk for lk in l_ks)
        if flb > bit_cap:
            return
        cls = _chunk_bitwidths(blocks, "ltz")
        cdf_w = _pack_chunks_by_width(chunks, cls)[-1]
        r2_bits = sum(l_ks)
        stor_bits = cdf_w * 64 + flb + 1 + r2_bits
        key = (stor_bits, r2_bits, len(blocks))
        if best_key is None or key < best_key:
            best_key = key
            best = (blocks, max(l_ks), cdf_w, flb, r2_bits, stor_bits)

    if c_chunks <= 14:
        cur: list[int] = []

        def _dfs(u: int, used_bits: int):
            if u == c_chunks:
                _consider(tuple(cur))
                return
            base_l = math.ceil(math.log2(u + 2))
            for tk in range(1, c_chunks - u + 1):
                lk = tk - 1 + base_l
                nb = used_bits + (1 << lk)
                if nb > bit_cap:
                    break
                cur.append(tk)
                _dfs(u + tk, nb)
                cur.pop()

        _dfs(0, 0)
    return best


@functools.cache
def _resolve_sum_f2_layout_cached(nbits: int, chunk_bits: int) -> SumLayout:
    span = int(nbits) - 1
    if span < 1 or nbits > 64:
        raise ValueError(f"Unsupported nbits={nbits} for F2 Step layout")
    if chunk_bits > 0:
        n_full, rem = divmod(span, chunk_bits)
        chunks = (chunk_bits,) * n_full + ((rem,) if rem else ())
        if len(chunks) <= 14:
            found = None
            for cap in (64, 128, 256):
                found = _best_f2_blocks_for_chunks(chunks, cap)
                if found is not None:
                    break
            if found is not None:
                return _make_sum_layout("ltz", int(nbits), chunks, found[0])

    for cap in (64, 128, 256):
        best_chunks = None
        best_blocks = None
        best_key = None
        for c_chunks in range(1, min(span, 14) + 1):
            w_lo, rem = divmod(span, c_chunks)
            chunks = (w_lo,) * (c_chunks - rem) + (w_lo + 1,) * rem
            if max(chunks) > 24:
                continue
            found = _best_f2_blocks_for_chunks(chunks, cap)
            if found is None:
                continue
            blocks, _lmax, _cdf_w, _flb, r2_bits, stor_bits = found
            key = (stor_bits, r2_bits, c_chunks, len(blocks))
            if best_key is None or key < best_key:
                best_key = key
                best_chunks = chunks
                best_blocks = blocks
        if best_chunks is not None:
            return _make_sum_layout("ltz", int(nbits), best_chunks, best_blocks)
    raise ValueError(f"Failed to resolve F2 Step layout for nbits={nbits}")


def resolve_sum_f2_layout(nbits: int, chunk_bits: int = 0) -> SumLayout:
    """Resolve optimal storage layout for 1-bit F2 LUT Step comparisons."""
    return _resolve_sum_f2_layout_cached(int(nbits), int(chunk_bits))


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


def rho_packed_len(lay: SumLayout, n: int) -> int:
    """Number of `int64` words along axis `-1` for lane-packed `rho`."""
    n_i = int(n)
    if n_i <= 0:
        return 0
    return (n_i + lay.rho_lanes - 1) // lay.rho_lanes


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


def _group_plane_op_jax(a_u64, b_u64, lay: SumLayout, fn):
    rows = a_u64.shape[1]
    if len(lay.width_groups) == 1:
        lv, _b0, bc, _p0 = lay.width_groups[0]
        return fn(
            a_u64.reshape(bc, lv, rows), b_u64.reshape(bc, lv, rows), lv
        ).reshape(bc * lv, rows)
    parts = [
        fn(
            a_u64[p0 : p0 + bc * lv].reshape(bc, lv, rows),
            b_u64[p0 : p0 + bc * lv].reshape(bc, lv, rows),
            lv,
        ).reshape(bc * lv, rows)
        for lv, _b0, bc, p0 in lay.width_groups
    ]
    return jnp.concatenate(parts, axis=0)


def add_blocks_mod2l_jax(a_u64, b_u64, lay: SumLayout):
    """Bit-parallel ``(a + b) mod 2^{L_b}`` on flat ``(cdf_words, n)``."""
    return _group_plane_op_jax(a_u64, b_u64, lay, add_planes_mod2l_jax)


def sub_blocks_mod2l_jax(a_u64, b_u64, lay: SumLayout):
    """Bit-parallel ``(a - b) mod 2^{L_b}`` on flat ``(cdf_words, n)``."""
    return _group_plane_op_jax(a_u64, b_u64, lay, sub_planes_mod2l_jax)


def half_add_plane0_blocks_mod2l_jax(d_cdf_u64, plane0_u64, lay: SumLayout):
    """Bit-parallel ``(a + plane0) mod 2^{L_b}`` on ``(cdf_words, n)``."""
    rows = d_cdf_u64.shape[1]
    if len(lay.width_groups) == 1:
        lv, _b0, bc, _p0 = lay.width_groups[0]
        return half_add_plane0_mod2l_jax(
            d_cdf_u64.reshape(bc, lv, rows), plane0_u64, lv
        ).reshape(bc * lv, rows)
    parts = [
        half_add_plane0_mod2l_jax(
            d_cdf_u64[p0 : p0 + bc * lv].reshape(bc, lv, rows),
            plane0_u64[b0 : b0 + bc],
            lv,
        ).reshape(bc * lv, rows)
        for lv, b0, bc, p0 in lay.width_groups
    ]
    return jnp.concatenate(parts, axis=0)


def add_blocks_mod2l_np(a_u64, b_u64, lay: SumLayout):
    """NumPy ``(a + b) mod 2^{L_b}`` on flat ``(cdf_words, n)``."""
    rows = a_u64.shape[1]
    if rows == 0:
        return np.empty_like(a_u64)
    if (
        step_c_enabled()
        and _sum_layout_c_compatible(lay)
        and (lib := _get_aes_lib())
    ):
        ac = np.ascontiguousarray(a_u64, dtype=np.uint64)
        bc = np.ascontiguousarray(b_u64, dtype=np.uint64)
        meta = _sum_layout_meta_np(lay)
        out = np.empty_like(ac)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        rc = lib.prix_step_sum_add_blocks_mod2l(
            ac.ctypes.data_as(u64_p),
            bc.ctypes.data_as(u64_p),
            out.ctypes.data_as(u64_p),
            ctypes.c_size_t(rows),
            meta.ctypes.data_as(i64_p),
            ctypes.c_size_t(meta.shape[0]),
        )
        check_aes_rc(rc, "prix_step_sum_add_blocks_mod2l")
        return out
    out = np.empty_like(a_u64)
    for lv, _b0, bc, p0 in lay.width_groups:
        pw = bc * lv
        out[p0 : p0 + pw] = add_planes_mod2l_np(
            a_u64[p0 : p0 + pw].reshape(bc, lv, rows),
            b_u64[p0 : p0 + pw].reshape(bc, lv, rows),
            lv,
        ).reshape(pw, rows)
    return out


def sub_blocks_mod2l_np(a_u64, b_u64, lay: SumLayout):
    """NumPy ``(a - b) mod 2^{L_b}`` on flat ``(cdf_words, n)``."""
    rows = a_u64.shape[1]
    if rows == 0:
        return np.empty_like(a_u64)
    if (
        step_c_enabled()
        and _sum_layout_c_compatible(lay)
        and (lib := _get_aes_lib())
    ):
        ac = np.ascontiguousarray(a_u64, dtype=np.uint64)
        bc = np.ascontiguousarray(b_u64, dtype=np.uint64)
        meta = _sum_layout_meta_np(lay)
        out = np.empty_like(ac)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        rc = lib.prix_step_sum_sub_blocks_mod2l(
            ac.ctypes.data_as(u64_p),
            bc.ctypes.data_as(u64_p),
            out.ctypes.data_as(u64_p),
            ctypes.c_size_t(rows),
            meta.ctypes.data_as(i64_p),
            ctypes.c_size_t(meta.shape[0]),
        )
        check_aes_rc(rc, "prix_step_sum_sub_blocks_mod2l")
        return out
    out = np.empty_like(a_u64)
    for lv, _b0, bc, p0 in lay.width_groups:
        pw = bc * lv
        out[p0 : p0 + pw] = sub_planes_mod2l_np(
            a_u64[p0 : p0 + pw].reshape(bc, lv, rows),
            b_u64[p0 : p0 + pw].reshape(bc, lv, rows),
            lv,
        ).reshape(pw, rows)
    return out


_SUM_KIND_CODE = {"ltz": 0, "eqz": 1, "ars": 2}


def _sum_layout_c_compatible(
    lay: SumLayout, *, wire: bool = False, dealer: bool = False
) -> bool:
    """Return whether `lay` satisfies the C/OpenMP kernel metadata limits."""
    return (
        1 <= len(lay.chunks) <= 32
        and 1 <= len(lay.l_ks) <= 32
        and 1 <= lay.n_blocks <= 4096
        and 1 <= lay.l_max <= (8 if dealer else 16)
        and 1 <= lay.rho_words <= 32
        and (not wire or lay.r2_bits <= 64)
    )


@functools.lru_cache(maxsize=256)
def _sum_layout_meta_np(lay: SumLayout) -> np.ndarray:
    """Pack `SumLayout` fields into a read-only `int64` C metadata vector."""
    hdr = [
        _SUM_KIND_CODE[lay.kind],
        lay.nbits,
        lay.span,
        len(lay.chunks),
        len(lay.l_ks),
        lay.n_blocks,
        lay.cdf_words,
        lay.lut_words,
        lay.l_max,
        lay.r2_bits,
        lay.rho_words,
        lay.rho_lane_bits,
        lay.rho_lanes,
        0,
        0,
        0,
    ]
    rho_slot_w = [slot[0] for slot in lay.rho_slots]
    rho_slot_off = [slot[1] for slot in lay.rho_slots]
    vals = (
        hdr
        + list(lay.chunks)
        + list(lay.chunk_shifts)
        + list(lay.chunk_offsets)
        + list(lay.chunk_ls)
        + list(lay.a_ks)
        + list(lay.b_ks)
        + list(lay.theta_ks)
        + list(lay.l_ks)
        + list(lay.d_ks)
        + rho_slot_w
        + rho_slot_off
        + list(lay.block_ls)
        + list(lay.block_plane_offsets)
    )
    arr = np.asarray(vals, dtype=np.int64)
    arr.setflags(write=False)
    return arr


def _step_sum_ffi_ok(lay: SumLayout, *, wire: bool = False) -> bool:
    return (
        jax.default_backend() == "cpu"
        and step_c_enabled()
        and _sum_layout_c_compatible(lay, wire=wire)
        and ensure_step_sum_ffi()
    )


# ------------------------------------------------------------------------------
# SoA rho packing/unpacking: `(..., rho_words, packed_n)` <-> `(..., M, n)`
# ------------------------------------------------------------------------------


def _sum_word_bits() -> int:
    """Native bit-plane word width: 32 on TPU (no native u64), 64 on CPU/GPU."""
    return 32 if jax.default_backend() == "tpu" else 64


def _bitcast_lanes_supported() -> bool:
    """Whether little-endian sub-64 bitcast lane pack/expand is supported."""
    return sys.byteorder == "little" and jax.default_backend() in ("cpu", "gpu")


def _expand_rho_lanes_jax(u64, lay: SumLayout, n: int):
    """Expand `(..., packed_n)` uint64 into `(..., n)` uint32 lane elements."""
    lanes = lay.rho_lanes
    lane_bits = lay.rho_lane_bits
    if _bitcast_lanes_supported():
        dt = {8: jnp.uint8, 16: jnp.uint16, 32: jnp.uint32}[lane_bits]
        raw = jax.lax.bitcast_convert_type(u64, dt).reshape(
            u64.shape[:-1] + (-1,)
        )[..., :n]
        return raw if dt == jnp.uint32 else raw.astype(jnp.uint32)
    half = lanes // 2
    lo = u64.astype(jnp.uint32)
    hi = (u64 >> jnp.uint64(32)).astype(jnp.uint32)
    if lane_bits == 32:
        parts = [lo, hi]
    else:
        mask = jnp.uint32((1 << lane_bits) - 1)
        parts = [
            ((lo >> jnp.uint32(j * lane_bits)) if j else lo) & mask
            for j in range(half)
        ] + [
            ((hi >> jnp.uint32(j * lane_bits)) if j else hi) & mask
            for j in range(half)
        ]
    expanded = jnp.stack(parts, axis=-1).reshape(
        u64.shape[:-1] + (u64.shape[-1] * lanes,)
    )
    return expanded[..., :n]


def _expand_rho_lanes_np(u64, lay: SumLayout, n: int):
    """NumPy mirror of `_expand_rho_lanes_jax`."""
    lanes = lay.rho_lanes
    lane_bits = lay.rho_lane_bits
    if sys.byteorder == "little":
        dt = {8: np.uint8, 16: np.uint16, 32: np.uint32}[lane_bits]
        u64_c = np.ascontiguousarray(u64)
        raw = u64_c.view(dt).reshape(u64.shape[:-1] + (-1,))[..., :n]
        return raw if dt == np.uint32 else raw.astype(np.uint32)
    half = lanes // 2
    lo = u64.astype(np.uint32)
    hi = (u64 >> np.uint64(32)).astype(np.uint32)
    if lane_bits == 32:
        parts = [lo, hi]
    else:
        mask = np.uint32((1 << lane_bits) - 1)
        parts = [
            ((lo >> np.uint32(j * lane_bits)) if j else lo) & mask
            for j in range(half)
        ] + [
            ((hi >> np.uint32(j * lane_bits)) if j else hi) & mask
            for j in range(half)
        ]
    expanded = np.stack(parts, axis=-1).reshape(
        u64.shape[:-1] + (u64.shape[-1] * lanes,)
    )
    return expanded[..., :n]


def unpack_rho_jax(rho_i64, lay: SumLayout, n: int | None = None):
    """Unpack `(..., rho_words, packed_n)` into `(..., len(l_ks), n)` u64."""
    rho_u = jax.lax.bitcast_convert_type(rho_i64, jnp.uint64)
    if lay.rho_lanes == 1:
        src = rho_u if n is None else rho_u[..., :n]
        rows = []
        for w_idx, bit_off, lk in lay.rho_slots:
            mask = jnp.uint64((1 << lk) - 1)
            rows.append((src[..., w_idx, :] >> jnp.uint64(bit_off)) & mask)
        return jnp.stack(rows, axis=-2)
    n_out = rho_u.shape[-1] * lay.rho_lanes if n is None else int(n)
    elem = _expand_rho_lanes_jax(rho_u[..., 0, :], lay, n_out).astype(
        jnp.uint64
    )
    rows = []
    for _, bit_off, lk in lay.rho_slots:
        mask = jnp.uint64((1 << lk) - 1)
        rows.append(((elem >> jnp.uint64(bit_off)) if bit_off else elem) & mask)
    return jnp.stack(rows, axis=-2)


def unpack_rho_np(rho_i64, lay: SumLayout, n: int | None = None):
    """NumPy unpack of `(..., rho_words, packed_n)` to `(..., len(l_ks), n)`."""
    rho_u = np.asarray(rho_i64, dtype=np.int64).view(np.uint64)
    if lay.rho_lanes == 1:
        src = rho_u if n is None else rho_u[..., :n]
        rows = []
        for w_idx, bit_off, lk in lay.rho_slots:
            mask = np.uint64((1 << lk) - 1)
            rows.append((src[..., w_idx, :] >> np.uint64(bit_off)) & mask)
        return np.stack(rows, axis=-2)
    n_out = rho_u.shape[-1] * lay.rho_lanes if n is None else int(n)
    elem = _expand_rho_lanes_np(rho_u[..., 0, :], lay, n_out).astype(np.uint64)
    rows = []
    for _, bit_off, lk in lay.rho_slots:
        mask = np.uint64((1 << lk) - 1)
        rows.append(((elem >> np.uint64(bit_off)) if bit_off else elem) & mask)
    return np.stack(rows, axis=-2)


def pack_rho_jax(slots_u64, lay: SumLayout):
    """Pack `(..., len(l_ks), n)` slots into `(..., rho_words, packed_n)`."""
    lead = slots_u64.shape[:-2]
    n = slots_u64.shape[-1]
    if lay.rho_lanes == 1:
        lead_and_n = lead + (n,)
        out_words = [
            jnp.zeros(lead_and_n, dtype=jnp.uint64)
            for _ in range(lay.rho_words)
        ]
        for k, (w_idx, bit_off, lk) in enumerate(lay.rho_slots):
            mask = jnp.uint64((1 << lk) - 1)
            part = (slots_u64[..., k, :] & mask) << jnp.uint64(bit_off)
            out_words[w_idx] = out_words[w_idx] | part
        stacked = jnp.stack(out_words, axis=-2)
        return jax.lax.bitcast_convert_type(stacked, DATATYPE)
    if n == 0:
        return jnp.zeros(lead + (1, 0), dtype=DATATYPE)
    slots_u32 = slots_u64.astype(jnp.uint32)
    elem = jnp.zeros(lead + (n,), dtype=jnp.uint32)
    for k, (_, bit_off, lk) in enumerate(lay.rho_slots):
        mask = jnp.uint32((1 << lk) - 1) if lk < 32 else jnp.uint32(0xFFFFFFFF)
        part = slots_u32[..., k, :] & mask
        if bit_off:
            part = part << jnp.uint32(bit_off)
        elem = elem | part
    lanes = lay.rho_lanes
    lane_bits = lay.rho_lane_bits
    rem = n % lanes
    if rem:
        pad_width = [(0, 0)] * len(lead) + [(0, lanes - rem)]
        elem = jnp.pad(elem, pad_width)
    if _bitcast_lanes_supported():
        dt = {8: jnp.uint8, 16: jnp.uint16, 32: jnp.uint32}[lane_bits]
        typed = elem if dt == jnp.uint32 else elem.astype(dt)
        packed = jax.lax.bitcast_convert_type(
            typed.reshape(lead + (-1, lanes)), DATATYPE
        )
        return packed[..., None, :]
    half = lanes // 2
    grouped = elem.reshape(lead + (-1, lanes))
    lo = grouped[..., 0]
    hi = grouped[..., half]
    for j in range(1, half):
        sh = jnp.uint32(j * lane_bits)
        lo = lo | (grouped[..., j] << sh)
        hi = hi | (grouped[..., half + j] << sh)
    packed_u64 = lo.astype(jnp.uint64) | (
        hi.astype(jnp.uint64) << jnp.uint64(32)
    )
    return jax.lax.bitcast_convert_type(packed_u64[..., None, :], DATATYPE)


# ------------------------------------------------------------------------------
# Dealer material generation (SoA `(width, n)`)
# ------------------------------------------------------------------------------


def _build_f2_lut_u64_row(
    rho_k_u64, lk: int, theta_k: int, flip_mask: jnp.ndarray | None = None
):
    """Build 1-bit LUT `(2^{lk}, n)` -> packed uint64 word(s) per element."""
    mk = 1 << lk
    z = jnp.arange(mk, dtype=jnp.uint64)[:, None]
    diff = (z - rho_k_u64[None, :]) & jnp.uint64(mk - 1)
    bits = (diff >= jnp.uint64(theta_k)).astype(jnp.uint64)
    if flip_mask is not None:
        bits = bits ^ flip_mask[None, :]
    if lk <= 6:
        packed = jnp.sum(
            bits << jnp.arange(mk, dtype=jnp.uint64)[:, None], axis=0
        )
        return packed
    return bits


@functools.partial(jax.jit, static_argnames=("lay",))
def dealer_f2_lut_words_from_slots(r_u, m_bit_u64, rho_slots_k, lay: SumLayout):
    """Build packed F2 LUT words `(f2_lut_words, n)` uint64 for `ltz` cmp."""
    n = r_u.shape[0]
    n_words = f2_lut_words(lay)
    if n == 0:
        return jnp.zeros((n_words, 0), dtype=jnp.uint64)
    q_u64 = (r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)
    qm = q_u64 ^ (m_bit_u64 & jnp.uint64(1))
    words = [jnp.zeros((n,), dtype=jnp.uint64) for _ in range(n_words)]
    bit_off = 0
    for k, (lk, theta_k) in enumerate(zip(lay.l_ks, lay.theta_ks, strict=True)):
        mk = 1 << lk
        flip = qm if k == 0 else None
        if lk <= 6 and (bit_off // 64) == ((bit_off + mk - 1) // 64):
            w_idx = bit_off // 64
            bo = bit_off % 64
            packed_k = _build_f2_lut_u64_row(
                rho_slots_k[k].astype(jnp.uint64), lk, theta_k, flip_mask=flip
            )
            words[w_idx] = words[w_idx] | (packed_k << jnp.uint64(bo))
        else:
            z = jnp.arange(mk, dtype=jnp.uint64)[:, None]
            rk = rho_slots_k[k].astype(jnp.uint64)
            diff = (z - rk[None, :]) & jnp.uint64(mk - 1)
            bits = (diff >= jnp.uint64(theta_k)).astype(jnp.uint64)
            if flip is not None:
                bits = bits ^ flip[None, :]
            for idx in range(mk):
                gb = bit_off + idx
                w_idx = gb // 64
                bo = gb % 64
                words[w_idx] = words[w_idx] | (bits[idx] << jnp.uint64(bo))
        bit_off += mk
    return jnp.stack(words, axis=0)


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _sum_f2_output_xor_bits_packed_jit(
    c_in, s_in, f2_lut_i64, lay: SumLayout, is_rank0: bool
):
    """Evaluate `m` F2 LUT comparisons and bit-pack `m * n` XOR shares."""
    from prix.communicator.bits import _pack_bits_1d_jit

    m, n = c_in.shape[0], c_in.shape[1]
    if n == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    lut_u = jax.lax.bitcast_convert_type(f2_lut_i64, jnp.uint64)
    c_u = jax.lax.bitcast_convert_type(c_in, jnp.uint64)
    p_in = (c_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)
    bits_list = []
    for j in range(m):
        acc = p_in[j] if is_rank0 else jnp.zeros((n,), dtype=jnp.uint64)
        bit_off = 0
        for k, lk in enumerate(lay.l_ks):
            mk = 1 << lk
            sk = s_in[j, k].astype(jnp.uint64)
            if lk <= 6 and (bit_off // 64) == ((bit_off + mk - 1) // 64):
                w_idx = bit_off // 64
                bo = bit_off % 64
                gb = jnp.uint64(bo) + sk
                b_k = (lut_u[j, w_idx] >> gb) & jnp.uint64(1)
            else:
                gb = jnp.uint64(bit_off) + sk
                w_idx = (gb >> jnp.uint64(6)).astype(jnp.int32)
                bo = gb & jnp.uint64(63)
                wd = jnp.take_along_axis(lut_u[j], w_idx[None, :], axis=0)[0]
                b_k = (wd >> bo) & jnp.uint64(1)
            acc = acc ^ b_k
            bit_off += mk
        bits_list.append(acc)
    flat = jnp.concatenate(bits_list, axis=0)
    rem = int(flat.shape[0]) % 64
    if rem != 0:
        flat = jnp.pad(flat, (0, 64 - rem))
    return _pack_bits_1d_jit(flat)


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _sum_f2_output_xor_bits_packed_ffi(
    c6, s6, f2_lut6_i64, lay: SumLayout, is_rank0: bool
):
    """Evaluate 6 F2 LUT comparisons and bit-pack `6 * n` XOR shares (FFI)."""
    n = c6.shape[1]
    n_words = (6 * n + 63) // 64
    meta = jnp.asarray(_sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_f2_xor_bits_packed",
        jax.ShapeDtypeStruct((n_words,), DATATYPE),
        vmap_method="sequential",
    )(c6, s6, f2_lut6_i64, jnp.int64(is_rank0), meta)


def sum_f2_output_xor_bits_packed(
    c_in, s_in, f2_lut_i64, lay: SumLayout, is_rank0: bool
):
    """Evaluate `m` F2 LUT comparisons and bit-pack `m * n` XOR shares."""
    if c_in.shape[1] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if _step_sum_ffi_ok(lay) and int(c_in.shape[0]) == 6:
        return _sum_f2_output_xor_bits_packed_ffi(
            c_in, s_in, f2_lut_i64, lay, is_rank0
        )
    return _sum_f2_output_xor_bits_packed_jit(
        c_in, s_in, f2_lut_i64, lay, is_rank0
    )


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


def _dealer_arith_rows_from_slots(r, r_u, rho_slots, lay: SumLayout, mode: str):
    """Build Z_{2^64} arithmetic rows SoA `(arith_words, n)` from slots."""
    k_masks, with_neg = mode_k_and_neg(mode)
    rows = []
    if lay.kind == "ltz":
        q = ((r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        sign_q = 1 - 2 * q
        rows.append(q[None, :])
        tau_0 = None
        if k_masks > 8:

            def _tau_for_t(rho_t):
                return jnp.concatenate(
                    [
                        _build_lut_rows(
                            rho_t[k], lk, theta_k, False, scale=sign_q
                        )
                        for k, (lk, theta_k) in enumerate(
                            zip(lay.l_ks, lay.theta_ks, strict=True)
                        )
                    ],
                    axis=0,
                )

            tau_all = jax.vmap(_tau_for_t)(rho_slots)
            tau_0 = tau_all[0]
            rows.append(tau_all.reshape(k_masks * lay.lut_words, -1))
        else:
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
        if k_masks > 8:
            tau_all = jax.vmap(
                lambda rt: _build_lut_rows(
                    rt[0], lay.l_ks[0], lay.theta_ks[0], True
                )
            )(rho_slots)
            rows.append(tau_all.reshape(k_masks * lay.lut_words, -1))
        else:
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


def _dealer_arith_rows(r, r_u, rho, lay: SumLayout, mode: str):
    """Build Z_{2^64} arithmetic rows SoA `(arith_words, n)` after cdf."""
    rho_slots = unpack_rho_jax(
        rho, lay, n=r.shape[0]
    )  # (k_masks, len(l_ks), n)
    return _dealer_arith_rows_from_slots(r, r_u, rho_slots, lay, mode)


@functools.partial(jax.jit, static_argnames=("lay", "mode"))
def dealer_material_parts_from_slots(
    r, rho_slots, lay: SumLayout, mode: str = "cmp"
):
    """Compute `(plane0_u64, arith_i64)` directly from unpacked `rho_slots`."""
    arith_words(lay, mode)
    n = r.shape[0]
    if n == 0:
        return (
            jnp.zeros((lay.n_blocks, 0), dtype=jnp.uint64),
            jnp.zeros((arith_words(lay, mode), 0), dtype=DATATYPE),
        )
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    plane0 = _build_plane0_words(r_u, lay)
    arith = _dealer_arith_rows_from_slots(r, r_u, rho_slots, lay, mode)
    return plane0, arith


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
    cdf_flat = (
        jnp.zeros((lay.cdf_words, n), dtype=jnp.uint64)
        .at[list(lay.block_plane_offsets), :]
        .set(plane0)
    )
    cdf_rows = jax.lax.bitcast_convert_type(cdf_flat, DATATYPE)
    arith_rows = _dealer_arith_rows(r, r_u, rho, lay, mode)
    return jnp.concatenate([cdf_rows, arith_rows], axis=0)


# ------------------------------------------------------------------------------
# Round-1 masked block sums (pure 1D SoA over elements, carry-shifted prev)
# ------------------------------------------------------------------------------


def _unpack_rho_list_u32(rho_2d, lay: SumLayout, n: int):
    """Unpack SoA `(rho_words, packed_n)` words into `M` 1D `(n,)` uint32s."""
    rho_u = jax.lax.bitcast_convert_type(rho_2d, jnp.uint64)
    if lay.rho_lanes == 1:
        return [
            (
                (rho_u[w_idx, :n] >> jnp.uint64(bit_off))
                & jnp.uint64((1 << lk) - 1)
            ).astype(jnp.uint32)
            for w_idx, bit_off, lk in lay.rho_slots
        ]
    elem = _expand_rho_lanes_jax(rho_u[0], lay, n)
    return [
        ((elem >> jnp.uint32(bit_off)) if bit_off else elem)
        & (jnp.uint32((1 << lk) - 1) if lk < 32 else jnp.uint32(0xFFFFFFFF))
        for _, bit_off, lk in lay.rho_slots
    ]


def _align_rho_chunk(chunk_size: int, lay: SumLayout) -> int:
    """Round `chunk_size` down to a positive multiple of `lay.rho_lanes`."""
    if chunk_size <= 0 or lay.rho_lanes <= 1:
        return chunk_size
    lanes = lay.rho_lanes
    return max(lanes, (chunk_size // lanes) * lanes)


def _align_wire_chunk(chunk_size: int, lay: SumLayout) -> int:
    """Round `chunk_size` down to a multiple of `lcm(64, lay.rho_lanes)`."""
    if chunk_size <= 0:
        return chunk_size
    step = math.lcm(64, lay.rho_lanes)
    return max(step, (chunk_size // step) * step)


def _select_1d_words(span_list, rel_idx, n_span: int):
    """Select 1D `(n,)` word per element from `n_span` 1D `(n,)` arrays."""
    if n_span == 1:
        return span_list[0]
    if n_span == 2:
        return jnp.where(
            (rel_idx & jnp.int32(1)) != 0, span_list[1], span_list[0]
        )
    if n_span <= 4:
        b0 = (rel_idx & jnp.int32(1)) != 0
        b1 = (rel_idx & jnp.int32(2)) != 0
        lo = jnp.where(b0, span_list[1], span_list[0])
        hi = jnp.where(b0, span_list[n_span - 1], span_list[2])
        return jnp.where(b1, hi, lo)
    if n_span <= 8:
        b0 = (rel_idx & jnp.int32(1)) != 0
        b1 = (rel_idx & jnp.int32(2)) != 0
        b2 = (rel_idx & jnp.int32(4)) != 0
        s = [span_list[min(j, n_span - 1)] for j in range(8)]
        p0 = jnp.where(b0, s[1], s[0])
        p1 = jnp.where(b0, s[3], s[2])
        p2 = jnp.where(b0, s[5], s[4])
        p3 = jnp.where(b0, s[7], s[6])
        lo = jnp.where(b1, p1, p0)
        hi = jnp.where(b1, p3, p2)
        return jnp.where(b2, hi, lo)
    return jnp.take_along_axis(span_list, rel_idx[None, :], axis=0)[0]


def _cdf_to_planes_bp(cdf_share, lay: SumLayout, word_bits: int):
    """Split `(cdf_words, n)` into per-block lists of `block_ls[b]` arrays."""
    cdf_u = jax.lax.bitcast_convert_type(cdf_share[: lay.cdf_words], jnp.uint64)
    if word_bits == 64:
        return [
            [
                cdf_u[lay.block_plane_offsets[b] + p]
                for p in range(lay.block_ls[b])
            ]
            for b in range(lay.n_blocks)
        ]
    planes_bp = []
    for b in range(lay.n_blocks):
        base = lay.block_plane_offsets[b]
        lb = lay.block_ls[b]
        planes_bp.append(
            [cdf_u[base + p].astype(jnp.uint32) for p in range(lb)]
        )
        planes_bp.append(
            [
                (cdf_u[base + p] >> jnp.uint64(32)).astype(jnp.uint32)
                for p in range(lb)
            ]
        )
    return planes_bp


def _sum_masked_sums_list_from_planes_bp(
    c, planes_bp, rho_2d, lay: SumLayout, is_rank0: bool, word_bits: int
):
    """Compute Round-1 masked block sums as a list of `M` 1D `(n,)` uint32s."""
    n = c.shape[0]
    rho_slots = _unpack_rho_list_u32(rho_2d, lay, n)
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    if word_bits == 64:
        word_dt = jnp.uint64
        shift_pow, bit_mask, top_shift = 6, 63, 63
        c_chunks = [
            (c_u >> jnp.uint64(lay.chunk_shifts[h])) & jnp.uint64((1 << w) - 1)
            for h, w in enumerate(lay.chunks)
        ]
    else:
        word_dt = jnp.uint32
        shift_pow, bit_mask, top_shift = 5, 31, 31
        c_lo = c_u.astype(jnp.uint32)
        c_hi = (c_u >> jnp.uint64(32)).astype(jnp.uint32)
        c_chunks = [
            _extract_chunk_u32(c_lo, c_hi, lay.chunk_shifts[h], w)
            for h, w in enumerate(lay.chunks)
        ]
    c_chunks_n = len(lay.chunks)
    r0 = jnp.uint32(1 if is_rank0 else 0)

    if lay.kind == "eqz":
        l0 = lay.l_ks[0]
        mask_0 = jnp.uint32((1 << l0) - 1)
        w0 = jnp.zeros((n,), dtype=jnp.uint32)
        for h, w in enumerate(lay.chunks):
            off = lay.chunk_offsets[h]
            lh = lay.chunk_ls[h]
            if w == 1:
                bo = word_dt(off & bit_mask)
                b_idx = off >> shift_pow
                eq_h = None
                for p in range(lh):
                    bp = (planes_bp[b_idx][p] >> bo) & word_dt(1)
                    if word_bits == 64:
                        bp = bp.astype(jnp.uint32)
                    eq_h = bp if p == 0 else (eq_h | (bp << jnp.uint32(p)))
                eq_h = jnp.where(c_chunks[h] == word_dt(0), r0 - eq_h, eq_h)
            else:
                b_lo = off >> shift_pow
                b_hi = (off + (1 << w) - 1) >> shift_pow
                n_span = b_hi - b_lo + 1
                if n_span == 1:
                    bo = word_dt(off & bit_mask) + c_chunks[h]
                    eq_h = None
                    for p in range(lh):
                        bp = (planes_bp[b_lo][p] >> bo) & word_dt(1)
                        if word_bits == 64:
                            bp = bp.astype(jnp.uint32)
                        eq_h = bp if p == 0 else (eq_h | (bp << jnp.uint32(p)))
                else:
                    idx = word_dt(off) + c_chunks[h]
                    rel = (idx >> word_dt(shift_pow)).astype(
                        jnp.int32
                    ) - jnp.int32(b_lo)
                    bo = idx & word_dt(bit_mask)
                    eq_h = None
                    for p in range(lh):
                        if n_span <= 8:
                            span_src = [
                                planes_bp[b][p] for b in range(b_lo, b_hi + 1)
                            ]
                        else:
                            span_src = jnp.stack(
                                [
                                    planes_bp[b][p]
                                    for b in range(b_lo, b_hi + 1)
                                ],
                                axis=0,
                            )
                        w_p = _select_1d_words(span_src, rel, n_span)
                        bp = (w_p >> bo) & word_dt(1)
                        if word_bits == 64:
                            bp = bp.astype(jnp.uint32)
                        eq_h = bp if p == 0 else (eq_h | (bp << jnp.uint32(p)))
            w0 = w0 + eq_h
        s0 = (w0 + rho_slots[0]) & mask_0
        return [s0]

    lts = []
    eqs = [jnp.zeros((n,), dtype=jnp.uint32)]
    for h, w in enumerate(lay.chunks):
        off = lay.chunk_offsets[h]
        ch = c_chunks[h]
        lh = lay.chunk_ls[h]
        mask_h = jnp.uint32((1 << lh) - 1)
        if w == 1:
            b_idx = off >> shift_pow
            bo = word_dt(off & bit_mask)
            v = None
            for p in range(lh):
                bp = (planes_bp[b_idx][p] >> bo) & word_dt(1)
                if word_bits == 64:
                    bp = bp.astype(jnp.uint32)
                v = bp if p == 0 else (v | (bp << jnp.uint32(p)))
            lts.append(jnp.where(ch == word_dt(0), v, jnp.uint32(0)))
            if h >= 1:
                eq_h = jnp.where(ch == word_dt(0), r0 - v, v)
                eqs.append(eq_h & mask_h)
            continue

        b_lo = off >> shift_pow
        b_hi = (off + (1 << w) - 1) >> shift_pow
        n_span = b_hi - b_lo + 1
        if n_span == 1:
            bo = word_dt(off & bit_mask) + ch
            v = None
            pv = None
            for p in range(lh):
                w_p = planes_bp[b_lo][p]
                bp = (w_p >> bo) & word_dt(1)
                if word_bits == 64:
                    bp = bp.astype(jnp.uint32)
                v = bp if p == 0 else (v | (bp << jnp.uint32(p)))
                if h >= 1:
                    pbp = ((w_p << word_dt(1)) >> bo) & word_dt(1)
                    if word_bits == 64:
                        pbp = pbp.astype(jnp.uint32)
                    pv = pbp if p == 0 else (pv | (pbp << jnp.uint32(p)))
            lts.append(v)
            if h >= 1:
                eq_h = jnp.where(ch > word_dt(0), pv - v, r0 - v)
                eqs.append(eq_h & mask_h)
            continue
        idx = word_dt(off) + ch
        rel = (idx >> word_dt(shift_pow)).astype(jnp.int32) - jnp.int32(b_lo)
        bo = idx & word_dt(bit_mask)
        if n_span <= 8:
            v = None
            pv = None
            for p in range(lh):
                span_p = [planes_bp[b][p] for b in range(b_lo, b_hi + 1)]
                w_p = _select_1d_words(span_p, rel, n_span)
                bp = (w_p >> bo) & word_dt(1)
                if word_bits == 64:
                    bp = bp.astype(jnp.uint32)
                v = bp if p == 0 else (v | (bp << jnp.uint32(p)))
                if h >= 1:
                    prev_p = [span_p[0] << word_dt(1)] + [
                        (span_p[j] << word_dt(1))
                        | (span_p[j - 1] >> word_dt(top_shift))
                        for j in range(1, n_span)
                    ]
                    pw_p = _select_1d_words(prev_p, rel, n_span)
                    pbp = (pw_p >> bo) & word_dt(1)
                    if word_bits == 64:
                        pbp = pbp.astype(jnp.uint32)
                    pv = pbp if p == 0 else (pv | (pbp << jnp.uint32(p)))
            lts.append(v)
            if h >= 1:
                eq_h = jnp.where(ch > word_dt(0), pv - v, r0 - v)
                eqs.append(eq_h & mask_h)
        else:
            if h >= 1:
                prev_ch = jnp.where(
                    ch > word_dt(0), ch - word_dt(1), word_dt(0)
                )
                prev_idx = word_dt(off) + prev_ch
                prev_rel = (prev_idx >> word_dt(shift_pow)).astype(
                    jnp.int32
                ) - jnp.int32(b_lo)
                prev_bo = prev_idx & word_dt(bit_mask)
            v = None
            pv = None
            for p in range(lh):
                span_arr = jnp.stack(
                    [planes_bp[b][p] for b in range(b_lo, b_hi + 1)], axis=0
                )
                w_p = jnp.take_along_axis(span_arr, rel[None, :], axis=0)[0]
                bp = (w_p >> bo) & word_dt(1)
                if word_bits == 64:
                    bp = bp.astype(jnp.uint32)
                v = bp if p == 0 else (v | (bp << jnp.uint32(p)))
                if h >= 1:
                    pw_p = jnp.take_along_axis(
                        span_arr, prev_rel[None, :], axis=0
                    )[0]
                    pbp = (pw_p >> prev_bo) & word_dt(1)
                    if word_bits == 64:
                        pbp = pbp.astype(jnp.uint32)
                    pv = pbp if p == 0 else (pv | (pbp << jnp.uint32(p)))
            lts.append(v)
            if h >= 1:
                eq_h = jnp.where(ch > word_dt(0), pv - v, r0 - v)
                eqs.append(eq_h & mask_h)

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
    return sks


def _sum_masked_sums_from_planes(
    c, cdf_share, rho_2d, lay: SumLayout, is_rank0: bool, word_bits: int
):
    """Compute Round-1 masked block sums SoA `(M, n)` u32 from `(cdf_w, n)`."""
    planes_bp = _cdf_to_planes_bp(cdf_share, lay, word_bits)
    return jnp.stack(
        _sum_masked_sums_list_from_planes_bp(
            c, planes_bp, rho_2d, lay, is_rank0, word_bits
        ),
        axis=0,
    )


def _sum_masked_sums_from_planes_u32(
    c, cdf_share, rho_2d, lay: SumLayout, is_rank0: bool
):
    """Compute Round-1 masked block sums SoA `(M, n)` u32 via u32 planes."""
    return _sum_masked_sums_from_planes(
        c, cdf_share, rho_2d, lay, is_rank0, word_bits=32
    )


def _sum_masked_sums_from_planes_u64(
    c, cdf_share, rho_2d, lay: SumLayout, is_rank0: bool
):
    """Compute Round-1 masked block sums SoA `(M, n)` u32 via u64 planes."""
    return _sum_masked_sums_from_planes(
        c, cdf_share, rho_2d, lay, is_rank0, word_bits=64
    )


def _sum_masked_sums_core(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool
):
    rho_2d = rho_share if rho_share.ndim == 2 else rho_share[0]
    word_bits = _sum_word_bits()
    planes_bp = _cdf_to_planes_bp(cdf_share, lay, word_bits)
    return jnp.stack(
        _sum_masked_sums_list_from_planes_bp(
            c, planes_bp, rho_2d, lay, is_rank0, word_bits
        ),
        axis=0,
    )


def _pack_slots_list_to_row_u32(sks, l_ks: tuple[int, ...]):
    """Combine `M` 1D `(n,)` masked-sum slot arrays into one `(n,)` uint32."""
    row_w = sks[0]
    slot_off = l_ks[0]
    for sk_arr, lk in zip(sks[1:], l_ks[1:], strict=True):
        row_w = row_w | (sk_arr << jnp.uint32(slot_off))
        slot_off += lk
    return row_w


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
    eff_chunk = _align_rho_chunk(chunk_size, lay)
    m_blocks = len(lay.l_ks)
    n_full = n // eff_chunk
    tail = n % eff_chunk
    n_main = n_full * eff_chunk
    rho_per_chunk = eff_chunk // lay.rho_lanes
    rho_main = n_full * rho_per_chunk
    rho_2d = rho_share if rho_share.ndim == 2 else rho_share[0]
    if n_full > 0:
        xs = (
            c[:n_main].reshape((n_full, eff_chunk)),
            cdf_share[: lay.cdf_words, :n_main]
            .reshape((lay.cdf_words, n_full, eff_chunk))
            .swapaxes(0, 1),
            rho_2d[:, :rho_main]
            .reshape((lay.rho_words, n_full, rho_per_chunk))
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
            rho_2d[:, rho_main:],
            lay,
            is_rank0,
        )
        out = jnp.concatenate([out, res], axis=1) if n_full > 0 else res
    return out


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "k_thresh", "c_is_stack")
)
def _sum_r1_raw_ffi(
    c,
    offsets_i64,
    cdf_share,
    rho_3d,
    lay: SumLayout,
    is_rank0: bool,
    k_thresh: int,
    c_is_stack: bool,
):
    n = c.shape[1] if c_is_stack else c.shape[0]
    m_blocks = len(lay.l_ks)
    meta = jnp.asarray(_sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_sum_r1_raw",
        jax.ShapeDtypeStruct((k_thresh, m_blocks, n), jnp.uint32),
        vmap_method="sequential",
    )(
        c,
        offsets_i64,
        cdf_share,
        rho_3d,
        meta,
        jnp.int64(is_rank0),
        jnp.int64(k_thresh),
        jnp.int64(c_is_stack),
    )


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "k_thresh", "c_is_stack")
)
def _sum_r1_wire_ffi(
    c,
    offsets_i64,
    cdf_share,
    rho_3d,
    lay: SumLayout,
    is_rank0: bool,
    k_thresh: int,
    c_is_stack: bool,
):
    n = c.shape[1] if c_is_stack else c.shape[0]
    n_words = (k_thresh * n * lay.r2_bits + 63) // 64
    meta = jnp.asarray(_sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_sum_r1_wire",
        jax.ShapeDtypeStruct((n_words,), DATATYPE),
        vmap_method="sequential",
    )(
        c,
        offsets_i64,
        cdf_share,
        rho_3d,
        meta,
        jnp.int64(is_rank0),
        jnp.int64(k_thresh),
        jnp.int64(c_is_stack),
    )


def sum_masked_sums(c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool):
    """Local Round-1 step: SoA `(M, n)` uint32 shares of `(W_k + rho_k)`."""
    if c.shape[0] == 0:
        return jnp.zeros((len(lay.l_ks), 0), dtype=jnp.uint32)
    if _step_sum_ffi_ok(lay):
        rho_3d = rho_share[None, :, :] if rho_share.ndim == 2 else rho_share
        out = _sum_r1_raw_ffi(
            c,
            jnp.zeros((1,), dtype=DATATYPE),
            cdf_share,
            rho_3d,
            lay,
            is_rank0,
            1,
            False,
        )
        return out[0]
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
    total_bits = sum(lay.l_ks)
    word_bits = _sum_word_bits()

    def _wire_blk(cb, tb, rb):
        planes_bp = _cdf_to_planes_bp(tb, lay, word_bits)
        sks = _sum_masked_sums_list_from_planes_bp(
            cb, planes_bp, rb, lay, is_rank0, word_bits
        )
        if total_bits <= 32:
            return _pack_row_words_u32_block(
                _pack_slots_list_to_row_u32(sks, lay.l_ks), total_bits
            )
        return _pack_mod_soa_block(jnp.stack(sks, axis=0), lay.l_ks)

    eff_chunk = _align_wire_chunk(chunk_size, lay)
    if eff_chunk <= 0 or n <= eff_chunk:
        return _wire_blk(c, cdf_share, rho_2d)
    n_full = n // eff_chunk
    tail = n % eff_chunk
    n_main = n_full * eff_chunk
    rho_per_chunk = eff_chunk // lay.rho_lanes
    rho_main = n_full * rho_per_chunk
    xs = (
        c[:n_main].reshape((n_full, eff_chunk)),
        cdf_share[: lay.cdf_words, :n_main]
        .reshape((lay.cdf_words, n_full, eff_chunk))
        .swapaxes(0, 1),
        rho_2d[:, :rho_main]
        .reshape((lay.rho_words, n_full, rho_per_chunk))
        .swapaxes(0, 1),
    )

    def step(_carry, item):
        cb, tb, rb = item
        return None, _wire_blk(cb, tb, rb)

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.reshape((-1,))
    if tail > 0:
        out = jnp.concatenate(
            [
                out,
                _wire_blk(
                    c[n_main:],
                    cdf_share[: lay.cdf_words, n_main:],
                    rho_2d[:, rho_main:],
                ),
            ],
            axis=0,
        )
    return out


def sum_masked_sums_wire(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool
):
    """Fused Round-1 masked sums + wire packing into 1D int64 words."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if _step_sum_ffi_ok(lay, wire=True):
        rho_3d = rho_share[None, :, :] if rho_share.ndim == 2 else rho_share
        return _sum_r1_wire_ffi(
            c,
            jnp.zeros((1,), dtype=DATATYPE),
            cdf_share,
            rho_3d,
            lay,
            is_rank0,
            1,
            False,
        )
    return _sum_masked_sums_wire_jit(
        c, cdf_share, rho_share, lay, is_rank0, _step_eval_chunk()
    )


def _sum_multi_masked_sums_core(
    c_stack, cdf_share, rho_multi_share, lay: SumLayout, is_rank0: bool
):
    """Fused Round-1 `(K, M, n)` uint32 shares reading `cdf_share` once."""
    k_thresh = c_stack.shape[0]
    word_bits = _sum_word_bits()
    planes_bp = _cdf_to_planes_bp(cdf_share, lay, word_bits)

    def _one_t(ct, rt):
        return jnp.stack(
            _sum_masked_sums_list_from_planes_bp(
                ct, planes_bp, rt, lay, is_rank0, word_bits
            ),
            axis=0,
        )

    if k_thresh > 8:
        if k_thresh * int(c_stack.shape[1]) <= 262144:
            return jax.vmap(_one_t)(c_stack, rho_multi_share)
        _, out = jax.lax.scan(
            lambda _, it: (None, _one_t(*it)),
            None,
            (c_stack, rho_multi_share),
        )
        return out
    return jnp.stack(
        [_one_t(c_stack[t], rho_multi_share[t]) for t in range(k_thresh)],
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
    eff_chunk = _align_rho_chunk(chunk_size, lay)
    m_blocks = len(lay.l_ks)
    n_full = n // eff_chunk
    tail = n % eff_chunk
    n_main = n_full * eff_chunk
    rho_per_chunk = eff_chunk // lay.rho_lanes
    rho_main = n_full * rho_per_chunk
    if n_full > 0:
        xs = (
            c_stack[:, :n_main]
            .reshape((k_thresh, n_full, eff_chunk))
            .swapaxes(0, 1),
            cdf_share[: lay.cdf_words, :n_main]
            .reshape((lay.cdf_words, n_full, eff_chunk))
            .swapaxes(0, 1),
            rho_multi_share[:, :, :rho_main]
            .reshape((k_thresh, lay.rho_words, n_full, rho_per_chunk))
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
            rho_multi_share[:, :, rho_main:],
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
    if _step_sum_ffi_ok(lay):
        return _sum_r1_raw_ffi(
            c_stack,
            jnp.zeros((1,), dtype=DATATYPE),
            cdf_share,
            rho_multi_share,
            lay,
            is_rank0,
            len(c_list),
            True,
        )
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
    k_thresh = int(offsets_i64.shape[0])
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    total_bits = sum(lay.l_ks)
    word_bits = _sum_word_bits()

    eff_chunk = _align_wire_chunk(chunk_size, lay)
    if total_bits <= 32:

        def _row_words_blk(cb, tb, rb):
            planes_bp = _cdf_to_planes_bp(tb, lay, word_bits)

            def _one_t(off_t, rt):
                return _pack_slots_list_to_row_u32(
                    _sum_masked_sums_list_from_planes_bp(
                        cb - off_t,
                        planes_bp,
                        rt,
                        lay,
                        is_rank0,
                        word_bits,
                    ),
                    lay.l_ks,
                )

            if k_thresh > 8:
                if k_thresh * int(cb.shape[0]) <= 262144:
                    return jax.vmap(_one_t)(offsets_i64, rb)
                return jax.lax.scan(
                    lambda _, it: (None, _one_t(*it)),
                    None,
                    (offsets_i64, rb),
                )[1]
            return jnp.stack(
                [_one_t(offsets_i64[t], rb[t]) for t in range(k_thresh)],
                axis=0,
            )

        if eff_chunk <= 0 or n <= eff_chunk:
            rw = _row_words_blk(c, cdf_share, rho_multi_share).reshape((-1,))
            return _pack_row_words_u32_block(rw, total_bits)

        n_full = n // eff_chunk
        tail = n % eff_chunk
        n_main = n_full * eff_chunk
        rho_per_chunk = eff_chunk // lay.rho_lanes
        rho_main = n_full * rho_per_chunk
        xs = (
            c[:n_main].reshape((n_full, eff_chunk)),
            cdf_share[: lay.cdf_words, :n_main]
            .reshape((lay.cdf_words, n_full, eff_chunk))
            .swapaxes(0, 1),
            rho_multi_share[:, :, :rho_main]
            .reshape((k_thresh, lay.rho_words, n_full, rho_per_chunk))
            .transpose(2, 0, 1, 3),
        )
        _, ys = jax.lax.scan(
            lambda _, item: (None, _row_words_blk(*item)),
            None,
            xs,
        )
        # ys: (n_full, k_thresh, eff_chunk) -> (k_thresh, n_main)
        rw_2d = ys.swapaxes(0, 1).reshape((k_thresh, n_main))
        if tail > 0:
            tail_ws = _row_words_blk(
                c[n_main:],
                cdf_share[: lay.cdf_words, n_main:],
                rho_multi_share[:, :, rho_main:],
            )
            rw_2d = jnp.concatenate([rw_2d, tail_ws], axis=1)
        rw = rw_2d.reshape((-1,))
        m_tot = k_thresh * n
        if m_tot <= eff_chunk:
            return _pack_row_words_u32_block(rw, total_bits)
        nf_p = m_tot // eff_chunk
        t_p = m_tot % eff_chunk
        nm_p = nf_p * eff_chunk
        _, wp = jax.lax.scan(
            lambda _, b: (None, _pack_row_words_u32_block(b, total_bits)),
            None,
            rw[:nm_p].reshape((nf_p, eff_chunk)),
        )
        out = wp.reshape((-1,))
        if t_p > 0:
            out = jnp.concatenate(
                [out, _pack_row_words_u32_block(rw[nm_p:], total_bits)], axis=0
            )
        return out

    if eff_chunk <= 0 or n <= eff_chunk:
        c_stack = c[None, :] - offsets_i64[:, None]
        s_k = _sum_multi_masked_sums_core(
            c_stack, cdf_share, rho_multi_share, lay, is_rank0
        )
        s_2d = jnp.moveaxis(s_k, 1, 0).reshape((m_blocks, k_thresh * n))
        return _pack_mod_soa_block(s_2d, lay.l_ks)
    n_full = n // eff_chunk
    tail = n % eff_chunk
    n_main = n_full * eff_chunk
    rho_per_chunk = eff_chunk // lay.rho_lanes
    rho_main = n_full * rho_per_chunk
    xs = (
        c[:n_main].reshape((n_full, eff_chunk)),
        cdf_share[: lay.cdf_words, :n_main]
        .reshape((lay.cdf_words, n_full, eff_chunk))
        .swapaxes(0, 1),
        rho_multi_share[:, :, :rho_main]
        .reshape((k_thresh, lay.rho_words, n_full, rho_per_chunk))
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
            rho_multi_share[:, :, rho_main:],
            lay,
            is_rank0,
        )
        s_k = jnp.concatenate([s_k, res], axis=2)
    s_2d = jnp.moveaxis(s_k, 1, 0).reshape((m_blocks, k_thresh * n))
    m_tot = k_thresh * n
    if m_tot <= eff_chunk:
        return _pack_mod_soa_block(s_2d, lay.l_ks)
    nf_p = m_tot // eff_chunk
    t_p = m_tot % eff_chunk
    nm_p = nf_p * eff_chunk
    _, wp = jax.lax.scan(
        lambda _, b: (None, _pack_mod_soa_block(b, lay.l_ks)),
        None,
        s_2d[:, :nm_p].reshape((m_blocks, nf_p, eff_chunk)).swapaxes(0, 1),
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
    if _step_sum_ffi_ok(lay, wire=True):
        return _sum_r1_wire_ffi(
            c,
            offsets_i64,
            cdf_share,
            rho_multi_share,
            lay,
            is_rank0,
            int(offsets_i64.shape[0]),
            False,
        )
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
    # Gather-free binary mux tree on CPU, GPU, and TPU (coalesced SoA reads).
    acc = jnp.zeros((s.shape[1],), dtype=DATATYPE)
    off = lut_offset
    for k, lk in enumerate(lay.l_ks):
        width_k = (1 << lk) - 1
        tbl_k = blk_share[off : off + width_k]  # (width_k, n)
        sk = s[k].astype(jnp.int32)
        val_0 = zero_terms[k] - jnp.sum(tbl_k, axis=0)
        if lk <= 5:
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


def _eval_lut_sum_batched(
    s, blk_share, lay: SumLayout, lut_offset: int, zero_coeffs
):
    """Evaluate `B` contiguous LUT sums sharing selector `s` `(M, n)`."""
    n = s.shape[1]
    b_cnt = zero_coeffs.shape[0]
    lw = lay.lut_words
    blks = blk_share[lut_offset : lut_offset + b_cnt * lw].reshape(
        (b_cnt, lw, n)
    )
    acc = jnp.zeros((b_cnt, n), dtype=DATATYPE)
    off = 0
    for k, (lk, dk) in enumerate(zip(lay.l_ks, lay.d_ks, strict=True)):
        width_k = (1 << lk) - 1
        tbl_k = blks[:, off : off + width_k, :]  # (B, width_k, n)
        sk = s[k].astype(jnp.int32)
        val_0 = jnp.int64(dk) * zero_coeffs - jnp.sum(tbl_k, axis=1)
        if lk <= 5:
            nodes = [val_0] + [tbl_k[:, j, :] for j in range(width_k)]
            for bit in range(lk):
                sel = ((sk & jnp.int32(1 << bit)) != 0)[None, :]
                nodes = [
                    jnp.where(sel, nodes[j + 1], nodes[j])
                    for j in range(0, len(nodes), 2)
                ]
            acc = acc + nodes[0]
        else:
            idx = jnp.maximum(sk - jnp.int32(1), jnp.int32(0))[None, None, :]
            val_nz = jnp.take_along_axis(tbl_k, idx, axis=1)[:, 0, :]
            acc = acc + jnp.where((sk == jnp.int32(0))[None, :], val_0, val_nz)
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


@functools.partial(
    jax.jit, static_argnames=("lay", "is_rank0", "lut_offset", "has_q")
)
def _sum_output_share_ffi(
    c,
    s,
    blk_share,
    q_arg,
    lay: SumLayout,
    is_rank0: bool,
    lut_offset: int,
    has_q: bool,
):
    meta = jnp.asarray(_sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_sum_r2_cmp",
        jax.ShapeDtypeStruct((c.shape[0],), DATATYPE),
        vmap_method="sequential",
    )(
        c,
        s,
        blk_share,
        q_arg,
        jnp.int64(has_q),
        jnp.int64(lut_offset),
        jnp.int64(is_rank0),
        meta,
    )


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
    if _step_sum_ffi_ok(lay):
        has_q = lay.kind == "ltz" and q_share is not None
        q_arg = q if has_q else jnp.zeros((0,), dtype=DATATYPE)
        return _sum_output_share_ffi(
            c, s, blk_share, q_arg, lay, is_rank0, int(off), has_q
        )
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


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _sum_ars_output_ffi(c, s, blk_share, lay: SumLayout, shift, is_rank0: bool):
    meta = jnp.asarray(_sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_sum_r2_ars",
        jax.ShapeDtypeStruct((c.shape[0],), DATATYPE),
        vmap_method="sequential",
    )(
        c,
        s,
        blk_share,
        jnp.asarray(shift, dtype=DATATYPE),
        jnp.int64(is_rank0),
        meta,
    )


def sum_ars_output_share(
    c, s, blk_share, lay: SumLayout, shift, is_rank0: bool
):
    """Fused Pi^sum ARS Round-2 borrow evaluation + ARS assembly."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if _step_sum_ffi_ok(lay):
        return _sum_ars_output_ffi(c, s, blk_share, lay, shift, is_rank0)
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


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "has_x"))
def _sum_relu_output_ffi(
    c,
    s,
    blk_share,
    r_share,
    x_arg,
    lay: SumLayout,
    is_rank0: bool,
    has_x: bool,
):
    n = c.shape[0]
    meta = jnp.asarray(_sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_sum_r2_relu",
        (
            jax.ShapeDtypeStruct((n,), DATATYPE),
            jax.ShapeDtypeStruct((n,), DATATYPE),
        ),
        vmap_method="sequential",
    )(
        c,
        s,
        blk_share,
        r_share,
        x_arg,
        jnp.int64(has_x),
        jnp.int64(is_rank0),
        meta,
    )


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
    has_x = x_share is not None
    if _step_sum_ffi_ok(lay):
        x_arg = x_share if has_x else jnp.zeros((0,), dtype=DATATYPE)
        return _sum_relu_output_ffi(
            c, s, blk_share, r_share, x_arg, lay, is_rank0, has_x
        )
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _sum_relu_output_block(
            c, s, blk_share, r_share, lay, is_rank0, x_share=x_share
        )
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
    if k_thresh > 8:
        n_b = int(c_stack.shape[1])
        lut_end = lut_base + k_thresh * lay.lut_words
        lut_3d = blk_share[lut_base:lut_end].reshape(
            k_thresh, lay.lut_words, n_b
        )

        def _one_out(ct, st, lt):
            return _sum_output_share_core(
                ct,
                st,
                lt,
                lay,
                is_rank0,
                lut_offset=0,
                q_share=q,
            )

        if k_thresh * n_b <= 262144:
            return jax.vmap(_one_out)(c_stack, s_stack, lut_3d)
        return jax.lax.scan(
            lambda _, it: (None, _one_out(*it)),
            None,
            (c_stack, s_stack, lut_3d),
        )[1]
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


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "c_is_stack"))
def _sum_multi_output_ffi(
    c_in,
    offsets_i64,
    s_stack,
    blk_share,
    lay: SumLayout,
    is_rank0: bool,
    c_is_stack: bool,
):
    k_thresh = s_stack.shape[0]
    n = s_stack.shape[2]
    meta = jnp.asarray(_sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_sum_r2_multi",
        jax.ShapeDtypeStruct((k_thresh, n), DATATYPE),
        vmap_method="sequential",
    )(
        c_in,
        offsets_i64,
        s_stack,
        blk_share,
        jnp.int64(c_is_stack),
        jnp.int64(is_rank0),
        meta,
    )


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
    if _step_sum_ffi_ok(lay):
        return _sum_multi_output_ffi(
            c_stack,
            jnp.zeros((1,), dtype=DATATYPE),
            s_stack,
            blk_share,
            lay,
            is_rank0,
            True,
        )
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
    if _step_sum_ffi_ok(lay):
        return _sum_multi_output_ffi(
            c, offsets_i64, s_stack, blk_share, lay, is_rank0, False
        )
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


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "with_neg"))
def _sum_ltz_abs_lt_output_ffi(
    c,
    w_int,
    s_3,
    blk_share,
    r_share,
    lay: SumLayout,
    is_rank0: bool,
    with_neg: bool,
):
    n = c.shape[0]
    meta = jnp.asarray(_sum_layout_meta_np(lay))
    target = "prix_step_sum_r2_gate3" if with_neg else "prix_step_sum_r2_gate2"
    out_shapes = (
        (
            jax.ShapeDtypeStruct((n,), DATATYPE),
            jax.ShapeDtypeStruct((n,), DATATYPE),
            jax.ShapeDtypeStruct((n,), DATATYPE),
        )
        if with_neg
        else (
            jax.ShapeDtypeStruct((n,), DATATYPE),
            jax.ShapeDtypeStruct((n,), DATATYPE),
        )
    )
    return jax.ffi.ffi_call(
        target,
        out_shapes,
        vmap_method="sequential",
    )(
        c,
        jnp.asarray(w_int, dtype=DATATYPE),
        s_3,
        blk_share,
        r_share,
        jnp.int64(is_rank0),
        meta,
    )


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
    if _step_sum_ffi_ok(lay):
        return _sum_ltz_abs_lt_output_ffi(
            c, w_int, s_3, blk_share, r_share, lay, is_rank0, with_neg
        )
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _sum_ltz_abs_lt_output_block(
            c, w_int, s_3, blk_share, r_share, lay, is_rank0, with_neg
        )
    return _sum_ltz_abs_lt_output_chunked(
        c, w_int, s_3, blk_share, r_share, lay, is_rank0, with_neg, chunk_size
    )

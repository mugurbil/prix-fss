#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Weighted chunk-sum 2-round Step kernels over Z_{2^64} (Pi^sum).

Combines monotonic step tables over Z_{2^{L_max}} (packed into L_max
64-entry uint64 bit-planes) with radix-weighted contiguous block sums
(Z_{2^{L_k}}) and omitted-zero folded threshold LUTs over Z_{2^64}.
"""

from dataclasses import dataclass
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from prix.step.kernels import DATATYPE
from prix.step.kernels import _step_eval_chunk
from prix.step.kernels import ars_finish
from prix.step.kernels import mode_k_and_neg

_BIT_SHIFTS_U64 = np.arange(64, dtype=np.uint64)

__all__ = [
    "SumLayout",
    "add_planes_mod2l_jax",
    "add_planes_mod2l_np",
    "arith_words",
    "ars_finish",
    "balanced_sum_layout",
    "block_width",
    "dealer_material",
    "fixed_sum_layout",
    "pack_rho_jax",
    "preproc_bits",
    "resolve_sum_layout",
    "sub_planes_mod2l_jax",
    "sub_planes_mod2l_np",
    "sum_ltz_abs_lt_masked_sums",
    "sum_ltz_abs_lt_output_shares",
    "sum_masked_sums",
    "sum_multi_masked_sums",
    "sum_multi_output_shares",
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
    entry_chunk: tuple[int, ...]
    entry_val: tuple[int, ...]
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
    e_chunk = []
    e_val = []
    bit_pos = 0
    off = 0
    for h, w in enumerate(chunks):
        shifts.append(bit_pos)
        offsets.append(off)
        if w == 1:
            e_chunk.append(h)
            e_val.append(1 if kind == "eqz" else 0)
            off += 1
        else:
            sz = 1 << w
            e_chunk.extend([h] * sz)
            e_val.extend(range(sz))
            off += sz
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
        entry_chunk=tuple(e_chunk),
        entry_val=tuple(e_val),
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
    """Total 64-bit columns per element in `blk` for `(lay, mode)`."""
    return lay.cdf_words + arith_words(lay, mode)


def preproc_bits(lay: SumLayout, n: int, mode: str) -> int:
    """Dealer/storage preprocessing bits per party for `n` elements."""
    k_masks, _ = mode_k_and_neg(mode)
    # r (1 word) + blk (cdf_words + arith_words) words + k_masks * r2_bits rho.
    return int(n) * (64 * (1 + block_width(lay, mode)) + k_masks * lay.r2_bits)


def add_planes_mod2l_jax(a_u64, b_u64, l_max: int):
    """Bit-parallel ``(a + b) mod 2^{l_max}`` across `(..., l_max)` planes."""
    if l_max == 1:
        return (a_u64 ^ b_u64)[..., :1]
    carry = jnp.zeros_like(a_u64[..., 0])
    out = []
    for p in range(l_max):
        ap = a_u64[..., p]
        bp = b_u64[..., p]
        out.append(ap ^ bp ^ carry)
        if p + 1 < l_max:
            carry = (ap & bp) | ((ap | bp) & carry)
    return jnp.stack(out, axis=-1)


def sub_planes_mod2l_jax(a_u64, b_u64, l_max: int):
    """Bit-parallel ``(a - b) mod 2^{l_max}`` across `(..., l_max)` planes."""
    if l_max == 1:
        return (a_u64 ^ b_u64)[..., :1]
    borrow = jnp.zeros_like(a_u64[..., 0])
    out = []
    for p in range(l_max):
        ap = a_u64[..., p]
        bp = b_u64[..., p]
        out.append(ap ^ bp ^ borrow)
        if p + 1 < l_max:
            borrow = (~ap & (bp | borrow)) | (bp & borrow)
    return jnp.stack(out, axis=-1)


def add_planes_mod2l_np(a_u64, b_u64, l_max: int):
    """NumPy bit-parallel ``(a + b) mod 2^{l_max}`` across `(..., l_max)`."""
    if l_max == 1:
        return (a_u64 ^ b_u64)[..., :1]
    out = np.empty_like(a_u64)
    carry = np.zeros(a_u64.shape[:-1], dtype=np.uint64)
    for p in range(l_max):
        ap = a_u64[..., p]
        bp = b_u64[..., p]
        out[..., p] = ap ^ bp ^ carry
        if p + 1 < l_max:
            carry = (ap & bp) | ((ap | bp) & carry)
    return out


def sub_planes_mod2l_np(a_u64, b_u64, l_max: int):
    """NumPy bit-parallel ``(a - b) mod 2^{l_max}`` across `(..., l_max)`."""
    if l_max == 1:
        return (a_u64 ^ b_u64)[..., :1]
    out = np.empty_like(a_u64)
    borrow = np.zeros(a_u64.shape[:-1], dtype=np.uint64)
    for p in range(l_max):
        ap = a_u64[..., p]
        bp = b_u64[..., p]
        out[..., p] = ap ^ bp ^ borrow
        if p + 1 < l_max:
            borrow = (~ap & (bp | borrow)) | (bp & borrow)
    return out


def unpack_rho_jax(rho_i64, lay: SumLayout):
    """Unpack `(..., rho_words)` words into `(..., len(l_ks))` uint64 slots."""
    rho_u = jax.lax.bitcast_convert_type(rho_i64, jnp.uint64)
    cols = []
    for w_idx, bit_off, lk in lay.rho_slots:
        mask = jnp.uint64((1 << lk) - 1)
        cols.append((rho_u[..., w_idx] >> jnp.uint64(bit_off)) & mask)
    return jnp.stack(cols, axis=-1)


def unpack_rho_np(rho_i64, lay: SumLayout):
    """NumPy unpack of `(..., rho_words)` words into `(..., len(l_ks))`."""
    rho_u = np.asarray(rho_i64, dtype=np.int64).view(np.uint64)
    cols = []
    for w_idx, bit_off, lk in lay.rho_slots:
        mask = np.uint64((1 << lk) - 1)
        cols.append((rho_u[..., w_idx] >> np.uint64(bit_off)) & mask)
    return np.stack(cols, axis=-1)


def pack_rho_jax(slots_u64, lay: SumLayout):
    """Pack `(..., len(l_ks))` slots into `(..., rho_words)` int64 words."""
    out_words = [
        jnp.zeros(slots_u64.shape[:-1], dtype=jnp.uint64)
        for _ in range(lay.rho_words)
    ]
    for k, (w_idx, bit_off, lk) in enumerate(lay.rho_slots):
        mask = jnp.uint64((1 << lk) - 1)
        part = (slots_u64[..., k] & mask) << jnp.uint64(bit_off)
        out_words[w_idx] = out_words[w_idx] | part
    stacked = jnp.stack(out_words, axis=-1)
    return jax.lax.bitcast_convert_type(stacked, DATATYPE)


def _build_lut_col(rho_k_u64, lk: int, theta_k: int, is_eq: bool, scale=None):
    """Build omitted-zero LUT columns `(n, 2^{lk} - 1)` in Z_{2^64}."""
    mk = 1 << lk
    z = jnp.arange(1, mk, dtype=jnp.uint64)[None, :]
    diff = (z - rho_k_u64[:, None]) & jnp.uint64(mk - 1)
    cond = (
        (diff == jnp.uint64(theta_k))
        if is_eq
        else (diff >= jnp.uint64(theta_k))
    )
    tbl = cond.astype(DATATYPE)
    if scale is not None:
        tbl = tbl * scale[:, None]
    return tbl


@functools.partial(jax.jit, static_argnames=("lay", "mode"))
def dealer_material(r, rho, lay: SumLayout, mode: str = "cmp"):
    """Compute cleartext dealer table `blk` of shape `(n, block_width)`.

    Columns are ``cdf`` bit-planes mod ``2^{L_max}`` followed by Z_{2^64}
    arithmetic columns for ``(q, tau_nz[, hq, h_nz])``, ``tau_nz`` (eqz), or
    ``(tau_nz, r_hi, r_msb)`` (ars).
    """
    k_masks, with_neg = mode_k_and_neg(mode)
    arith_words(lay, mode)  # validates (lay.kind, mode) compatibility
    n = r.shape[0]
    if n == 0:
        return jnp.zeros((0, block_width(lay, mode)), dtype=DATATYPE)

    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    r_chunks = jnp.stack(
        [
            (r_u >> jnp.uint64(lay.chunk_shifts[h])) & jnp.uint64((1 << w) - 1)
            for h, w in enumerate(lay.chunks)
        ],
        axis=1,
    )
    e_chunk = jnp.asarray(lay.entry_chunk, dtype=jnp.int32)
    e_val = jnp.asarray(lay.entry_val, dtype=jnp.uint64)[None, :]
    r_entry = r_chunks[:, e_chunk]
    bits = (e_val == r_entry) if lay.kind == "eqz" else (e_val < r_entry)
    pad = lay.n_blocks * 64 - lay.total_entries
    if pad > 0:
        bits = jnp.pad(bits, ((0, 0), (0, pad)))
    plane0 = jnp.sum(
        bits.reshape(n, lay.n_blocks, 64).astype(jnp.uint64)
        << jnp.asarray(_BIT_SHIFTS_U64)[None, None, :],
        axis=-1,
    )
    cdf_planes = (
        jnp.zeros((n, lay.n_blocks, lay.l_max), dtype=jnp.uint64)
        .at[:, :, 0]
        .set(plane0)
    )
    cdf_cols = jax.lax.bitcast_convert_type(
        cdf_planes.reshape(n, lay.cdf_words), DATATYPE
    )

    rho_slots = unpack_rho_jax(rho, lay)
    cols = [cdf_cols]

    if lay.kind == "ltz":
        q = ((r_u >> jnp.uint64(lay.nbits - 1)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        sign_q = 1 - 2 * q
        cols.append(q[:, None])
        tau_0 = None
        for t in range(k_masks):
            t_cols = []
            for k, (lk, theta_k) in enumerate(
                zip(lay.l_ks, lay.theta_ks, strict=True)
            ):
                t_cols.append(
                    _build_lut_col(
                        rho_slots[:, t, k], lk, theta_k, False, scale=sign_q
                    )
                )
            tau_t = jnp.concatenate(t_cols, axis=1)
            if t == 0:
                tau_0 = tau_t
            cols.append(tau_t)
        if with_neg:
            cols.append((r * q)[:, None])
            cols.append(tau_0 * r[:, None])
    elif lay.kind == "eqz":
        for t in range(k_masks):
            cols.append(
                _build_lut_col(
                    rho_slots[:, t, 0], lay.l_ks[0], lay.theta_ks[0], True
                )
            )
    else:
        for k, (lk, theta_k) in enumerate(
            zip(lay.l_ks, lay.theta_ks, strict=True)
        ):
            cols.append(_build_lut_col(rho_slots[:, 0, k], lk, theta_k, False))
        r_hi = (
            jnp.zeros_like(r)
            if lay.span == 64
            else (r_u >> jnp.uint64(lay.span)).astype(DATATYPE)
        )
        r_msb = (r_u >> jnp.uint64(63)).astype(DATATYPE)
        cols.append(r_hi[:, None])
        cols.append(r_msb[:, None])

    return jnp.concatenate(cols, axis=1)


def _lookup_cdf_planes(cdf_planes_u64, idx_u32, l_max: int):
    """Look up `(n, R)` table indices in `(n, n_blocks, l_max)` planes."""
    blk_idx = (idx_u32 >> jnp.uint32(6)).astype(jnp.int32)
    bit_off = (idx_u32 & jnp.uint32(63)).astype(jnp.uint64)
    words = jnp.take_along_axis(cdf_planes_u64, blk_idx[:, :, None], axis=1)
    bits = ((words >> bit_off[:, :, None]) & jnp.uint64(1)).astype(jnp.uint32)
    shifts = jnp.arange(l_max, dtype=jnp.uint32)[None, None, :]
    return jnp.sum(bits << shifts, axis=-1)


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _sum_masked_sums_block(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool
):
    """Compute Round-1 masked block sums `s_k` mod ``2^{l_k}``."""
    n = c.shape[0]
    rho_2d = rho_share if rho_share.ndim == 2 else rho_share[:, 0, :]
    rho_slots = unpack_rho_jax(rho_2d, lay).astype(jnp.uint32)
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    cdf_planes = jax.lax.bitcast_convert_type(
        cdf_share[:, : lay.cdf_words], jnp.uint64
    ).reshape(n, lay.n_blocks, lay.l_max)

    c_chunks = [
        (
            (c_u >> jnp.uint64(lay.chunk_shifts[h])) & jnp.uint64((1 << w) - 1)
        ).astype(jnp.uint32)
        for h, w in enumerate(lay.chunks)
    ]
    c_chunks_n = len(lay.chunks)
    idx_main = [
        jnp.full((n,), jnp.uint32(lay.chunk_offsets[h]), dtype=jnp.uint32)
        if lay.chunks[h] == 1
        else jnp.uint32(lay.chunk_offsets[h]) + c_chunks[h]
        for h in range(c_chunks_n)
    ]
    if lay.kind == "eqz":
        all_idx = jnp.stack(idx_main, axis=1)
        vals = _lookup_cdf_planes(cdf_planes, all_idx, lay.l_max)
        r0 = jnp.uint32(1 if is_rank0 else 0)
        mask_0 = jnp.uint32((1 << lay.l_ks[0]) - 1)
        w0 = jnp.zeros((n,), dtype=jnp.uint32)
        for h, w in enumerate(lay.chunks):
            v = vals[:, h]
            if w == 1:
                eq_h = jnp.where(c_chunks[h] == 0, r0 - v, v)
            else:
                eq_h = v
            w0 = w0 + eq_h
        s0 = (w0 + rho_slots[:, 0]) & mask_0
        return s0[:, None].astype(DATATYPE)

    idx_prev = [
        jnp.full((n,), jnp.uint32(lay.chunk_offsets[h]), dtype=jnp.uint32)
        if lay.chunks[h] == 1
        else jnp.uint32(lay.chunk_offsets[h])
        + jnp.where(c_chunks[h] > 0, c_chunks[h] - jnp.uint32(1), jnp.uint32(0))
        for h in range(1, c_chunks_n)
    ]
    all_idx = jnp.stack(idx_main + idx_prev, axis=1)
    vals = _lookup_cdf_planes(cdf_planes, all_idx, lay.l_max)

    r0 = jnp.uint32(1 if is_rank0 else 0)
    mask_max = jnp.uint32((1 << lay.l_max) - 1)
    lts = []
    eqs = [jnp.zeros((n,), dtype=jnp.uint32)]
    for h, w in enumerate(lay.chunks):
        v = vals[:, h]
        if w == 1:
            lt_h = jnp.where(c_chunks[h] == 0, v, jnp.uint32(0))
        else:
            lt_h = v
        lts.append(lt_h)
        if h >= 1:
            if w == 1:
                eq_h = jnp.where(c_chunks[h] == 0, r0 - v, v)
            else:
                pv = vals[:, c_chunks_n + h - 1]
                eq_h = jnp.where(c_chunks[h] > 0, pv - v, r0 - v)
            eqs.append(eq_h & mask_max)

    sks = []
    for k, (a_k, b_k, lk) in enumerate(
        zip(lay.a_ks, lay.b_ks, lay.l_ks, strict=True)
    ):
        ext_eq = jnp.zeros((n,), dtype=jnp.uint32)
        for j in range(b_k + 1, c_chunks_n):
            ext_eq = ext_eq + eqs[j]
        wk = ext_eq << jnp.uint32(b_k - a_k)
        for m in range(b_k - a_k + 1):
            wk = wk + (lts[a_k + m] << jnp.uint32(m))
        for m in range(1, b_k - a_k + 1):
            wk = wk + (eqs[a_k + m] << jnp.uint32(m - 1))
        mask_k = jnp.uint32((1 << lk) - 1)
        sks.append((wk + rho_slots[:, k]) & mask_k)

    return jnp.stack(sks, axis=1).astype(DATATYPE)


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _sum_masked_sums_chunked(
    c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool, chunk_size: int
):
    n = c.shape[0]
    m_blocks = len(lay.l_ks)
    n_full = n // chunk_size
    tail = n % chunk_size
    out = jnp.zeros((n, m_blocks), dtype=DATATYPE)

    def body(i, acc):
        start = i * chunk_size
        cb = jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0)
        tb = jax.lax.dynamic_slice_in_dim(cdf_share, start, chunk_size, axis=0)
        rb = jax.lax.dynamic_slice_in_dim(rho_share, start, chunk_size, axis=0)
        res = _sum_masked_sums_block(cb, tb, rb, lay, is_rank0)
        return jax.lax.dynamic_update_slice_in_dim(acc, res, start, axis=0)

    if n_full > 0:
        out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        start = n_full * chunk_size
        res = _sum_masked_sums_block(
            c[start:], cdf_share[start:], rho_share[start:], lay, is_rank0
        )
        out = out.at[start:].set(res)
    return out


def sum_masked_sums(c, cdf_share, rho_share, lay: SumLayout, is_rank0: bool):
    """Local Round-1 step: ``s_k = (W_k + rho_k) mod 2^{L_k}`` shares."""
    if c.shape[0] == 0:
        return jnp.zeros((0, len(lay.l_ks)), dtype=DATATYPE)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _sum_masked_sums_block(c, cdf_share, rho_share, lay, is_rank0)
    return _sum_masked_sums_chunked(
        c, cdf_share, rho_share, lay, is_rank0, chunk_size
    )


def sum_multi_masked_sums(
    c_list, cdf_share, rho_multi_share, lay: SumLayout, is_rank0: bool
):
    """Compute Round-1 ``(K, n, M)`` shares sharing ``cdf_share``."""
    if not c_list:
        return jnp.zeros((0, cdf_share.shape[0], len(lay.l_ks)), dtype=DATATYPE)
    return jnp.stack(
        [
            sum_masked_sums(
                c_list[t], cdf_share, rho_multi_share[:, t, :], lay, is_rank0
            )
            for t in range(len(c_list))
        ],
        axis=0,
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


def _eval_lut_sum(s, blk_share, lay: SumLayout, lut_offset: int, zero_terms):
    """Reconstruct omitted-0 LUT lookup sum across all blocks."""
    acc = jnp.zeros((s.shape[0],), dtype=DATATYPE)
    off = lut_offset
    for k, lk in enumerate(lay.l_ks):
        width_k = (1 << lk) - 1
        tbl_k = blk_share[:, off : off + width_k]
        sk = s[:, k].astype(jnp.int32)
        idx = jnp.maximum(sk - jnp.int32(1), jnp.int32(0))[:, None]
        val_nz = jnp.take_along_axis(tbl_k, idx, axis=1)[:, 0]
        val_0 = zero_terms[k] - jnp.sum(tbl_k, axis=1)
        acc = acc + jnp.where(sk == jnp.int32(0), val_0, val_nz)
        off += width_k
    return acc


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
    n = c.shape[0]
    if lay.kind == "ltz":
        q = blk_share[:, lay.cdf_words] if q_share is None else q_share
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
    n_full = n // chunk_size
    tail = n % chunk_size
    out = jnp.zeros((n,), dtype=DATATYPE)

    def body(i, acc):
        start = i * chunk_size
        cb = jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0)
        sb = jax.lax.dynamic_slice_in_dim(s, start, chunk_size, axis=0)
        lb = jax.lax.dynamic_slice(
            blk_share, (start, lut_offset), (chunk_size, lay.lut_words)
        )
        qb = (
            None
            if q_share is None
            else jax.lax.dynamic_slice_in_dim(
                q_share, start, chunk_size, axis=0
            )
        )
        res = _sum_output_share_block(
            cb, sb, lb, lay, is_rank0, lut_offset=0, q_share=qb
        )
        return jax.lax.dynamic_update_slice_in_dim(acc, res, start, axis=0)

    if n_full > 0:
        out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        start = n_full * chunk_size
        res = _sum_output_share_block(
            c[start:],
            s[start:],
            blk_share[start:, lut_offset : lut_offset + lay.lut_words],
            lay,
            is_rank0,
            lut_offset=0,
            q_share=None if q_share is None else q_share[start:],
        )
        out = out.at[start:].set(res)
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
        q = blk_share[:, lay.cdf_words] if q_share is None else q_share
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
    off = lay.cdf_words
    q = blk_share[:, off]
    tau_off = off + 1
    hq = blk_share[:, off + 1 + lay.lut_words]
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
    n_full = n // chunk_size
    tail = n % chunk_size
    z_out = jnp.zeros((n,), dtype=DATATYPE)
    r_out = jnp.zeros((n,), dtype=DATATYPE)

    def body(i, acc):
        z_a, r_a = acc
        start = i * chunk_size
        xb = (
            jax.lax.dynamic_slice_in_dim(x_share, start, chunk_size, axis=0)
            if has_x
            else None
        )
        zb, rb = _sum_relu_output_block(
            jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0),
            jax.lax.dynamic_slice_in_dim(s, start, chunk_size, axis=0),
            jax.lax.dynamic_slice_in_dim(blk_share, start, chunk_size, axis=0),
            jax.lax.dynamic_slice_in_dim(r_share, start, chunk_size, axis=0),
            lay,
            is_rank0,
            x_share=xb,
        )
        return (
            jax.lax.dynamic_update_slice_in_dim(z_a, zb, start, axis=0),
            jax.lax.dynamic_update_slice_in_dim(r_a, rb, start, axis=0),
        )

    if n_full > 0:
        z_out, r_out = jax.lax.fori_loop(0, n_full, body, (z_out, r_out))
    if tail > 0:
        start = n_full * chunk_size
        xb = x_share[start:] if has_x else None
        zb, rb = _sum_relu_output_block(
            c[start:],
            s[start:],
            blk_share[start:],
            r_share[start:],
            lay,
            is_rank0,
            x_share=xb,
        )
        z_out = z_out.at[start:].set(zb)
        r_out = r_out.at[start:].set(rb)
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


def sum_multi_output_shares(
    c_list, s_stack, blk_share, lay: SumLayout, is_rank0: bool
):
    """Local Round-2 `(K, n)` shares for multi-threshold weighted sums."""
    if not c_list:
        return jnp.zeros((0, blk_share.shape[0]), dtype=DATATYPE)
    q = blk_share[:, lay.cdf_words] if lay.kind == "ltz" else None
    lut_base = lay.cdf_words + (1 if lay.kind == "ltz" else 0)
    return jnp.stack(
        [
            sum_output_share(
                c_list[t],
                s_stack[t],
                blk_share,
                lay,
                is_rank0,
                lut_offset=lut_base + t * lay.lut_words,
                q_share=q,
            )
            for t in range(len(c_list))
        ],
        axis=0,
    )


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
    w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
    w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
    q = blk_share[:, lay.cdf_words]
    tau_base = lay.cdf_words + 1

    z1 = _sum_output_share_block(
        c - w_i64,
        s_3[1],
        blk_share,
        lay,
        is_rank0,
        lut_offset=tau_base + lay.lut_words,
        q_share=q,
    )
    z2 = _sum_output_share_block(
        c + w_m1,
        s_3[2],
        blk_share,
        lay,
        is_rank0,
        lut_offset=tau_base + 2 * lay.lut_words,
        q_share=q,
    )
    check = z1 - z2

    z0 = _sum_output_share_block(
        c, s_3[0], blk_share, lay, is_rank0, lut_offset=tau_base, q_share=q
    )
    if not with_neg:
        return z0, check

    hq_col = tau_base + 3 * lay.lut_words
    hq = blk_share[:, hq_col]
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
    n_full = n // chunk_size
    tail = n % chunk_size
    n_out = 3 if with_neg else 2
    init = tuple(jnp.zeros((n,), dtype=DATATYPE) for _ in range(n_out))

    def body(i, acc):
        start = i * chunk_size
        res = _sum_ltz_abs_lt_output_block(
            jax.lax.dynamic_slice_in_dim(c, start, chunk_size, axis=0),
            w_int,
            jax.lax.dynamic_slice_in_dim(s_3, start, chunk_size, axis=1),
            jax.lax.dynamic_slice_in_dim(blk_share, start, chunk_size, axis=0),
            jax.lax.dynamic_slice_in_dim(r_share, start, chunk_size, axis=0),
            lay,
            is_rank0,
            with_neg,
        )
        return tuple(
            jax.lax.dynamic_update_slice_in_dim(a, b, start, axis=0)
            for a, b in zip(acc, res, strict=True)
        )

    out = jax.lax.fori_loop(0, n_full, body, init) if n_full > 0 else init
    if tail > 0:
        start = n_full * chunk_size
        res = _sum_ltz_abs_lt_output_block(
            c[start:],
            w_int,
            s_3[:, start:],
            blk_share[start:],
            r_share[start:],
            lay,
            is_rank0,
            with_neg,
        )
        out = tuple(a.at[start:].set(b) for a, b in zip(out, res, strict=True))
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

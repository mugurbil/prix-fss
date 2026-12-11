#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""64-to-1 bit-packing and gather-free static-period binary/mod reveal."""

import functools
import math
import sys

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.runtime.csrc_loader import ensure_step_sum_ffi
from prix.runtime.csrc_loader import step_c_enabled

DATATYPE = jnp.int64

# NumPy literals avoid eagerly initializing JAX/XLA backends on `import prix`.
_BIT_SHIFTS_U64 = np.arange(64, dtype=np.uint64)
_BIT_SHIFTS_U32 = np.arange(32, dtype=np.uint32)


@jax.jit
def _pack_bits_1d_jit(padded_u64):
    """Packs a 1D uint64 array of {0,1} values into 64-bit words."""
    blocks = (padded_u64 & jnp.uint64(1)).reshape(-1, 64)
    shifted = blocks << _BIT_SHIFTS_U64[None, :]
    packed = jnp.sum(shifted, axis=1)
    return jax.lax.bitcast_convert_type(packed, DATATYPE)


@functools.partial(jax.jit, static_argnames=("n_orig",))
def _unpack_bits_1d_jit(packed_i64, n_orig: int):
    """Unpacks a 1D int64 array of packed bits into n_orig values in {0, 1}."""
    packed_u64 = jax.lax.bitcast_convert_type(packed_i64, jnp.uint64)
    bits_2d = (packed_u64[:, None] >> _BIT_SHIFTS_U64[None, :]) & jnp.uint64(1)
    return bits_2d.reshape(-1)[:n_orig].astype(DATATYPE)


def pack_bits(bit_share):
    """Packs an arbitrary-shape {0, 1} array into a 64x smaller 1D array."""
    from prix.diagnostics.cost_model import _MetaShare

    if isinstance(bit_share, _MetaShare):
        n = bit_share.size
        return _MetaShare(((n + 63) // 64 if n > 0 else 0,), np.int64)
    flat = jnp.asarray(bit_share, dtype=DATATYPE).reshape(-1)
    n = flat.shape[0]
    if n == 0:
        return flat
    rem = n % 64
    if rem != 0:
        flat = jnp.pad(flat, (0, 64 - rem))
    return _pack_bits_1d_jit(jax.lax.bitcast_convert_type(flat, jnp.uint64))


def unpack_bits(packed_i64, shape):
    """Unpacks a 1D packed int64 array back to `shape` with values in {0, 1}."""
    from prix.diagnostics.cost_model import _MetaShare

    if isinstance(packed_i64, _MetaShare):
        return _MetaShare(shape, np.int64)
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return jnp.zeros(shape, dtype=DATATYPE)
    flat = _unpack_bits_1d_jit(packed_i64, n)
    return flat.reshape(shape)


def reveal_packed_bits(bit_share, async_op: bool = False):
    """Reveals a binary-shared {0, 1} tensor via bit-packed all_reduce."""
    shape = bit_share.shape
    packed = pack_bits(bit_share)
    if async_op:
        from prix.communicator import AsyncCommHandle

        h = comm.get().all_reduce(packed, op="bxor", async_op=True)
        return AsyncCommHandle(
            lambda: unpack_bits(h.wait(), shape), h.is_completed
        )
    revealed_packed = comm.get().all_reduce(packed, op="bxor")
    return unpack_bits(revealed_packed, shape)


# Exact multiple of 64; 2M covers 3x FFN gates on CPU without lax.scan.
_MOD_CHUNK_ROWS = 1 << 21
# Divides 98304, 196608, 393216, 131072, 524288 (tail == 0 on BERT/GPT/LLaMA).
_MOD_CHUNK_ROWS_TPU = 32768
_MOD_CHUNK_ROWS_GPU = 524288  # Avoids splitting 393K BERT-base rows on GPU.


def _mod_chunk_rows() -> int:
    backend = jax.default_backend()
    if backend == "tpu":
        return int(_MOD_CHUNK_ROWS_TPU)
    if backend != "cpu":
        return int(_MOD_CHUNK_ROWS_GPU)
    return int(_MOD_CHUNK_ROWS)


def _u32_pairs_to_i64(words_u32):
    """Combine even-length 1D uint32 words into 1D int64 little-endian words."""
    pairs = words_u32.reshape(-1, 2)
    lo = pairs[:, 0].astype(jnp.uint64)
    hi = pairs[:, 1].astype(jnp.uint64)
    return jax.lax.bitcast_convert_type(lo | (hi << jnp.uint64(32)), DATATYPE)


def _i64_to_u32_flat(words_i64):
    """Split `(..., n_words)` int64 into `(..., 2 * n_words)` uint32 words."""
    u64 = jax.lax.bitcast_convert_type(words_i64, jnp.uint64)
    lo = u64.astype(jnp.uint32)
    hi = (u64 >> jnp.uint64(32)).astype(jnp.uint32)
    return jnp.stack([lo, hi], axis=-1).reshape(u64.shape[:-1] + (-1,))


def _bitcast_bytes_supported() -> bool:
    """Whether little-endian byte/u16 bitcast pack/unpack is supported."""
    return sys.byteorder == "little" and jax.default_backend() in ("cpu", "gpu")


def _pack_row_words_u32_block(row_words_u32, bits_per_row: int):
    """Pack `(m,)` `bits_per_row`-bit uint32 words (`b <= 32`) into int64s.

    Uses minimal static period `period = 32 // gcd(b, 32)` (`wpp = b // gcd`)
    in pure 32-bit arithmetic with zero dynamic shifts or gathers. Element `i`,
    bit `v` lands at global bit `i * b + v`, bit-identical to `pack_bits`.
    """
    m = row_words_u32.shape[0]
    b = int(bits_per_row)
    n_out = (m * b + 63) // 64
    if b == 1:
        rem = m % 64
        padded = jnp.pad(row_words_u32, (0, 64 - rem)) if rem else row_words_u32
        blocks = (padded & jnp.uint32(1)).reshape(-1, 32)
        packed_u32 = jnp.sum(blocks << _BIT_SHIFTS_U32[None, :], axis=1)
        return _u32_pairs_to_i64(packed_u32[: 2 * n_out])
    if b == 8 and _bitcast_bytes_supported():
        u8 = (row_words_u32 & jnp.uint32(0xFF)).astype(jnp.uint8)
        rem = m % 8
        if rem:
            u8 = jnp.pad(u8, (0, 8 - rem))
        return jax.lax.bitcast_convert_type(u8.reshape(-1, 8), DATATYPE)

    if b == 16 and _bitcast_bytes_supported():
        u16 = (row_words_u32 & jnp.uint32(0xFFFF)).astype(jnp.uint16)
        rem = m % 4
        if rem:
            u16 = jnp.pad(u16, (0, 4 - rem))
        return jax.lax.bitcast_convert_type(u16.reshape(-1, 4), DATATYPE)

    mask = jnp.uint32((1 << b) - 1) if b < 32 else jnp.uint32(0xFFFFFFFF)
    masked = row_words_u32 & mask
    if b == 32:
        if m % 2:
            masked = jnp.pad(masked, (0, 1))
        return _u32_pairs_to_i64(masked[: 2 * n_out])

    g = math.gcd(b, 32)
    period = 32 // g
    wpp = b // g
    rem = m % period
    if rem:
        masked = jnp.pad(masked, (0, period - rem))
    # Transpose to (period, n_groups) so n_groups is minor (TPU/GPU/CPU).
    rows_t = masked.reshape(-1, period).T
    if wpp == 1:
        packed_u32 = rows_t[0]
        for r in range(1, period):
            packed_u32 = packed_u32 | (rows_t[r] << jnp.uint32(r * b))
    else:
        out_words = []
        for w in range(wpp):
            bit_lo = 32 * w
            bit_hi = bit_lo + 32
            r_start = bit_lo // b
            r_end = min(period - 1, (bit_hi - 1) // b)
            acc = None
            for r in range(r_start, r_end + 1):
                delta = r * b - bit_lo
                if delta == 0:
                    term = rows_t[r]
                elif delta > 0:
                    term = rows_t[r] << jnp.uint32(delta)
                else:
                    term = rows_t[r] >> jnp.uint32(-delta)
                acc = term if acc is None else (acc | term)
            out_words.append(acc)
        packed_u32 = jnp.stack(out_words, axis=1).reshape(-1)
    need_u32 = 2 * n_out
    if packed_u32.shape[0] < need_u32:
        packed_u32 = jnp.pad(packed_u32, (0, need_u32 - packed_u32.shape[0]))
    return _u32_pairs_to_i64(packed_u32[:need_u32])


def _pack_row_words_u64_block(row_words_u64, bits_per_row: int):
    """Pack `(m,)` `bits_per_row`-bit uint64 words into 1D int64 wire words.

    Element `i`, bit `v` (`0 <= v < bits_per_row`) lands at global bit
    `i * bits_per_row + v`, bit-identical to `pack_bits` on `(m, bits_per_row)`.
    """
    b = int(bits_per_row)
    if b <= 32:
        return _pack_row_words_u32_block(row_words_u64.astype(jnp.uint32), b)
    if b == 64:
        return jax.lax.bitcast_convert_type(row_words_u64, DATATYPE)

    m = row_words_u64.shape[0]
    n_out = (m * b + 63) // 64
    mask = jnp.uint64((1 << b) - 1)
    masked = row_words_u64 & mask
    g = math.gcd(b, 64)
    period = 64 // g
    wpp = b // g
    rem = m % period
    if rem:
        masked = jnp.pad(masked, (0, period - rem))
    rows_t = masked.reshape(-1, period).T
    out_words = []
    for w in range(wpp):
        bit_lo = 64 * w
        bit_hi = bit_lo + 64
        r_start = bit_lo // b
        r_end = min(period - 1, (bit_hi - 1) // b)
        acc = None
        for r in range(r_start, r_end + 1):
            delta = r * b - bit_lo
            if delta == 0:
                term = rows_t[r]
            elif delta > 0:
                term = rows_t[r] << jnp.uint64(delta)
            else:
                term = rows_t[r] >> jnp.uint64(-delta)
            acc = term if acc is None else (acc | term)
        out_words.append(acc)
    packed = jnp.stack(out_words, axis=1).reshape(-1)[:n_out]
    return jax.lax.bitcast_convert_type(packed, DATATYPE)


@functools.partial(jax.jit, static_argnames=("bits_per_row", "chunk_rows"))
def _pack_row_words_jit(row_words, bits_per_row: int, chunk_rows: int):
    """Chunked `jax.lax.scan` packer for `(m,)` `bits_per_row`-bit words."""
    m = row_words.shape[0]
    if m <= chunk_rows:
        return _pack_row_words_u64_block(row_words, bits_per_row)
    n_full = m // chunk_rows
    tail = m % chunk_rows
    n_main = n_full * chunk_rows
    xs = row_words[:n_main].reshape((n_full, chunk_rows))

    def step(_carry, blk):
        return None, _pack_row_words_u64_block(blk, bits_per_row)

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.reshape((-1,))
    if tail > 0:
        tail_words = _pack_row_words_u64_block(row_words[n_main:], bits_per_row)
        out = jnp.concatenate([out, tail_words], axis=0)
    return out


def _unpack_row_words_u32_static_block(
    words_u32, n_rows: int, bits_per_row: int
):
    """Gather-free static-period unpack into `(n_rows,)` uint32 (`b <= 32`)."""
    b = int(bits_per_row)
    mask = jnp.uint32((1 << b) - 1) if b < 32 else jnp.uint32(0xFFFFFFFF)
    g = math.gcd(b, 32)
    period = 32 // g
    wpp = b // g
    n_groups = (n_rows + period - 1) // period
    need_u32 = n_groups * wpp
    if words_u32.shape[0] < need_u32:
        words_u32 = jnp.pad(words_u32, (0, need_u32 - words_u32.shape[0]))
    if wpp == 1:
        if period == 1:
            return words_u32[:n_rows]
        w0 = words_u32[:need_u32]
        cols = [
            ((w0 >> jnp.uint32(r * b)) if r else w0) & mask
            for r in range(period)
        ]
        return jnp.stack(cols, axis=1).reshape(-1)[:n_rows]
    # Transpose to (wpp, n_groups) so n_groups is minor (coalesced & zero-pad).
    w = words_u32[:need_u32].reshape(n_groups, wpp).T
    cols = []
    for r in range(period):
        bit_lo = r * b
        wi = bit_lo // 32
        bo = bit_lo % 32
        lo = (w[wi] >> jnp.uint32(bo)) if bo else w[wi]
        if bo + b > 32:
            val = (lo | (w[wi + 1] << jnp.uint32(32 - bo))) & mask
        elif b == 32:
            val = lo
        else:
            val = lo & mask
        cols.append(val)
    return jnp.stack(cols, axis=1).reshape(-1)[:n_rows]


def _unpack_row_words_u64_static_block(
    words_u64, n_rows: int, bits_per_row: int
):
    """Gather-free static-period unpack into `(n_rows,)` uint64 (`b <= 64`)."""
    b = int(bits_per_row)
    if b == 64:
        if words_u64.shape[0] < n_rows:
            words_u64 = jnp.pad(words_u64, (0, n_rows - words_u64.shape[0]))
        return words_u64[:n_rows]
    mask = jnp.uint64((1 << b) - 1)
    g = math.gcd(b, 64)
    period = 64 // g
    wpp = b // g
    n_groups = (n_rows + period - 1) // period
    need_u64 = n_groups * wpp
    if words_u64.shape[0] < need_u64:
        words_u64 = jnp.pad(words_u64, (0, need_u64 - words_u64.shape[0]))
    w = words_u64[:need_u64].reshape(n_groups, wpp).T
    cols = []
    for r in range(period):
        bit_lo = r * b
        wi = bit_lo // 64
        bo = bit_lo % 64
        lo = (w[wi] >> jnp.uint64(bo)) if bo else w[wi]
        if bo + b > 64:
            val = (lo | (w[wi + 1] << jnp.uint64(64 - bo))) & mask
        else:
            val = lo & mask
        cols.append(val)
    return jnp.stack(cols, axis=1).reshape(-1)[:n_rows]


@functools.partial(
    jax.jit,
    static_argnames=("n_rows", "bits_per_row", "chunk_rows", "out_u32"),
)
def _unpack_row_words_jit(
    packed_i64,
    n_rows: int,
    bits_per_row: int,
    chunk_rows: int,
    out_u32: bool = False,
):
    """Gather-free unpack of 1D int64 wire words into `(n_rows,)` bitmasks."""
    b = int(bits_per_row)
    use_u32 = b <= 32
    if use_u32:
        words = _i64_to_u32_flat(packed_i64)
        words_per_chunk = (chunk_rows // 32) * b
        unpack_blk = _unpack_row_words_u32_static_block
    else:
        words = jax.lax.bitcast_convert_type(packed_i64, jnp.uint64)
        words_per_chunk = (chunk_rows // 64) * b
        unpack_blk = _unpack_row_words_u64_static_block

    if n_rows <= chunk_rows:
        out = unpack_blk(words, n_rows, b)
    else:
        n_full = n_rows // chunk_rows
        tail = n_rows % chunk_rows
        n_main = n_full * chunk_rows
        w_main = n_full * words_per_chunk
        xs = words[:w_main].reshape((n_full, words_per_chunk))

        def step(_carry, w_blk):
            return None, unpack_blk(w_blk, chunk_rows, b)

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.reshape((n_main,))
        if tail > 0:
            res = unpack_blk(words[w_main:], tail, b)
            out = jnp.concatenate([out, res], axis=0)

    if out_u32 and use_u32:
        return out
    return out.astype(jnp.uint64) if use_u32 else out


def pack_row_bits_u64(row_words, bits_per_row: int):
    """Pack `(...,)` `bits_per_row`-bit uint32/uint64 words into 1D int64s."""
    from prix.diagnostics.cost_model import _MetaShare

    b = int(bits_per_row)
    if not (0 <= b <= 64):
        raise ValueError(f"bits_per_row must be in [0, 64], got {b}")
    if isinstance(row_words, _MetaShare):
        n = row_words.size * b
        return _MetaShare(((n + 63) // 64 if n > 0 else 0,), np.int64)
    flat = row_words.reshape(-1)
    if flat.shape[0] == 0 or b == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if b <= 32:
        if flat.dtype != jnp.uint32:
            flat = flat.astype(jnp.uint32)
    elif flat.dtype != jnp.uint64:
        flat = jax.lax.bitcast_convert_type(flat, jnp.uint64)
    return _pack_row_words_jit(flat, b, _mod_chunk_rows())


def unpack_row_bits_u64(
    packed_i64, shape, bits_per_row: int, *, out_u32: bool = False
):
    """Unpack 1D int64 wire words into `shape` uint64 (or uint32) bitmasks."""
    from prix.diagnostics.cost_model import _MetaShare

    b = int(bits_per_row)
    if not (0 <= b <= 64):
        raise ValueError(f"bits_per_row must be in [0, 64], got {b}")
    if isinstance(packed_i64, _MetaShare):
        return _MetaShare(shape, np.int64)
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    dt = jnp.uint32 if (out_u32 and b <= 32) else jnp.uint64
    if n == 0 or b == 0:
        return jnp.zeros(shape, dtype=dt)
    flat = _unpack_row_words_jit(
        packed_i64, n, b, _mod_chunk_rows(), out_u32=out_u32
    )
    return flat.reshape(shape)


def reveal_packed_row_bits(
    row_words,
    bits_per_row: int,
    async_op: bool = False,
    *,
    already_packed: bool = False,
    out_shape=None,
    out_u32: bool = False,
):
    """Reveal `(...,)` `bits_per_row`-bit XOR shares without bit-expansion.

    When `already_packed=True`, `row_words` is already a 1D int64 wire tensor
    produced by a fused Round-1+pack kernel, and `out_shape` gives the logical
    unpacked shape.
    """
    shape = out_shape if already_packed else row_words.shape
    packed = (
        row_words
        if already_packed
        else pack_row_bits_u64(row_words, bits_per_row)
    )
    use_u32 = out_u32 or (
        not already_packed
        and hasattr(row_words, "dtype")
        and row_words.dtype == jnp.uint32
    )
    if async_op:
        from prix.communicator import AsyncCommHandle

        h = comm.get().all_reduce(packed, op="bxor", async_op=True)
        return AsyncCommHandle(
            lambda: unpack_row_bits_u64(
                h.wait(), shape, bits_per_row, out_u32=use_u32
            ),
            h.is_completed,
        )
    revealed_packed = comm.get().all_reduce(packed, op="bxor")
    return unpack_row_bits_u64(
        revealed_packed, shape, bits_per_row, out_u32=use_u32
    )


def _pack_mod_soa_block(s_soa, l_ks: tuple[int, ...]):
    """Pack SoA `(len(l_ks), rows)` mod shares into 1D int64 wire words."""
    total_bits = sum(l_ks)
    rows = s_soa.shape[1]
    if total_bits <= 32:
        s_u = s_soa.astype(jnp.uint32)
        row_w = jnp.zeros((rows,), dtype=jnp.uint32)
        slot_off = 0
        for k, lk in enumerate(l_ks):
            mask = (
                jnp.uint32((1 << lk) - 1) if lk < 32 else jnp.uint32(0xFFFFFFFF)
            )
            part = s_u[k] & mask
            if slot_off:
                part = part << jnp.uint32(slot_off)
            row_w = row_w | part
            slot_off += lk
        return _pack_row_words_u32_block(row_w, total_bits)
    if total_bits <= 63:
        s_u = (
            s_soa
            if s_soa.dtype == jnp.uint64
            else (
                jax.lax.bitcast_convert_type(s_soa, jnp.uint64)
                if s_soa.dtype == jnp.int64
                else s_soa.astype(jnp.uint64)
            )
        )
        row_w = jnp.zeros((rows,), dtype=jnp.uint64)
        slot_off = 0
        for k, lk in enumerate(l_ks):
            mask = jnp.uint64((1 << lk) - 1)
            part = s_u[k] & mask
            if slot_off:
                part = part << jnp.uint64(slot_off)
            row_w = row_w | part
            slot_off += lk
        return _pack_row_words_u64_block(row_w, total_bits)
    s_u = (
        s_soa
        if s_soa.dtype == jnp.uint64
        else (
            jax.lax.bitcast_convert_type(s_soa, jnp.uint64)
            if s_soa.dtype == jnp.int64
            else s_soa.astype(jnp.uint64)
        )
    )
    src_cols = np.concatenate(
        [np.full(lk, k, dtype=np.int32) for k, lk in enumerate(l_ks)]
    )
    bit_pos = np.concatenate([np.arange(lk, dtype=np.uint64) for lk in l_ks])
    bits = ((s_u[src_cols, :].T >> bit_pos[None, :]) & jnp.uint64(1)).reshape(
        -1
    )
    n_bits = bits.shape[0]
    rem = n_bits % 64
    if rem != 0:
        bits = jnp.pad(bits, (0, 64 - rem))
    packed = jnp.sum(bits.reshape(-1, 64) << _BIT_SHIFTS_U64[None, :], axis=1)
    return jax.lax.bitcast_convert_type(packed, DATATYPE)


@functools.partial(jax.jit, static_argnames=("l_ks", "chunk_rows"))
def _pack_mod_shares_jit(
    s_soa, l_ks: tuple[int, ...], chunk_rows: int = _MOD_CHUNK_ROWS
):
    """Pack SoA `(len(l_ks), m)` mod shares into 1D int64s via `lax.scan`."""
    m = s_soa.shape[1]
    if m <= chunk_rows:
        return _pack_mod_soa_block(s_soa, l_ks)
    n_full = m // chunk_rows
    tail = m % chunk_rows
    n_main = n_full * chunk_rows
    xs = (
        s_soa[:, :n_main]
        .reshape((len(l_ks), n_full, chunk_rows))
        .swapaxes(0, 1)
    )

    def step(_carry, blk):
        return None, _pack_mod_soa_block(blk, l_ks)

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.reshape((-1,))
    if tail > 0:
        words = _pack_mod_soa_block(s_soa[:, n_main:], l_ks)
        out = jnp.concatenate([out, words], axis=0)
    return out


def _soa_mod_to_2d(s_shares, n_slots: int):
    """Normalize `(*batch, n_slots, n)` mod shares into `(n_slots, m)`."""
    if len(s_shares.shape) < 2 or s_shares.shape[-2] != n_slots:
        raise ValueError(
            f"Expected SoA mod shares with axis -2 == {n_slots}, "
            f"got {s_shares.shape}"
        )
    if s_shares.ndim == 2:
        return s_shares, (s_shares.shape[1],)
    batch = s_shares.shape[:-2]
    n = s_shares.shape[-1]
    m = int(np.prod(batch)) * n
    # Move slot axis to front: (*batch, M, N) -> (M, *batch, N) -> (M, m).
    moved = jnp.moveaxis(s_shares, -2, 0).reshape((n_slots, m))
    return moved, batch + (n,)


def pack_mod_shares(s_shares, l_ks: tuple[int, ...]):
    """Pack SoA `(*batch, len(l_ks), n)` mod shares into 1D int64 words."""
    from prix.diagnostics.cost_model import _MetaShare

    l_ks_t = tuple(int(v) for v in l_ks)
    n_slots = len(l_ks_t)
    if len(s_shares.shape) < 2 or s_shares.shape[-2] != n_slots:
        raise ValueError(
            f"Expected SoA mod shares with axis -2 == {n_slots}, "
            f"got {s_shares.shape}"
        )
    prefix_shape = s_shares.shape[:-2] + (s_shares.shape[-1],)
    m = int(np.prod(prefix_shape)) if prefix_shape else 1
    total_bits = sum(l_ks_t)
    total_n = m * total_bits
    n_words = (total_n + 63) // 64 if total_n > 0 else 0
    if isinstance(s_shares, _MetaShare):
        return _MetaShare((n_words,), np.int64)
    if total_n == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    s_2d, _ = _soa_mod_to_2d(s_shares, n_slots)
    return _pack_mod_shares_jit(s_2d, l_ks_t, _mod_chunk_rows())


def _sum_mod_slots_u32(row_win_u32, l_ks: tuple[int, ...], ws: int):
    """Sum `(ws, rows)` packed u32 windows per slot into `(M, rows)` u32."""
    cols = []
    slot_off = 0
    for lk in l_ks:
        mask = jnp.uint32((1 << lk) - 1) if lk < 32 else jnp.uint32(0xFFFFFFFF)
        if ws <= 8:
            acc = (
                (row_win_u32[0] >> jnp.uint32(slot_off))
                if slot_off
                else row_win_u32[0]
            )
            for p in range(1, ws):
                term = (
                    (row_win_u32[p] >> jnp.uint32(slot_off))
                    if slot_off
                    else row_win_u32[p]
                )
                acc = acc + term
            cols.append(acc & mask)
        else:
            vals = (
                (row_win_u32 >> jnp.uint32(slot_off))
                if slot_off
                else row_win_u32
            ) & mask
            cols.append(jnp.sum(vals, axis=0, dtype=jnp.uint32) & mask)
        slot_off += lk
    return jnp.stack(cols, axis=0)


def _sum_mod_slots_u64(row_win_u64, l_ks: tuple[int, ...], ws: int):
    """Sum `(ws, rows)` packed u64 windows per slot into `(M, rows)` int64."""
    cols = []
    slot_off = 0
    for lk in l_ks:
        mask = (
            jnp.uint64((1 << lk) - 1)
            if lk < 64
            else jnp.uint64(0xFFFFFFFFFFFFFFFF)
        )
        if ws <= 8:
            acc = (
                (row_win_u64[0] >> jnp.uint64(slot_off))
                if slot_off
                else row_win_u64[0]
            )
            for p in range(1, ws):
                term = (
                    (row_win_u64[p] >> jnp.uint64(slot_off))
                    if slot_off
                    else row_win_u64[p]
                )
                acc = acc + term
            cols.append((acc & mask).astype(DATATYPE))
        else:
            vals = (
                (row_win_u64 >> jnp.uint64(slot_off))
                if slot_off
                else row_win_u64
            ) & mask
            cols.append((jnp.sum(vals, axis=0) & mask).astype(DATATYPE))
        slot_off += lk
    return jnp.stack(cols, axis=0)


def _unpack_summed_mod_static_u32_block(
    words_u32_ws, rows: int, l_ks: tuple[int, ...]
):
    """Gather-free static-period unpack & sum into `(M, rows)` uint32."""
    total_bits = sum(l_ks)
    ws = int(words_u32_ws.shape[0])
    row_win = jnp.stack(
        [
            _unpack_row_words_u32_static_block(
                words_u32_ws[p], rows, total_bits
            )
            for p in range(ws)
        ],
        axis=0,
    )
    return _sum_mod_slots_u32(row_win, l_ks, ws)


def _unpack_summed_mod_static_u64_block(
    words_u64_ws, rows: int, l_ks: tuple[int, ...]
):
    """Gather-free static-period unpack & sum into `(M, rows)` int64."""
    total_bits = sum(l_ks)
    ws = int(words_u64_ws.shape[0])
    row_win = jnp.stack(
        [
            _unpack_row_words_u64_static_block(
                words_u64_ws[p], rows, total_bits
            )
            for p in range(ws)
        ],
        axis=0,
    )
    return _sum_mod_slots_u64(row_win, l_ks, ws)


def _unpack_summed_mod_dynamic_block(
    packed_pad,
    bit_offset_u64,
    row_start_u64,
    rows: int,
    l_ks: tuple[int, ...],
):
    """General bit-offset unpack & sum into SoA `(len(l_ks), rows)`."""
    total_bits = sum(l_ks)
    total_bits_u64 = jnp.uint64(total_bits)
    r_idx = jnp.arange(rows, dtype=jnp.uint64)
    row_base = bit_offset_u64 + (row_start_u64 + r_idx) * total_bits_u64
    ws = int(packed_pad.shape[0])
    if total_bits <= 64:
        w = (row_base >> jnp.uint64(6)).astype(jnp.int32)
        bo = row_base & jnp.uint64(63)
        lo = packed_pad[:, w] >> bo[None, :]
        hi = jnp.where(
            bo[None, :] == jnp.uint64(0),
            jnp.uint64(0),
            packed_pad[:, w + jnp.int32(1)] << (jnp.uint64(64) - bo[None, :]),
        )
        row_win = lo | hi
        if total_bits <= 32:
            return _sum_mod_slots_u32(row_win.astype(jnp.uint32), l_ks, ws)
        return _sum_mod_slots_u64(row_win, l_ks, ws)

    cols = []
    slot_off = 0
    for lk in l_ks:
        g = row_base + jnp.uint64(slot_off)
        w = (g >> jnp.uint64(6)).astype(jnp.int32)
        bo = g & jnp.uint64(63)
        lo = packed_pad[:, w] >> bo[None, :]
        hi = jnp.where(
            bo[None, :] == jnp.uint64(0),
            jnp.uint64(0),
            packed_pad[:, w + jnp.int32(1)] << (jnp.uint64(64) - bo[None, :]),
        )
        mask = jnp.uint64((1 << lk) - 1)
        win = lo | hi
        if ws <= 8:
            acc = win[0]
            for p in range(1, ws):
                acc = acc + win[p]
            cols.append((acc & mask).astype(DATATYPE))
        else:
            vals = win & mask
            cols.append((jnp.sum(vals, axis=0) & mask).astype(DATATYPE))
        slot_off += lk
    return jnp.stack(cols, axis=0)


def _unpack_summed_mod_b8_le(
    stacked_packed, prefix_t: tuple[int, ...], l_ks: tuple[int, ...]
):
    """Little-endian byte-direct unpack & mod-sum when `sum(l_ks) == 8`."""
    ws = int(stacked_packed.shape[0])
    m = int(np.prod(prefix_t)) if prefix_t else 1
    bytes_ws = jax.lax.bitcast_convert_type(stacked_packed, jnp.uint8).reshape(
        ws, -1
    )[:, :m]
    if prefix_t:
        bytes_ws = bytes_ws.reshape((ws,) + prefix_t)
    else:
        bytes_ws = bytes_ws.reshape((ws,))
    cols = []
    slot_off = 0
    for lk in l_ks:
        mask8 = jnp.uint8((1 << lk) - 1) if lk < 8 else jnp.uint8(0xFF)
        if ws <= 8:
            acc = (
                (bytes_ws[0] >> jnp.uint8(slot_off))
                if slot_off
                else bytes_ws[0]
            )
            for p in range(1, ws):
                term = (
                    (bytes_ws[p] >> jnp.uint8(slot_off))
                    if slot_off
                    else bytes_ws[p]
                )
                acc = acc + term
            cols.append((acc & mask8).astype(jnp.uint32))
        else:
            vals = (
                (bytes_ws >> jnp.uint8(slot_off)) if slot_off else bytes_ws
            ) & mask8
            cols.append(
                jnp.sum(vals, axis=0, dtype=jnp.uint32)
                & jnp.uint32((1 << lk) - 1)
            )
        slot_off += lk
    stack_axis = -2 if prefix_t else 0
    return jnp.stack(cols, axis=stack_axis)


def _unpack_summed_mod_b16_le(
    stacked_packed, prefix_t: tuple[int, ...], l_ks: tuple[int, ...]
):
    """Little-endian uint16 unpack & mod-sum when `sum(l_ks) == 16`."""
    ws = int(stacked_packed.shape[0])
    m = int(np.prod(prefix_t)) if prefix_t else 1
    u16_ws = jax.lax.bitcast_convert_type(stacked_packed, jnp.uint16).reshape(
        ws, -1
    )[:, :m]
    if prefix_t:
        u16_ws = u16_ws.reshape((ws,) + prefix_t)
    else:
        u16_ws = u16_ws.reshape((ws,))
    cols = []
    slot_off = 0
    for lk in l_ks:
        mask16 = jnp.uint16((1 << lk) - 1) if lk < 16 else jnp.uint16(0xFFFF)
        if ws <= 8:
            acc = (u16_ws[0] >> jnp.uint16(slot_off)) if slot_off else u16_ws[0]
            for p in range(1, ws):
                term = (
                    (u16_ws[p] >> jnp.uint16(slot_off))
                    if slot_off
                    else u16_ws[p]
                )
                acc = acc + term
            cols.append((acc & mask16).astype(jnp.uint32))
        else:
            vals = (
                (u16_ws >> jnp.uint16(slot_off)) if slot_off else u16_ws
            ) & mask16
            cols.append(
                jnp.sum(vals, axis=0, dtype=jnp.uint32)
                & jnp.uint32((1 << lk) - 1)
            )
        slot_off += lk
    stack_axis = -2 if prefix_t else 0
    return jnp.stack(cols, axis=stack_axis)


@functools.partial(
    jax.jit, static_argnames=("prefix_t", "l_ks", "chunk_rows", "zero_offset")
)
def _unpack_summed_mod_jit(
    gathered_or_stacked,
    bit_offset,
    prefix_t: tuple[int, ...],
    l_ks: tuple[int, ...],
    chunk_rows: int = _MOD_CHUNK_ROWS,
    zero_offset: bool = False,
):
    """Unpacks & sums `(ws, n_words)` packed shares into `out_shape`."""
    stacked_packed = (
        jnp.stack(gathered_or_stacked, axis=0)
        if isinstance(gathered_or_stacked, (tuple, list))
        else gathered_or_stacked
    )
    total_bits = sum(l_ks)
    out_shape = (
        (len(l_ks),)
        if not prefix_t
        else prefix_t[:-1] + (len(l_ks), prefix_t[-1])
    )
    if zero_offset and total_bits in (8, 16) and _bitcast_bytes_supported():
        if total_bits == 8:
            return _unpack_summed_mod_b8_le(stacked_packed, prefix_t, l_ks)
        return _unpack_summed_mod_b16_le(stacked_packed, prefix_t, l_ks)

    m = int(np.prod(prefix_t)) if prefix_t else 1
    if zero_offset and total_bits <= 64:
        ws = int(stacked_packed.shape[0])
        if total_bits <= 32:
            words = _i64_to_u32_flat(stacked_packed)
            words_per_chunk = (chunk_rows // 32) * total_bits
            unpack_blk = _unpack_summed_mod_static_u32_block
        else:
            words = jax.lax.bitcast_convert_type(stacked_packed, jnp.uint64)
            words_per_chunk = (chunk_rows // 64) * total_bits
            unpack_blk = _unpack_summed_mod_static_u64_block

        if m <= chunk_rows:
            res_2d = unpack_blk(words, m, l_ks)
        else:
            n_full = m // chunk_rows
            tail = m % chunk_rows
            n_main = n_full * chunk_rows
            w_main = n_full * words_per_chunk
            xs = (
                words[:, :w_main]
                .reshape((ws, n_full, words_per_chunk))
                .swapaxes(0, 1)
            )

            def step_static(_carry, w_blk):
                return None, unpack_blk(w_blk, chunk_rows, l_ks)

            _, ys = jax.lax.scan(step_static, None, xs)
            res_2d = ys.swapaxes(0, 1).reshape((len(l_ks), n_main))
            if tail > 0:
                blk = unpack_blk(words[:, w_main:], tail, l_ks)
                res_2d = jnp.concatenate([res_2d, blk], axis=1)
    else:
        packed_u = jax.lax.bitcast_convert_type(stacked_packed, jnp.uint64)
        packed_pad = jnp.pad(packed_u, ((0, 0), (0, 1)))
        bit_off_u64 = jnp.asarray(bit_offset, dtype=jnp.uint64)
        if m <= chunk_rows:
            res_2d = _unpack_summed_mod_dynamic_block(
                packed_pad, bit_off_u64, jnp.uint64(0), m, l_ks
            )
        else:
            n_full = m // chunk_rows
            tail = m % chunk_rows
            n_main = n_full * chunk_rows
            starts = jnp.arange(n_full, dtype=jnp.uint64) * jnp.uint64(
                chunk_rows
            )

            def step(_carry, row_start):
                return None, _unpack_summed_mod_dynamic_block(
                    packed_pad, bit_off_u64, row_start, chunk_rows, l_ks
                )

            _, ys = jax.lax.scan(step, None, starts)
            res_2d = ys.swapaxes(0, 1).reshape((len(l_ks), n_main))
            if tail > 0:
                blk = _unpack_summed_mod_dynamic_block(
                    packed_pad, bit_off_u64, jnp.uint64(n_main), tail, l_ks
                )
                res_2d = jnp.concatenate([res_2d, blk], axis=1)

    if len(prefix_t) <= 1:
        return res_2d.reshape(out_shape)
    return jnp.moveaxis(res_2d.reshape((len(l_ks),) + prefix_t), 0, -2)


@functools.partial(
    jax.jit, static_argnames=("batch", "n_inner", "l_ks", "out_shape")
)
def _unpack_summed_mod_ffi(
    stacked_packed,
    batch: int,
    n_inner: int,
    l_ks: tuple[int, ...],
    out_shape: tuple[int, ...],
):
    total_bits = sum(l_ks)
    n_slots = len(l_ks)
    lks_arr = jnp.asarray(l_ks, dtype=DATATYPE)
    if total_bits <= 32:
        res = jax.ffi.ffi_call(
            "prix_unpack_summed_mod_u32",
            jax.ShapeDtypeStruct((batch, n_slots, n_inner), jnp.uint32),
            vmap_method="sequential",
        )(stacked_packed, lks_arr)
    else:
        res = jax.ffi.ffi_call(
            "prix_unpack_summed_mod_i64",
            jax.ShapeDtypeStruct((batch, n_slots, n_inner), DATATYPE),
            vmap_method="sequential",
        )(stacked_packed, lks_arr)
    return res.reshape(out_shape)


def unpack_summed_mod_from_packed(
    gathered_packed,
    bit_offset: int,
    prefix_shape,
    l_ks: tuple[int, ...],
):
    """Reconstruct SoA ``(*batch, len(l_ks), n)`` from packed shares.

    `prefix_shape` is `(*batch, n)` (e.g. `(n,)` for single comparisons,
    `(k, n)` for `k`-threshold comparisons). Returns `uint32` when
    `sum(l_ks) <= 32` and `int64` otherwise.
    """
    from prix.diagnostics.cost_model import _MetaShare

    l_ks_t = tuple(int(v) for v in l_ks)
    prefix_t = tuple(int(v) for v in prefix_shape)
    if len(prefix_t) == 0:
        out_shape = (len(l_ks_t),)
    else:
        out_shape = prefix_t[:-1] + (len(l_ks_t), prefix_t[-1])
    if isinstance(gathered_packed, _MetaShare):
        return _MetaShare(out_shape, np.int64)
    if isinstance(gathered_packed, (list, tuple)):
        if gathered_packed and isinstance(gathered_packed[0], _MetaShare):
            return _MetaShare(out_shape, np.int64)
        inp = tuple(gathered_packed)
    else:
        inp = gathered_packed
    m = int(np.prod(prefix_t)) if prefix_t else 1
    total_bits = sum(l_ks_t)
    dt = jnp.uint32 if total_bits <= 32 else DATATYPE
    if m == 0 or total_bits == 0:
        return jnp.zeros(out_shape, dtype=dt)
    zero_off = (
        isinstance(bit_offset, (int, np.integer)) and int(bit_offset) == 0
    )
    if (
        zero_off
        and 1 <= total_bits <= 64
        and 1 <= len(l_ks_t) <= 32
        and jax.default_backend() == "cpu"
        and step_c_enabled()
        and ensure_step_sum_ffi()
    ):
        stacked = jnp.stack(inp, axis=0) if isinstance(inp, tuple) else inp
        n_inner = prefix_t[-1] if prefix_t else 1
        batch = m // n_inner
        return _unpack_summed_mod_ffi(
            stacked, batch, n_inner, l_ks_t, out_shape
        )
    return _unpack_summed_mod_jit(
        inp,
        0 if zero_off else bit_offset,
        prefix_t,
        l_ks_t,
        _mod_chunk_rows(),
        zero_offset=zero_off,
    )


@functools.partial(jax.jit, static_argnames=("l_ks",))
def _mod_shares_to_bits_jit(s_2d, l_ks: tuple[int, ...]):
    """Unpack SoA `(len(l_ks), m)` mod shares into `(m, sum(l_ks))` bits."""
    src_cols = np.concatenate(
        [np.full(lk, k, dtype=np.int32) for k, lk in enumerate(l_ks)]
    )
    bit_pos = np.concatenate([np.arange(lk, dtype=np.uint64) for lk in l_ks])
    s_u = (
        s_2d
        if s_2d.dtype == jnp.uint64
        else (
            jax.lax.bitcast_convert_type(s_2d, jnp.uint64)
            if s_2d.dtype == jnp.int64
            else s_2d.astype(jnp.uint64)
        )
    )
    return ((s_u[src_cols, :].T >> bit_pos[None, :]) & jnp.uint64(1)).astype(
        DATATYPE
    )


def mod_shares_to_bits(s_shares, l_ks: tuple[int, ...]):
    """Expand SoA `(*batch, len(l_ks), n)` shares into `(*batch, n, B)` bits."""
    from prix.diagnostics.cost_model import _MetaShare

    l_ks_t = tuple(int(v) for v in l_ks)
    n_slots = len(l_ks_t)
    if len(s_shares.shape) < 2 or s_shares.shape[-2] != n_slots:
        raise ValueError(
            f"Expected SoA mod shares with axis -2 == {n_slots}, "
            f"got {s_shares.shape}"
        )
    prefix_shape = s_shares.shape[:-2] + (s_shares.shape[-1],)
    total_bits = sum(l_ks_t)
    out_shape = prefix_shape + (total_bits,)
    if isinstance(s_shares, _MetaShare):
        return _MetaShare(out_shape, np.int64)
    m = int(np.prod(prefix_shape)) if prefix_shape else 1
    if m == 0 or total_bits == 0:
        return jnp.zeros(out_shape, dtype=DATATYPE)
    s_2d, _ = _soa_mod_to_2d(s_shares, n_slots)
    bits_2d = _mod_shares_to_bits_jit(s_2d, l_ks_t)
    return bits_2d.reshape(out_shape)


def reveal_packed_mod(
    s_shares,
    l_ks: tuple[int, ...],
    async_op: bool = False,
    *,
    already_packed: bool = False,
    prefix_shape=None,
):
    """Reveal per-slot ``Z_{2^{l_k}}`` additive shares via packed all_gather.

    When `already_packed=True`, `s_shares` is a 1D int64 wire tensor produced
    by a fused Round-1+pack kernel and `prefix_shape` is `(*batch, n)`.
    """
    l_ks_t = tuple(int(v) for v in l_ks)
    if already_packed:
        if prefix_shape is None:
            raise ValueError(
                "prefix_shape is required when already_packed=True"
            )
        pref = tuple(prefix_shape)
        packed = s_shares
    else:
        pref = s_shares.shape[:-2] + (s_shares.shape[-1],)
        packed = pack_mod_shares(s_shares, l_ks_t)

    def _finish(gathered):
        return unpack_summed_mod_from_packed(gathered, 0, pref, l_ks_t)

    if async_op:
        from prix.communicator import AsyncCommHandle

        h = comm.get().all_gather(packed, async_op=True)
        return AsyncCommHandle(lambda: _finish(h.wait()), h.is_completed)
    return _finish(comm.get().all_gather(packed))

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""64-to-1 bit-packing and packed binary reveal helpers."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm

DATATYPE = jnp.int64

# NumPy literals avoid eagerly initializing JAX/XLA backends on `import prix`.
_BIT_SHIFTS_U64 = np.arange(64, dtype=np.uint64)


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


_MOD_CHUNK_ROWS = 8192  # Exact multiple of 64 for word-aligned mod packing.
_MOD_CHUNK_ROWS_TPU = 65536
_MOD_CHUNK_ROWS_GPU = 524288  # Avoids splitting 393K BERT-base rows on GPU.


def _mod_chunk_rows() -> int:
    backend = jax.default_backend()
    if backend == "tpu":
        return int(_MOD_CHUNK_ROWS_TPU)
    if backend != "cpu":
        return int(_MOD_CHUNK_ROWS_GPU)
    return int(_MOD_CHUNK_ROWS)


def _pack_row_words_u64_block(row_words_u64, bits_per_row: int):
    """Pack `(m,)` `bits_per_row`-bit uint64 words into 1D int64 wire words.

    Element `i`, bit `v` (`0 <= v < bits_per_row`) lands at global bit
    `i * bits_per_row + v`, bit-identical to `pack_bits` on `(m, bits_per_row)`.
    """
    m = row_words_u64.shape[0]
    b = int(bits_per_row)
    n_out = (m * b + 63) // 64
    if b == 1:
        rem = m % 64
        padded = jnp.pad(row_words_u64, (0, 64 - rem)) if rem else row_words_u64
        blocks = (padded & jnp.uint64(1)).reshape(-1, 64)
        packed = jnp.sum(blocks << _BIT_SHIFTS_U64[None, :], axis=1)
        return jax.lax.bitcast_convert_type(packed, DATATYPE)

    mask = jnp.uint64((1 << b) - 1)
    masked = row_words_u64 & mask
    rem = m % 64
    if rem:
        masked = jnp.pad(masked, (0, 64 - rem))
    rows = masked.reshape(-1, 64)
    out_words = []
    for w in range(b):
        bit_lo = 64 * w
        bit_hi = bit_lo + 64
        r_start = bit_lo // b
        r_end = min(63, (bit_hi - 1) // b)
        acc = None
        for r in range(r_start, r_end + 1):
            delta = r * b - bit_lo
            if delta == 0:
                term = rows[:, r]
            elif delta > 0:
                term = rows[:, r] << jnp.uint64(delta)
            else:
                term = rows[:, r] >> jnp.uint64(-delta)
            acc = term if acc is None else (acc | term)
        out_words.append(acc)
    packed = jnp.stack(out_words, axis=1).reshape(-1)[:n_out]
    return jax.lax.bitcast_convert_type(packed, DATATYPE)


@functools.partial(jax.jit, static_argnames=("bits_per_row", "chunk_rows"))
def _pack_row_words_u64_jit(row_words_u64, bits_per_row: int, chunk_rows: int):
    """Chunked `jax.lax.scan` packer for `(m,)` `bits_per_row`-bit uint64s."""
    m = row_words_u64.shape[0]
    if m <= chunk_rows:
        return _pack_row_words_u64_block(row_words_u64, bits_per_row)
    n_full = m // chunk_rows
    tail = m % chunk_rows
    n_main = n_full * chunk_rows
    xs = row_words_u64[:n_main].reshape((n_full, chunk_rows))

    def step(_carry, blk):
        return None, _pack_row_words_u64_block(blk, bits_per_row)

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.reshape((-1,))
    if tail > 0:
        tail_words = _pack_row_words_u64_block(
            row_words_u64[n_main:], bits_per_row
        )
        out = jnp.concatenate([out, tail_words], axis=0)
    return out


def _unpack_row_words_u64_block(
    packed_pad_u64, row_start_u64, rows: int, bits_per_row: int
):
    """Unpack `rows` `bits_per_row`-bit uint64 words using 2 loads per row."""
    b = int(bits_per_row)
    mask = jnp.uint64((1 << b) - 1)
    r_idx = jnp.arange(rows, dtype=jnp.uint64)
    g = (row_start_u64 + r_idx) * jnp.uint64(b)
    w = (g >> jnp.uint64(6)).astype(jnp.int32)
    bo = g & jnp.uint64(63)
    lo = packed_pad_u64[w] >> bo
    hi = jnp.where(
        bo == jnp.uint64(0),
        jnp.uint64(0),
        packed_pad_u64[w + jnp.int32(1)] << (jnp.uint64(64) - bo),
    )
    return (lo | hi) & mask


@functools.partial(
    jax.jit, static_argnames=("n_rows", "bits_per_row", "chunk_rows")
)
def _unpack_row_words_u64_jit(
    packed_i64, n_rows: int, bits_per_row: int, chunk_rows: int
):
    """Unpack 1D packed int64 wire words into `(n_rows,)` uint64 bitmasks."""
    packed_u = jax.lax.bitcast_convert_type(packed_i64, jnp.uint64)
    packed_pad = jnp.pad(packed_u, (0, 1))
    if n_rows <= chunk_rows:
        return _unpack_row_words_u64_block(
            packed_pad, jnp.uint64(0), n_rows, bits_per_row
        )
    n_full = n_rows // chunk_rows
    tail = n_rows % chunk_rows
    n_main = n_full * chunk_rows
    starts = jnp.arange(n_full, dtype=jnp.uint64) * jnp.uint64(chunk_rows)

    def step(_carry, start):
        return None, _unpack_row_words_u64_block(
            packed_pad, start, chunk_rows, bits_per_row
        )

    _, ys = jax.lax.scan(step, None, starts)
    out = ys.reshape((n_main,))
    if tail > 0:
        res = _unpack_row_words_u64_block(
            packed_pad, jnp.uint64(n_main), tail, bits_per_row
        )
        out = jnp.concatenate([out, res], axis=0)
    return out


def pack_row_bits_u64(row_words_u64, bits_per_row: int):
    """Pack `(...,)` `bits_per_row`-bit uint64 words into 1D int64 words."""
    from prix.diagnostics.cost_model import _MetaShare

    b = int(bits_per_row)
    if not (0 <= b <= 64):
        raise ValueError(f"bits_per_row must be in [0, 64], got {b}")
    if isinstance(row_words_u64, _MetaShare):
        n = row_words_u64.size * b
        return _MetaShare(((n + 63) // 64 if n > 0 else 0,), np.int64)
    flat = row_words_u64.reshape(-1)
    if flat.shape[0] == 0 or b == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if flat.dtype != jnp.uint64:
        flat = jax.lax.bitcast_convert_type(flat, jnp.uint64)
    return _pack_row_words_u64_jit(flat, b, _mod_chunk_rows())


def unpack_row_bits_u64(packed_i64, shape, bits_per_row: int):
    """Unpack 1D packed int64 wire words into `shape` uint64 bitmasks."""
    from prix.diagnostics.cost_model import _MetaShare

    b = int(bits_per_row)
    if not (0 <= b <= 64):
        raise ValueError(f"bits_per_row must be in [0, 64], got {b}")
    if isinstance(packed_i64, _MetaShare):
        return _MetaShare(shape, np.int64)
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0 or b == 0:
        return jnp.zeros(shape, dtype=jnp.uint64)
    flat = _unpack_row_words_u64_jit(packed_i64, n, b, _mod_chunk_rows())
    return flat.reshape(shape)


def reveal_packed_row_bits(
    row_words_u64, bits_per_row: int, async_op: bool = False
):
    """Reveal `(...,)` `bits_per_row`-bit XOR shares without bit-expansion."""
    shape = row_words_u64.shape
    packed = pack_row_bits_u64(row_words_u64, bits_per_row)
    if async_op:
        from prix.communicator import AsyncCommHandle

        h = comm.get().all_reduce(packed, op="bxor", async_op=True)
        return AsyncCommHandle(
            lambda: unpack_row_bits_u64(h.wait(), shape, bits_per_row),
            h.is_completed,
        )
    revealed_packed = comm.get().all_reduce(packed, op="bxor")
    return unpack_row_bits_u64(revealed_packed, shape, bits_per_row)


def _pack_mod_block(s_block, l_ks: tuple[int, ...]):
    """Packs `(rows, len(l_ks))` int64 mod shares into 64-bit words."""
    total_bits = sum(l_ks)
    s_u = jax.lax.bitcast_convert_type(s_block, jnp.uint64)
    if total_bits <= 63:
        row_w = jnp.zeros((s_block.shape[0],), dtype=jnp.uint64)
        slot_off = 0
        for k, lk in enumerate(l_ks):
            mask = jnp.uint64((1 << lk) - 1)
            part = s_u[:, k] & mask
            if slot_off:
                part = part << jnp.uint64(slot_off)
            row_w = row_w | part
            slot_off += lk
        return _pack_row_words_u64_block(row_w, total_bits)
    src_cols = np.concatenate(
        [np.full(lk, k, dtype=np.int32) for k, lk in enumerate(l_ks)]
    )
    bit_pos = np.concatenate([np.arange(lk, dtype=np.uint64) for lk in l_ks])
    bits = ((s_u[:, src_cols] >> bit_pos[None, :]) & jnp.uint64(1)).reshape(-1)
    n_bits = bits.shape[0]
    rem = n_bits % 64
    if rem != 0:
        bits = jnp.pad(bits, (0, 64 - rem))
    packed = jnp.sum(bits.reshape(-1, 64) << _BIT_SHIFTS_U64[None, :], axis=1)
    return jax.lax.bitcast_convert_type(packed, DATATYPE)


@functools.partial(jax.jit, static_argnames=("l_ks", "chunk_rows"))
def _pack_mod_shares_jit(
    s_flat, l_ks: tuple[int, ...], chunk_rows: int = _MOD_CHUNK_ROWS
):
    """Packs `(m, len(l_ks))` mod shares into 1D int64 words via `lax.scan`."""
    m = s_flat.shape[0]
    if m <= chunk_rows:
        return _pack_mod_block(s_flat, l_ks)
    n_full = m // chunk_rows
    tail = m % chunk_rows
    n_main = n_full * chunk_rows
    xs = s_flat[:n_main].reshape((n_full, chunk_rows, len(l_ks)))

    def step(_carry, blk):
        return None, _pack_mod_block(blk, l_ks)

    _, ys = jax.lax.scan(step, None, xs)
    out = ys.reshape((-1,))
    if tail > 0:
        words = _pack_mod_block(s_flat[n_main:], l_ks)
        out = jnp.concatenate([out, words], axis=0)
    return out


def pack_mod_shares(s_shares, l_ks: tuple[int, ...]):
    """Directly packs ``Z_{2^{l_k}}`` shares into 64-bit words."""
    from prix.diagnostics.cost_model import _MetaShare

    l_ks_t = tuple(int(v) for v in l_ks)
    if len(s_shares.shape) == 0 or s_shares.shape[-1] != len(l_ks_t):
        raise ValueError(
            f"Expected trailing axis {len(l_ks_t)}, got {s_shares.shape}"
        )
    prefix_shape = s_shares.shape[:-1]
    m = int(np.prod(prefix_shape)) if prefix_shape else 1
    total_bits = sum(l_ks_t)
    total_n = m * total_bits
    n_words = (total_n + 63) // 64 if total_n > 0 else 0
    if isinstance(s_shares, _MetaShare):
        return _MetaShare((n_words,), np.int64)
    if total_n == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    return _pack_mod_shares_jit(
        s_shares.reshape(m, len(l_ks_t)), l_ks_t, _mod_chunk_rows()
    )


def _unpack_summed_mod_block(
    packed_pad,
    bit_offset_u64,
    row_start_u64,
    rows: int,
    l_ks: tuple[int, ...],
):
    """Extracts and sums `rows` mod-`2^{l_k}` slots from packed words."""
    total_bits = sum(l_ks)
    total_bits_u64 = jnp.uint64(total_bits)
    r_idx = jnp.arange(rows, dtype=jnp.uint64)
    row_base = bit_offset_u64 + (row_start_u64 + r_idx) * total_bits_u64
    ws = int(packed_pad.shape[0])
    if total_bits <= 64:
        # Load the whole row bit-window once (2 gathers vs 2*len(l_ks)).
        w = (row_base >> jnp.uint64(6)).astype(jnp.int32)
        bo = row_base & jnp.uint64(63)
        lo = packed_pad[:, w] >> bo[None, :]
        hi = jnp.where(
            bo[None, :] == jnp.uint64(0),
            jnp.uint64(0),
            packed_pad[:, w + jnp.int32(1)] << (jnp.uint64(64) - bo[None, :]),
        )
        row_win = lo | hi
        cols = []
        slot_off = 0
        for lk in l_ks:
            mask = jnp.uint64((1 << lk) - 1)
            if ws <= 8:
                acc = (
                    (row_win[0] >> jnp.uint64(slot_off))
                    if slot_off
                    else row_win[0]
                )
                for p in range(1, ws):
                    term = (
                        (row_win[p] >> jnp.uint64(slot_off))
                        if slot_off
                        else row_win[p]
                    )
                    acc = acc + term
                cols.append((acc & mask).astype(DATATYPE))
            else:
                vals = (
                    (row_win >> jnp.uint64(slot_off)) if slot_off else row_win
                ) & mask
                cols.append((jnp.sum(vals, axis=0) & mask).astype(DATATYPE))
            slot_off += lk
        return jnp.stack(cols, axis=1)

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
    return jnp.stack(cols, axis=1)


@functools.partial(jax.jit, static_argnames=("m", "l_ks", "chunk_rows"))
def _unpack_summed_mod_jit(
    stacked_packed,
    bit_offset,
    m: int,
    l_ks: tuple[int, ...],
    chunk_rows: int = _MOD_CHUNK_ROWS,
):
    """Unpacks & sums `(ws, n_words)` packed shares into `(m, len(l_ks))`."""
    packed_u = jax.lax.bitcast_convert_type(stacked_packed, jnp.uint64)
    packed_pad = jnp.pad(packed_u, ((0, 0), (0, 1)))
    bit_off_u64 = jnp.asarray(bit_offset, dtype=jnp.uint64)
    if m <= chunk_rows:
        return _unpack_summed_mod_block(
            packed_pad, bit_off_u64, jnp.uint64(0), m, l_ks
        )
    n_full = m // chunk_rows
    tail = m % chunk_rows
    n_main = n_full * chunk_rows
    starts = jnp.arange(n_full, dtype=jnp.uint64) * jnp.uint64(chunk_rows)

    def step(_carry, row_start):
        return None, _unpack_summed_mod_block(
            packed_pad, bit_off_u64, row_start, chunk_rows, l_ks
        )

    _, ys = jax.lax.scan(step, None, starts)
    out = ys.reshape((n_main, len(l_ks)))
    if tail > 0:
        blk = _unpack_summed_mod_block(
            packed_pad, bit_off_u64, jnp.uint64(n_main), tail, l_ks
        )
        out = jnp.concatenate([out, blk], axis=0)
    return out


def unpack_summed_mod_from_packed(
    gathered_packed,
    bit_offset: int,
    prefix_shape,
    l_ks: tuple[int, ...],
):
    """Reconstructs ``(sum_j s_{j,k}) mod 2^{l_k}`` from packed words."""
    from prix.diagnostics.cost_model import _MetaShare

    l_ks_t = tuple(int(v) for v in l_ks)
    out_shape = tuple(prefix_shape) + (len(l_ks_t),)
    if isinstance(gathered_packed, _MetaShare):
        return _MetaShare(out_shape, np.int64)
    if isinstance(gathered_packed, (list, tuple)):
        if gathered_packed and isinstance(gathered_packed[0], _MetaShare):
            return _MetaShare(out_shape, np.int64)
        stacked = jnp.stack(gathered_packed, axis=0)
    else:
        stacked = gathered_packed
    m = int(np.prod(prefix_shape)) if prefix_shape else 1
    total_bits = sum(l_ks_t)
    if m == 0 or total_bits == 0:
        return jnp.zeros(out_shape, dtype=DATATYPE)
    res_2d = _unpack_summed_mod_jit(
        stacked, bit_offset, m, l_ks_t, _mod_chunk_rows()
    )
    return res_2d.reshape(out_shape)


@functools.partial(jax.jit, static_argnames=("l_ks",))
def _mod_shares_to_bits_jit(s_flat, l_ks: tuple[int, ...]):
    """Unpacks `(m, len(l_ks))` int64 mod shares into `(m, sum(l_ks))` bits."""
    src_cols = np.concatenate(
        [np.full(lk, k, dtype=np.int32) for k, lk in enumerate(l_ks)]
    )
    bit_pos = np.concatenate([np.arange(lk, dtype=np.uint64) for lk in l_ks])
    s_u = jax.lax.bitcast_convert_type(s_flat, jnp.uint64)
    return ((s_u[:, src_cols] >> bit_pos[None, :]) & jnp.uint64(1)).astype(
        DATATYPE
    )


def mod_shares_to_bits(s_shares, l_ks: tuple[int, ...]):
    """Expands per-slot ``Z_{2^{l_k}}`` shares into packed binary bits."""
    from prix.diagnostics.cost_model import _MetaShare

    l_ks_t = tuple(int(v) for v in l_ks)
    if len(s_shares.shape) == 0 or s_shares.shape[-1] != len(l_ks_t):
        raise ValueError(
            f"Expected trailing axis {len(l_ks_t)}, got {s_shares.shape}"
        )
    prefix_shape = s_shares.shape[:-1]
    total_bits = sum(l_ks_t)
    out_shape = prefix_shape + (total_bits,)
    if isinstance(s_shares, _MetaShare):
        return _MetaShare(out_shape, np.int64)
    m = int(np.prod(prefix_shape)) if prefix_shape else 1
    if m == 0 or total_bits == 0:
        return jnp.zeros(out_shape, dtype=DATATYPE)
    bits_2d = _mod_shares_to_bits_jit(s_shares.reshape(m, len(l_ks_t)), l_ks_t)
    return bits_2d.reshape(out_shape)


def reveal_packed_mod(s_shares, l_ks: tuple[int, ...], async_op: bool = False):
    """Reveal per-slot ``Z_{2^{l_k}}`` additive shares via packed all_gather."""
    l_ks_t = tuple(int(v) for v in l_ks)
    prefix_shape = s_shares.shape[:-1]
    packed = pack_mod_shares(s_shares, l_ks_t)

    def _finish(gathered):
        return unpack_summed_mod_from_packed(gathered, 0, prefix_shape, l_ks_t)

    if async_op:
        from prix.communicator import AsyncCommHandle

        h = comm.get().all_gather(packed, async_op=True)
        return AsyncCommHandle(lambda: _finish(h.wait()), h.is_completed)
    return _finish(comm.get().all_gather(packed))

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
_MOD_CHUNK_ROWS_ACCEL = 65536


def _mod_chunk_rows() -> int:
    if jax.default_backend() != "cpu":
        return int(_MOD_CHUNK_ROWS_ACCEL)
    return int(_MOD_CHUNK_ROWS)


def _pack_mod_block(s_block, l_ks: tuple[int, ...]):
    """Packs `(rows, len(l_ks))` int64 mod shares into 64-bit words."""
    src_cols = np.concatenate(
        [np.full(lk, k, dtype=np.int32) for k, lk in enumerate(l_ks)]
    )
    bit_pos = np.concatenate([np.arange(lk, dtype=np.uint64) for lk in l_ks])
    s_u = jax.lax.bitcast_convert_type(s_block, jnp.uint64)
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
    """Packs `(m, len(l_ks))` mod shares into 1D int64 words in chunks."""
    m = s_flat.shape[0]
    total_bits = sum(l_ks)
    if m <= chunk_rows:
        return _pack_mod_block(s_flat, l_ks)
    n_full = m // chunk_rows
    tail = m % chunk_rows
    chunk_words = (chunk_rows // 64) * total_bits
    total_words = (m * total_bits + 63) // 64
    out = jnp.zeros((total_words,), dtype=DATATYPE)

    def body(i, acc):
        row_start = i * chunk_rows
        blk = jax.lax.dynamic_slice_in_dim(
            s_flat, row_start, chunk_rows, axis=0
        )
        words = _pack_mod_block(blk, l_ks)
        return jax.lax.dynamic_update_slice_in_dim(
            acc, words, i * chunk_words, axis=0
        )

    out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        words = _pack_mod_block(s_flat[n_full * chunk_rows :], l_ks)
        out = out.at[n_full * chunk_words :].set(words)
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
    total_bits_u64 = jnp.uint64(sum(l_ks))
    r_idx = jnp.arange(rows, dtype=jnp.uint64)
    row_base = bit_offset_u64 + (row_start_u64 + r_idx) * total_bits_u64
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
        vals = (lo | hi) & mask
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
    out = jnp.zeros((m, len(l_ks)), dtype=DATATYPE)

    def body(i, acc):
        row_start = i * chunk_rows
        blk = _unpack_summed_mod_block(
            packed_pad,
            bit_off_u64,
            jnp.asarray(row_start, dtype=jnp.uint64),
            chunk_rows,
            l_ks,
        )
        return jax.lax.dynamic_update_slice_in_dim(acc, blk, row_start, axis=0)

    out = jax.lax.fori_loop(0, n_full, body, out)
    if tail > 0:
        row_start = n_full * chunk_rows
        blk = _unpack_summed_mod_block(
            packed_pad,
            bit_off_u64,
            jnp.uint64(row_start),
            tail,
            l_ks,
        )
        out = out.at[row_start:].set(blk)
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

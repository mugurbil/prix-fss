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


@functools.partial(jax.jit, static_argnames=("l_ks",))
def _bits_to_summed_mod_jit(stacked_bits, l_ks: tuple[int, ...]):
    """Sums party bit decompositions ``(ws, m, sum(l_ks))`` mod ``2^{l_k}``."""
    bits_u = jax.lax.bitcast_convert_type(stacked_bits, jnp.uint64)
    summed = jnp.sum(bits_u, axis=0)
    cols = []
    off = 0
    for lk in l_ks:
        shifts = jnp.arange(lk, dtype=np.uint64)[None, :]
        val = jnp.sum(summed[:, off : off + lk] << shifts, axis=1)
        cols.append((val & jnp.uint64((1 << lk) - 1)).astype(DATATYPE))
        off += lk
    return jnp.stack(cols, axis=1)


def bits_to_summed_mod(party_bits, prefix_shape, l_ks: tuple[int, ...]):
    """Reconstructs ``s_k = (sum_j s_{j,k}) mod 2^{l_k}`` from party bits."""
    from prix.diagnostics.cost_model import _MetaShare

    l_ks_t = tuple(int(v) for v in l_ks)
    out_shape = tuple(prefix_shape) + (len(l_ks_t),)
    if isinstance(party_bits, _MetaShare):
        return _MetaShare(out_shape, np.int64)
    if isinstance(party_bits, (list, tuple)):
        if party_bits and isinstance(party_bits[0], _MetaShare):
            return _MetaShare(out_shape, np.int64)
        stacked = jnp.stack(party_bits, axis=0)
    else:
        stacked = party_bits
    ws = int(stacked.shape[0])
    m = int(np.prod(prefix_shape)) if prefix_shape else 1
    total_bits = sum(l_ks_t)
    if m == 0 or total_bits == 0:
        return jnp.zeros(out_shape, dtype=DATATYPE)
    res_2d = _bits_to_summed_mod_jit(stacked.reshape(ws, m, total_bits), l_ks_t)
    return res_2d.reshape(out_shape)


def reveal_packed_mod(s_shares, l_ks: tuple[int, ...], async_op: bool = False):
    """Reveal per-slot ``Z_{2^{l_k}}`` additive shares via packed all_gather."""
    from prix.diagnostics.cost_model import _MetaShare

    l_ks_t = tuple(int(v) for v in l_ks)
    prefix_shape = s_shares.shape[:-1]
    bits = mod_shares_to_bits(s_shares, l_ks_t)
    bit_shape = bits.shape
    packed = pack_bits(bits)

    def _finish(gathered):
        if isinstance(gathered, _MetaShare) or (
            isinstance(gathered, (list, tuple))
            and gathered
            and isinstance(gathered[0], _MetaShare)
        ):
            return _MetaShare(prefix_shape + (len(l_ks_t),), np.int64)
        unpacked = [unpack_bits(g, bit_shape) for g in gathered]
        return bits_to_summed_mod(unpacked, prefix_shape, l_ks_t)

    if async_op:
        from prix.communicator import AsyncCommHandle

        h = comm.get().all_gather(packed, async_op=True)
        return AsyncCommHandle(lambda: _finish(h.wait()), h.is_completed)
    return _finish(comm.get().all_gather(packed))

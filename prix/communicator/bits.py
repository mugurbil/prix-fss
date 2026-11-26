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

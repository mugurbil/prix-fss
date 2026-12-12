#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fixed-point encoding, decoding, and JAX device/sharding placement."""

import functools
import os
import threading

import jax
from jax import numpy as jnp
import numpy as np

from prix.config import cfg

jax.config.update("jax_enable_x64", True)


def use_fused_kernels():
    """Return True if fused on-device JIT kernels should be used.

    Defaults to True on GPU and TPU instead of host NumPy + transfer (default
    on CPU). Both paths draw identical PRNG streams, so parties may differ.
    Override with PRIX_FUSED_KERNELS=1/0 (read on every call).
    """
    v = os.environ.get("PRIX_FUSED_KERNELS", "auto").lower()
    if v in ("1", "true", "on"):
        return True
    if v in ("0", "false", "off"):
        return False
    return jax.default_backend() in ("gpu", "tpu")


DATATYPE = jnp.int64
_FAST_COPY_MIN_BYTES = 2 << 20
_FAST_COPY_DTYPES = frozenset(
    (
        np.dtype(np.int64),
        np.dtype(np.uint64),
        np.dtype(np.int32),
        np.dtype(np.uint32),
        np.dtype(np.int16),
        np.dtype(np.uint16),
        np.dtype(np.int8),
        np.dtype(np.uint8),
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.bool_),
    )
)


@functools.partial(jax.jit, static_argnames=("n_elem", "dtype"))
def _copy_from_ptr_1d_ffi(ptr_u64, nbytes_u64, n_elem: int, dtype):
    return jax.ffi.ffi_call(
        "prix_copy_from_ptr",
        jax.ShapeDtypeStruct((n_elem,), dtype),
        vmap_method="sequential",
    )(ptr_u64, nbytes_u64)


def _cpu_fast_device_put(arr, device):
    """Copy a large contiguous host ndarray into CPU JAX memory in parallel."""
    from prix.runtime.csrc_loader import ensure_host_copy_ffi
    from prix.runtime.csrc_loader import step_c_enabled

    if (
        not isinstance(arr, np.ndarray)
        or arr.ndim == 0
        or arr.nbytes < _FAST_COPY_MIN_BYTES
        or not arr.flags.c_contiguous
        or arr.dtype not in _FAST_COPY_DTYPES
        or jax.default_backend() != "cpu"
    ):
        return None
    if (
        arr.dtype
        in (
            np.dtype(np.int64),
            np.dtype(np.uint64),
            np.dtype(np.float64),
        )
        and not jax.config.jax_enable_x64
    ):
        return None
    if device is not None and not (
        isinstance(device, jax.Device)
        and device.platform == "cpu"
        and device == jax.devices("cpu")[0]
    ):
        return None
    if (
        not step_c_enabled()
        or not ensure_host_copy_ffi()
        or isinstance(jnp.uint64(0), jax.core.Tracer)
    ):
        return None
    out = _copy_from_ptr_1d_ffi(
        jnp.uint64(arr.ctypes.data),
        jnp.uint64(arr.nbytes),
        int(arr.size),
        arr.dtype,
    )
    out.block_until_ready()
    _ = (
        arr.ctypes.data
    )  # keep source ndarray alive until parallel memcpy finishes
    return out if arr.ndim == 1 else out.reshape(arr.shape)


@functools.cache
def _default_device():
    return jax.devices()[0]


@functools.lru_cache(maxsize=64)
def resolve_device(device):
    """Resolve a device spec (None, str, Device, or Sharding)."""
    if device is None:
        return None
    if isinstance(device, (jax.Device, jax.sharding.Sharding)):
        return device
    if isinstance(device, str):
        dev_str = device.lower()
        if dev_str in ("metal", "metal:0", "mps", "mps:0"):
            from prix.runtime.metal_loader import _require_metal

            _require_metal()
            return jax.devices("cpu")[0]
        if ":" in dev_str:
            backend, idx = dev_str.split(":", 1)
            if backend in ("cuda", "rocm"):
                backend = "gpu"
            return jax.devices(backend)[int(idx)]
        if dev_str in ("cuda", "rocm"):
            dev_str = "gpu"
        return jax.devices(dev_str)[0]
    return device


def replicated_device(device):
    """Return replicated `NamedSharding` if `device` is one, else resolved."""
    dev = resolve_device(device)
    if isinstance(dev, jax.sharding.NamedSharding):
        return jax.sharding.NamedSharding(
            dev.mesh, jax.sharding.PartitionSpec()
        )
    return dev


def adapt_sharding(device, shape):
    """Adapt a `jax.sharding.Sharding` or `jax.Device` to match `shape`."""
    dev = resolve_device(device)
    if dev is None or isinstance(dev, jax.Device):
        return dev
    if isinstance(dev, jax.sharding.NamedSharding):
        ndim = len(shape)
        spec = tuple(dev.spec)
        mesh = dev.mesh
        if ndim == 0:
            return jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec()
            )
        if ndim == 1:
            for axis_spec in spec:
                if axis_spec is not None:
                    axes = (
                        axis_spec
                        if isinstance(axis_spec, tuple)
                        else (axis_spec,)
                    )
                    div = 1
                    for a in axes:
                        div *= int(mesh.shape[a])
                    if shape[0] % div == 0:
                        return jax.sharding.NamedSharding(
                            mesh, jax.sharding.PartitionSpec(axis_spec)
                        )
            return jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec()
            )
        if ndim > len(spec):
            cand = spec + (None,) * (ndim - len(spec))
        elif ndim < len(spec):
            if spec[0] is not None and all(x is None for x in spec[1:]):
                cand = (spec[0],) + (None,) * (ndim - 1)
            else:
                cand = spec[-ndim:]
                if all(x is None for x in cand):
                    non_none = [x for x in spec if x is not None]
                    if non_none:
                        cand = (None,) * (ndim - 1) + (non_none[0],)
        else:
            cand = spec
        valid_spec = []
        for dim_len, axis_spec in zip(shape, cand, strict=True):
            if axis_spec is None:
                valid_spec.append(None)
            else:
                axes = (
                    axis_spec if isinstance(axis_spec, tuple) else (axis_spec,)
                )
                div = 1
                for a in axes:
                    div *= int(mesh.shape[a])
                valid_spec.append(axis_spec if (dim_len % div == 0) else None)
        if all(x is None for x in valid_spec):
            return jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec()
            )
        return jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(*valid_spec)
        )
    return dev


_DEV_TREE_LOCK = threading.Lock()
_DEV_TREE_CACHE = {}
_DEV_TREE_MAX = 256


def cached_device_tree(namespace, key, np_tree, device=None):
    """Place a pytree of small public NumPy arrays onto `device` once.

    Avoids per-call H2D transfers for repeated FSS/LUT table lookups on GPU
    and TPU, replicating onto the mesh when `device` is a `NamedSharding`.
    """
    dev = replicated_device(device)
    dev_key = dev
    if dev_key is not None:
        try:
            hash(dev_key)
        except TypeError:
            dev = None
            dev_key = None
    backend = jax.default_backend()
    full_key = (namespace, backend, dev_key, key)
    with _DEV_TREE_LOCK:
        cached = _DEV_TREE_CACHE.get(full_key)
        if cached is not None and all(
            not (isinstance(a, jax.Array) and a.is_deleted())
            for a in jax.tree.leaves(cached)
        ):
            return cached

    def _put(x):
        if x is None:
            return None
        arr_np = np.asarray(x)
        if dev is not None:
            return jax.device_put(arr_np, dev)
        if backend != "cpu":
            return jax.device_put(arr_np)
        return jnp.asarray(arr_np)

    placed = jax.tree.map(_put, np_tree)
    with _DEV_TREE_LOCK:
        if len(_DEV_TREE_CACHE) >= _DEV_TREE_MAX:
            _DEV_TREE_CACHE.clear()
        _DEV_TREE_CACHE[full_key] = placed
    return placed


def to_jax(arr, device=None, dtype=DATATYPE):
    """Convert `arr` to a JAX array on `device` without redundant transfers."""
    if isinstance(arr, jnp.ndarray):
        if arr.dtype != dtype:
            arr = arr.astype(dtype)
        if device is not None:
            dev = adapt_sharding(device, arr.shape)
            if dev is not None:
                if isinstance(dev, jax.sharding.Sharding):
                    if arr.sharding != dev:
                        arr = jax.device_put(arr, dev)
                elif (
                    len(arr.devices()) != 1 or next(iter(arr.devices())) != dev
                ):
                    arr = jax.device_put(arr, dev)
        return arr
    arr_np = np.asarray(arr, dtype=dtype)
    dev = adapt_sharding(device, arr_np.shape) if device is not None else None
    fast = _cpu_fast_device_put(arr_np, dev)
    if fast is not None:
        return fast
    if dev is not None and dev != _default_device():
        return jax.device_put(arr_np, dev)
    if jax.default_backend() != "cpu":
        return jax.device_put(arr_np)
    return jnp.asarray(arr_np, dtype=dtype)


def encode(x, precision=None, device=None):
    """Encode plaintext data into the fixed-point integer ring."""
    if precision is None:
        precision = cfg.encoder.precision_bits

    # Already an encoded/secret-shared PriX Array
    if hasattr(x, "share"):
        return x

    prec = int(precision)
    if not (0 <= prec < 63):
        raise ValueError(f"precision must be in [0, 62], got {prec}")
    scale = 1 << prec
    if isinstance(x, (int, float, np.number)):
        if isinstance(x, (int, np.integer)):
            return to_jax(int(x) * scale, device=device, dtype=DATATYPE)
        return to_jax(np.round(scale * float(x)), device=device, dtype=DATATYPE)
    elif isinstance(x, (list, tuple)):
        arr_np = np.asarray(x)
        if np.issubdtype(arr_np.dtype, np.integer):
            return to_jax(
                arr_np.astype(np.int64) * scale, device=device, dtype=DATATYPE
            )
        return to_jax(
            np.round(arr_np.astype(np.float64) * scale),
            device=device,
            dtype=DATATYPE,
        )
    elif isinstance(x, np.ndarray):
        if np.issubdtype(x.dtype, np.floating):
            return to_jax(
                np.round(x.astype(np.float64) * scale),
                device=device,
                dtype=DATATYPE,
            )
        else:
            return to_jax(
                x.astype(np.int64) * scale, device=device, dtype=DATATYPE
            )
    elif hasattr(x, "dtype"):
        if x.dtype == DATATYPE and prec == 0:
            arr = x
        elif jnp.issubdtype(x.dtype, jnp.floating):
            # Scaling by a power of 2 is exact in float32 (exponent shift only),
            # avoiding software-emulated float64 on TPU and 1:64 FP64 on L4
            # for float16 / bfloat16 / float32 tensors.
            if x.dtype in (jnp.float16, jnp.bfloat16, jnp.float32):
                arr = jnp.round(
                    x.astype(jnp.float32) * jnp.float32(scale)
                ).astype(DATATYPE)
            else:
                arr = jnp.round(x.astype(jnp.float64) * scale).astype(DATATYPE)
        elif jnp.issubdtype(x.dtype, jnp.integer) or x.dtype == jnp.bool_:
            arr = (
                x.astype(DATATYPE) if scale == 1 else x.astype(DATATYPE) * scale
            )
        else:
            raise TypeError(f"Unsupported array dtype: {x.dtype}.")
        return to_jax(arr, device=device, dtype=DATATYPE)
    else:
        raise TypeError(f"Unknown array type: {type(x)}.")


def decode(x, precision=None):
    """Helper function that decodes from scaled fixed-point integer array."""
    if x is None:
        return None
    if precision is None:
        precision = cfg.encoder.precision_bits
    prec = int(precision)
    if not (0 <= prec < 63):
        raise ValueError(f"precision must be in [0, 62], got {prec}")

    if not jnp.issubdtype(x.dtype, jnp.integer):
        raise TypeError(f"input must be an int array, got {x.dtype}")
    x = x.astype(DATATYPE)

    if prec > 0:
        scale = 1 << prec
        dividend = x >> prec
        remainder = x & (scale - 1)
        # Decode in float64: float32 has a 24-bit mantissa, so for
        # |x| >= 2^(24 - precision) (|x| >= 2^8 at f = 16) it would round away
        # fixed-point bits and quantize reported errors. float64 represents
        # every value with |x| < 2^(53 - precision) exactly.
        return dividend.astype(jnp.float64) + remainder.astype(
            jnp.float64
        ) / float(scale)
    return x

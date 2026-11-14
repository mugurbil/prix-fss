#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fixed-point encoding, decoding, and JAX device/sharding placement."""

import functools
import os

import jax
from jax import numpy as jnp
import numpy as np

from prix.config import cfg

jax.config.update("jax_enable_x64", True)

PRECISION = 16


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
        if ":" in dev_str:
            backend, idx = dev_str.split(":", 1)
            if backend == "cuda":
                backend = "gpu"
            return jax.devices(backend)[int(idx)]
        if dev_str == "cuda":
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


def to_jax(arr, device=None, dtype=DATATYPE):
    """Convert `arr` to a JAX array on `device` without redundant transfers."""
    if isinstance(arr, jnp.ndarray):
        if arr.dtype != dtype:
            arr = arr.astype(dtype)
        if device is not None:
            dev = adapt_sharding(device, arr.shape)
            if dev is not None and dev != _default_device():
                if isinstance(dev, jax.sharding.Sharding):
                    if arr.sharding != dev:
                        arr = jax.device_put(arr, dev)
                elif (
                    len(arr.devices()) != 1 or next(iter(arr.devices())) != dev
                ):
                    arr = jax.device_put(arr, dev)
        return arr
    arr_np = np.asarray(arr, dtype=dtype)
    if device is not None:
        dev = adapt_sharding(device, arr_np.shape)
        if dev is not None and dev != _default_device():
            return jax.device_put(arr_np, dev)
    return jnp.asarray(arr_np, dtype=dtype)


def encode(x, precision=None, device=None):
    """Encode plaintext data into the fixed-point integer ring."""
    if precision is None:
        precision = cfg.encoder.precision_bits

    # Already an encoded/secret-shared PriX Array
    if hasattr(x, "share"):
        return x

    scale = int(2**precision)
    if isinstance(x, (int, float, np.number)):
        return to_jax(np.round(scale * x), device=device, dtype=DATATYPE)
    elif isinstance(x, (list, tuple)):
        return to_jax(
            np.round(np.asarray(x, dtype=np.float64) * scale),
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
        if x.dtype == DATATYPE and precision == 0:
            arr = x
        elif jnp.issubdtype(x.dtype, jnp.floating):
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

    assert jnp.issubdtype(x.dtype, jnp.integer), (
        f"input must be an int array, got {x.dtype}"
    )
    x = x.astype(DATATYPE)

    if precision > 0:
        scale = int(2**precision)
        dividend = x >> precision
        remainder = x & (scale - 1)
        # Decode in float64: float32 has a 24-bit mantissa, so for
        # |x| >= 2^(24 - precision) (|x| >= 2^8 at f = 16) it would round away
        # fixed-point bits and quantize reported errors. float64 represents
        # every value with |x| < 2^(53 - precision) exactly.
        return dividend.astype(jnp.float64) + remainder.astype(
            jnp.float64
        ) / float(scale)
    return x


class FixedPointEncoder:
    """Encoder mapping floats/ints into scaled 64-bit fixed-point integers."""

    def __init__(self, precision_bits=None):
        if precision_bits is None:
            precision_bits = cfg.encoder.precision_bits
        self._precision_bits = int(precision_bits)

    @property
    def precision_bits(self):
        """Return the number of fractional precision bits."""
        return self._precision_bits

    @precision_bits.setter
    def precision_bits(self, value):
        self._precision_bits = int(value)

    @property
    def scale(self):
        """Return the fixed-point scaling factor 2**precision_bits."""
        return int(2**self._precision_bits)

    @property
    def _scale(self):
        return int(2**self._precision_bits)

    @_scale.setter
    def _scale(self, value):
        self._precision_bits = int(np.log2(value))

    def encode(self, x, device=None):
        """Encode `x` using this encoder's precision and target `device`."""
        return encode(x, precision=self._precision_bits, device=device)

    def decode(self, tensor):
        """Decode `tensor` using this encoder's precision."""
        return decode(tensor, precision=self._precision_bits)

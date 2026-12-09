#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Quantized Mixed-Precision Linear Layers (`Int8Linear`) for PriX.

Quantizes weights to symmetric per-channel INT8 ($W_q \in [-127, 127]$ with FP32
scale $s_c = \max_j |W_{c,j}| / 127$) and executes the inner matrix
multiplication via 8-bit radix-256 limb decomposition with
`jax.lax.dot_general(..., preferred_element_type=jnp.int32)`, unlocking GPU
INT8 Tensor Cores and Cloud TPU INT8 MXUs while preserving exact
$\mathbb{Z}_{2^{64}}$ ring arithmetic before per-channel rescaling.
"""

import math

import jax
import jax.numpy as jnp

import prix
from prix.encoder import DATATYPE
from prix.nn.base import Module
from prix.nn.base import _next_init_key
from prix.nn.linear import Linear

# Max K per int8 x int8 -> int32 chunk: max product is 128 * 127 = 16256, so
# 2^16 * 16256 = 1.065e9 < 2^31 - 1 (exact in signed int32 with 2x headroom).
_INT8_X_I64_MAX_K = 1 << 16


def _int8_x_int64_matmul_chunk(
    x_2d: jnp.ndarray, w_i8_t: jnp.ndarray, pad_n: int, n_dim: int
) -> jnp.ndarray:
    from prix.ring import _int8_digits

    k_chunk = int(x_2d.shape[-1])
    k_align = 16 if jax.default_backend() == "gpu" else 4
    pad_k = (-k_chunk) % k_align
    if pad_k:
        x_2d = jnp.pad(x_2d, ((0, 0), (0, pad_k)))
        w_i8_t = jnp.pad(w_i8_t, ((0, pad_k), (0, 0)))
    if pad_n:
        w_i8_t = jnp.pad(w_i8_t, ((0, 0), (0, pad_n)))

    # Stack all 8 int8 digits of x along batch axis:
    # (8, M, K) @ (K, N) -> (8, M, N) in int32
    x_digits = jnp.stack(_int8_digits(x_2d), axis=0)
    prods_i32 = jax.lax.dot_general(
        x_digits,
        w_i8_t,
        dimension_numbers=(((2,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    if pad_n:
        prods_i32 = prods_i32[..., :n_dim]
    prods_u64 = jax.lax.bitcast_convert_type(
        prods_i32.astype(jnp.int64), jnp.uint64
    )
    shifts = jnp.arange(0, 64, 8, dtype=jnp.uint64)[:, None, None]
    acc_u64 = jnp.sum(prods_u64 << shifts, axis=0)
    return jax.lax.bitcast_convert_type(acc_u64, DATATYPE)


@jax.jit
def _int8_x_int64_matmul_int8_jit(
    x_i64: jnp.ndarray, w_i8_t: jnp.ndarray
) -> jnp.ndarray:
    """Exact ring matmul `x_i64 @ w_i8_t (mod 2^64)` via int8 `dot_general`."""
    orig_shape = x_i64.shape
    k_dim = int(orig_shape[-1])
    n_dim = int(w_i8_t.shape[-1])
    x_2d = x_i64.reshape(-1, k_dim)
    pad_n = (-n_dim) % 4 if jax.default_backend() == "gpu" else 0
    max_k = _INT8_X_I64_MAX_K
    if k_dim <= max_k:
        out_2d = _int8_x_int64_matmul_chunk(x_2d, w_i8_t, pad_n, n_dim)
    else:
        out_2d = None
        for start in range(0, k_dim, max_k):
            stop = min(start + max_k, k_dim)
            part = _int8_x_int64_matmul_chunk(
                jax.lax.slice_in_dim(x_2d, start, stop, axis=1),
                jax.lax.slice_in_dim(w_i8_t, start, stop, axis=0),
                pad_n,
                n_dim,
            )
            out_2d = part if out_2d is None else out_2d + part
    return out_2d.reshape(orig_shape[:-1] + (n_dim,))


def _int8_x_int64_matmul_jit(
    x_i64: jnp.ndarray, w_i8_t: jnp.ndarray
) -> jnp.ndarray:
    """Computes exact ring matrix multiplication `x_i64 @ w_i8_t (mod 2^64)`.

    `w_i8_t` is `int8` in `[-127, 127]` and `x_i64` is decomposed into 8 signed
    radix-256 `int8` digits. Falls back to `_int64_matmul` on GPUs where XLA
    cannot lower int8 GEMMs (e.g. Turing / T4 or unsupported ROCm targets).
    """
    from prix.ring import _gpu_int8_gemm_supported
    from prix.ring import _int64_matmul

    if jax.default_backend() == "gpu" and not _gpu_int8_gemm_supported():
        return _int64_matmul(x_i64, w_i8_t.astype(DATATYPE))
    return _int8_x_int64_matmul_int8_jit(x_i64, w_i8_t)


def quantize_per_channel_int8(weight: jnp.ndarray):
    """Quantizes a 2D weight tensor to symmetric per-channel `int8`.

    Returns `int8` values in `[-127, 127]` for `(out_features, in_features)`
    and a 1D `float32` scale vector `(out_features,)`.
    """
    w = jnp.asarray(weight, dtype=jnp.float32)
    max_abs = jnp.max(jnp.abs(w), axis=-1)
    scale = jnp.where(max_abs > 0, max_abs / 127.0, jnp.float32(1.0 / 127.0))
    w_q = jnp.clip(jnp.round(w / scale[:, None]), -127.0, 127.0).astype(
        jnp.int8
    )
    return w_q, scale


class Int8Linear(Module):
    """Per-channel INT8 weight-quantized Linear layer.

    Supports both public quantized weights (`private_weights=False`, 0 rounds,
    INT8 MXU/TensorCore `dot_general`) and secret-shared quantized weights
    (`private_weights=True`, precision-0 integer matmul + per-channel scale).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        private_weights: bool = False,
        weight=None,
        bias_val=None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.private_weights = bool(private_weights)

        bound = 1.0 / math.sqrt(max(1, self.in_features))
        if weight is None:
            weight = jax.random.uniform(
                _next_init_key(),
                (self.out_features, self.in_features),
                dtype=jnp.float32,
                minval=-bound,
                maxval=bound,
            )
        w_q, w_scale = quantize_per_channel_int8(weight)
        object.__setattr__(self, "w_int8", w_q)
        object.__setattr__(self, "w_scale", w_scale)

        if self.private_weights:
            self.register_parameter("weight_q", w_q.astype(jnp.float32))
        if bias:
            if bias_val is None:
                bias_val = jax.random.uniform(
                    _next_init_key(),
                    (self.out_features,),
                    dtype=jnp.float32,
                    minval=-bound,
                    maxval=bound,
                )
            self.register_parameter(
                "bias", jnp.asarray(bias_val, dtype=jnp.float32)
            )

    @classmethod
    def from_linear(cls, linear_mod: Linear, private_weights: bool = False):
        """Creates an `Int8Linear` layer from an existing `Linear` module."""
        has_bias = (
            "bias" in linear_mod._parameters and linear_mod.bias is not None
        )
        if isinstance(linear_mod.weight, prix.Array) or (
            has_bias and isinstance(linear_mod.bias, prix.Array)
        ):
            raise TypeError(
                "Int8Linear.from_linear requires a public Linear layer; "
                "quantize before calling make_private()"
            )
        w = linear_mod.weight
        b = linear_mod.bias if has_bias else None
        return cls(
            in_features=linear_mod.in_features,
            out_features=linear_mod.out_features,
            bias=has_bias,
            private_weights=private_weights,
            weight=w,
            bias_val=b,
        )

    def make_private(self, mode=True, src=0):
        """Secret-shares (or opens) parameters, buffers, and int8 weights."""
        if not mode:
            out = super().make_private(mode=False, src=src)
            if isinstance(getattr(self, "w_scale", None), prix.Array):
                plain_scale = jnp.asarray(
                    self.w_scale.reconstruct(), dtype=jnp.float32
                )
                object.__setattr__(self, "w_scale", plain_scale)
            return out
        was_private = bool(self.private)
        saved_wq = None
        if (
            self.private_weights
            and not was_private
            and "weight_q" in self._parameters
            and not isinstance(self._parameters["weight_q"], prix.Array)
        ):
            # Avoid secret-sharing float32 weight_q in super() only to
            # overwrite it with precision=0 int8 shares below.
            saved_wq = self._parameters.pop("weight_q")
        try:
            out = super().make_private(mode=True, src=src)
        except Exception:
            if saved_wq is not None:
                self._parameters["weight_q"] = saved_wq
            raise
        if self.private_weights and (
            saved_wq is not None
            or not isinstance(self._parameters.get("weight_q"), prix.Array)
        ):
            enc_q = prix.array(
                self.w_int8.astype(jnp.int64), src=src, precision=0
            )
            enc_q._is_parameter = True
            enc_q._w_src = int(src)
            prix.dealer.register_weight(enc_q)
            if prix.comm.get().get_rank() == src:
                enc_q._plain_encoded = self.w_int8.astype(DATATYPE)
            self.register_parameter("weight_q", enc_q)
            if not isinstance(self.w_scale, prix.Array):
                enc_scale = prix.array(self.w_scale, src=src)
                object.__setattr__(self, "w_scale", enc_scale)
        return out

    def forward(self, x):
        """Applies the quantized linear transformation to `x`."""
        if isinstance(x, prix.Array):
            if self.private_weights:
                w_t = self.weight_q.t()
                prod_int = x.matmul(
                    w_t
                )  # precision remains `x.precision` since `w_t.precision == 0`
                out = prod_int * self.w_scale
            else:
                from prix.diagnostics.cost_model import _MetaShare

                if isinstance(x.share, _MetaShare):
                    raw_share = _MetaShare(
                        x.shape[:-1] + (self.out_features,), x.share.dtype
                    )
                else:
                    w_i8_t = jnp.swapaxes(self.w_int8, -1, -2)
                    raw_share = _int8_x_int64_matmul_jit(x.share, w_i8_t)
                prod_int = prix.Array.from_shares(
                    raw_share, precision=x.precision, device=x.device
                )
                out = prod_int * self.w_scale
            if "bias" in self._parameters and self.bias is not None:
                out = out + self.bias
            return out

        if isinstance(self.w_scale, prix.Array) or isinstance(
            getattr(self, "weight_q", None), prix.Array
        ):
            raise TypeError(
                "Cannot pass plaintext input to an Int8Linear with private "
                "weights; secret-share the input or call make_public()"
            )
        w_dequant_t = jnp.swapaxes(
            self.w_int8.astype(jnp.float32) * self.w_scale[:, None], -1, -2
        )
        out = jnp.matmul(x, w_dequant_t)
        if "bias" in self._parameters and self.bias is not None:
            if isinstance(self.bias, prix.Array):
                raise TypeError(
                    "Cannot pass plaintext input to an Int8Linear with "
                    "private bias; secret-share the input or make_public()"
                )
            out = out + self.bias
        return out


__all__ = ["Int8Linear", "quantize_per_channel_int8"]

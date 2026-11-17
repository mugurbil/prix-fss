#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bit-exact 64-bit ring matrix multiplication and convolution kernels."""

import os

import jax
import jax.numpy as jnp
import numpy as np

from prix.encoder import DATATYPE

# Largest contraction size K for which each limb-product GEMM is exact in
# float64 (every entry of A_i @ B_j must stay below 2^53):
#   22-bit limbs: K * 2^44 <= 2^53  ->  K <= 2^9
#   16-bit limbs: K * 2^32 <= 2^53  ->  K <= 2^21
# Larger contractions are split into chunks of at most _MATMUL_MAX_K_16 and the
# exact uint64 partial results are summed (wrap-around addition is exact mod
# 2^64).
_MATMUL_MAX_K_22 = 1 << 9
_MATMUL_MAX_K_16 = 1 << 21

# int8-limb path (TPU MXU: int8 x int8 -> int32). Each operand is split into 8
# balanced radix-256 digits in [-128, 127]; diagonal s = i + j (s < 8) is one
# GEMM over the K-concatenation of (s + 1) digit pairs, so its int32 entries
# are bounded by 8 * K * 2^14 <= 2^31 - 1 -> K <= 2^14 - 1 (all digits -128
# attains the bound); we use the power of two 2^13 so that we never rely on
# int32 wrap-around.
_MATMUL_MAX_K_INT8 = 1 << 13

# Ring matmul implementation: 'auto' (int8 on TPUs and on GPUs with compute
# capability >= 8.0 but throttled FP64, float64 limbs elsewhere), 'f64', or
# 'int8'.
_MATMUL_IMPL = os.environ.get("PRIX_MATMUL_IMPL", "auto").lower()


@jax.jit
def _int64_matmul(a, b):
    """Compute bit-exact 64-bit ring matrix multiplication mod 2^64.

    Uses limb splitting in float64:
    - For K <= 512: 3 limbs of 22 bits (6 float64 matmuls instead of CrypTen's
      9).
    - For K > 512: 4 limbs of 16 bits (10 float64 matmuls instead of CrypTen's
      16).
    - For K > 2^21: the contraction is split into chunks of at most 2^21, each
      computed exactly as above, and the partial results are summed mod 2^64.
    On GPU, limbs are stacked along axis 0 to execute a single
    cublasDgemmStridedBatched kernel. On TPU (no float64 hardware) the
    int8-limb path `_int64_matmul_int8` is used instead.
    """
    if _use_int8_matmul():
        exact_fn, max_k = _int64_matmul_int8, _MATMUL_MAX_K_INT8
    else:
        exact_fn, max_k = _int64_matmul_exact, _MATMUL_MAX_K_16
    k = a.shape[-1]
    if k <= max_k:
        return exact_fn(a, b)
    b_axis = b.ndim - 2 if b.ndim >= 2 else 0
    res = None
    for start in range(0, k, max_k):
        stop = min(start + max_k, k)
        part = exact_fn(
            jax.lax.slice_in_dim(a, start, stop, axis=a.ndim - 1),
            jax.lax.slice_in_dim(b, start, stop, axis=b_axis),
        )
        res = (
            part if res is None else res + part
        )  # int64 addition wraps mod 2^64
    return res


@jax.jit
def _split_u16_f64(x):
    """Split int64/uint64 `x` into four 16-bit unsigned float64 limb arrays."""
    ux = jax.lax.bitcast_convert_type(x, jnp.uint64)
    mask16 = jnp.uint64(0xFFFF)
    return (
        (ux & mask16).astype(jnp.float64),
        ((ux >> 16) & mask16).astype(jnp.float64),
        ((ux >> 32) & mask16).astype(jnp.float64),
        (ux >> 48).astype(jnp.float64),
    )


@jax.jit
def _int64_matmul_presplit16(a, b0, b1, b2, b3):
    """Exact mod-2^64 matmul (`K <= 2^21`) with pre-split 16-bit RHS limbs."""
    a0, a1, a2, a3 = _split_u16_f64(a)
    if jax.default_backend() == "gpu":
        if a0.ndim > b0.ndim:
            pad = (1,) * (a0.ndim - b0.ndim)
            b0, b1, b2, b3 = (
                b0.reshape(pad + b0.shape),
                b1.reshape(pad + b1.shape),
                b2.reshape(pad + b2.shape),
                b3.reshape(pad + b3.shape),
            )
        elif b0.ndim > a0.ndim:
            pad = (1,) * (b0.ndim - a0.ndim)
            a0, a1, a2, a3 = (
                a0.reshape(pad + a0.shape),
                a1.reshape(pad + a1.shape),
                a2.reshape(pad + a2.shape),
                a3.reshape(pad + a3.shape),
            )
        lhs = jnp.stack([a0, a0, a1, a0, a1, a2, a0, a1, a2, a3], axis=0)
        rhs = jnp.stack([b0, b1, b0, b2, b1, b0, b3, b2, b1, b0], axis=0)
        p = jnp.matmul(lhs, rhs).astype(jnp.uint64)
        c0 = p[0]
        c1 = p[1] + p[2]
        c2 = p[3] + p[4] + p[5]
        c3 = p[6] + p[7] + p[8] + p[9]
    else:
        # Convert each limb product to uint64 before summing, so every float64
        # value stays below K * 2^32 <= 2^53 (exact for K <= 2^21, as on GPU).
        def u(x):
            return x.astype(jnp.uint64)

        c0 = u(a0 @ b0)
        c1 = u(a0 @ b1) + u(a1 @ b0)
        c2 = u(a0 @ b2) + u(a1 @ b1) + u(a2 @ b0)
        c3 = u(a0 @ b3) + u(a1 @ b2) + u(a2 @ b1) + u(a3 @ b0)
    res = (
        c0
        + (c1 << jnp.uint64(16))
        + (c2 << jnp.uint64(32))
        + (c3 << jnp.uint64(48))
    )
    return jax.lax.bitcast_convert_type(res, DATATYPE)


@jax.jit
def _dot_i64_vec(a, b):
    """Exact mod-2^64 vector-matrix dot `(1, K) @ (K, D)` in native int64."""
    return jax.lax.dot_general(
        a, b, (((1,), (0,)), ((), ())), preferred_element_type=DATATYPE
    )


_CPU_LIMB_TILE_ELEMS = 1 << 23  # ~256 MiB of 4x float64 limbs per RHS tile


def _int64_matmul_presplit_lhs16(a0, a1, a2, a3, b):
    """Exact mod-2^64 2-D CPU matmul (`K <= 2^21`) with pre-split LHS limbs."""
    b0, b1, b2, b3 = _split_u16_f64(b)

    def u(x):
        return x.astype(jnp.uint64)

    c0 = u(a0 @ b0)
    c1 = u(a0 @ b1) + u(a1 @ b0)
    c2 = u(a0 @ b2) + u(a1 @ b1) + u(a2 @ b0)
    c3 = u(a0 @ b3) + u(a1 @ b2) + u(a2 @ b1) + u(a3 @ b0)
    res = (
        c0
        + (c1 << jnp.uint64(16))
        + (c2 << jnp.uint64(32))
        + (c3 << jnp.uint64(48))
    )
    return jax.lax.bitcast_convert_type(res, DATATYPE)


def _int64_matmul_exact(a, b):
    """Exact limb-split matmul for a single chunk with K <= _MATMUL_MAX_K_16."""
    is_gpu = jax.default_backend() == "gpu"
    if (
        not is_gpu
        and jax.default_backend() == "cpu"
        and a.ndim == 2
        and b.ndim == 2
        and a.shape[0] == 1
    ):
        return _dot_i64_vec(a, b)
    ua = jax.lax.bitcast_convert_type(a, jnp.uint64)
    ub = jax.lax.bitcast_convert_type(b, jnp.uint64)
    k = a.shape[-1]
    if is_gpu:
        if ua.ndim > ub.ndim:
            ub = ub.reshape((1,) * (ua.ndim - ub.ndim) + ub.shape)
        elif ub.ndim > ua.ndim:
            ua = ua.reshape((1,) * (ub.ndim - ua.ndim) + ua.shape)
    if k <= _MATMUL_MAX_K_22:
        mask22 = jnp.uint64((1 << 22) - 1)
        a0 = (ua & mask22).astype(jnp.float64)
        a1 = ((ua >> 22) & mask22).astype(jnp.float64)
        a2 = (ua >> 44).astype(jnp.float64)
        b0 = (ub & mask22).astype(jnp.float64)
        b1 = ((ub >> 22) & mask22).astype(jnp.float64)
        b2 = (ub >> 44).astype(jnp.float64)

        if is_gpu:
            lhs = jnp.stack([a0, a0, a1, a0, a1, a2], axis=0)
            rhs = jnp.stack([b0, b1, b0, b2, b1, b0], axis=0)
            p = jnp.matmul(lhs, rhs).astype(jnp.uint64)
            c0 = p[0]
            c1 = p[1] + p[2]
            c2 = p[3] + p[4] + p[5]
        elif k <= 128:
            c0 = (a0 @ b0).astype(jnp.float64).astype(jnp.uint64)
            c1 = (a0 @ b1 + a1 @ b0).astype(jnp.float64).astype(jnp.uint64)
            c2 = (
                (a0 @ b2 + a1 @ b1 + a2 @ b0)
                .astype(jnp.float64)
                .astype(jnp.uint64)
            )
        else:
            c0 = (a0 @ b0).astype(jnp.uint64)
            c1 = (a0 @ b1).astype(jnp.uint64) + (a1 @ b0).astype(jnp.uint64)
            c2 = (
                (a0 @ b2).astype(jnp.uint64)
                + (a1 @ b1).astype(jnp.uint64)
                + (a2 @ b0).astype(jnp.uint64)
            )
        res = c0 + (c1 << jnp.uint64(22)) + (c2 << jnp.uint64(44))
        return jax.lax.bitcast_convert_type(res, DATATYPE)

    if (
        not is_gpu
        and a.ndim == 2
        and b.ndim == 2
        and b.size > _CPU_LIMB_TILE_ELEMS
    ):
        cols = int(b.shape[1])
        tile = max(64, _CPU_LIMB_TILE_ELEMS // max(1, int(k)))
        if tile < cols:
            a0, a1, a2, a3 = _split_u16_f64(a)
            m_rows = int(a.shape[0])
            out = jnp.zeros((m_rows, cols), dtype=DATATYPE)
            n_full = cols // tile

            def col_body(i, acc):
                c0_idx = i * tile
                b_sl = jax.lax.dynamic_slice(b, (0, c0_idx), (int(k), tile))
                part = _int64_matmul_presplit_lhs16(a0, a1, a2, a3, b_sl)
                return jax.lax.dynamic_update_slice(acc, part, (0, c0_idx))

            out = jax.lax.fori_loop(0, n_full, col_body, out)
            rem = cols - n_full * tile
            if rem:
                c0_idx = n_full * tile
                part = _int64_matmul_presplit_lhs16(
                    a0, a1, a2, a3, b[:, c0_idx:]
                )
                out = jax.lax.dynamic_update_slice(out, part, (0, c0_idx))
            return out

    b0, b1, b2, b3 = _split_u16_f64(b)
    return _int64_matmul_presplit16(a, b0, b1, b2, b3)


def _gpu_has_fast_fp64() -> bool:
    """Return True if the primary GPU has unthrottled datacenter FP64 cores.

    Datacenter GPUs have a 1:2 FP64:FP32 throughput ratio (e.g., NVIDIA V100,
    A100, H100, H200, B100, B200, GH200). Returns False on inference/consumer
    GPUs (e.g., Tesla T4, L4, L40, A10, RTX, GTX) where FP64 is throttled to
    1:32 or 1:64 of FP32 throughput and INT8 Tensor Cores are >10x faster.
    """
    try:
        devs = jax.devices("gpu")
        if not devs:
            return False
        kind = str(getattr(devs[0], "device_kind", "")).upper()
        return any(
            tag in kind
            for tag in (
                "V100",
                "A100",
                "A800",
                "H100",
                "H800",
                "H200",
                "GH200",
                "B100",
                "B200",
                "MI2",
                "MI3",
            )
        )
    except Exception:
        return False


def _gpu_int8_gemm_supported() -> bool:
    """Return True if XLA can lower the batched int8 GEMMs on the primary GPU.

    XLA lowers int8 x int8 -> int32 dots to cuBLASLt, which finds no algorithm
    for the batched, strided layouts of `_int64_matmul_int8` before Ampere
    (compute capability 8.0): on a Tesla T4 (7.5) compilation fails with
    "cublasLtMatmulAlgoGetHeuristic ... the requested functionality is not
    supported".
    """
    try:
        cc = str(getattr(jax.devices("gpu")[0], "compute_capability", ""))
        return int(cc.split(".")[0]) >= 8
    except Exception:
        return False


def _use_int8_matmul():
    """True if ring matmuls should use int8 limbs (trace-time decision)."""
    impl = _MATMUL_IMPL
    if impl == "int8":
        return True
    if impl == "f64":
        return False
    backend = jax.default_backend()
    if backend == "tpu":
        return True
    if backend == "gpu":
        return not _gpu_has_fast_fp64() and _gpu_int8_gemm_supported()
    return False


def _int8_digits(x):
    """Split int64 `x` into 8 balanced radix-256 digits in [-128, 127].

    Satisfies sum_i d_i * 256^i == x (mod 2^64). The final carry out of digit
    7 vanishes mod 2^64.
    """
    u = jax.lax.bitcast_convert_type(x, jnp.uint64)
    carry = jnp.zeros(x.shape, dtype=jnp.int32)
    digits = []
    for i in range(8):
        byte = ((u >> jnp.uint64(8 * i)) & jnp.uint64(0xFF)).astype(
            jnp.int32
        ) + carry
        hi = byte >= 128
        digits.append(jnp.where(hi, byte - 256, byte).astype(jnp.int8))
        carry = hi.astype(jnp.int32)
    return digits


def _int64_matmul_int8(a, b):
    """Exact mod-2^64 matmul for a single chunk using int8 GEMMs.

    Uses only int8 x int8 -> int32 GEMMs (native on the TPU MXU; no float64
    or int64 GEMMs) for chunks with K <= _MATMUL_MAX_K_INT8.

    With a = sum_i A_i 256^i and b = sum_j B_j 256^j, only digit pairs with
    i + j < 8 survive mod 2^64. Diagonal s is computed as one GEMM by
    concatenating [A_0 .. A_s] along K against [B_s .. B_0], i.e. 8 GEMMs /
    36 digit products total.
    """
    da, db = _int8_digits(a), _int8_digits(b)
    b_axis = b.ndim - 2 if b.ndim >= 2 else 0
    res = None
    for s in range(8):
        lhs = jnp.concatenate([da[i] for i in range(s + 1)], axis=-1)
        rhs = jnp.concatenate([db[s - i] for i in range(s + 1)], axis=b_axis)
        c = jnp.matmul(lhs, rhs, preferred_element_type=jnp.int32).astype(
            DATATYPE
        )
        term = (
            c
            if s == 0
            else jax.lax.shift_left(c, jnp.asarray(8 * s, dtype=DATATYPE))
        )
        res = (
            term if res is None else res + term
        )  # int64 addition wraps mod 2^64
    return res


def _ring_conv(a, b, **conv_kwargs):
    """Exact mod-2^64 `jax.lax.conv_general_dilated` on int64 shares.

    Uses the native int64 convolution, or int8 digit convolutions (see
    `_int64_matmul_int8`) when `_use_int8_matmul()` (TPU has no 64-bit
    convolution hardware).

    On the int8 path a grouped convolution runs as one ungrouped convolution
    per group (int8 grouped convolutions were observed to be inexact on TPU),
    and the contraction K = C_in * prod(kernel spatial dims) is split over
    input channels into chunks of at most _MATMUL_MAX_K_INT8 so the int32
    accumulators cannot overflow.
    """
    if not _use_int8_matmul():
        return jax.lax.conv_general_dilated(a, b, **conv_kwargs)
    groups = conv_kwargs.get("feature_group_count", 1)
    if groups != 1:
        kw = dict(conv_kwargs, feature_group_count=1)
        cin_g, cout_g = b.shape[1], b.shape[0] // groups
        return jnp.concatenate(
            [
                _ring_conv(
                    jax.lax.slice_in_dim(a, g * cin_g, (g + 1) * cin_g, axis=1),
                    jax.lax.slice_in_dim(
                        b, g * cout_g, (g + 1) * cout_g, axis=0
                    ),
                    **kw,
                )
                for g in range(groups)
            ],
            axis=1,
        )
    spatial = int(np.prod(b.shape[2:]))
    max_k = _MATMUL_MAX_K_INT8
    if b.shape[1] * spatial <= max_k:
        return _int64_conv_int8(a, b, conv_kwargs)
    # Split input channels: conv is linear in the channel sum.
    c_chunk = max(1, max_k // spatial)
    res = None
    for start in range(0, b.shape[1], c_chunk):
        stop = min(start + c_chunk, b.shape[1])
        part = _int64_conv_int8(
            jax.lax.slice_in_dim(a, start, stop, axis=1),
            jax.lax.slice_in_dim(b, start, stop, axis=1),
            conv_kwargs,
        )
        res = part if res is None else res + part
    return res


def _int64_conv_int8(a, b, conv_kwargs):
    """Single-chunk ungrouped int8-digit ring convolution.

    Like `_int64_matmul_int8`, diagonal s = i + j < 8 is one int8 x int8 ->
    int32 conv over the channel-concatenation of its s + 1 digit pairs (8
    convs total).
    """
    da, db = _int8_digits(a), _int8_digits(b)
    res = None
    for s in range(8):
        lhs = jnp.concatenate([da[i] for i in range(s + 1)], axis=1)
        rhs = jnp.concatenate([db[s - i] for i in range(s + 1)], axis=1)
        c = jax.lax.conv_general_dilated(
            lhs, rhs, preferred_element_type=jnp.int32, **conv_kwargs
        ).astype(DATATYPE)
        term = (
            c
            if s == 0
            else jax.lax.shift_left(c, jnp.asarray(8 * s, dtype=DATATYPE))
        )
        res = term if res is None else res + term
    return res


def _eval_ring_op(op, a, b, *args, **kwargs):
    """Evaluate a ring operation on int64 JAX arrays."""
    if op == "mul":
        return a * b
    elif op == "matmul":
        return _int64_matmul(a, b)
    elif op == "conv1d":
        stride = kwargs.get("stride", args[0] if len(args) > 0 else 1)
        padding = kwargs.get("padding", args[1] if len(args) > 1 else 0)
        dilation = kwargs.get("dilation", args[2] if len(args) > 2 else 1)
        groups = kwargs.get("groups", args[3] if len(args) > 3 else 1)
        s = (stride,) if isinstance(stride, int) else tuple(stride)
        p = (
            [(padding, padding)]
            if isinstance(padding, int)
            else [(padding[0], padding[0])]
        )
        d = (dilation,) if isinstance(dilation, int) else tuple(dilation)
        return _ring_conv(
            a,
            b,
            window_strides=s,
            padding=p,
            rhs_dilation=d,
            feature_group_count=groups,
            dimension_numbers=("NCH", "OIH", "NCH"),
        )
    elif op == "conv2d":
        stride = kwargs.get("stride", args[0] if len(args) > 0 else 1)
        padding = kwargs.get("padding", args[1] if len(args) > 1 else 0)
        dilation = kwargs.get("dilation", args[2] if len(args) > 2 else 1)
        groups = kwargs.get("groups", args[3] if len(args) > 3 else 1)
        s = (stride, stride) if isinstance(stride, int) else tuple(stride)
        if isinstance(padding, int):
            p = [(padding, padding), (padding, padding)]
        else:
            p = [(padding[0], padding[0]), (padding[1], padding[1])]
        d = (
            (dilation, dilation)
            if isinstance(dilation, int)
            else tuple(dilation)
        )
        return _ring_conv(
            a,
            b,
            window_strides=s,
            padding=p,
            rhs_dilation=d,
            feature_group_count=groups,
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )
    else:
        raise ValueError(f"Unsupported ring operation: {op}")

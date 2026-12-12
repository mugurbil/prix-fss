#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bit-exact 64-bit ring matrix multiplication and convolution kernels."""

import ctypes
import functools
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from prix.encoder import DATATYPE
from prix.runtime.csrc_loader import _require_aes
from prix.runtime.csrc_loader import check_aes_rc
from prix.runtime.csrc_loader import cpu_matmul_isa
from prix.runtime.csrc_loader import cpu_matmul_threads
from prix.runtime.csrc_loader import ensure_cpu_matmul_ffi
from prix.runtime.metal_loader import _require_accelerate
from prix.runtime.metal_loader import _require_metal
from prix.runtime.metal_loader import check_metal_rc
from prix.runtime.metal_loader import ensure_accelerate_matmul_ffi
from prix.runtime.metal_loader import ensure_metal_matmul_ffi
from prix.runtime.metal_loader import metal_active
from prix.runtime.metal_loader import metal_matmul_impl_code
from prix.runtime.metal_loader import metal_matmul_min_ops

# Largest contraction size K for which each limb-product GEMM is exact in
# float64 (every entry of A_i @ B_j must stay in [-2^53, 2^53]):
#   signed balanced 22-bit limbs (|d_i| <= 2^21): K * 2^42 <= 2^53 -> K <= 2^11
#   unsigned 16-bit limbs (presplit16):           K * 2^32 <= 2^53 -> K <= 2^21
# Larger contractions are split into chunks of at most _MATMUL_MAX_K_22 (6
# GEMMs per chunk) and the exact int64 partial results are summed (wrap-around
# addition is exact mod 2^64).
_MATMUL_MAX_K_22 = 1 << 11
_MATMUL_MAX_K_16 = 1 << 21

# int8-limb path (TPU MXU: int8 x int8 -> int32). Each operand is split into 8
# balanced radix-256 digits in [-128, 127]; diagonal s = i + j (s < 8) is one
# GEMM over the K-concatenation of (s + 1) digit pairs, so its int32 entries
# are bounded by 8 * K * 2^14 <= 2^31 - 1 -> K <= 2^14 - 1 (all digits -128
# attains the bound); we use the power of two 2^13 so that we never rely on
# int32 wrap-around.
_MATMUL_MAX_K_INT8 = 1 << 13

# Ring matmul implementation: 'auto' (metal when active for M > 1, AVX-512DQ /
# AVX2 C/OpenMP SIMD on x86-64 CPU, int8 on TPUs and on GPUs with compute
# capability >= 8.0 but throttled FP64, balanced float64 limbs elsewhere),
# 'simd', 'avx512', 'avx2', 'f64', 'int8', 'metal', or 'accelerate'.
_MATMUL_IMPL = os.environ.get("PRIX_MATMUL_IMPL", "auto").lower()
_CPU_SIMD_MIN_OPS = 1 << 15  # avoid pure_callback overhead on tiny matmuls


def _matmul_impl():
    env = os.environ.get("PRIX_MATMUL_IMPL")
    if env is not None:
        return env.strip().lower()
    return _MATMUL_IMPL


def _prep_matmul_batch(a, b):
    """Normalizes `(..., M, K) @ (..., K, N)` for C/Metal batched matmul."""
    a_is_1d = a.ndim == 1
    b_is_1d = b.ndim == 1
    if a_is_1d:
        a = a[None, :]
    if b_is_1d:
        b = b[:, None]
    m, k = int(a.shape[-2]), int(a.shape[-1])
    n = int(b.shape[-1])
    a_batch = a.shape[:-2]
    b_batch = b.shape[:-2]
    out_batch = np.broadcast_shapes(a_batch, b_batch)
    b_b = int(np.prod(b_batch)) if b_batch else 1
    b_out = int(np.prod(out_batch)) if out_batch else 1
    if b_b == 1:
        # Fold batch into M: (B_a, M, K) @ (1, K, N) -> (B_a * M, K) @ (K, N)
        a_3d = a.reshape(b_out, m, k)
        b_3d = b.reshape(1, k, n)
        ba_c, bb_c = b_out, 1
    else:
        a_3d = jnp.broadcast_to(a, out_batch + (m, k)).reshape(b_out, m, k)
        b_3d = jnp.broadcast_to(b, out_batch + (k, n)).reshape(b_out, k, n)
        ba_c, bb_c = b_out, b_out
    out_shape = out_batch
    if not a_is_1d:
        out_shape = out_shape + (m,)
    if not b_is_1d:
        out_shape = out_shape + (n,)
    return a_3d, b_3d, ba_c, bb_c, m, k, n, out_shape


def _as_contig_i64(x):
    """Return a zero-copy C-contiguous int64 view when possible."""
    arr = np.asarray(x)
    if arr.dtype == np.int64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.int64)


def _native_int64_matmul(a, b, backend: str):
    """Exact mod-2^64 matmul via Metal/MPS (`'metal'`) or Accelerate AMX."""
    impl_code = metal_matmul_impl_code() if backend == "metal" else 0
    if backend == "metal" and ensure_metal_matmul_ffi():
        suffix = (
            "mps" if impl_code == 1 else ("u64" if impl_code == 2 else "auto")
        )
        return _cpu_simd_ffi_matmul_jit(
            a, b, f"prix_metal_int64_matmul_{suffix}"
        )
    if backend != "metal" and ensure_accelerate_matmul_ffi():
        return _cpu_simd_ffi_matmul_jit(a, b, "prix_accelerate_int64_matmul")

    a_3d, b_3d, ba_c, bb_c, m, k, n, out_shape = _prep_matmul_batch(a, b)
    if ba_c == 0 or bb_c == 0 or m == 0 or n == 0:
        return jnp.zeros(out_shape, dtype=jnp.int64)
    if k == 0:
        return jnp.zeros(out_shape, dtype=jnp.int64)

    def _cb(a_np, b_np):
        ac = _as_contig_i64(a_np)
        bc = _as_contig_i64(b_np)
        b_out = max(ba_c, bb_c)
        out = np.empty((b_out, m, n), dtype=np.int64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        if backend == "metal":
            lib = _require_metal()
            rc = lib.prix_metal_int64_matmul(
                ac.ctypes.data_as(i64_p),
                bc.ctypes.data_as(i64_p),
                out.ctypes.data_as(i64_p),
                ctypes.c_size_t(ba_c),
                ctypes.c_size_t(bb_c),
                ctypes.c_size_t(m),
                ctypes.c_size_t(k),
                ctypes.c_size_t(n),
                ctypes.c_int(impl_code),
            )
            check_metal_rc(rc, "prix_metal_int64_matmul")
        else:
            lib = _require_accelerate()
            rc = lib.prix_accelerate_int64_matmul(
                ac.ctypes.data_as(i64_p),
                bc.ctypes.data_as(i64_p),
                out.ctypes.data_as(i64_p),
                ctypes.c_size_t(ba_c),
                ctypes.c_size_t(bb_c),
                ctypes.c_size_t(m),
                ctypes.c_size_t(k),
                ctypes.c_size_t(n),
            )
            check_metal_rc(rc, "prix_accelerate_int64_matmul")
        return out.reshape(out_shape)

    if not isinstance(a_3d, jax.core.Tracer) and not isinstance(
        b_3d, jax.core.Tracer
    ):
        return jnp.asarray(_cb(a_3d, b_3d), dtype=DATATYPE)
    sh_out = jax.ShapeDtypeStruct(out_shape, DATATYPE)
    return jax.pure_callback(_cb, sh_out, a_3d, b_3d, vmap_method="sequential")


@functools.partial(jax.jit, static_argnames=("target",))
def _cpu_simd_ffi_matmul_jit(a, b, target: str):
    a_3d, b_3d, ba_c, bb_c, m, k, n, out_shape = _prep_matmul_batch(a, b)
    if ba_c == 0 or bb_c == 0 or m == 0 or n == 0 or k == 0:
        return jnp.zeros(out_shape, dtype=DATATYPE)
    if a_3d.dtype != DATATYPE:
        a_3d = a_3d.astype(DATATYPE)
    if b_3d.dtype != DATATYPE:
        b_3d = b_3d.astype(DATATYPE)
    b_out = max(ba_c, bb_c)
    sh_out = jax.ShapeDtypeStruct((b_out, m, n), DATATYPE)
    out_3d = jax.ffi.ffi_call(
        target,
        sh_out,
        vmap_method="sequential",
    )(a_3d, b_3d)
    return out_3d.reshape(out_shape)


def _native_cpu_simd_matmul(a, b, isa_override: int = 0):
    """Exact mod-2^64 matmul via C/OpenMP AVX-512DQ / AVX2 SIMD kernel."""
    if ensure_cpu_matmul_ffi():
        suffix = (
            "avx512"
            if isa_override == 2
            else ("avx2" if isa_override == 1 else "auto")
        )
        return _cpu_simd_ffi_matmul_jit(a, b, f"prix_cpu_int64_matmul_{suffix}")

    a_3d, b_3d, ba_c, bb_c, m, k, n, out_shape = _prep_matmul_batch(a, b)
    if ba_c == 0 or bb_c == 0 or m == 0 or n == 0 or k == 0:
        return jnp.zeros(out_shape, dtype=DATATYPE)
    b_out = max(ba_c, bb_c)
    nthreads = cpu_matmul_threads()

    def _cb(a_np, b_np):
        ac = _as_contig_i64(a_np)
        bc = _as_contig_i64(b_np)
        out = np.empty((b_out, m, n), dtype=np.int64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        lib = _require_aes()
        rc = lib.prix_cpu_int64_matmul(
            ac.ctypes.data_as(i64_p),
            bc.ctypes.data_as(i64_p),
            out.ctypes.data_as(i64_p),
            ctypes.c_size_t(ba_c),
            ctypes.c_size_t(bb_c),
            ctypes.c_size_t(m),
            ctypes.c_size_t(k),
            ctypes.c_size_t(n),
            ctypes.c_int(isa_override),
            ctypes.c_int(nthreads),
        )
        check_aes_rc(rc, "prix_cpu_int64_matmul")
        return out.reshape(out_shape)

    if not isinstance(a_3d, jax.core.Tracer) and not isinstance(
        b_3d, jax.core.Tracer
    ):
        return jnp.asarray(_cb(a_3d, b_3d), dtype=DATATYPE)
    sh_out = jax.ShapeDtypeStruct(out_shape, DATATYPE)
    return jax.pure_callback(_cb, sh_out, a_3d, b_3d, vmap_method="sequential")


def _use_cpu_simd_matmul() -> bool:
    """Return True if C uint64 SIMD ring matmul is active on CPU."""
    if jax.default_backend() != "cpu":
        return False
    impl = _matmul_impl()
    if impl in ("simd", "avx512", "avx2"):
        return True
    if impl != "auto":
        return False
    return cpu_matmul_isa() > 0


def _matmul_ops(a, b) -> int:
    m = 1 if a.ndim == 1 else int(a.shape[-2])
    k = int(a.shape[-1])
    n = 1 if b.ndim == 1 else int(b.shape[-1])
    out_batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    batch = int(np.prod(out_batch)) if out_batch else 1
    return batch * m * k * n


@functools.partial(jax.jit, static_argnames=("use_int8",))
def _int64_matmul_xla_impl(a, b, use_int8: bool):
    if use_int8:
        exact_fn, max_k = _int64_matmul_int8, _MATMUL_MAX_K_INT8
    else:
        exact_fn, max_k = _int64_matmul_exact, _MATMUL_MAX_K_22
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


def _int64_matmul_xla(a, b):
    """XLA-compiled exact 64-bit ring matrix multiplication mod 2^64."""
    return _int64_matmul_xla_impl(a, b, _use_int8_matmul())


def _int64_matmul(a, b):
    """Compute bit-exact 64-bit ring matrix multiplication mod 2^64.

    Uses Metal/MPS on Apple Silicon when `device="metal"` is active, Apple
    Accelerate (AMX) via `PRIX_MATMUL_IMPL=accelerate` on macOS ARM64,
    AVX-512DQ / AVX2 C/OpenMP SIMD on x86-64 CPU, int8 limbs on TPU and
    throttled-FP64 Ampere+ GPUs, and balanced 22-bit float64 limbs elsewhere.
    """
    impl = _matmul_impl()
    ops = _matmul_ops(a, b)
    if impl == "metal":
        return _native_int64_matmul(a, b, "metal")
    if impl == "accelerate":
        return _native_int64_matmul(a, b, "accelerate")
    if impl in ("simd", "avx512", "avx2"):
        isa = 2 if impl == "avx512" else (1 if impl == "avx2" else 0)
        return _native_cpu_simd_matmul(a, b, isa_override=isa)
    if impl == "auto" and jax.default_backend() == "cpu":
        m_dim = 1 if a.ndim == 1 else int(a.shape[-2])
        if metal_active() and m_dim > 1 and ops >= metal_matmul_min_ops():
            return _native_int64_matmul(a, b, "metal")
        if ops >= _CPU_SIMD_MIN_OPS and cpu_matmul_isa() > 0:
            return _native_cpu_simd_matmul(a, b, isa_override=0)
    return _int64_matmul_xla(a, b)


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


# Threshold (in int64 elements) above which the GPU FP64 limb paths avoid
# 6x/10x stacked RHS copies and instead issue 3/4 grouped GEMMs (cutting peak
# FP64 VRAM scratch and weight HBM reads by 2x-2.5x).
_GPU_FP64_STACK_MAX_ELEMS = 1 << 20


@jax.jit
def _int64_matmul_presplit16(a, b0, b1, b2, b3):
    """Exact mod-2^64 matmul (`K <= 2^21`) with pre-split 16-bit RHS limbs."""
    a0, a1, a2, a3 = _split_u16_f64(a)
    if jax.default_backend() == "gpu":
        a_1d = a0.ndim == 1
        b_1d = b0.ndim == 1
        if a_1d:
            a0, a1, a2, a3 = (x[None, :] for x in (a0, a1, a2, a3))
        if b_1d:
            b0, b1, b2, b3 = (x[:, None] for x in (b0, b1, b2, b3))
        folded_shape = None
        if (
            not a_1d
            and not b_1d
            and a0.ndim > 2
            and b0.ndim >= 2
            and all(d == 1 for d in b0.shape[:-2])
        ):
            lead = (1,) * max(0, b0.ndim - a0.ndim)
            folded_shape = lead + a0.shape[:-1] + (b0.shape[-1],)
            a0, a1, a2, a3 = (
                x.reshape((-1, x.shape[-1])) for x in (a0, a1, a2, a3)
            )
            b0, b1, b2, b3 = (
                x.reshape((x.shape[-2], x.shape[-1])) for x in (b0, b1, b2, b3)
            )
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
        if max(a0.size, b0.size) > _GPU_FP64_STACK_MAX_ELEMS:
            a_limbs = (a0, a1, a2, a3)
            b_limbs = (b0, b1, b2, b3)
            m_dim = int(a0.shape[-2])
            n_dim = int(b0.shape[-1])
            c_acc = [None, None, None, None]
            if m_dim <= n_dim:
                for j in range(4):
                    cnt = 4 - j
                    lhs_j = (
                        a_limbs[0]
                        if cnt == 1
                        else jnp.concatenate(a_limbs[:cnt], axis=-2)
                    )
                    pj = jnp.matmul(lhs_j, b_limbs[j]).astype(jnp.uint64)
                    if cnt == 1:
                        c_acc[j] = pj if c_acc[j] is None else c_acc[j] + pj
                    else:
                        pj = pj.reshape(pj.shape[:-2] + (cnt, m_dim, n_dim))
                        for i in range(cnt):
                            s = i + j
                            part = pj[..., i, :, :]
                            c_acc[s] = (
                                part if c_acc[s] is None else c_acc[s] + part
                            )
            else:
                for i in range(4):
                    cnt = 4 - i
                    rhs_i = (
                        b_limbs[0]
                        if cnt == 1
                        else jnp.concatenate(b_limbs[:cnt], axis=-1)
                    )
                    pi = jnp.matmul(a_limbs[i], rhs_i).astype(jnp.uint64)
                    if cnt == 1:
                        c_acc[i] = pi if c_acc[i] is None else c_acc[i] + pi
                    else:
                        pi = pi.reshape(pi.shape[:-1] + (cnt, n_dim))
                        for j in range(cnt):
                            s = i + j
                            part = pi[..., j, :]
                            c_acc[s] = (
                                part if c_acc[s] is None else c_acc[s] + part
                            )
            c0, c1, c2, c3 = c_acc
        else:
            lhs = jnp.stack([a0, a0, a1, a0, a1, a2, a0, a1, a2, a3], axis=0)
            rhs = jnp.stack([b0, b1, b0, b2, b1, b0, b3, b2, b1, b0], axis=0)
            p = jnp.matmul(lhs, rhs).astype(jnp.uint64)
            c0 = p[0]
            c1 = p[1] + p[2]
            c2 = p[3] + p[4] + p[5]
            c3 = p[6] + p[7] + p[8] + p[9]
        res = (
            c0
            + (c1 << jnp.uint64(16))
            + (c2 << jnp.uint64(32))
            + (c3 << jnp.uint64(48))
        )
        if folded_shape is not None:
            res = res.reshape(folded_shape)
        if a_1d and b_1d:
            res = res[0, 0]
        elif a_1d:
            res = res[..., 0, :]
        elif b_1d:
            res = res[..., 0]
        return jax.lax.bitcast_convert_type(res, DATATYPE)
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


_CPU_LIMB_TILE_ELEMS = 1 << 23  # ~256 MiB of float64 limbs per RHS tile


def _split_s22_f64(x):
    """Split int64/uint64 `x` into three balanced signed 22-bit float64 limbs.

    Digits lie in `d0, d1 in [-2^21, 2^21 - 1]` and `d2 in [-2^19, 2^19 - 1]`
    with `d0 + 2^22 * d1 + 2^44 * d2 == x (mod 2^64)`. Every pairwise product
    is bounded by `2^42`, so `K <= 2^11 = 2048` accumulates exactly in float64.
    """
    u = jax.lax.bitcast_convert_type(x, jnp.uint64)
    mask22 = jnp.uint64((1 << 22) - 1)
    half22 = jnp.uint64(1 << 21)
    d0 = ((u + half22) & mask22).astype(jnp.int64) - jnp.int64(1 << 21)
    u1 = (u - jax.lax.bitcast_convert_type(d0, jnp.uint64)) >> jnp.uint64(22)
    d1 = ((u1 + half22) & mask22).astype(jnp.int64) - jnp.int64(1 << 21)
    u2 = (u1 - jax.lax.bitcast_convert_type(d1, jnp.uint64)) >> jnp.uint64(22)
    mask20 = jnp.uint64((1 << 20) - 1)
    half20 = jnp.uint64(1 << 19)
    d2 = ((u2 + half20) & mask20).astype(jnp.int64) - jnp.int64(1 << 19)
    return (
        d0.astype(jnp.float64),
        d1.astype(jnp.float64),
        d2.astype(jnp.float64),
    )


def _int64_matmul_presplit_lhs22(a0, a1, a2, b):
    """Exact mod-2^64 2-D CPU matmul (`K <= 2048`) with balanced 22-bit LHS."""
    b0, b1, b2 = _split_s22_f64(b)

    def u(x):
        return x.astype(jnp.int64).astype(jnp.uint64)

    c0 = u(a0 @ b0)
    c1 = u(a0 @ b1) + u(a1 @ b0)
    c2 = u(a0 @ b2) + u(a1 @ b1) + u(a2 @ b0)
    res = c0 + (c1 << jnp.uint64(22)) + (c2 << jnp.uint64(44))
    return jax.lax.bitcast_convert_type(res, DATATYPE)


def _int64_matmul_exact(a, b):
    """Exact limb-split matmul for a single chunk with K <= _MATMUL_MAX_K_22."""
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
    a_1d = is_gpu and ua.ndim == 1
    b_1d = is_gpu and ub.ndim == 1
    folded_shape = None
    if is_gpu:
        if a_1d:
            ua = ua[None, :]
        if b_1d:
            ub = ub[:, None]
        if (
            not a_1d
            and not b_1d
            and ua.ndim > 2
            and ub.ndim >= 2
            and all(d == 1 for d in ub.shape[:-2])
        ):
            lead = (1,) * max(0, ub.ndim - ua.ndim)
            folded_shape = lead + ua.shape[:-1] + (ub.shape[-1],)
            ua = ua.reshape((-1, ua.shape[-1]))
            ub = ub.reshape((ub.shape[-2], ub.shape[-1]))
        if ua.ndim > ub.ndim:
            ub = ub.reshape((1,) * (ua.ndim - ub.ndim) + ub.shape)
        elif ub.ndim > ua.ndim:
            ua = ua.reshape((1,) * (ub.ndim - ua.ndim) + ua.shape)
    if k <= _MATMUL_MAX_K_22:
        if (
            not is_gpu
            and a.ndim == 2
            and b.ndim == 2
            and b.size > _CPU_LIMB_TILE_ELEMS
        ):
            cols = int(b.shape[1])
            tile = max(64, _CPU_LIMB_TILE_ELEMS // max(1, int(k)))
            if tile < cols:
                a0, a1, a2 = _split_s22_f64(a)
                m_rows = int(a.shape[0])
                out = jnp.zeros((m_rows, cols), dtype=DATATYPE)
                n_full = cols // tile

                def col_body(i, acc):
                    c0_idx = i * tile
                    b_sl = jax.lax.dynamic_slice(b, (0, c0_idx), (int(k), tile))
                    part = _int64_matmul_presplit_lhs22(a0, a1, a2, b_sl)
                    return jax.lax.dynamic_update_slice(acc, part, (0, c0_idx))

                out = jax.lax.fori_loop(0, n_full, col_body, out)
                rem = cols - n_full * tile
                if rem:
                    c0_idx = n_full * tile
                    part = _int64_matmul_presplit_lhs22(
                        a0, a1, a2, b[:, c0_idx:]
                    )
                    out = jax.lax.dynamic_update_slice(out, part, (0, c0_idx))
                return out

        a0, a1, a2 = _split_s22_f64(ua)
        b0, b1, b2 = _split_s22_f64(ub)

        def u(x):
            return x.astype(jnp.int64).astype(jnp.uint64)

        if is_gpu:
            if max(a0.size, b0.size) > _GPU_FP64_STACK_MAX_ELEMS:
                m_dim = int(a0.shape[-2])
                n_dim = int(b0.shape[-1])
                if m_dim <= n_dim:
                    p0 = u(
                        jnp.matmul(jnp.concatenate([a0, a1, a2], axis=-2), b0)
                    )
                    p0 = p0.reshape(p0.shape[:-2] + (3, m_dim, n_dim))
                    p1 = u(jnp.matmul(jnp.concatenate([a0, a1], axis=-2), b1))
                    p1 = p1.reshape(p1.shape[:-2] + (2, m_dim, n_dim))
                    p2 = u(jnp.matmul(a0, b2))
                    c0 = p0[..., 0, :, :]
                    c1 = p1[..., 0, :, :] + p0[..., 1, :, :]
                    c2 = p2 + p1[..., 1, :, :] + p0[..., 2, :, :]
                else:
                    p0 = u(
                        jnp.matmul(a0, jnp.concatenate([b0, b1, b2], axis=-1))
                    )
                    p0 = p0.reshape(p0.shape[:-1] + (3, n_dim))
                    p1 = u(jnp.matmul(a1, jnp.concatenate([b0, b1], axis=-1)))
                    p1 = p1.reshape(p1.shape[:-1] + (2, n_dim))
                    p2 = u(jnp.matmul(a2, b0))
                    c0 = p0[..., 0, :]
                    c1 = p0[..., 1, :] + p1[..., 0, :]
                    c2 = p0[..., 2, :] + p1[..., 1, :] + p2
            else:
                lhs = jnp.stack([a0, a0, a1, a0, a1, a2], axis=0)
                rhs = jnp.stack([b0, b1, b0, b2, b1, b0], axis=0)
                p = u(jnp.matmul(lhs, rhs))
                c0 = p[0]
                c1 = p[1] + p[2]
                c2 = p[3] + p[4] + p[5]
        elif k <= 512:
            c0 = u(a0 @ b0)
            c1 = u(a0 @ b1 + a1 @ b0)
            c2 = u(a0 @ b2 + a1 @ b1 + a2 @ b0)
        else:
            c0 = u(a0 @ b0)
            c1 = u(a0 @ b1) + u(a1 @ b0)
            c2 = u(a0 @ b2) + u(a1 @ b1) + u(a2 @ b0)
        res = c0 + (c1 << jnp.uint64(22)) + (c2 << jnp.uint64(44))
        if folded_shape is not None:
            res = res.reshape(folded_shape)
        if a_1d and b_1d:
            res = res[0, 0]
        elif a_1d:
            res = res[..., 0, :]
        elif b_1d:
            res = res[..., 0]
        return jax.lax.bitcast_convert_type(res, DATATYPE)

    b0, b1, b2, b3 = _split_u16_f64(b)
    return _int64_matmul_presplit16(a, b0, b1, b2, b3)


@functools.lru_cache(maxsize=32)
def _gpu_kind_has_fast_fp64(kind: str, cc: str) -> bool:
    info = f"{kind.upper()} {cc.upper()}"
    return any(
        tag in info
        for tag in (
            "P100",
            "V100",
            "A30",
            "A100",
            "A800",
            "H100",
            "H800",
            "H200",
            "GH200",
            "B100",
            "B200",
            "B300",
            "GB200",
            "GB300",
            "MI50",
            "MI60",
            "MI100",
            "MI2",
            "MI3",
            "GFX906",
            "GFX908",
            "GFX90A",
            "GFX940",
            "GFX941",
            "GFX942",
            "GFX950",
        )
    )


def _gpu_has_fast_fp64() -> bool:
    """Return True if the primary GPU has unthrottled datacenter FP64 cores.

    Datacenter GPUs have a 1:2 or 1:1 FP64:FP32 throughput ratio (e.g., NVIDIA
    P100, V100, A30, A100, H100, H200, B100, B200, B300, GH200, GB200, GB300;
    AMD Instinct MI50/MI60, MI100, MI210/MI250, MI300/MI325/MI350). Returns
    False on inference/consumer GPUs (e.g., Tesla T4, L4, L40, A10, RTX, GTX,
    Radeon RX) where FP64 is throttled to 1:16–1:64 of FP32 throughput.
    """
    try:
        devs = jax.devices("gpu")
        if not devs:
            return False
        kind = str(getattr(devs[0], "device_kind", ""))
        cc = str(getattr(devs[0], "compute_capability", ""))
        return _gpu_kind_has_fast_fp64(kind, cc)
    except Exception:
        return False


@functools.lru_cache(maxsize=32)
def _gpu_kind_int8_supported(kind: str, cc: str) -> bool:
    cc_s = cc.strip()
    if cc_s:
        if cc_s.lower().startswith("gfx"):
            return False
        return int(cc_s.split(".")[0]) >= 8
    kind_u = kind.upper()
    return any(
        tag in kind_u
        for tag in (
            "L4",
            "L40",
            "A10",
            "A30",
            "A40",
            "RTX 30",
            "RTX 40",
            "RTX 50",
            "RTX A",
            "RTX PRO",
        )
    )


def _gpu_int8_gemm_supported() -> bool:
    """Return True if XLA can lower the batched int8 GEMMs on the primary GPU.

    XLA lowers int8 x int8 -> int32 dots to cuBLASLt on CUDA, which finds no
    algorithm for the batched, strided layouts of `_int64_matmul_int8` before
    Ampere (compute capability 8.0): on a Tesla T4 (7.5) compilation fails with
    "cublasLtMatmulAlgoGetHeuristic ... the requested functionality is not
    supported". On AMD ROCm (`compute_capability` like `"gfx1100"`), returns
    False so `auto` defaults to the portable float64-limb path (override with
    `PRIX_MATMUL_IMPL=int8` to opt in on RDNA 3/4 GPUs).
    """
    try:
        dev = jax.devices("gpu")[0]
        kind = str(getattr(dev, "device_kind", ""))
        cc = str(getattr(dev, "compute_capability", ""))
        return _gpu_kind_int8_supported(kind, cc)
    except Exception:
        return False


def _use_int8_matmul():
    """True if ring matmuls should use int8 limbs (trace-time decision)."""
    impl = _matmul_impl()
    if impl == "int8":
        return True
    if impl in ("f64", "metal", "accelerate", "simd", "avx512", "avx2"):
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
    if sys.byteorder == "little":
        # Adding 0x80 per byte propagates carry = 1{b_i + c_i >= 128} across
        # all 8 bytes in one uint64 add; XORing 0x80 converts each byte to its
        # signed two's-complement balanced digit in [-128, 127].
        m = jnp.uint64(0x8080808080808080)
        bal = jax.lax.bitcast_convert_type((u + m) ^ m, jnp.int8)
        return [bal[..., i] for i in range(8)]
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

    Uses only int8 x int8 -> int32 GEMMs (native on the TPU MXU and Ampere+
    Tensor Cores; no float64 or int64 GEMMs) for chunks with
    K <= _MATMUL_MAX_K_INT8.

    With a = sum_i A_i 256^i and b = sum_j B_j 256^j, only digit pairs with
    i + j < 8 survive mod 2^64 (36 digit products total across 8 GEMMs). Picks
    the HBM-optimal grouping:
      - RHS-stationary (`M <= K` and `M <= N`): reads each `B_j` once (4.5x-9x
        lower weight HBM traffic and up to 8x better TPU MXU row fill on
        small-M decode/prefill).
      - LHS-stationary (`N < M` and `N <= K`): reads each `A_i` once.
      - Diagonal (`M > K` and `N > K`): concatenates along K to minimize C
        writes (8 GEMM outputs instead of 36).
    """
    a_1d = a.ndim == 1
    b_1d = b.ndim == 1
    if a_1d:
        a = a[None, :]
    if b_1d:
        b = b[:, None]

    # Fold batch dims of `a` into M whenever `b` is 2D (or broadcast batch=1)
    # to avoid per-batch MXU padding on TPU and repeated weight reads on GPU.
    folded_shape = None
    if (
        not a_1d
        and not b_1d
        and a.ndim > 2
        and b.ndim >= 2
        and all(d == 1 for d in b.shape[:-2])
    ):
        lead = (1,) * max(0, b.ndim - a.ndim)
        folded_shape = lead + a.shape[:-1] + (b.shape[-1],)
        a = a.reshape((-1, a.shape[-1]))
        b = b.reshape((b.shape[-2], b.shape[-1]))

    m_dim = int(a.shape[-2])
    k_dim = int(a.shape[-1])
    n_dim = int(b.shape[-1])
    out_batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    if m_dim == 0 or k_dim == 0 or n_dim == 0 or (0 in out_batch):
        res = jnp.zeros(out_batch + (m_dim, n_dim), dtype=DATATYPE)
        if folded_shape is not None:
            res = res.reshape(folded_shape)
        if a_1d and b_1d:
            return res[0, 0]
        if a_1d:
            return res[..., 0, :]
        if b_1d:
            return res[..., 0]
        return res

    # Align K to 16 on GPU (Blackwell/cuBLASLt batched s8->s32 GEMMs silently
    # miscompute when B > 1, N >= 32, and K % 16 != 0) and 4 on CPU/TPU.
    k_align = 16 if jax.default_backend() == "gpu" else 4
    pad_k = (-k_dim) % k_align
    if pad_k:
        a = jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad_k)])
        b_pad = [(0, 0)] * b.ndim
        b_pad[-2] = (0, pad_k)
        b = jnp.pad(b, b_pad)

    orig_n = None
    n_pad = n_dim
    if jax.default_backend() == "gpu":
        pad_n = (-n_dim) % 4
        if pad_n:
            orig_n = n_dim
            n_pad = n_dim + pad_n
            b = jnp.pad(b, [(0, 0)] * (b.ndim - 1) + [(0, pad_n)])

    da, db = _int8_digits(a), _int8_digits(b)
    # On GPU, stationary schedules write 36x M*N int32 intermediates (vs 8x for
    # Diagonal), so they only win HBM traffic once M or N is <= K / 4. On TPU,
    # stacking cnt*M rows also fills the 128-row MXU, so M <= K stays optimal.
    k_ratio = 4 if jax.default_backend() == "gpu" else 1
    res_u = None
    if k_ratio * m_dim <= k_dim and m_dim <= n_dim:
        # RHS-stationary: each B_j is read once with zero RHS concatenation.
        for j in range(8):
            cnt = 8 - j
            lhs = da[0] if cnt == 1 else jnp.concatenate(da[:cnt], axis=-2)
            c = jnp.matmul(lhs, db[j], preferred_element_type=jnp.int32)
            c_u = jax.lax.bitcast_convert_type(c.astype(DATATYPE), jnp.uint64)
            if cnt == 1:
                term = c_u << jnp.uint64(8 * j)
            else:
                c_u = c_u.reshape(c_u.shape[:-2] + (cnt, m_dim, n_pad))
                shifts = jnp.arange(8 * j, 64, 8, dtype=jnp.uint64)[
                    :, None, None
                ]
                term = jnp.sum(c_u << shifts, axis=-3)
            res_u = term if res_u is None else res_u + term
    elif k_ratio * n_dim <= k_dim and n_dim < m_dim:
        # LHS-stationary: each A_i is read once with zero LHS concatenation.
        for i in range(8):
            cnt = 8 - i
            rhs = db[0] if cnt == 1 else jnp.concatenate(db[:cnt], axis=-1)
            c = jnp.matmul(da[i], rhs, preferred_element_type=jnp.int32)
            c_u = jax.lax.bitcast_convert_type(c.astype(DATATYPE), jnp.uint64)
            if cnt == 1:
                term = c_u << jnp.uint64(8 * i)
            else:
                c_u = c_u.reshape(c_u.shape[:-1] + (cnt, n_pad))
                shifts = jnp.arange(8 * i, 64, 8, dtype=jnp.uint64)[:, None]
                term = jnp.sum(c_u << shifts, axis=-2)
            res_u = term if res_u is None else res_u + term
    else:
        # Diagonal: minimizes C output writes when M, N > K.
        for s in range(8):
            lhs = jnp.concatenate([da[i] for i in range(s + 1)], axis=-1)
            rhs = jnp.concatenate([db[s - i] for i in range(s + 1)], axis=-2)
            c = jnp.matmul(lhs, rhs, preferred_element_type=jnp.int32)
            c_u = jax.lax.bitcast_convert_type(c.astype(DATATYPE), jnp.uint64)
            term = c_u if s == 0 else (c_u << jnp.uint64(8 * s))
            res_u = term if res_u is None else res_u + term

    res = jax.lax.bitcast_convert_type(res_u, DATATYPE)
    if orig_n is not None:
        res = res[..., :orig_n]
    if folded_shape is not None:
        res = res.reshape(folded_shape)
    if a_1d and b_1d:
        res = res[0, 0]
    elif a_1d:
        res = res[..., 0, :]
    elif b_1d:
        res = res[..., 0]
    return res


def _metal_ring_conv(a, b, conv_kwargs):
    """Exact mod-2^64 NCHW/NCH convolution via Metal im2col + ring matmul."""
    dims = conv_kwargs.get("dimension_numbers")
    is_1d = dims == ("NCH", "OIH", "NCH")
    is_2d = dims == ("NCHW", "OIHW", "NCHW")
    if not (is_1d or is_2d):
        return None
    if int(conv_kwargs.get("batch_group_count", 1)) != 1:
        return None
    lhs_dil = conv_kwargs.get("lhs_dilation")
    if lhs_dil is not None and any(int(d) != 1 for d in lhs_dil):
        return None
    padding = conv_kwargs.get("padding", [(0, 0)] * (1 if is_1d else 2))
    if isinstance(padding, str) or any(
        lo != hi or int(lo) < 0 for lo, hi in padding
    ):
        return None
    strides = conv_kwargs.get("window_strides", (1,) * (1 if is_1d else 2))
    dilations = conv_kwargs.get("rhs_dilation", (1,) * (1 if is_1d else 2))
    groups = int(conv_kwargs.get("feature_group_count", 1))

    if is_1d:
        x4 = a[:, :, None, :]
        w4 = b[:, :, None, :]
        sh, sw = 1, int(strides[0])
        ph, pw = 0, int(padding[0][0])
        dh, dw = 1, int(dilations[0])
    else:
        x4, w4 = a, b
        sh, sw = int(strides[0]), int(strides[1])
        ph, pw = int(padding[0][0]), int(padding[1][0])
        dh, dw = int(dilations[0]), int(dilations[1])

    n_b, c_in, h_in, w_in = (int(s) for s in x4.shape)
    c_out, _, kh, kw = (int(s) for s in w4.shape)
    if (
        groups <= 0
        or sh <= 0
        or sw <= 0
        or dh <= 0
        or dw <= 0
        or kh <= 0
        or kw <= 0
        or c_in == 0
        or n_b == 0
        or c_out == 0
    ):
        return None
    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1
    if h_in + 2 * ph < eff_kh or w_in + 2 * pw < eff_kw:
        return None
    h_out = (h_in + 2 * ph - eff_kh) // sh + 1
    w_out = (w_in + 2 * pw - eff_kw) // sw + 1
    if h_out <= 0 or w_out <= 0:
        return None
    ops = n_b * h_out * w_out * c_out * (c_in // groups) * kh * kw
    if _matmul_impl() != "metal" and ops < metal_matmul_min_ops():
        return None
    impl_code = metal_matmul_impl_code()
    out_shape = (n_b, c_out, w_out) if is_1d else (n_b, c_out, h_out, w_out)

    def _cb(x_np, w_np):
        xc = np.ascontiguousarray(x_np, dtype=np.int64)
        wc = np.ascontiguousarray(w_np, dtype=np.int64)
        out = np.empty((n_b, c_out, h_out, w_out), dtype=np.int64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        lib = _require_metal()
        rc = lib.prix_metal_int64_conv2d(
            xc.ctypes.data_as(i64_p),
            wc.ctypes.data_as(i64_p),
            out.ctypes.data_as(i64_p),
            ctypes.c_size_t(n_b),
            ctypes.c_size_t(c_in),
            ctypes.c_size_t(h_in),
            ctypes.c_size_t(w_in),
            ctypes.c_size_t(c_out),
            ctypes.c_size_t(kh),
            ctypes.c_size_t(kw),
            ctypes.c_size_t(sh),
            ctypes.c_size_t(sw),
            ctypes.c_size_t(ph),
            ctypes.c_size_t(pw),
            ctypes.c_size_t(dh),
            ctypes.c_size_t(dw),
            ctypes.c_size_t(groups),
            ctypes.c_int(impl_code),
        )
        check_metal_rc(rc, "prix_metal_int64_conv2d")
        return out[:, :, 0, :] if is_1d else out

    if not isinstance(x4, jax.core.Tracer) and not isinstance(
        w4, jax.core.Tracer
    ):
        return jnp.asarray(_cb(x4, w4), dtype=DATATYPE)
    sh_out = jax.ShapeDtypeStruct(out_shape, DATATYPE)
    return jax.pure_callback(_cb, sh_out, x4, w4, vmap_method="sequential")


_GPU_IM2COL_MAX_ELEMS = 1 << 27  # 1 GiB int64 patch buffer cap


@functools.partial(
    jax.jit,
    static_argnames=(
        "is_1d",
        "strides",
        "pads",
        "dilations",
        "groups",
        "use_int8",
    ),
)
def _gpu_im2col_ring_conv_jit(
    a, b, is_1d, strides, pads, dilations, groups, use_int8: bool = False
):
    """Exact mod-2^64 NCHW/NCH conv on GPU via im2col + ring matmul."""
    if is_1d:
        n_b, c_in, w_in = (int(s) for s in a.shape)
        c_out, cin_g, kw = (int(s) for s in b.shape)
        sw, dw = int(strides[0]), int(dilations[0])
        pw_lo, pw_hi = int(pads[0][0]), int(pads[0][1])
        eff_kw = (kw - 1) * dw + 1
        w_out = (w_in + pw_lo + pw_hi - eff_kw) // sw + 1
        if kw == 1 and sw == 1 and pw_lo == 0 and pw_hi == 0:
            patches = a.transpose(0, 2, 1)  # (N, W_out, C_in)
            if groups == 1:
                lhs = patches.reshape(n_b * w_out, c_in)
                rhs = b.reshape(c_out, cin_g).T
                out = _int64_matmul_xla_impl(lhs, rhs, use_int8)
                return out.reshape(n_b, w_out, c_out).transpose(0, 2, 1)
            cout_g = c_out // groups
            lhs = patches.reshape(n_b * w_out, groups, cin_g).transpose(1, 0, 2)
            if cout_g == 1:
                out = jnp.sum(
                    lhs * b.reshape(groups, 1, cin_g), axis=-1, keepdims=True
                )
            else:
                rhs = b.reshape(groups, cout_g, cin_g).transpose(0, 2, 1)
                out = _int64_matmul_xla_impl(lhs, rhs, use_int8)
            return (
                out.reshape(groups, n_b, w_out, cout_g)
                .transpose(1, 0, 3, 2)
                .reshape(n_b, c_out, w_out)
            )
        xp = (
            jnp.pad(a, [(0, 0), (0, 0), (pw_lo, pw_hi)])
            if (pw_lo or pw_hi)
            else a
        )
        c_idx = (
            jnp.arange(w_out, dtype=jnp.int32)[:, None] * sw
            + jnp.arange(kw, dtype=jnp.int32)[None, :] * dw
        )
        cols = xp[:, :, c_idx]  # (N, C_in, W_out, kw)
        k_g = cin_g * kw
        if groups == 1:
            lhs = cols.transpose(0, 2, 1, 3).reshape(n_b * w_out, k_g)
            rhs = b.reshape(c_out, k_g).T
            out = _int64_matmul_xla_impl(lhs, rhs, use_int8)
            return out.reshape(n_b, w_out, c_out).transpose(0, 2, 1)
        cout_g = c_out // groups
        lhs = (
            cols.reshape(n_b, groups, cin_g, w_out, kw)
            .transpose(1, 0, 3, 2, 4)
            .reshape(groups, n_b * w_out, k_g)
        )
        if cout_g == 1:
            out = jnp.sum(
                lhs * b.reshape(groups, 1, k_g), axis=-1, keepdims=True
            )
        else:
            rhs = b.reshape(groups, cout_g, k_g).transpose(0, 2, 1)
            out = _int64_matmul_xla_impl(lhs, rhs, use_int8)
        return (
            out.reshape(groups, n_b, w_out, cout_g)
            .transpose(1, 0, 3, 2)
            .reshape(n_b, c_out, w_out)
        )

    n_b, c_in, h_in, w_in = (int(s) for s in a.shape)
    c_out, cin_g, kh, kw = (int(s) for s in b.shape)
    sh, sw = int(strides[0]), int(strides[1])
    dh, dw = int(dilations[0]), int(dilations[1])
    ph_lo, ph_hi = int(pads[0][0]), int(pads[0][1])
    pw_lo, pw_hi = int(pads[1][0]), int(pads[1][1])
    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1
    h_out = (h_in + ph_lo + ph_hi - eff_kh) // sh + 1
    w_out = (w_in + pw_lo + pw_hi - eff_kw) // sw + 1
    if (
        kh == 1
        and kw == 1
        and sh == 1
        and sw == 1
        and ph_lo == 0
        and ph_hi == 0
        and pw_lo == 0
        and pw_hi == 0
    ):
        patches = a.transpose(0, 2, 3, 1)  # (N, H_out, W_out, C_in)
        if groups == 1:
            lhs = patches.reshape(n_b * h_out * w_out, c_in)
            rhs = b.reshape(c_out, cin_g).T
            out = _int64_matmul_xla_impl(lhs, rhs, use_int8)
            return out.reshape(n_b, h_out, w_out, c_out).transpose(0, 3, 1, 2)
        cout_g = c_out // groups
        lhs = patches.reshape(n_b * h_out * w_out, groups, cin_g).transpose(
            1, 0, 2
        )
        if cout_g == 1:
            out = jnp.sum(
                lhs * b.reshape(groups, 1, cin_g), axis=-1, keepdims=True
            )
        else:
            rhs = b.reshape(groups, cout_g, cin_g).transpose(0, 2, 1)
            out = _int64_matmul_xla_impl(lhs, rhs, use_int8)
        return (
            out.reshape(groups, n_b, h_out, w_out, cout_g)
            .transpose(1, 0, 4, 2, 3)
            .reshape(n_b, c_out, h_out, w_out)
        )
    xp = (
        jnp.pad(a, [(0, 0), (0, 0), (ph_lo, ph_hi), (pw_lo, pw_hi)])
        if (ph_lo or ph_hi or pw_lo or pw_hi)
        else a
    )
    r_idx = (
        jnp.arange(h_out, dtype=jnp.int32)[:, None] * sh
        + jnp.arange(kh, dtype=jnp.int32)[None, :] * dh
    )
    c_idx = (
        jnp.arange(w_out, dtype=jnp.int32)[:, None] * sw
        + jnp.arange(kw, dtype=jnp.int32)[None, :] * dw
    )
    cols = xp[
        :, :, r_idx[:, None, :, None], c_idx[None, :, None, :]
    ]  # (N, C_in, H_out, W_out, kh, kw)
    k_g = cin_g * kh * kw
    if groups == 1:
        lhs = cols.transpose(0, 2, 3, 1, 4, 5).reshape(n_b * h_out * w_out, k_g)
        rhs = b.reshape(c_out, k_g).T
        out = _int64_matmul_xla_impl(lhs, rhs, use_int8)
        return out.reshape(n_b, h_out, w_out, c_out).transpose(0, 3, 1, 2)
    cout_g = c_out // groups
    lhs = (
        cols.reshape(n_b, groups, cin_g, h_out, w_out, kh, kw)
        .transpose(1, 0, 3, 4, 2, 5, 6)
        .reshape(groups, n_b * h_out * w_out, k_g)
    )
    if cout_g == 1:
        out = jnp.sum(lhs * b.reshape(groups, 1, k_g), axis=-1, keepdims=True)
    else:
        rhs = b.reshape(groups, cout_g, k_g).transpose(0, 2, 1)
        out = _int64_matmul_xla_impl(lhs, rhs, use_int8)
    return (
        out.reshape(groups, n_b, h_out, w_out, cout_g)
        .transpose(1, 0, 4, 2, 3)
        .reshape(n_b, c_out, h_out, w_out)
    )


def _gpu_im2col_ring_conv(a, b, conv_kwargs, use_int8: bool = False):
    """GPU im2col + ring matmul conv (cuDNN rejects s64 and s8->s32 convs)."""
    dims = conv_kwargs.get("dimension_numbers")
    is_1d = dims == ("NCH", "OIH", "NCH")
    is_2d = dims == ("NCHW", "OIHW", "NCHW")
    if not (is_1d or is_2d):
        return None
    if int(conv_kwargs.get("batch_group_count", 1)) != 1:
        return None
    lhs_dil = conv_kwargs.get("lhs_dilation")
    if lhs_dil is not None and any(int(d) != 1 for d in lhs_dil):
        return None
    nsp = 1 if is_1d else 2
    strides = tuple(
        int(s) for s in conv_kwargs.get("window_strides", (1,) * nsp)
    )
    rhs_dil = conv_kwargs.get("rhs_dilation")
    dilations = (
        (1,) * nsp if rhs_dil is None else tuple(int(d) for d in rhs_dil)
    )
    groups = int(conv_kwargs.get("feature_group_count", 1))
    raw_pad = conv_kwargs.get("padding", "VALID")
    if isinstance(raw_pad, str):
        eff_k = tuple(
            (int(b.shape[2 + i]) - 1) * dilations[i] + 1 for i in range(nsp)
        )
        pads = tuple(
            jax.lax.padtype_to_pads(a.shape[2:], eff_k, strides, raw_pad)
        )
    else:
        pads = tuple((int(lo), int(hi)) for lo, hi in raw_pad)
    if any(lo < 0 or hi < 0 for lo, hi in pads):
        return None
    n_b, c_in = int(a.shape[0]), int(a.shape[1])
    c_out = int(b.shape[0])
    if (
        groups <= 0
        or n_b == 0
        or c_in == 0
        or c_out == 0
        or c_in % groups != 0
        or c_out % groups != 0
        or int(b.shape[1]) * groups != c_in
        or any(s <= 0 for s in strides)
        or any(d <= 0 for d in dilations)
        or any(int(k) <= 0 for k in b.shape[2:])
    ):
        return None
    out_sp = []
    for i in range(nsp):
        eff_k = (int(b.shape[2 + i]) - 1) * dilations[i] + 1
        in_d = int(a.shape[2 + i]) + pads[i][0] + pads[i][1]
        if in_d < eff_k:
            return None
        o_d = (in_d - eff_k) // strides[i] + 1
        if o_d <= 0:
            return None
        out_sp.append(o_d)
    k_sp = int(np.prod(b.shape[2:]))
    patch_elems = n_b * c_in * k_sp * int(np.prod(out_sp))
    if patch_elems > _GPU_IM2COL_MAX_ELEMS:
        return None
    return _gpu_im2col_ring_conv_jit(
        a, b, is_1d, strides, pads, dilations, groups, use_int8
    )


def _ring_conv(a, b, **conv_kwargs):
    """Exact mod-2^64 `jax.lax.conv_general_dilated` on int64 shares.

    Uses Metal im2col + ring matmul when Metal is active, GPU im2col + ring
    matmul on GPU (cuDNN rejects both s64 and s8->s32 convolutions), JIT int8
    digit convolutions on TPU, and native int64 convolution on CPU.
    """
    if (
        _matmul_impl() == "metal"
        or (_matmul_impl() == "auto" and metal_active())
    ) and jax.default_backend() == "cpu":
        metal_res = _metal_ring_conv(a, b, conv_kwargs)
        if metal_res is not None:
            return metal_res
    use_int8 = _use_int8_matmul()
    if jax.default_backend() == "gpu":
        gpu_res = _gpu_im2col_ring_conv(a, b, conv_kwargs, use_int8)
        if gpu_res is not None:
            return gpu_res
    if not use_int8:
        return jax.lax.conv_general_dilated(a, b, **conv_kwargs)
    window_strides = tuple(conv_kwargs.get("window_strides", ()))
    raw_pad = conv_kwargs.get("padding", "VALID")
    padding = (
        raw_pad
        if isinstance(raw_pad, str)
        else tuple((int(lo), int(hi)) for lo, hi in raw_pad)
    )
    lhs_dilation = conv_kwargs.get("lhs_dilation")
    if lhs_dilation is not None:
        lhs_dilation = tuple(lhs_dilation)
    rhs_dilation = conv_kwargs.get("rhs_dilation")
    if rhs_dilation is not None:
        rhs_dilation = tuple(rhs_dilation)
    groups = int(conv_kwargs.get("feature_group_count", 1))
    batch_groups = int(conv_kwargs.get("batch_group_count", 1))
    dims = conv_kwargs.get("dimension_numbers")
    if isinstance(dims, list):
        dims = tuple(dims)
    return _ring_conv_int8_jit(
        a,
        b,
        window_strides,
        padding,
        lhs_dilation,
        rhs_dilation,
        groups,
        batch_groups,
        dims,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "window_strides",
        "padding",
        "lhs_dilation",
        "rhs_dilation",
        "groups",
        "batch_groups",
        "dimension_numbers",
    ),
)
def _ring_conv_int8_jit(
    a,
    b,
    window_strides,
    padding,
    lhs_dilation,
    rhs_dilation,
    groups: int,
    batch_groups: int,
    dimension_numbers,
):
    """Compiled int8-digit ring convolution (native grouped & K chunking)."""
    dn = jax.lax.conv_dimension_numbers(a.shape, b.shape, dimension_numbers)
    lhs_c = int(dn.lhs_spec[1])
    rhs_i = int(dn.rhs_spec[1])
    rhs_sp = dn.rhs_spec[2:]
    spatial = int(np.prod([int(b.shape[ax]) for ax in rhs_sp])) if rhs_sp else 1
    cin_g = int(b.shape[rhs_i])
    conv_kwargs = {
        "window_strides": window_strides,
        "padding": padding,
        "lhs_dilation": lhs_dilation,
        "rhs_dilation": rhs_dilation,
        "feature_group_count": groups,
        "batch_group_count": batch_groups,
        "dimension_numbers": dimension_numbers,
    }
    max_k = _MATMUL_MAX_K_INT8
    if cin_g * spatial <= max_k:
        return _int64_conv_int8(a, b, conv_kwargs, dn)
    c_chunk = max(1, max_k // max(1, spatial))
    res = None
    if groups == 1:
        for start in range(0, cin_g, c_chunk):
            stop = min(start + c_chunk, cin_g)
            part = _int64_conv_int8(
                jax.lax.slice_in_dim(a, start, stop, axis=lhs_c),
                jax.lax.slice_in_dim(b, start, stop, axis=rhs_i),
                conv_kwargs,
                dn,
            )
            res = part if res is None else res + part
        return res
    a_g_shape = a.shape[:lhs_c] + (groups, cin_g) + a.shape[lhs_c + 1 :]
    a_g = a.reshape(a_g_shape)
    for start in range(0, cin_g, c_chunk):
        stop = min(start + c_chunk, cin_g)
        a_sl = jax.lax.slice_in_dim(a_g, start, stop, axis=lhs_c + 1)
        a_sl = a_sl.reshape(
            a.shape[:lhs_c] + (groups * (stop - start),) + a.shape[lhs_c + 1 :]
        )
        b_sl = jax.lax.slice_in_dim(b, start, stop, axis=rhs_i)
        part = _int64_conv_int8(a_sl, b_sl, conv_kwargs, dn)
        res = part if res is None else res + part
    return res


def _int64_conv_int8(a, b, conv_kwargs, dn=None):
    """Single-chunk int8-digit ring convolution (native grouped, NHWC/NHC)."""
    dims = conv_kwargs.get("dimension_numbers")
    groups = int(conv_kwargs.get("feature_group_count", 1))
    is_nchw = dims == ("NCHW", "OIHW", "NCHW")
    is_nch = dims == ("NCH", "OIH", "NCH")
    if is_nchw or is_nch:
        # Channels-last layout is native on TPU and required for cuDNN INT8.
        if is_nchw:
            a_cl = jnp.transpose(a, (0, 2, 3, 1))
            b_cl = jnp.transpose(b, (2, 3, 1, 0))
            cl_dims = ("NHWC", "HWIO", "NHWC")
            out_perm = (0, 3, 1, 2)
        else:
            a_cl = jnp.transpose(a, (0, 2, 1))
            b_cl = jnp.transpose(b, (2, 1, 0))
            cl_dims = ("NHC", "HIO", "NHC")
            out_perm = (0, 2, 1)

        cl_kwargs = dict(conv_kwargs, dimension_numbers=cl_dims)
        cin_g = int(b_cl.shape[-2])
        orig_cout = int(b_cl.shape[-1])
        cout_g = orig_cout // groups
        pad_cin = (-cin_g) % 4
        pad_cout_g = (-cout_g) % 4 if jax.default_backend() == "gpu" else 0
        cin_p = cin_g + pad_cin
        cout_g_p = cout_g + pad_cout_g

        a_lead = a_cl.shape[:-1]
        if groups > 1:
            a_cl = a_cl.reshape(a_lead + (groups, cin_g))
        if pad_cin:
            a_cl = jnp.pad(a_cl, [(0, 0)] * (a_cl.ndim - 1) + [(0, pad_cin)])
            b_pad = [(0, 0)] * b_cl.ndim
            b_pad[-2] = (0, pad_cin)
            b_cl = jnp.pad(b_cl, b_pad)
        if pad_cout_g:
            if groups == 1:
                b_cl = jnp.pad(
                    b_cl, [(0, 0)] * (b_cl.ndim - 1) + [(0, pad_cout_g)]
                )
            else:
                b_sp = b_cl.shape[:-1]
                b_cl = jnp.pad(
                    b_cl.reshape(b_sp + (groups, cout_g)),
                    [(0, 0)] * len(b_sp) + [(0, 0), (0, pad_cout_g)],
                ).reshape(b_sp + (groups * cout_g_p,))

        da, db = _int8_digits(a_cl), _int8_digits(b_cl)
        res = None
        for s in range(8):
            lhs = jnp.concatenate([da[i] for i in range(s + 1)], axis=-1)
            if groups > 1:
                lhs = lhs.reshape(a_lead + (groups * (s + 1) * cin_p,))
            rhs = jnp.concatenate([db[s - i] for i in range(s + 1)], axis=-2)
            c = jax.lax.conv_general_dilated(
                lhs, rhs, preferred_element_type=jnp.int32, **cl_kwargs
            ).astype(DATATYPE)
            term = (
                c
                if s == 0
                else jax.lax.shift_left(c, jnp.asarray(8 * s, dtype=DATATYPE))
            )
            res = term if res is None else res + term
        if pad_cout_g:
            if groups == 1:
                res = res[..., :orig_cout]
            else:
                out_lead = res.shape[:-1]
                res = res.reshape(out_lead + (groups, cout_g_p))[
                    ..., :cout_g
                ].reshape(out_lead + (orig_cout,))
        return jnp.transpose(res, out_perm)

    if dn is None:
        dn = jax.lax.conv_dimension_numbers(a.shape, b.shape, dims)
    lhs_c = int(dn.lhs_spec[1])
    rhs_i = int(dn.rhs_spec[1])
    cin_g = int(b.shape[rhs_i])
    if groups > 1:
        a_g = a.reshape(
            a.shape[:lhs_c] + (groups, cin_g) + a.shape[lhs_c + 1 :]
        )
        da, db = _int8_digits(a_g), _int8_digits(b)
    else:
        da, db = _int8_digits(a), _int8_digits(b)
    res = None
    for s in range(8):
        if groups > 1:
            lhs = jnp.concatenate(
                [da[i] for i in range(s + 1)], axis=lhs_c + 1
            ).reshape(
                a.shape[:lhs_c]
                + (groups * (s + 1) * cin_g,)
                + a.shape[lhs_c + 1 :]
            )
        else:
            lhs = jnp.concatenate([da[i] for i in range(s + 1)], axis=lhs_c)
        rhs = jnp.concatenate([db[s - i] for i in range(s + 1)], axis=rhs_i)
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

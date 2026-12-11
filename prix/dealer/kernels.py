#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fused XLA PRG kernels for `SimulatedDealer`."""

import jax
import jax.numpy as jnp
import numpy as np

from prix.encoder import DATATYPE
from prix.random import _aes128_ctr_soa_raw
from prix.random import _host_aes_preferred
from prix.random import _key_jax
from prix.random import _offset_jax
from prix.random import _prg_raw
from prix.random import prng_tag
from prix.ring import _int64_matmul
from prix.runtime.csrc_loader import ensure_aes_ctr_ffi
from prix.runtime.jit import prng_jit

_ORIG_PRG_RAW = _prg_raw


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _sim_mul_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _prg_raw(s0, c0, (tot,)) - _prg_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _prg_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = a * b
        return diff_a + a, diff_b + b, diff_c + c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _sim_matmul_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _prg_raw(s0, c0, (tot,)) - _prg_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _prg_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = _int64_matmul(a, b)
        return diff_a + a, diff_b + b, diff_c + c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("s0_shape", "c_shape", "is_rank0"))
def _sim_linear_matmul_jit(
    w_plain, c_loc, c0, c1, s_loc, s0, s1, s0_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n2
    diff_all = _prg_raw(s0, c0, (tot,)) - _prg_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_c = diff_all[n0:].reshape(c_shape)
    if is_rank0:
        a = _prg_raw(s_loc, c_loc, s0_shape)
        c = _int64_matmul(a, w_plain)
        return diff_a + a, diff_c + c
    return diff_a, diff_c


@prng_jit(static_argnames=("s0_shape", "c_shape", "is_rank0"))
def _sim_linear_mul_jit(
    w_plain, c_loc, c0, c1, s_loc, s0, s1, s0_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n2
    diff_all = _prg_raw(s0, c0, (tot,)) - _prg_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_c = diff_all[n0:].reshape(c_shape)
    if is_rank0:
        a = _prg_raw(s_loc, c_loc, s0_shape)
        c = a * w_plain
        return diff_a + a, diff_c + c
    return diff_a, diff_c


@prng_jit(static_argnames=("s0_shape", "c_shape", "is_rank0"))
def _sim_square_and_linear_mul_jit(
    w_plain, c_loc, c0, c1, s_loc, s0, s1, s0_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = 2 * n0 + n2
    diff_all = _prg_raw(s0, c0, (tot,)) - _prg_raw(s1, c1, (tot,))
    diff_r = diff_all[:n0].reshape(s0_shape)
    diff_r2 = diff_all[n0 : 2 * n0].reshape(s0_shape)
    diff_c = diff_all[2 * n0 :].reshape(c_shape)
    if is_rank0:
        r = _prg_raw(s_loc, c_loc, s0_shape)
        r2 = r * r
        c = r * w_plain
        return diff_r + r, diff_r2 + r2, diff_c + c
    return diff_r, diff_r2, diff_c


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _sim_square_and_mul_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = 2 * n0 + n1 + n2
    diff_all = _prg_raw(s0, c0, (tot,)) - _prg_raw(s1, c1, (tot,))
    diff_r = diff_all[:n0].reshape(s0_shape)
    diff_r2 = diff_all[n0 : 2 * n0].reshape(s0_shape)
    diff_b = diff_all[2 * n0 : 2 * n0 + n1].reshape(s1_shape)
    diff_c = diff_all[2 * n0 + n1 :].reshape(c_shape)
    if is_rank0:
        rb = _prg_raw(s_loc, c_loc, (n0 + n1,))
        r = rb[:n0].reshape(s0_shape)
        b = rb[n0:].reshape(s1_shape)
        r2 = r * r
        c = r * b
        return diff_r + r, diff_r2 + r2, diff_b + b, diff_c + c
    return diff_r, diff_r2, diff_b, diff_c


@prng_jit(static_argnames=("shape", "is_rank0"))
def _sim_mul_triple_and_pre_jit(
    x_share, y_share, c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0
):
    diff = _prg_raw(s0, c0, (3, *shape)) - _prg_raw(s1, c1, (3, *shape))
    if is_rank0:
        ab = _prg_raw(s_loc, c_loc, (2, *shape))
        a_sh = diff[0] + ab[0]
        b_sh = diff[1] + ab[1]
        c_sh = diff[2] + ab[0] * ab[1]
    else:
        a_sh, b_sh, c_sh = diff[0], diff[1], diff[2]
    ed_share = jnp.stack([x_share - a_sh, y_share - b_sh], axis=0)
    return ed_share, a_sh, b_sh, c_sh


@prng_jit(static_argnames=("shape", "is_rank0"))
def _sim_square_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    diff = _prg_raw(s0, c0, (2, *shape)) - _prg_raw(s1, c1, (2, *shape))
    if is_rank0:
        r = _prg_raw(s_loc, c_loc, shape)
        return diff[0] + r, diff[1] + (r * r)
    return diff[0], diff[1]


@prng_jit(static_argnames=("shape", "is_rank0"))
def _sim_square_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0
):
    diff = _prg_raw(s0, c0, (2, *shape)) - _prg_raw(s1, c1, (2, *shape))
    if is_rank0:
        r = _prg_raw(s_loc, c_loc, shape)
        r_sh = diff[0] + r
        r2_sh = diff[1] + (r * r)
    else:
        r_sh, r2_sh = diff[0], diff[1]
    return x_share - r_sh, r_sh, r2_sh


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _sim_binary_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _prg_raw(s0, c0, (tot,)) ^ _prg_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _prg_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = a & b
        return diff_a ^ a, diff_b ^ b, diff_c ^ c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("shape", "k_rounds", "is_rank0"))
def _sim_spk_triples_jit(
    c_loc, c0, c1, s_loc, s0, s1, shape, k_rounds, is_rank0
):
    a_shape = (k_rounds,) + shape
    b_shape = (k_rounds, 2) + shape
    n_a = int(np.prod(a_shape))
    n_b = int(np.prod(b_shape))
    tot = n_a + 2 * n_b
    diff_all = _prg_raw(s0, c0, (tot,)) ^ _prg_raw(s1, c1, (tot,))
    diff_a = diff_all[:n_a].reshape(a_shape)
    diff_b = diff_all[n_a : n_a + n_b].reshape(b_shape)
    diff_c = diff_all[n_a + n_b :].reshape(b_shape)
    if is_rank0:
        ab = _prg_raw(s_loc, c_loc, (n_a + n_b,))
        a = ab[:n_a].reshape(a_shape)
        b = ab[n_a:].reshape(b_shape)
        c = a[:, None] & b
        return diff_a ^ a, diff_b ^ b, diff_c ^ c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("shape", "k_rounds", "is_rank0"))
def _sim_ltz_rng_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, k_rounds, is_rank0
):
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    a_shape = (k_rounds,) + shape
    b_shape = (k_rounds, 2) + shape
    n_a = k_rounds * n
    n_b = k_rounds * 2 * n
    tot_bin = 3 * n + n_a + 2 * n_b
    tot_all = tot_bin + 2 * n

    u0 = _prg_raw(s0, c0, (tot_all,))
    u1 = _prg_raw(s1, c1, (tot_all,))
    diff_xor = u0 ^ u1
    diff_rA = (u0[tot_bin : tot_bin + n] - u1[tot_bin : tot_bin + n]).reshape(
        shape
    )
    diff_rB = diff_xor[tot_bin + n : tot_bin + 2 * n].reshape(
        shape
    ) & jnp.int64(1)

    diff_a0 = diff_xor[:n].reshape(shape)
    diff_b0 = diff_xor[n : 2 * n].reshape(shape)
    diff_c0 = diff_xor[2 * n : 3 * n].reshape(shape)
    off = 3 * n
    diff_a = diff_xor[off : off + n_a].reshape(a_shape)
    diff_b = diff_xor[off + n_a : off + n_a + n_b].reshape(b_shape)
    diff_c = diff_xor[off + n_a + n_b : tot_bin].reshape(b_shape)

    if is_rank0:
        loc = _prg_raw(s_loc, c_loc, (2 * n + n_a + n_b + n,))
        a0 = loc[:n].reshape(shape)
        b0 = loc[n : 2 * n].reshape(shape)
        c0 = a0 & b0
        a_spk = loc[2 * n : 2 * n + n_a].reshape(a_shape)
        b_spk = loc[2 * n + n_a : 2 * n + n_a + n_b].reshape(b_shape)
        c_spk = a_spk[:, None] & b_spk
        r_bit = loc[2 * n + n_a + n_b :].reshape(shape) & jnp.int64(1)

        a0_sh = diff_a0 ^ a0
        b0_sh = diff_b0 ^ b0
        c0_sh = diff_c0 ^ c0
        a_all = diff_a ^ a_spk
        b_all = diff_b ^ b_spk
        c_all = diff_c ^ c_spk
        rA_sh = diff_rA + r_bit
        rB_sh = diff_rB ^ r_bit
        ed_share = jnp.stack([x_share ^ a0_sh, b0_sh], axis=0)
    else:
        a0_sh, b0_sh, c0_sh = diff_a0, diff_b0, diff_c0
        a_all, b_all, c_all = diff_a, diff_b, diff_c
        rA_sh, rB_sh = diff_rA, diff_rB
        ed_share = jnp.stack([a0_sh, x_share ^ b0_sh], axis=0)

    return ed_share, a0_sh, b0_sh, c0_sh, a_all, b_all, c_all, rA_sh, rB_sh


@prng_jit(static_argnames=("shape", "is_rank0"))
def _sim_b2a_rng_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    u0 = _prg_raw(s0, c0, (2, *shape))
    u1 = _prg_raw(s1, c1, (2, *shape))
    diff_a = u0[0] - u1[0]
    diff_b = (u0[1] ^ u1[1]) & jnp.int64(1)
    if is_rank0:
        r = _prg_raw(s_loc, c_loc, shape) & jnp.int64(1)
        return diff_a + r, diff_b ^ r
    return diff_a, diff_b


# Unchunked on CPU: XLA:CPU runs while bodies single-threaded.
_PRZS_CHUNK_U64 = 1 << 26
_PRZS_CHUNK_U64_GPU = 1 << 22  # 32 MiB per PRG stream on GPU
_PRZS_CHUNK_U64_TPU = 1 << 19  # 4 MiB per PRG stream (fits in 32 MiB TPU VMEM)


def _przs_chunk_u64() -> int:
    backend = jax.default_backend()
    if backend == "tpu":
        return min(int(_PRZS_CHUNK_U64), int(_PRZS_CHUNK_U64_TPU))
    if backend != "cpu":
        return min(int(_PRZS_CHUNK_U64), int(_PRZS_CHUNK_U64_GPU))
    return int(_PRZS_CHUNK_U64)


def _przs_row_chunk(n_rows: int, width: int) -> int:
    """Choose row chunk size; power-of-2 >= 128 on TPU avoids tail HLO dup."""
    raw = max(1, _przs_chunk_u64() // max(1, width))
    if jax.default_backend() == "tpu" and raw >= 128 and n_rows > raw:
        return 1 << (raw.bit_length() - 1)
    return raw


def _trig_harmonics_f32(theta_f32, terms: int):
    """Compute `(sin(k*theta), cos(k*theta))` for `k=1..terms`."""
    n_terms = int(terms)
    if n_terms <= 0:
        empty = jnp.zeros((0,) + theta_f32.shape, dtype=theta_f32.dtype)
        return empty, empty
    s1 = jnp.sin(theta_f32)
    c1 = jnp.cos(theta_f32)
    s_list = [s1]
    c_list = [c1]
    sk, ck = s1, c1
    for _ in range(1, n_terms):
        sk, ck = sk * c1 + ck * s1, ck * c1 - sk * s1
        s_list.append(sk)
        c_list.append(ck)
    return jnp.stack(s_list, axis=0), jnp.stack(c_list, axis=0)


def _prg_raw_chunked(seed, offset, n: int):
    """Counter-mode PRG words `[offset, offset + n)` chunked for TPU VMEM."""
    off0 = _offset_jax(offset)
    chunk = _przs_chunk_u64()
    if n <= chunk:
        return _prg_raw(seed, off0, (n,))
    n_full = n // chunk
    rem = n - n_full * chunk
    if jax.default_backend() == "tpu":
        offs = jnp.arange(n_full, dtype=jnp.uint64) * jnp.uint64(chunk)

        def step(_carry, off):
            return None, _prg_raw(seed, off0 + off, (chunk,))

        _, ys = jax.lax.scan(step, None, offs)
        out = ys.reshape((n_full * chunk,))
        if rem:
            off = jnp.uint64(n_full * chunk)
            out = jnp.concatenate(
                [out, _prg_raw(seed, off0 + off, (rem,))], axis=0
            )
        return out

    def body(i, buf):
        off = i.astype(jnp.uint64) * jnp.uint64(chunk)
        return jax.lax.dynamic_update_slice(
            buf, _prg_raw(seed, off0 + off, (chunk,)), (i * chunk,)
        )

    buf = jax.lax.fori_loop(0, n_full, body, jnp.zeros((n,), dtype=DATATYPE))
    if rem:
        off = jnp.uint64(n_full * chunk)
        buf = jax.lax.dynamic_update_slice(
            buf, _prg_raw(seed, off0 + off, (rem,)), (n_full * chunk,)
        )
    return buf


def _przs_diff_chunked(s0, c0, s1, c1, start, n):
    """Words [start, start + n) of `prg(s0, c0) - prg(s1, c1)`."""
    c0 = _offset_jax(c0) + jnp.uint64(start)
    c1 = _offset_jax(c1) + jnp.uint64(start)
    chunk = _przs_chunk_u64()
    if n <= chunk:
        return _prg_raw(s0, c0, (n,)) - _prg_raw(s1, c1, (n,))
    n_full = n // chunk
    rem = n - n_full * chunk
    if jax.default_backend() == "tpu":
        offs = jnp.arange(n_full, dtype=jnp.uint64) * jnp.uint64(chunk)

        def step(_carry, off):
            return None, _prg_raw(s0, c0 + off, (chunk,)) - _prg_raw(
                s1, c1 + off, (chunk,)
            )

        _, ys = jax.lax.scan(step, None, offs)
        out = ys.reshape((n_full * chunk,))
        if rem:
            off = jnp.uint64(n_full * chunk)
            tail = _prg_raw(s0, c0 + off, (rem,)) - _prg_raw(
                s1, c1 + off, (rem,)
            )
            out = jnp.concatenate([out, tail], axis=0)
        return out

    def body(i, buf):
        off = i.astype(jnp.uint64) * jnp.uint64(chunk)
        d = _prg_raw(s0, c0 + off, (chunk,)) - _prg_raw(s1, c1 + off, (chunk,))
        return jax.lax.dynamic_update_slice(buf, d, (i * chunk,))

    buf = jax.lax.fori_loop(0, n_full, body, jnp.zeros((n,), dtype=DATATYPE))
    if rem:
        off = jnp.uint64(n_full * chunk)
        d = _prg_raw(s0, c0 + off, (rem,)) - _prg_raw(s1, c1 + off, (rem,))
        buf = jax.lax.dynamic_update_slice(buf, d, (n_full * chunk,))
    return buf


def _prg_soa_tile(seed, base_off, n_rows: int, width: int, row0, rows: int):
    """Draw SoA `(width, rows)` at `base_off + w * n_rows + row0`.

    Bit-identical to `_prg_raw(seed, base_off, (width * n_rows,)).reshape(
    width, n_rows)[:, row0 : row0 + rows]` regardless of chunk size, so
    heterogeneous `[tpu/gpu, cpu]` PRZS parties always cancel identically.
    """
    if rows == n_rows:
        return _prg_raw(seed, base_off, (width * n_rows,)).reshape(width, rows)
    row0_u64 = jnp.asarray(row0, dtype=jnp.uint64)
    if width == 1:
        return _prg_raw(seed, base_off + row0_u64, (rows,)).reshape(1, rows)
    if (
        _prg_raw is _ORIG_PRG_RAW
        and prng_tag() == "aes128-ni"
        and _host_aes_preferred()
        and ensure_aes_ctr_ffi()
    ):
        return _aes128_ctr_soa_raw(
            seed, base_off, n_rows, row0_u64, width, rows
        )
    offs = (
        base_off
        + jnp.arange(width, dtype=jnp.uint64) * jnp.uint64(n_rows)
        + row0_u64
    )
    return jax.vmap(lambda off: _prg_raw(seed, off, (rows,)))(offs)


def _przs_block_chunked(s0, c0, s1, c1, start, n_rows, width, n_xor, val_fn):
    """Words [start, start + n_rows * width) of PRZS as SoA `(width, n_rows)`.

    Rows below `n_xor` combine by XOR (binary shares), the rest by
    difference/sum (arithmetic shares).
    """
    if n_rows == 0:
        return jnp.zeros((width, 0), dtype=DATATYPE)
    c0 = _offset_jax(c0) + jnp.uint64(start)
    c1 = _offset_jax(c1) + jnp.uint64(start)

    def combine(a, b, add):
        if n_xor == width:
            return a ^ b
        if n_xor == 0:
            return a + b if add else a - b
        lo = a[:n_xor] ^ b[:n_xor]
        hi = a[n_xor:] + b[n_xor:] if add else a[n_xor:] - b[n_xor:]
        return jnp.concatenate([lo, hi], axis=0)

    def rows_at(row0, rows):
        a0 = _prg_soa_tile(s0, c0, n_rows, width, row0, rows)
        a1 = _prg_soa_tile(s1, c1, n_rows, width, row0, rows)
        d = combine(a0, a1, add=False)
        if val_fn is not None:
            d = combine(d, val_fn(row0, rows), add=True)
        return d

    chunk = _przs_row_chunk(n_rows, width)
    if n_rows <= chunk:
        return rows_at(0, n_rows)
    n_full = n_rows // chunk
    rem = n_rows - n_full * chunk
    if jax.default_backend() == "tpu":
        row_starts = jnp.arange(n_full, dtype=jnp.int32) * jnp.int32(chunk)

        def step(_carry, row0):
            return None, rows_at(row0, chunk)

        _, ys = jax.lax.scan(step, None, row_starts)
        out = ys.swapaxes(0, 1).reshape((width, n_full * chunk))
        if rem:
            tail = rows_at(n_full * chunk, rem)
            out = jnp.concatenate([out, tail], axis=1)
        return out

    def body(i, buf):
        return jax.lax.dynamic_update_slice(
            buf, rows_at(i * chunk, chunk), (0, i * chunk)
        )

    buf = jax.lax.fori_loop(
        0, n_full, body, jnp.zeros((width, n_rows), dtype=DATATYPE)
    )
    if rem:
        buf = jax.lax.dynamic_update_slice(
            buf, rows_at(n_full * chunk, rem), (0, n_full * chunk)
        )
    return buf


@prng_jit(static_argnames=("n", "lay", "mode", "is_rank0"))
def _sim_step_jit(c_loc, c0, c1, s_loc, s0, s1, n, lay, mode, is_rank0):
    from prix.step import kernels as step_kernels

    k_masks, _ = step_kernels.mode_k_and_neg(mode)
    is_vec_m = mode not in ("cmp", "relu", "ars")
    m_shape = (k_masks, n) if is_vec_m else (n,)
    width = step_kernels.block_width(lay, mode)
    n_xor = step_kernels.block_xor_words(lay, mode)

    prefix_n = n * (1 + k_masks)
    if prefix_n <= _przs_chunk_u64():
        u0_pre = _prg_raw(s0, _offset_jax(c0), (prefix_n,))
        u1_pre = _prg_raw(s1, _offset_jax(c1), (prefix_n,))
        d_r = u0_pre[:n] - u1_pre[:n]
        d_m = (u0_pre[n:] ^ u1_pre[n:]).reshape(m_shape)
    else:
        d_r = _przs_diff_chunked(s0, c0, s1, c1, 0, n)
        d_m = _przs_block_chunked(
            s0, c0, s1, c1, n, n, k_masks, k_masks, None
        ).reshape(m_shape)
    val_fn = None
    if is_rank0:
        rm = _prg_raw_chunked(s_loc, c_loc, prefix_n)
        r = rm[:n]
        m = rm[n:].reshape(m_shape)

        def val_fn(row0, rows):
            return step_kernels.dealer_material(
                jax.lax.dynamic_slice_in_dim(r, row0, rows),
                jax.lax.dynamic_slice_in_dim(m, row0, rows, axis=-1),
                lay,
                mode,
            )

    blk = _przs_block_chunked(s0, c0, s1, c1, prefix_n, n, width, n_xor, val_fn)
    if is_rank0:
        return d_r + r, d_m ^ m, blk
    return d_r, d_m, blk


def _przs_sum_block_chunked(
    s0,
    c0,
    s1,
    c1,
    start,
    n_rows,
    width,
    lay,
    parts_fn,
):
    """PRZS SoA ``(width, n_rows)`` with per-block ``cdf_words`` moduli."""
    from prix.step import sum_kernels

    if n_rows == 0:
        return jnp.zeros((width, 0), dtype=DATATYPE)
    c0 = _offset_jax(c0) + jnp.uint64(start)
    c1 = _offset_jax(c1) + jnp.uint64(start)
    cdf_words = lay.cdf_words

    def rows_at(row0, rows):
        a0 = _prg_soa_tile(s0, c0, n_rows, width, row0, rows)
        a1 = _prg_soa_tile(s1, c1, n_rows, width, row0, rows)
        a0_cdf = jax.lax.bitcast_convert_type(a0[:cdf_words], jnp.uint64)
        a1_cdf = jax.lax.bitcast_convert_type(a1[:cdf_words], jnp.uint64)
        d_cdf = sum_kernels.sub_blocks_mod2l_jax(a0_cdf, a1_cdf, lay)
        d_arith = a0[cdf_words:] - a1[cdf_words:]
        if parts_fn is not None:
            plane0, arith_val = parts_fn(row0, rows)
            d_cdf = sum_kernels.half_add_plane0_blocks_mod2l_jax(
                d_cdf, plane0, lay
            )
            d_arith = d_arith + arith_val
        lo_res = jax.lax.bitcast_convert_type(d_cdf, DATATYPE)
        return jnp.concatenate([lo_res, d_arith], axis=0)

    chunk = _przs_row_chunk(n_rows, width)
    if n_rows <= chunk:
        return rows_at(0, n_rows)
    n_full = n_rows // chunk
    rem = n_rows - n_full * chunk
    if jax.default_backend() == "tpu":
        row_starts = jnp.arange(n_full, dtype=jnp.int32) * jnp.int32(chunk)

        def step(_carry, row0):
            return None, rows_at(row0, chunk)

        _, ys = jax.lax.scan(step, None, row_starts)
        out = ys.swapaxes(0, 1).reshape((width, n_full * chunk))
        if rem:
            tail = rows_at(n_full * chunk, rem)
            out = jnp.concatenate([out, tail], axis=1)
        return out

    def body(i, buf):
        return jax.lax.dynamic_update_slice(
            buf, rows_at(i * chunk, chunk), (0, i * chunk)
        )

    buf = jax.lax.fori_loop(
        0, n_full, body, jnp.zeros((width, n_rows), dtype=DATATYPE)
    )
    if rem:
        buf = jax.lax.dynamic_update_slice(
            buf, rows_at(n_full * chunk, rem), (0, n_full * chunk)
        )
    return buf


@prng_jit(static_argnames=("n", "lay", "mode", "is_rank0"))
def _sim_step_sum_jit(c_loc, c0, c1, s_loc, s0, s1, n, lay, mode, is_rank0):
    """Fused PRZS Step-sum correlated randomness kernel (SoA layout)."""
    from prix.step import sum_kernels

    k_masks, _ = sum_kernels.mode_k_and_neg(mode)
    rho_words = lay.rho_words
    packed_n = sum_kernels.rho_packed_len(lay, n)
    n_rho = k_masks * rho_words * packed_n
    width = sum_kernels.block_width(lay, mode)
    if n == 0:
        return (
            jnp.zeros((0,), dtype=DATATYPE),
            jnp.zeros((k_masks, rho_words, 0), dtype=DATATYPE),
            jnp.zeros((width, 0), dtype=DATATYPE),
        )

    prefix_n = n + n_rho
    if prefix_n <= _przs_chunk_u64():
        u0_pre = _prg_raw(s0, _offset_jax(c0), (prefix_n,))
        u1_pre = _prg_raw(s1, _offset_jax(c1), (prefix_n,))
        d_r = u0_pre[:n] - u1_pre[:n]
        u0_rho = u0_pre[n:].reshape(k_masks, rho_words, packed_n)
        u1_rho = u1_pre[n:].reshape(k_masks, rho_words, packed_n)
    else:
        d_r = _przs_diff_chunked(s0, c0, s1, c1, 0, n)
        u0_rho = _prg_raw_chunked(
            s0, _offset_jax(c0) + jnp.uint64(n), n_rho
        ).reshape(k_masks, rho_words, packed_n)
        u1_rho = _prg_raw_chunked(
            s1, _offset_jax(c1) + jnp.uint64(n), n_rho
        ).reshape(k_masks, rho_words, packed_n)

    slot_masks = jnp.asarray(
        [(1 << lk) - 1 for lk in lay.l_ks], dtype=jnp.uint64
    )[None, :, None]
    rho_slots_diff = (
        sum_kernels.unpack_rho_jax(u0_rho, lay, n=n)
        - sum_kernels.unpack_rho_jax(u1_rho, lay, n=n)
    ) & slot_masks

    parts_fn = None
    if is_rank0:
        rm = _prg_raw_chunked(s_loc, c_loc, prefix_n)
        r = rm[:n]
        rho_loc = rm[n:].reshape(k_masks, rho_words, packed_n)
        rho_slots_loc = sum_kernels.unpack_rho_jax(rho_loc, lay, n=n)
        d_rho = sum_kernels.pack_rho_jax(
            (rho_slots_diff + rho_slots_loc) & slot_masks, lay
        )

        def parts_fn(row0, rows):
            return sum_kernels.dealer_material_parts_from_slots(
                jax.lax.dynamic_slice_in_dim(r, row0, rows),
                jax.lax.dynamic_slice_in_dim(
                    rho_slots_loc, row0, rows, axis=-1
                ),
                lay,
                mode,
            )

    else:
        d_rho = sum_kernels.pack_rho_jax(rho_slots_diff, lay)

    blk = _przs_sum_block_chunked(
        s0,
        c0,
        s1,
        c1,
        prefix_n,
        n,
        width,
        lay,
        parts_fn,
    )
    if is_rank0:
        return d_r + r, d_rho, blk
    return d_r, d_rho, blk


@prng_jit(static_argnames=("n", "lay", "mode", "is_rank0"))
def _sim_step_sum_ffi_jit(c_loc, c0, c1, s_loc, s0, s1, n, lay, mode, is_rank0):
    """Fused AES-CTR + Pi^sum SoA correlation XLA FFI kernel on CPU."""
    from prix.step import sum_kernels

    k_masks, with_neg = sum_kernels.mode_k_and_neg(mode)
    packed_n = sum_kernels.rho_packed_len(lay, n)
    width = sum_kernels.block_width(lay, mode)
    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_sum_sim_aes",
        (
            jax.ShapeDtypeStruct((n,), DATATYPE),
            jax.ShapeDtypeStruct((k_masks, lay.rho_words, packed_n), DATATYPE),
            jax.ShapeDtypeStruct((width, n), DATATYPE),
        ),
        vmap_method="sequential",
    )(
        k_loc,
        _offset_jax(c_loc),
        k_0,
        _offset_jax(c0),
        k_1,
        _offset_jax(c1),
        jnp.int64(is_rank0),
        jnp.int64(k_masks),
        jnp.int64(int(with_neg)),
        meta,
    )


@prng_jit(static_argnames=("t_shape", "lut_size", "is_rank0"))
def _sim_one_hot_ffi_jit(
    c_loc, c0, c1, s_loc, s0, s1, t_shape, lut_size, is_rank0
):
    """Fused AES-CTR + one-hot share XLA FFI kernel on CPU."""
    n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    r_1d, oh_sh = jax.ffi.ffi_call(
        "prix_one_hot_sim_aes",
        (
            jax.ShapeDtypeStruct((n_elem,), DATATYPE),
            jax.ShapeDtypeStruct((n_elem, lut_size), DATATYPE),
        ),
        vmap_method="sequential",
    )(
        k_loc,
        _offset_jax(c_loc),
        k_0,
        _offset_jax(c0),
        k_1,
        _offset_jax(c1),
        jnp.int64(is_rank0),
    )
    return r_1d.reshape(t_shape), oh_sh


@prng_jit(static_argnames=("t_shape", "lut_size", "is_rank0"))
def _sim_one_hot_jit(c_loc, c0, c1, s_loc, s0, s1, t_shape, lut_size, is_rank0):
    n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
    oh_shape = (n_elem, lut_size)
    if n_elem == 0:
        return (
            jnp.zeros(t_shape, dtype=DATATYPE),
            jnp.zeros(oh_shape, dtype=DATATYPE),
        )
    diff_r = _przs_diff_chunked(s0, c0, s1, c1, 0, n_elem).reshape(t_shape)
    if is_rank0:
        r = _prg_raw_chunked(s_loc, c_loc, n_elem).reshape(t_shape)
        if (lut_size & (lut_size - 1)) == 0:
            r_clear = (
                (r & jnp.int64(lut_size - 1)).reshape(-1).astype(jnp.int32)
            )
        else:
            r_clear = (
                jnp.mod(r, jnp.int64(lut_size)).reshape(-1).astype(jnp.int32)
            )
        r_share = diff_r + r
    else:
        r_clear = None
        r_share = diff_r

    c0_oh = _offset_jax(c0) + jnp.uint64(n_elem)
    c1_oh = _offset_jax(c1) + jnp.uint64(n_elem)
    lut_arange = jnp.arange(lut_size, dtype=jnp.int32)[None, :]

    def oh_rows(row0, rows):
        off = jnp.asarray(row0, dtype=jnp.uint64) * jnp.uint64(lut_size)
        d = (
            _prg_raw(s0, c0_oh + off, (rows * lut_size,))
            - _prg_raw(s1, c1_oh + off, (rows * lut_size,))
        ).reshape(rows, lut_size)
        if is_rank0:
            rc = jax.lax.dynamic_slice_in_dim(r_clear, row0, rows)
            if lut_size <= 128:
                # Scatter-free fused VMEM addition for small LUTs (exp, gelu).
                d = d + (lut_arange == rc[:, None]).astype(DATATYPE)
            else:
                d = d.at[jnp.arange(rows), rc].add(jnp.int64(1))
        return d

    chunk = _przs_row_chunk(n_elem, lut_size)
    if n_elem <= chunk:
        oh_share = oh_rows(0, n_elem)
    else:
        n_full = n_elem // chunk
        rem = n_elem - n_full * chunk
        if jax.default_backend() == "tpu":
            row_starts = jnp.arange(n_full, dtype=jnp.int32) * jnp.int32(chunk)

            def step(_carry, row0):
                return None, oh_rows(row0, chunk)

            _, ys = jax.lax.scan(step, None, row_starts)
            oh_share = ys.reshape((n_full * chunk, lut_size))
            if rem:
                oh_share = jnp.concatenate(
                    [oh_share, oh_rows(n_full * chunk, rem)], axis=0
                )
        else:

            def body(i, buf):
                return jax.lax.dynamic_update_slice(
                    buf, oh_rows(i * chunk, chunk), (i * chunk, 0)
                )

            oh_share = jax.lax.fori_loop(
                0, n_full, body, jnp.zeros(oh_shape, dtype=DATATYPE)
            )
            if rem:
                oh_share = jax.lax.dynamic_update_slice(
                    oh_share, oh_rows(n_full * chunk, rem), (n_full * chunk, 0)
                )
    return r_share, oh_share


@prng_jit(static_argnames=("shape", "l_minus_m", "m", "is_rank0"))
def _sim_prob_trunc_rng_jit(
    c_loc, c0, c1, s_loc, s0, s1, shape, l_minus_m, m, is_rank0
):
    diff = _prg_raw(s0, c0, (3, *shape)) - _prg_raw(s1, c1, (3, *shape))
    if is_rank0:
        loc = _prg_raw(s_loc, c_loc, (3, *shape))
        r = loc[0] & jnp.int64((1 << l_minus_m) - 1)
        rp = loc[1] & jnp.int64((1 << m) - 1)
        b = loc[2] & jnp.int64(1)
        return diff[0] + r, diff[1] + rp, diff[2] + b
    return diff[0], diff[1], diff[2]


@prng_jit(static_argnames=("shape", "l_bits", "m", "is_rank0"))
def _sim_prob_trunc_rng_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, l_bits, m, is_rank0
):
    l_minus_m = l_bits - m
    diff = _prg_raw(s0, c0, (3, *shape)) - _prg_raw(s1, c1, (3, *shape))
    if is_rank0:
        loc = _prg_raw(s_loc, c_loc, (3, *shape))
        r_sh = diff[0] + (loc[0] & jnp.int64((1 << l_minus_m) - 1))
        rp_sh = diff[1] + (loc[1] & jnp.int64((1 << m) - 1))
        b_sh = diff[2] + (loc[2] & jnp.int64(1))
        a_p = x_share + (jnp.int64(1) << (l_bits - 1))
    else:
        r_sh, rp_sh, b_sh = diff[0], diff[1], diff[2]
        a_p = x_share
    rpp = (jnp.int64(1) << m) * r_sh + rp_sh
    enc_c_share = (jnp.int64(1) << (64 - l_bits - 1)) * (
        a_p + (jnp.int64(1) << l_bits) * b_sh + rpp
    )
    return enc_c_share, r_sh, b_sh


@prng_jit(
    static_argnames=(
        "shape",
        "period_scaled",
        "period_f",
        "terms",
        "scale",
        "is_rank0",
    ),
)
def _sim_trig_triple_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    shape,
    period_scaled,
    period_f,
    terms,
    scale,
    is_rank0,
):
    n0 = int(np.prod(shape)) if len(shape) > 0 else 1
    uv_shape = (terms,) + shape
    n_uv = terms * n0
    tot = n0 + 2 * n_uv
    diff_all = _prg_raw(s0, c0, (tot,)) - _prg_raw(s1, c1, (tot,))
    diff_t = diff_all[:n0].reshape(shape)
    diff_u = diff_all[n0 : n0 + n_uv].reshape(uv_shape)
    diff_v = diff_all[n0 + n_uv :].reshape(uv_shape)
    if is_rank0:
        # t is uniform over the whole ring, so delta = x - t is uniform
        # (perfect masking); the series only needs t mod P*2^f, which is
        # consistent because P*2^f divides 2^64.
        t = _prg_raw(s_loc, c_loc, shape)
        t_mod = (t & jnp.int64(period_scaled - 1)).astype(
            jnp.float32
        ) / jnp.float32(scale)
        theta = t_mod * jnp.float32(2.0 * np.pi / period_f)
        sin_h, cos_h = _trig_harmonics_f32(theta, terms)
        u = jnp.round(sin_h * jnp.float32(scale)).astype(DATATYPE)
        v = jnp.round(cos_h * jnp.float32(scale)).astype(DATATYPE)
        return diff_t + t, diff_u + u, diff_v + v
    return diff_t, diff_u, diff_v


@prng_jit(
    static_argnames=(
        "n",
        "p",
        "nbits",
        "index_shift",
        "poly_shift",
        "poly_nbits",
    )
)
def _sim_spline_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    n,
    p,
    nbits,
    index_shift,
    poly_shift,
    poly_nbits,
    is_rank0,
):
    """FuseFSS spline-gate key: masks, root seeds, DCF keys and shares."""
    from prix.fss import seed_from_raw
    from prix.fss import spline as fss_spline

    glob = _prg_raw(s_glob, c_glob, (5, n))
    r = glob[0]
    k0 = seed_from_raw(glob[1], glob[2])
    k1 = seed_from_raw(glob[3], glob[4])
    rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
        r, k0, k1, nbits, p, index_shift, poly_shift, poly_nbits
    )
    diff = _prg_raw(s0, c0, (1 + p, n)) - _prg_raw(s1, c1, (1 + p, n))
    return (
        diff[0] + jnp.where(is_rank0, r, jnp.int64(0)),
        diff[1:].T + jnp.where(is_rank0, rho, jnp.int64(0)),
        jnp.where(is_rank0, k0, k1),
        cw_all,
        v_cw_all,
        g_cw,
    )


@prng_jit(
    static_argnames=(
        "n",
        "p",
        "nbits",
        "index_shift",
        "poly_shift",
        "poly_nbits",
    )
)
def _sim_grotto_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    n,
    p,
    nbits,
    index_shift,
    poly_shift,
    poly_nbits,
    is_rank0,
):
    """Grotto-selected spline-gate key: mask, DPF key, product correlation."""
    from prix.fss import grotto
    from prix.fss import seed_from_raw

    glob = _prg_raw(s_glob, c_glob, (6 + p, n))
    r = glob[0]
    k0 = seed_from_raw(glob[1], glob[2])
    k1 = seed_from_raw(glob[3], glob[4])
    cw_all, t_plain = grotto.grotto_gen_jit(
        r,
        k0,
        k1,
        glob[5],
        glob[6:],
        nbits,
        p,
        index_shift,
        poly_shift,
        poly_nbits,
    )
    t_n = grotto.tuple_words(p)
    diff = _prg_raw(s0, c0, (1 + t_n, n)) - _prg_raw(s1, c1, (1 + t_n, n))
    return (
        diff[0] + jnp.where(is_rank0, r, jnp.int64(0)),
        jnp.where(is_rank0, k0, k1),
        cw_all,
        diff[1:] + jnp.where(is_rank0, t_plain, jnp.int64(0)),
    )


@prng_jit(static_argnames=("n", "nbits", "j_depth", "linear"))
def _sim_wave_full_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    n,
    nbits,
    j_depth,
    linear,
    is_rank0,
):
    """Full-domain Wave LUT key: mask, DPF/DCF keys, product correlation."""
    from prix.fss import seed_from_raw
    from prix.fss import wave_full

    glob = _prg_raw(s_glob, c_glob, (14, n))
    r = glob[0]
    seeds = [seed_from_raw(glob[1 + 2 * i], glob[2 + 2 * i]) for i in range(4)]
    cw_dpf, r_lo, cw_dcf, v_cw, g_cw, rows = wave_full.wave_full_gen_jit(
        r,
        seeds[0],
        seeds[1],
        seeds[2],
        seeds[3],
        glob[9:14],
        nbits,
        j_depth,
        linear,
    )
    k = 2 + wave_full.wave_full_tuple_rows(linear)
    diff = _prg_raw(s0, c0, (k, n)) - _prg_raw(s1, c1, (k, n))
    plain = jnp.concatenate([r[None], r_lo[None], rows], axis=0)
    sh = diff + jnp.where(is_rank0, plain, jnp.int64(0))
    return (
        sh[0],
        sh[1],
        jnp.where(is_rank0, seeds[0], seeds[1]),
        cw_dpf,
        jnp.where(is_rank0, seeds[2], seeds[3]),
        cw_dcf,
        v_cw,
        g_cw,
        sh[2:],
    )


@prng_jit(static_argnames=("n", "m_pieces", "p", "nbits", "poly_shift"))
def _sim_fusefss_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    b_starts,
    origins,
    q_coeffs,
    n,
    m_pieces,
    p,
    nbits,
    poly_shift,
    is_rank0,
):
    """FuseFSS DMPF gate key: masks, root seeds, DCF keys, and base shares."""
    from prix.fss import fusefss
    from prix.fss import seed_from_raw

    r = _prg_raw(s_glob, c_glob, (n,))
    seeds_raw = _prg_raw(s_glob, c_glob + jnp.uint64(n), (4, n * m_pieces))
    k0 = seed_from_raw(seeds_raw[0], seeds_raw[1])
    k1 = seed_from_raw(seeds_raw[2], seeds_raw[3])
    base, cw_all, v_cw_all, g_cw = fusefss.dmpf_gen_jit(
        r, k0, k1, b_starts, origins, q_coeffs, nbits, poly_shift
    )
    diff = _prg_raw(s0, c0, (1 + p, n)) - _prg_raw(s1, c1, (1 + p, n))
    return (
        diff[0] + jnp.where(is_rank0, r, jnp.int64(0)),
        diff[1:].T + jnp.where(is_rank0, base, jnp.int64(0)),
        jnp.where(is_rank0, k0, k1),
        cw_all,
        v_cw_all,
        g_cw,
    )


@prng_jit(static_argnames=("n",))
def _sim_fusefss_mask_jit(c_glob, c0, c1, s_glob, s0, s1, n, is_rank0):
    """Input masks `(r, r_sh)` for a chunked FuseFSS DMPF gate."""
    r = _prg_raw(s_glob, c_glob, (n,))
    diff = _prg_raw(s0, c0, (n,)) - _prg_raw(s1, c1, (n,))
    return r, diff + jnp.where(is_rank0, r, jnp.int64(0))


@prng_jit(static_argnames=("n", "m_pieces", "p", "nbits", "poly_shift"))
def _sim_fusefss_chunk_jit(
    r,
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    b_starts,
    origins,
    q_coeffs,
    n,
    m_pieces,
    p,
    nbits,
    poly_shift,
    is_rank0,
):
    """Chunked FuseFSS DMPF gate key slice for pre-drawn mask `r`."""
    from prix.fss import fusefss
    from prix.fss import seed_from_raw

    seeds_raw = _prg_raw(s_glob, c_glob, (4, n * m_pieces))
    k0 = seed_from_raw(seeds_raw[0], seeds_raw[1])
    k1 = seed_from_raw(seeds_raw[2], seeds_raw[3])
    base, cw_all, v_cw_all, g_cw = fusefss.dmpf_gen_jit(
        r, k0, k1, b_starts, origins, q_coeffs, nbits, poly_shift
    )
    diff = _prg_raw(s0, c0, (p, n)) - _prg_raw(s1, c1, (p, n))
    return (
        diff.T + jnp.where(is_rank0, base, jnp.int64(0)),
        jnp.where(is_rank0, k0, k1),
        cw_all,
        v_cw_all,
        g_cw,
    )

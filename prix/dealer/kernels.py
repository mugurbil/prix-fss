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
from prix.random import _chacha12_ctr_soa_raw
from prix.random import _host_aes_preferred
from prix.random import _key_jax
from prix.random import _offset_jax
from prix.random import _prg_raw
from prix.random import prng_tag
from prix.ring import _int64_matmul
from prix.runtime.csrc_loader import ensure_aes_ctr_ffi
from prix.runtime.csrc_loader import ensure_chacha12_ctr_ffi
from prix.runtime.csrc_loader import step_c_enabled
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
def _sim_bit_mul_triple_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    diff = _prg_raw(s0, c0, (3, *shape)) - _prg_raw(s1, c1, (3, *shape))
    if is_rank0:
        loc = _prg_raw(s_loc, c_loc, (2, *shape))
        r_b = loc[0] & jnp.int64(1)
        r_x = loc[1]
        w = r_b * r_x
        return diff[0] + r_b, diff[1] + r_x, diff[2] + w
    return diff[0], diff[1], diff[2]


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
        and jax.default_backend() == "cpu"
        and step_c_enabled()
    ):
        tag = prng_tag()
        if (
            tag == "aes128-ni"
            and _host_aes_preferred()
            and ensure_aes_ctr_ffi()
        ):
            return _aes128_ctr_soa_raw(
                seed, base_off, n_rows, row0_u64, width, rows
            )
        if tag == "chacha12" and ensure_chacha12_ctr_ffi():
            return _chacha12_ctr_soa_raw(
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


@prng_jit(static_argnames=("n", "lay", "mode", "is_rank0", "prg_id"))
def _sim_step_sum_ffi_jit(
    c_loc, c0, c1, s_loc, s0, s1, n, lay, mode, is_rank0, prg_id=0
):
    """Fused PRG-CTR + Pi^sum SoA correlation XLA FFI kernel on CPU."""
    from prix.step import sum_kernels

    k_masks, with_neg = sum_kernels.mode_k_and_neg(mode)
    packed_n = sum_kernels.rho_packed_len(lay, n)
    width = sum_kernels.block_width(lay, mode)
    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_sum_sim_prg",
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
        jnp.int64(int(prg_id)),
        meta,
    )


@prng_jit(static_argnames=("n", "lay", "is_rank0"))
def _sim_step_tele_jit(c_loc, c0, c1, s_loc, s0, s1, n, lay, is_rank0):
    """Fused PRZS Telescoping-Step correlated randomness kernel (SoA)."""
    from prix.step import tele_kernels

    width = lay.width
    n_u = lay.n_u_words
    if n == 0:
        return (
            jnp.zeros((0,), dtype=DATATYPE),
            jnp.zeros((width, 0), dtype=DATATYPE),
        )
    d_r = _przs_diff_chunked(s0, c0, s1, c1, 0, n)
    val_fn = None
    if is_rank0:
        ru = _prg_raw_chunked(s_loc, c_loc, n * (1 + n_u))
        r = ru[:n]
        u_words = (
            ru[n:].reshape(n_u, n)
            if n_u > 0
            else jnp.zeros((0, n), dtype=DATATYPE)
        )

        def val_fn(row0, rows):
            return tele_kernels.dealer_material(
                jax.lax.dynamic_slice_in_dim(r, row0, rows),
                jax.lax.dynamic_slice_in_dim(u_words, row0, rows, axis=-1),
                lay,
            )

    blk = _przs_block_chunked(s0, c0, s1, c1, n, n, width, 0, val_fn)
    if is_rank0:
        return d_r + r, blk
    return d_r, blk


@prng_jit(static_argnames=("n", "lay", "is_rank0", "prg_id"))
def _sim_step_tele_ffi_jit(
    c_loc, c0, c1, s_loc, s0, s1, n, lay, is_rank0, prg_id=0
):
    """Fused PRG-CTR + Telescoping-Step SoA correlation XLA FFI kernel."""
    from prix.step import tele_kernels

    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    meta = jnp.asarray(tele_kernels._tele_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_tele_sim_prg",
        (
            jax.ShapeDtypeStruct((n,), DATATYPE),
            jax.ShapeDtypeStruct((lay.width, n), DATATYPE),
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
        jnp.int64(int(prg_id)),
        meta,
    )


@prng_jit(static_argnames=("t_shape", "lut_size", "is_rank0", "prg_id"))
def _sim_one_hot_ffi_jit(
    c_loc, c0, c1, s_loc, s0, s1, t_shape, lut_size, is_rank0, prg_id=0
):
    """Fused PRG-CTR + one-hot share XLA FFI kernel on CPU."""
    n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    r_1d, oh_sh = jax.ffi.ffi_call(
        "prix_one_hot_sim_prg",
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
        jnp.int64(int(prg_id)),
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


@prng_jit(static_argnames=("shape", "nbits", "chunk_bits", "is_rank0"))
def _sim_step_radix4_max_jit(
    c_loc, c0, c1, s_loc, s0, s1, shape, nbits, chunk_bits, is_rank0
):
    """Fused PRZS Step-sum F2 radix-4 max correlated randomness kernel."""
    from prix.fss.comparisons import _radix4_e7_re7_jit
    from prix.step import sum_kernels

    lay = sum_kernels.resolve_sum_f2_layout(nbits, chunk_bits)
    f2_w = sum_kernels.f2_lut_words(lay)
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return (
            jnp.zeros((3,) + shape, dtype=DATATYPE),
            jnp.zeros((1, lay.rho_words, 0), dtype=DATATYPE),
            jnp.zeros((lay.cdf_words, 0), dtype=DATATYPE),
            jnp.zeros((6, f2_w, 0), dtype=DATATYPE),
            jnp.zeros((3, 7, 0), dtype=DATATYPE),
            jnp.zeros((3, 7, 0), dtype=DATATYPE),
        )
    n6 = 6 * n
    packed_6n = sum_kernels.rho_packed_len(lay, n6)
    n_rho = lay.rho_words * packed_6n
    n_cdf = lay.cdf_words * n6
    n_f2 = 6 * f2_w * n
    n_e7 = 21 * n
    n_re7 = 21 * n
    tot = 3 * n + n_rho + n_cdf + n_f2 + n_e7 + n_re7

    u0 = _prg_raw_chunked(s0, c0, tot)
    u1 = _prg_raw_chunked(s1, c1, tot)
    off = 0
    d_r = (u0[off : off + 3 * n] - u1[off : off + 3 * n]).reshape(3, n)
    off += 3 * n
    u0_rho = u0[off : off + n_rho].reshape(1, lay.rho_words, packed_6n)
    u1_rho = u1[off : off + n_rho].reshape(1, lay.rho_words, packed_6n)
    off += n_rho
    u0_cdf = jax.lax.bitcast_convert_type(
        u0[off : off + n_cdf].reshape(lay.cdf_words, n6), jnp.uint64
    )
    u1_cdf = jax.lax.bitcast_convert_type(
        u1[off : off + n_cdf].reshape(lay.cdf_words, n6), jnp.uint64
    )
    d_cdf = sum_kernels.sub_blocks_mod2l_jax(u0_cdf, u1_cdf, lay)
    off += n_cdf
    d_f2 = jax.lax.bitcast_convert_type(
        (u0[off : off + n_f2] ^ u1[off : off + n_f2]).reshape(6, f2_w, n),
        jnp.uint64,
    )
    off += n_f2
    d_e7 = (u0[off : off + n_e7] - u1[off : off + n_e7]).reshape(3, 7, n)
    off += n_e7
    d_re7 = (u0[off : off + n_re7] - u1[off : off + n_re7]).reshape(3, 7, n)

    slot_masks = jnp.asarray(
        [(1 << lk) - 1 for lk in lay.l_ks], dtype=jnp.uint64
    )[None, :, None]
    rho_slots_diff = (
        sum_kernels.unpack_rho_jax(u0_rho, lay, n=n6)
        - sum_kernels.unpack_rho_jax(u1_rho, lay, n=n6)
    ) & slot_masks

    if not is_rank0:
        d_rho = sum_kernels.pack_rho_jax(rho_slots_diff, lay)
        return (
            d_r.reshape((3,) + shape),
            d_rho,
            jax.lax.bitcast_convert_type(d_cdf, DATATYPE),
            jax.lax.bitcast_convert_type(d_f2, DATATYPE),
            d_e7,
            d_re7,
        )

    loc_raw = _prg_raw_chunked(s_loc, c_loc, 3 * n + n_rho + n6)
    r_loc = loc_raw[: 3 * n].reshape(3, n)
    rho_loc = loc_raw[3 * n : 3 * n + n_rho].reshape(
        1, lay.rho_words, packed_6n
    )
    m6_loc = jax.lax.bitcast_convert_type(
        loc_raw[3 * n + n_rho :] & jnp.int64(1), jnp.uint64
    )

    rho_slots_loc = sum_kernels.unpack_rho_jax(rho_loc, lay, n=n6)
    d_rho = sum_kernels.pack_rho_jax(
        (rho_slots_diff + rho_slots_loc) & slot_masks, lay
    )

    r6 = jnp.concatenate(
        [
            r_loc[0],
            r_loc[1],
            r_loc[2],
            r_loc[0] - r_loc[1],
            r_loc[0] - r_loc[2],
            r_loc[1] - r_loc[2],
        ],
        axis=0,
    )
    r6_u = jax.lax.bitcast_convert_type(r6, jnp.uint64)
    plane0 = sum_kernels._build_plane0_words(r6_u, lay)
    d_cdf = sum_kernels.half_add_plane0_blocks_mod2l_jax(d_cdf, plane0, lay)

    f2_full = (
        sum_kernels.dealer_f2_lut_words_from_slots(
            r6_u, m6_loc, rho_slots_loc[0], lay
        )
        .reshape(f2_w, 6, n)
        .swapaxes(0, 1)
    )
    d_f2 = d_f2 ^ f2_full

    e7_loc, re7_loc = _radix4_e7_re7_jit(
        jax.lax.bitcast_convert_type(m6_loc, DATATYPE), r_loc
    )
    return (
        (d_r + r_loc).reshape((3,) + shape),
        d_rho,
        jax.lax.bitcast_convert_type(d_cdf, DATATYPE),
        jax.lax.bitcast_convert_type(d_f2, DATATYPE),
        d_e7 + e7_loc,
        d_re7 + re7_loc,
    )


@prng_jit(
    static_argnames=(
        "n",
        "j_depths",
        "lut_size",
        "cmp_nbits",
        "k_cmp",
        "chunk_bits",
        "is_rank0",
        "rem_shift",
    )
)
def _sim_step_bior2r_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    j_depths,
    lut_size,
    cmp_nbits,
    k_cmp,
    chunk_bits,
    is_rank0,
    rem_shift=0,
):
    """Fused PRZS 2-round NO-F Step bior LUT correlated randomness kernel."""
    from prix.step import sum_kernels
    from prix.step import tele_kernels

    jd = tuple(int(j) for j in j_depths)
    k_wins = len(jd)
    s_sz = int(lut_size)
    rs_i = int(rem_shift)
    k_lut_b = 4 if rs_i > 0 else 3
    base_w_b = 7 if rs_i > 0 else 6
    act_j = [j for j in jd if j > 0]
    n_act = len(act_j)
    lays_b = [
        sum_kernels.resolve_sum_layout_custom(
            j_k,
            "ars",
            k_masks=1,
            k_lut=k_lut_b,
            base_words=base_w_b,
            chunk_bits=chunk_bits,
        )
        for j_k in act_j
    ]
    lay_cmp = (
        sum_kernels.resolve_sum_layout(
            int(cmp_nbits), int(chunk_bits), kind="ltz", mode=f"multi_{k_cmp}"
        )
        if k_cmp > 0
        else None
    )
    cmp_mode = f"multi_{k_cmp}" if k_cmp > 0 else ""

    if n == 0:
        res = (
            jnp.zeros((0,), dtype=DATATYPE),
            jnp.zeros((k_wins, 0, s_sz), dtype=DATATYPE),
            jnp.zeros((n_act, 3, 0), dtype=DATATYPE),
            tuple(
                jnp.zeros((1, lb.rho_words, 0), dtype=DATATYPE) for lb in lays_b
            ),
            tuple(
                jnp.zeros(
                    (lb.cdf_words + k_lut_b * lb.lut_words + 3, 0),
                    dtype=DATATYPE,
                )
                for lb in lays_b
            ),
            (
                jnp.zeros((k_cmp, lay_cmp.rho_words, 0), dtype=DATATYPE)
                if lay_cmp is not None
                else None
            ),
            (
                jnp.zeros(
                    (sum_kernels.block_width(lay_cmp, cmp_mode), 0),
                    dtype=DATATYPE,
                )
                if lay_cmp is not None
                else None
            ),
        )
        if rs_i > 0:
            return (*res, jnp.zeros((rs_i + 1, 0), dtype=DATATYPE))
        return res

    c0_base = _offset_jax(c0)
    c1_base = _offset_jax(c1)
    c_loc_base = _offset_jax(c_loc)

    # Stream layout (shared):
    # [r (n), E_all (K*n*S), u_pqr_all (n_act*3*n),
    #  for b: (rho_b, blk_b), cmp: (rho_c, blk_c)]
    off = 0
    d_r = _przs_diff_chunked(s0, c0_base, s1, c1_base, 0, n)
    off += n

    if is_rank0:
        loc_off = 0
        r_loc = _prg_raw_chunked(s_loc, c_loc_base + jnp.uint64(loc_off), n)
        loc_off += n
        r_u = jax.lax.bitcast_convert_type(r_loc, jnp.uint64)
        r_out = d_r + r_loc
    else:
        r_loc = None
        r_u = None
        r_out = d_r

    # E_all: (K, n, S)
    lut_arange = jnp.arange(s_sz, dtype=jnp.int32)[None, :]
    e_wins = []
    for k_idx, j_k in enumerate(jd):
        e_off_k = off + k_idx * n * s_sz
        d_e = _przs_diff_chunked(
            s0,
            c0_base + jnp.uint64(e_off_k),
            s1,
            c1_base + jnp.uint64(e_off_k),
            0,
            n * s_sz,
        ).reshape(n, s_sz)
        if is_rank0:
            r_hi = (r_u >> jnp.uint64(j_k)) if j_k < 64 else jnp.zeros_like(r_u)
            if (s_sz & (s_sz - 1)) == 0:
                rc = ((jnp.uint64(0) - r_hi) & jnp.uint64(s_sz - 1)).astype(
                    jnp.int32
                )
            else:
                rem = r_hi % jnp.uint64(s_sz)
                rc = jnp.where(
                    rem == jnp.uint64(0),
                    jnp.uint64(0),
                    jnp.uint64(s_sz) - rem,
                ).astype(jnp.int32)
            if s_sz <= 128:
                d_e = d_e + (lut_arange == rc[:, None]).astype(DATATYPE)
            else:
                d_e = d_e.at[jnp.arange(n), rc].add(jnp.int64(1))
        e_wins.append(d_e)
    e_out = jnp.stack(e_wins, axis=0)
    off += k_wins * n * s_sz

    # u_pqr_all: (n_act, 3, n)
    if n_act > 0:
        n_u = n_act * 3 * n
        d_u = _przs_diff_chunked(
            s0, c0_base + jnp.uint64(off), s1, c1_base + jnp.uint64(off), 0, n_u
        ).reshape(n_act, 3, n)
        off += n_u
        if is_rank0:
            u_loc = _prg_raw_chunked(
                s_loc, c_loc_base + jnp.uint64(loc_off), n_u
            ).reshape(n_act, 3, n)
            loc_off += n_u
            u_out = d_u + u_loc
        else:
            u_loc = None
            u_out = d_u
    else:
        u_out = jnp.zeros((0, 3, n), dtype=DATATYPE)
        u_loc = None

    lay_t = (
        tele_kernels.resolve_tele_layout(rs_i, max_chunks=0)
        if rs_i > 0
        else None
    )
    if rs_i > 0 and is_rank0:
        u_t = _prg_raw_chunked(s_loc, c_loc_base + jnp.uint64(loc_off), n)
        loc_off += n
        n_ut = lay_t.n_u_words
        u_tele_words = (
            _prg_raw_chunked(
                s_loc, c_loc_base + jnp.uint64(loc_off), n_ut * n
            ).reshape(n_ut, n)
            if n_ut > 0
            else jnp.zeros((0, n), dtype=DATATYPE)
        )
        loc_off += n_ut * n
    else:
        u_t = None
        u_tele_words = None

    rho_b_list = []
    bb_list = []
    for idx, (j_k, lay_b) in enumerate(zip(act_j, lays_b, strict=True)):
        packed_n = sum_kernels.rho_packed_len(lay_b, n)
        n_rho_b = lay_b.rho_words * packed_n
        u0_rho = _prg_raw_chunked(
            s0, c0_base + jnp.uint64(off), n_rho_b
        ).reshape(1, lay_b.rho_words, packed_n)
        u1_rho = _prg_raw_chunked(
            s1, c1_base + jnp.uint64(off), n_rho_b
        ).reshape(1, lay_b.rho_words, packed_n)
        off += n_rho_b
        slot_masks = jnp.asarray(
            [(1 << lk) - 1 for lk in lay_b.l_ks], dtype=jnp.uint64
        )[None, :, None]
        rho_slots_diff = (
            sum_kernels.unpack_rho_jax(u0_rho, lay_b, n=n)
            - sum_kernels.unpack_rho_jax(u1_rho, lay_b, n=n)
        ) & slot_masks
        width_b = lay_b.cdf_words + k_lut_b * lay_b.lut_words + 3
        if is_rank0:
            rho_loc_raw = _prg_raw_chunked(
                s_loc, c_loc_base + jnp.uint64(loc_off), n_rho_b
            ).reshape(1, lay_b.rho_words, packed_n)
            loc_off += n_rho_b
            rho_slots_loc = sum_kernels.unpack_rho_jax(rho_loc_raw, lay_b, n=n)
            rho_b = sum_kernels.pack_rho_jax(
                (rho_slots_diff + rho_slots_loc) & slot_masks, lay_b
            )

            def _borrow_parts(
                row0,
                rows,
                _idx=idx,
                _jk=j_k,
                _lay=lay_b,
                _rho_sl=rho_slots_loc,
            ):
                ru_s = jax.lax.dynamic_slice_in_dim(r_u, row0, rows)
                ul_s = jax.lax.dynamic_slice_in_dim(
                    u_loc[_idx], row0, rows, axis=-1
                )
                rs_s = jax.lax.dynamic_slice_in_dim(
                    _rho_sl, row0, rows, axis=-1
                )
                up = ul_s[0]
                uq = ul_s[1]
                ur = ul_s[2]
                if rs_i > 0:
                    ut_s = jax.lax.dynamic_slice_in_dim(u_t, row0, rows)
                    r_mid = jax.lax.bitcast_convert_type(
                        (ru_s & jnp.uint64((1 << _jk) - 1)) >> jnp.uint64(rs_i),
                        DATATYPE,
                    )
                    r_eff = r_mid + ut_s
                else:
                    r_eff = jax.lax.bitcast_convert_type(
                        ru_s & jnp.uint64((1 << _jk) - 1), DATATYPE
                    )
                plane0_b = sum_kernels._build_plane0_words(ru_s, _lay)
                v = uq - ur * r_eff
                u_pr = up * r_eff
                t0, t1, t2, t3 = [], [], [], []
                for kb, (lk, theta_k) in enumerate(
                    zip(_lay.l_ks, _lay.theta_ks, strict=True)
                ):
                    t0.append(
                        sum_kernels._build_lut_rows(
                            rs_s[0, kb], lk, theta_k, False
                        )
                    )
                    t1.append(
                        sum_kernels._build_lut_rows(
                            rs_s[0, kb], lk, theta_k, False, scale=r_eff
                        )
                    )
                    t2.append(
                        sum_kernels._build_lut_rows(
                            rs_s[0, kb], lk, theta_k, False, scale=v
                        )
                    )
                    if rs_i > 0:
                        t3.append(
                            sum_kernels._build_lut_rows(
                                rs_s[0, kb], lk, theta_k, False, scale=ur
                            )
                        )
                arith_b_loc = jnp.concatenate(
                    t0
                    + t1
                    + t2
                    + t3
                    + [r_eff[None, :], v[None, :], u_pr[None, :]],
                    axis=0,
                )
                return plane0_b, arith_b_loc

        else:
            rho_b = sum_kernels.pack_rho_jax(rho_slots_diff, lay_b)
            _borrow_parts = None
        rho_b_list.append(rho_b)

        bb_list.append(
            _przs_sum_block_chunked(
                s0,
                c0_base,
                s1,
                c1_base,
                off,
                n,
                width_b,
                lay_b,
                _borrow_parts,
            )
        )
        off += width_b * n

    cmp_rho_out = None
    cmp_blk_out = None
    if lay_cmp is not None:
        packed_nc = sum_kernels.rho_packed_len(lay_cmp, n)
        n_rho_c = k_cmp * lay_cmp.rho_words * packed_nc
        width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
        u0_rc = _prg_raw_chunked(
            s0, c0_base + jnp.uint64(off), n_rho_c
        ).reshape(k_cmp, lay_cmp.rho_words, packed_nc)
        u1_rc = _prg_raw_chunked(
            s1, c1_base + jnp.uint64(off), n_rho_c
        ).reshape(k_cmp, lay_cmp.rho_words, packed_nc)
        off += n_rho_c
        slot_masks_c = jnp.asarray(
            [(1 << lk) - 1 for lk in lay_cmp.l_ks], dtype=jnp.uint64
        )[None, :, None]
        rho_slots_c_diff = (
            sum_kernels.unpack_rho_jax(u0_rc, lay_cmp, n=n)
            - sum_kernels.unpack_rho_jax(u1_rc, lay_cmp, n=n)
        ) & slot_masks_c
        if is_rank0:
            rc_loc = _prg_raw_chunked(
                s_loc, c_loc_base + jnp.uint64(loc_off), n_rho_c
            ).reshape(k_cmp, lay_cmp.rho_words, packed_nc)
            rho_slots_c_loc = sum_kernels.unpack_rho_jax(rc_loc, lay_cmp, n=n)
            cmp_rho_out = sum_kernels.pack_rho_jax(
                (rho_slots_c_diff + rho_slots_c_loc) & slot_masks_c, lay_cmp
            )

            def _cmp_parts(row0, rows):
                return sum_kernels.dealer_material_parts_from_slots(
                    jax.lax.dynamic_slice_in_dim(r_loc, row0, rows),
                    jax.lax.dynamic_slice_in_dim(
                        rho_slots_c_loc, row0, rows, axis=-1
                    ),
                    lay_cmp,
                    cmp_mode,
                )

        else:
            cmp_rho_out = sum_kernels.pack_rho_jax(rho_slots_c_diff, lay_cmp)
            _cmp_parts = None

        cmp_blk_out = _przs_sum_block_chunked(
            s0,
            c0_base,
            s1,
            c1_base,
            off,
            n,
            width_c,
            lay_cmp,
            _cmp_parts,
        )
        off += width_c * n

    res = (
        r_out,
        e_out,
        u_out,
        tuple(rho_b_list),
        tuple(bb_list),
        cmp_rho_out,
        cmp_blk_out,
    )
    if rs_i > 0:
        if is_rank0:

            def _tele_parts(row0, rows):
                r_s = jax.lax.dynamic_slice_in_dim(r_loc, row0, rows)
                ut_s = jax.lax.dynamic_slice_in_dim(u_t, row0, rows)
                uw_s = jax.lax.dynamic_slice_in_dim(
                    u_tele_words, row0, rows, axis=-1
                )
                blk_t = tele_kernels.dealer_material(r_s, uw_s, lay_t)
                ru_s = jax.lax.bitcast_convert_type(r_s, jnp.uint64)
                r_hi_s = jax.lax.bitcast_convert_type(
                    ru_s >> jnp.uint64(rs_i), DATATYPE
                )
                t0 = blk_t[0] - r_hi_s - ut_s
                return jnp.concatenate([t0[None, :], blk_t[2:]], axis=0)

        else:
            _tele_parts = None

        tele_out = _przs_block_chunked(
            s0,
            c0_base,
            s1,
            c1_base,
            off,
            n,
            rs_i + 1,
            0,
            _tele_parts,
        )
        return (*res, tele_out)
    return res


@prng_jit(
    static_argnames=(
        "n",
        "lut_size",
        "j_bits",
        "cmp_nbits",
        "k_cmp",
        "s_in",
        "with_x_mask",
        "chunk_bits",
        "is_rank0",
    )
)
def _sim_step_y0_gate_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    lut_size,
    j_bits,
    cmp_nbits,
    k_cmp,
    s_in,
    with_x_mask,
    chunk_bits,
    is_rank0,
):
    """Fused PRZS 2-round step_prob Y0 gate correlated randomness kernel."""
    from prix.step import sum_kernels

    n_i = int(n)
    s_sz = int(lut_size)
    j_i = int(j_bits)
    c_nb = int(cmp_nbits)
    k_c = int(k_cmp)
    s_in_i = int(s_in)
    wx = bool(with_x_mask)
    cb = int(chunk_bits)
    n_u = 3 if wx else 2
    n_sc = 7 if wx else 5
    base_words = 9 if wx else 7
    lay_cmp = sum_kernels.resolve_sum_layout_custom(
        c_nb,
        "ltz",
        k_masks=k_c,
        k_lut=3 * k_c,
        base_words=base_words,
        chunk_bits=cb,
    )
    width_c = lay_cmp.cdf_words + n_sc + 3 * k_c * lay_cmp.lut_words
    packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)
    n_rho = k_c * lay_cmp.rho_words * packed_n

    if n_i == 0:
        r_z = jnp.zeros((0,), dtype=DATATYPE)
        e_z = jnp.zeros((0, s_sz), dtype=DATATYPE)
        u_z = jnp.zeros((n_u, 0), dtype=DATATYPE)
        rho_z = jnp.zeros((k_c, lay_cmp.rho_words, 0), dtype=DATATYPE)
        blk_z = jnp.zeros((width_c, 0), dtype=DATATYPE)
        return (
            r_z,
            e_z,
            u_z,
            rho_z,
            blk_z,
            (r_z if s_in_i > 0 else None),
            (r_z if s_in_i > 0 else None),
        )

    c0_b = _offset_jax(c0)
    c1_b = _offset_jax(c1)
    cl_b = _offset_jax(c_loc)

    # Stream layout (shared):
    # [r (n), E (n*S), u_mask (n_u*n), cmp_rho (n_rho), cmp_blk (width_c*n),
    #  extra (2*n if s_in > 0)]
    d_r = _przs_diff_chunked(s0, c0_b, s1, c1_b, 0, n_i)
    e_off = n_i
    u_off = e_off + n_i * s_sz
    rho_off = u_off + n_u * n_i
    blk_off = rho_off + n_rho
    extra_off = blk_off + width_c * n_i

    if is_rank0:
        r_loc_raw = _prg_raw_chunked(s_loc, cl_b, n_i)
        r_u = jax.lax.bitcast_convert_type(r_loc_raw, jnp.uint64)
        if s_in_i > 0:
            r_u = r_u & jnp.uint64((1 << (62 - s_in_i)) - 1)
        r_loc = jax.lax.bitcast_convert_type(r_u, DATATYPE)
        r_out = d_r + r_loc
        u_loc = _prg_raw_chunked(
            s_loc, cl_b + jnp.uint64(n_i), n_u * n_i
        ).reshape(n_u, n_i)
        rho_loc_raw = _prg_raw_chunked(
            s_loc, cl_b + jnp.uint64(n_i + n_u * n_i), n_rho
        ).reshape(k_c, lay_cmp.rho_words, packed_n)
    else:
        r_u = None
        r_loc = None
        r_out = d_r
        u_loc = None

    d_e = _przs_diff_chunked(
        s0,
        c0_b + jnp.uint64(e_off),
        s1,
        c1_b + jnp.uint64(e_off),
        0,
        n_i * s_sz,
    ).reshape(n_i, s_sz)
    if is_rank0:
        r_hi = (r_u >> jnp.uint64(j_i)) if j_i < 64 else jnp.zeros_like(r_u)
        if (s_sz & (s_sz - 1)) == 0:
            rc = ((jnp.uint64(0) - r_hi) & jnp.uint64(s_sz - 1)).astype(
                jnp.int32
            )
        else:
            rem = r_hi % jnp.uint64(s_sz)
            rc = jnp.where(
                rem == jnp.uint64(0),
                jnp.uint64(0),
                jnp.uint64(s_sz) - rem,
            ).astype(jnp.int32)
        if s_sz <= 128:
            lut_arange = jnp.arange(s_sz, dtype=jnp.int32)[None, :]
            e_out = d_e + (lut_arange == rc[:, None]).astype(DATATYPE)
        else:
            e_out = d_e.at[jnp.arange(n_i), rc].add(jnp.int64(1))
    else:
        e_out = d_e

    d_u = _przs_diff_chunked(
        s0,
        c0_b + jnp.uint64(u_off),
        s1,
        c1_b + jnp.uint64(u_off),
        0,
        n_u * n_i,
    ).reshape(n_u, n_i)
    u_out = (d_u + u_loc) if is_rank0 else d_u

    u0_rc = _prg_raw_chunked(s0, c0_b + jnp.uint64(rho_off), n_rho).reshape(
        k_c, lay_cmp.rho_words, packed_n
    )
    u1_rc = _prg_raw_chunked(s1, c1_b + jnp.uint64(rho_off), n_rho).reshape(
        k_c, lay_cmp.rho_words, packed_n
    )
    slot_masks = jnp.asarray(
        [(1 << lk) - 1 for lk in lay_cmp.l_ks], dtype=jnp.uint64
    )[None, :, None]
    rho_diff = (
        sum_kernels.unpack_rho_jax(u0_rc, lay_cmp, n=n_i)
        - sum_kernels.unpack_rho_jax(u1_rc, lay_cmp, n=n_i)
    ) & slot_masks
    if is_rank0:
        rho_slots_loc = sum_kernels.unpack_rho_jax(rho_loc_raw, lay_cmp, n=n_i)
        cmp_rho = sum_kernels.pack_rho_jax(
            (rho_diff + rho_slots_loc) & slot_masks, lay_cmp
        )

        def _y0_parts(row0, rows):
            ru_s = jax.lax.dynamic_slice_in_dim(r_u, row0, rows)
            ul_s = jax.lax.dynamic_slice_in_dim(u_loc, row0, rows, axis=-1)
            rs_s = jax.lax.dynamic_slice_in_dim(
                rho_slots_loc, row0, rows, axis=-1
            )
            plane0 = sum_kernels._build_plane0_words(ru_s, lay_cmp)
            q = ((ru_s >> jnp.uint64(c_nb - 1)) & jnp.uint64(1)).astype(
                DATATYPE
            )
            sign_q = 1 - 2 * q
            r_lo = jax.lax.bitcast_convert_type(
                ru_s & jnp.uint64((1 << j_i) - 1), DATATYPE
            )
            ua = ul_s[0]
            ub = ul_s[1]
            v0 = ua - ub * r_lo
            sc_rows = [q, r_lo, r_lo * q, v0, v0 * q]
            if wx:
                ux = ul_s[2]
                v1 = v0 - ux
                sc_rows.extend([v1, v1 * q])
            a_rows = [row[None, :] for row in sc_rows]
            for t in range(k_c):
                vt = v1 if (wx and t == 1) else v0
                for sc in (sign_q, r_lo * sign_q, vt * sign_q):
                    for kb, (lk, theta_k) in enumerate(
                        zip(lay_cmp.l_ks, lay_cmp.theta_ks, strict=True)
                    ):
                        a_rows.append(
                            sum_kernels._build_lut_rows(
                                rs_s[t, kb], lk, theta_k, False, scale=sc
                            )
                        )
            return plane0, jnp.concatenate(a_rows, axis=0)

    else:
        cmp_rho = sum_kernels.pack_rho_jax(rho_diff, lay_cmp)
        _y0_parts = None

    cmp_blk = _przs_sum_block_chunked(
        s0,
        c0_b,
        s1,
        c1_b,
        blk_off,
        n_i,
        width_c,
        lay_cmp,
        _y0_parts,
    )

    if s_in_i > 0:
        d_ex = _przs_diff_chunked(
            s0,
            c0_b + jnp.uint64(extra_off),
            s1,
            c1_b + jnp.uint64(extra_off),
            0,
            2 * n_i,
        ).reshape(2, n_i)
        if is_rank0:
            ex_loc_off = cl_b + jnp.uint64(n_i + n_u * n_i + n_rho)
            ex_loc = jax.lax.bitcast_convert_type(
                _prg_raw_chunked(s_loc, ex_loc_off, 2 * n_i).reshape(2, n_i),
                jnp.uint64,
            )
            b_wrap_u = ex_loc[0] & jnp.uint64(1)
            r_lo_in_u = ex_loc[1] & jnp.uint64((1 << s_in_i) - 1)
            rmask_u = (
                (b_wrap_u << jnp.uint64(62))
                + (r_u << jnp.uint64(s_in_i))
                + r_lo_in_u
            )
            r_mask_out = d_ex[0] + jax.lax.bitcast_convert_type(
                rmask_u, DATATYPE
            )
            b_wrap_out = d_ex[1] + jax.lax.bitcast_convert_type(
                b_wrap_u, DATATYPE
            )
        else:
            r_mask_out = d_ex[0]
            b_wrap_out = d_ex[1]
    else:
        r_mask_out = None
        b_wrap_out = None

    return r_out, e_out, u_out, cmp_rho, cmp_blk, r_mask_out, b_wrap_out


@prng_jit(
    static_argnames=(
        "n",
        "lut_size",
        "j_depths",
        "d_shifts",
        "w_los",
        "cmp_nbits",
        "k_cmp",
        "saturate",
        "s_in",
        "chunk_bits",
        "is_rank0",
    )
)
def _sim_step_y0_multi_gate_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    lut_size,
    j_depths,
    d_shifts,
    w_los,
    cmp_nbits,
    k_cmp,
    saturate,
    s_in,
    chunk_bits,
    is_rank0,
):
    """Fused PRZS multi-window 2-round step_prob Y0 gate correlation kernel."""
    from prix.step import sum_kernels

    n_i = int(n)
    s_sz = int(lut_size)
    jd_t = tuple(int(j) for j in j_depths)
    ds_t = tuple(int(d) for d in d_shifts)
    wl_t = tuple(int(w) for w in w_los)
    k_wins = len(jd_t)
    c_nb = int(cmp_nbits)
    k_c = int(k_cmp)
    sat = bool(saturate)
    s_in_i = int(s_in)
    cb = int(chunk_bits)
    n_lut_blocks = 4 * (k_wins - 1) + (6 if sat else 0)
    n_sc = 1 + 2 * k_wins + 2 * k_c + (0 if sat else 1)
    base_words = 2 + n_sc
    lay_cmp = sum_kernels.resolve_sum_layout_custom(
        c_nb,
        "ltz",
        k_masks=k_c,
        k_lut=n_lut_blocks,
        base_words=base_words,
        chunk_bits=cb,
    )
    width_c = lay_cmp.cdf_words + n_sc + n_lut_blocks * lay_cmp.lut_words
    packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)
    n_rho = k_c * lay_cmp.rho_words * packed_n

    if n_i == 0:
        r_z = jnp.zeros((0,), dtype=DATATYPE)
        return (
            (None if s_in_i > 0 else r_z),
            jnp.zeros((k_wins, 0, s_sz), dtype=DATATYPE),
            jnp.zeros((k_wins, 2, 0), dtype=DATATYPE),
            jnp.zeros((k_c, lay_cmp.rho_words, 0), dtype=DATATYPE),
            jnp.zeros((width_c, 0), dtype=DATATYPE),
            (r_z if s_in_i > 0 else None),
        )

    c0_b = _offset_jax(c0)
    c1_b = _offset_jax(c1)
    cl_b = _offset_jax(c_loc)

    # Shared PRZS stream layout:
    # [r/r_mask (n), e_all (K*n*S), u_mask (2*K*n), cmp_rho (n_rho),
    #  cmp_blk (width_c*n)]
    d_r = _przs_diff_chunked(s0, c0_b, s1, c1_b, 0, n_i)
    e_off = n_i
    u_off = e_off + k_wins * n_i * s_sz
    rho_off = u_off + 2 * k_wins * n_i
    blk_off = rho_off + n_rho

    if is_rank0:
        n_r_loc = 2 * n_i if s_in_i > 0 else n_i
        r_loc_raw = jax.lax.bitcast_convert_type(
            _prg_raw_chunked(s_loc, cl_b, n_r_loc), jnp.uint64
        )
        if s_in_i > 0:
            r_u = r_loc_raw[:n_i] & jnp.uint64((1 << (62 - s_in_i)) - 1)
            r_lo_in = r_loc_raw[n_i:] & jnp.uint64((1 << s_in_i) - 1)
            r_mask_loc = jax.lax.bitcast_convert_type(
                (r_u << jnp.uint64(s_in_i)) + r_lo_in, DATATYPE
            )
            r_mask_out = d_r + r_mask_loc
            r_out = None
        else:
            r_u = r_loc_raw
            r_out = d_r + jax.lax.bitcast_convert_type(r_u, DATATYPE)
            r_mask_out = None
        u_loc = _prg_raw_chunked(
            s_loc, cl_b + jnp.uint64(n_r_loc), 2 * k_wins * n_i
        ).reshape(k_wins, 2, n_i)
        rho_loc_raw = _prg_raw_chunked(
            s_loc,
            cl_b + jnp.uint64(n_r_loc + 2 * k_wins * n_i),
            n_rho,
        ).reshape(k_c, lay_cmp.rho_words, packed_n)
    else:
        r_u = None
        r_out = None if s_in_i > 0 else d_r
        r_mask_out = d_r if s_in_i > 0 else None
        u_loc = None
        rho_loc_raw = None

    d_e = _przs_diff_chunked(
        s0,
        c0_b + jnp.uint64(e_off),
        s1,
        c1_b + jnp.uint64(e_off),
        0,
        k_wins * n_i * s_sz,
    ).reshape(k_wins, n_i, s_sz)
    if is_rank0:
        lut_arange = jnp.arange(s_sz, dtype=jnp.int32)[None, :]
        ar_n = None if s_sz <= 128 else jnp.arange(n_i)
        e_wins = []
        for k in range(k_wins):
            j_k = int(jd_t[k])
            r_hi_k = (
                (r_u >> jnp.uint64(j_k)) if j_k < 64 else jnp.zeros_like(r_u)
            )
            if (s_sz & (s_sz - 1)) == 0:
                rc_k = ((jnp.uint64(0) - r_hi_k) & jnp.uint64(s_sz - 1)).astype(
                    jnp.int32
                )
            else:
                rem_k = r_hi_k % jnp.uint64(s_sz)
                rc_k = jnp.where(
                    rem_k == jnp.uint64(0),
                    jnp.uint64(0),
                    jnp.uint64(s_sz) - rem_k,
                ).astype(jnp.int32)
            if s_sz <= 128:
                e_wins.append(
                    d_e[k] + (lut_arange == rc_k[:, None]).astype(DATATYPE)
                )
            else:
                e_wins.append(d_e[k].at[ar_n, rc_k].add(jnp.int64(1)))
        e_out = jnp.stack(e_wins, axis=0)
    else:
        e_out = d_e

    d_u = _przs_diff_chunked(
        s0,
        c0_b + jnp.uint64(u_off),
        s1,
        c1_b + jnp.uint64(u_off),
        0,
        2 * k_wins * n_i,
    ).reshape(k_wins, 2, n_i)
    u_out = (d_u + u_loc) if is_rank0 else d_u

    u0_rc = _prg_raw_chunked(s0, c0_b + jnp.uint64(rho_off), n_rho).reshape(
        k_c, lay_cmp.rho_words, packed_n
    )
    u1_rc = _prg_raw_chunked(s1, c1_b + jnp.uint64(rho_off), n_rho).reshape(
        k_c, lay_cmp.rho_words, packed_n
    )
    slot_masks = jnp.asarray(
        [(1 << lk) - 1 for lk in lay_cmp.l_ks], dtype=jnp.uint64
    )[None, :, None]
    rho_diff = (
        sum_kernels.unpack_rho_jax(u0_rc, lay_cmp, n=n_i)
        - sum_kernels.unpack_rho_jax(u1_rc, lay_cmp, n=n_i)
    ) & slot_masks
    if is_rank0:
        rho_slots_loc = sum_kernels.unpack_rho_jax(rho_loc_raw, lay_cmp, n=n_i)
        cmp_rho = sum_kernels.pack_rho_jax(
            (rho_diff + rho_slots_loc) & slot_masks, lay_cmp
        )

        def _y0m_parts(row0, rows):
            ru_s = jax.lax.dynamic_slice_in_dim(r_u, row0, rows)
            ul_s = jax.lax.dynamic_slice_in_dim(u_loc, row0, rows, axis=-1)
            rs_s = jax.lax.dynamic_slice_in_dim(
                rho_slots_loc, row0, rows, axis=-1
            )
            plane0 = sum_kernels._build_plane0_words(ru_s, lay_cmp)
            q = ((ru_s >> jnp.uint64(c_nb - 1)) & jnp.uint64(1)).astype(
                DATATYPE
            )
            sign_q = 1 - 2 * q
            ua = ul_s[:, 0, :]
            ub = ul_s[:, 1, :]
            r_lo = []
            for k in range(k_wins):
                if wl_t[k] == 0:
                    rl = jnp.zeros((rows,), dtype=DATATYPE)
                else:
                    rl = jax.lax.bitcast_convert_type(
                        (ru_s >> jnp.uint64(ds_t[k]))
                        & jnp.uint64((1 << wl_t[k]) - 1),
                        DATATYPE,
                    )
                r_lo.append(rl)
            u_vals = [ua[k] - ub[k] * r_lo[k] for k in range(k_wins)]
            v_list = [u_vals[t + 1] - u_vals[t] for t in range(k_wins - 1)]
            if sat:
                v_list.extend([u_vals[0], -u_vals[k_wins - 1]])

            sc_rows = [q]
            for rl in r_lo:
                sc_rows.extend([rl, rl * q])
            for vt in v_list:
                sc_rows.extend([vt, vt * q])
            if not sat:
                sc_rows.append(ub[0] * r_lo[0])

            a_rows = [row[None, :] for row in sc_rows]
            lut_scales = []
            for t in range(k_wins - 1):
                lut_scales.append(
                    (
                        sign_q,
                        r_lo[t + 1] * sign_q,
                        r_lo[t] * sign_q,
                        v_list[t] * sign_q,
                    )
                )
            if sat:
                lut_scales.append(
                    (sign_q, r_lo[0] * sign_q, v_list[k_wins - 1] * sign_q)
                )
                lut_scales.append(
                    (sign_q, r_lo[k_wins - 1] * sign_q, v_list[k_wins] * sign_q)
                )
            for t, sc_tuple in enumerate(lut_scales):
                for sc in sc_tuple:
                    for kb, (lk, theta_k) in enumerate(
                        zip(lay_cmp.l_ks, lay_cmp.theta_ks, strict=True)
                    ):
                        a_rows.append(
                            sum_kernels._build_lut_rows(
                                rs_s[t, kb], lk, theta_k, False, scale=sc
                            )
                        )
            return plane0, jnp.concatenate(a_rows, axis=0)

    else:
        cmp_rho = sum_kernels.pack_rho_jax(rho_diff, lay_cmp)
        _y0m_parts = None

    cmp_blk = _przs_sum_block_chunked(
        s0,
        c0_b,
        s1,
        c1_b,
        blk_off,
        n_i,
        width_c,
        lay_cmp,
        _y0m_parts,
    )
    return r_out, e_out, u_out, cmp_rho, cmp_blk, r_mask_out


@prng_jit(static_argnames=("shape", "nbits", "chunk_bits", "is_rank0"))
def _sim_step_radix8_max_jit(
    c_loc, c0, c1, s_loc, s0, s1, shape, nbits, chunk_bits, is_rank0
):
    """Fused PRZS Step-sum F2 radix-8 max correlated randomness kernel."""
    from prix.step import comparisons as step_comparisons
    from prix.step import sum_kernels

    lay = sum_kernels.resolve_sum_f2_layout(nbits, chunk_bits)
    f2_w = sum_kernels.f2_lut_words(lay)
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return (
            jnp.zeros((7,) + shape, dtype=DATATYPE),
            jnp.zeros((1, lay.rho_words, 0), dtype=DATATYPE),
            jnp.zeros((lay.cdf_words, 0), dtype=DATATYPE),
            jnp.zeros((28, f2_w, 0), dtype=DATATYPE),
            jnp.zeros((7, 127, 0), dtype=DATATYPE),
            jnp.zeros((7, 127, 0), dtype=DATATYPE),
        )
    n28 = 28 * n
    packed_28n = sum_kernels.rho_packed_len(lay, n28)
    n_rho = lay.rho_words * packed_28n
    n_cdf = lay.cdf_words * n28
    n_f2 = 28 * f2_w * n
    n_e = 7 * 127 * n

    c0_b = _offset_jax(c0)
    c1_b = _offset_jax(c1)
    cl_b = _offset_jax(c_loc)

    off = 0
    d_r = _przs_diff_chunked(s0, c0_b, s1, c1_b, off, 7 * n).reshape(7, n)
    off += 7 * n
    u0_rho = _prg_raw_chunked(s0, c0_b + jnp.uint64(off), n_rho).reshape(
        1, lay.rho_words, packed_28n
    )
    u1_rho = _prg_raw_chunked(s1, c1_b + jnp.uint64(off), n_rho).reshape(
        1, lay.rho_words, packed_28n
    )
    off += n_rho
    u0_cdf = jax.lax.bitcast_convert_type(
        _prg_raw_chunked(s0, c0_b + jnp.uint64(off), n_cdf).reshape(
            lay.cdf_words, n28
        ),
        jnp.uint64,
    )
    u1_cdf = jax.lax.bitcast_convert_type(
        _prg_raw_chunked(s1, c1_b + jnp.uint64(off), n_cdf).reshape(
            lay.cdf_words, n28
        ),
        jnp.uint64,
    )
    d_cdf = sum_kernels.sub_blocks_mod2l_jax(u0_cdf, u1_cdf, lay)
    off += n_cdf
    u0_f2 = _prg_raw_chunked(s0, c0_b + jnp.uint64(off), n_f2)
    u1_f2 = _prg_raw_chunked(s1, c1_b + jnp.uint64(off), n_f2)
    d_f2 = jax.lax.bitcast_convert_type(
        (u0_f2 ^ u1_f2).reshape(28, f2_w, n), jnp.uint64
    )
    off += n_f2
    off_e = off
    off_re = off_e + n_e

    slot_masks = jnp.asarray(
        [(1 << lk) - 1 for lk in lay.l_ks], dtype=jnp.uint64
    )[None, :, None]
    rho_slots_diff = (
        sum_kernels.unpack_rho_jax(u0_rho, lay, n=n28)
        - sum_kernels.unpack_rho_jax(u1_rho, lay, n=n28)
    ) & slot_masks

    if not is_rank0:
        d_rho = sum_kernels.pack_rho_jax(rho_slots_diff, lay)
        e_wins = [
            _przs_block_chunked(
                s0, c0_b, s1, c1_b, off_e + i * 127 * n, n, 127, 0, None
            )
            for i in range(7)
        ]
        re_wins = [
            _przs_block_chunked(
                s0, c0_b, s1, c1_b, off_re + i * 127 * n, n, 127, 0, None
            )
            for i in range(7)
        ]
        return (
            d_r.reshape((7,) + shape),
            d_rho,
            jax.lax.bitcast_convert_type(d_cdf, DATATYPE),
            jax.lax.bitcast_convert_type(d_f2, DATATYPE),
            jnp.stack(e_wins, axis=0),
            jnp.stack(re_wins, axis=0),
        )

    loc_raw = _prg_raw_chunked(s_loc, cl_b, 7 * n + n_rho + n28)
    r_loc = loc_raw[: 7 * n].reshape(7, n)
    rho_loc = loc_raw[7 * n : 7 * n + n_rho].reshape(
        1, lay.rho_words, packed_28n
    )
    m28_raw = loc_raw[7 * n + n_rho :] & jnp.int64(1)
    m28_loc = jax.lax.bitcast_convert_type(m28_raw, jnp.uint64)

    rho_slots_loc = sum_kernels.unpack_rho_jax(rho_loc, lay, n=n28)
    d_rho = sum_kernels.pack_rho_jax(
        (rho_slots_diff + rho_slots_loc) & slot_masks, lay
    )

    r_segs = [-r_loc[b - 1] for b in range(1, 8)]
    for a in range(1, 8):
        for b in range(a + 1, 8):
            r_segs.append(r_loc[a - 1] - r_loc[b - 1])
    r28 = jnp.concatenate(r_segs, axis=0)
    r28_u = jax.lax.bitcast_convert_type(r28, jnp.uint64)
    plane0 = sum_kernels._build_plane0_words(r28_u, lay)
    d_cdf = sum_kernels.half_add_plane0_blocks_mod2l_jax(d_cdf, plane0, lay)

    f2_full = (
        sum_kernels.dealer_f2_lut_words_from_slots(
            r28_u, m28_loc, rho_slots_loc[0], lay
        )
        .reshape(f2_w, 28, n)
        .swapaxes(0, 1)
    )
    d_f2 = d_f2 ^ f2_full

    priv = step_comparisons._radix8_priv_idx_jit(m28_raw.reshape(28, n))
    idx_127 = jnp.arange(127, dtype=jnp.int32)[:, None]
    e_wins = []
    re_wins = []
    for i in range(7):

        def _val_e(row0, rows, _p=priv[i]):
            ps = jax.lax.dynamic_slice_in_dim(_p, row0, rows).astype(jnp.int32)
            return (idx_127 == ps[None, :]).astype(DATATYPE)

        def _val_re(row0, rows, _p=priv[i], _r=r_loc[i]):
            ps = jax.lax.dynamic_slice_in_dim(_p, row0, rows).astype(jnp.int32)
            rs = jax.lax.dynamic_slice_in_dim(_r, row0, rows)
            return jnp.where(idx_127 == ps[None, :], rs[None, :], jnp.int64(0))

        e_wins.append(
            _przs_block_chunked(
                s0, c0_b, s1, c1_b, off_e + i * 127 * n, n, 127, 0, _val_e
            )
        )
        re_wins.append(
            _przs_block_chunked(
                s0, c0_b, s1, c1_b, off_re + i * 127 * n, n, 127, 0, _val_re
            )
        )

    return (
        (d_r + r_loc).reshape((7,) + shape),
        d_rho,
        jax.lax.bitcast_convert_type(d_cdf, DATATYPE),
        jax.lax.bitcast_convert_type(d_f2, DATATYPE),
        jnp.stack(e_wins, axis=0),
        jnp.stack(re_wins, axis=0),
    )


@prng_jit(
    static_argnames=("shape", "nbits", "chunk_bits", "is_rank0", "prg_id")
)
def _sim_step_radix4_max_ffi_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    shape,
    nbits,
    chunk_bits,
    is_rank0,
    prg_id=0,
):
    """Fused PRG-CTR + 3-round Step radix-4 max correlation XLA FFI kernel."""
    from prix.step import sum_kernels

    n = int(np.prod(shape)) if len(shape) > 0 else 1
    lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
    f2_w = sum_kernels.f2_lut_words(lay)
    if n == 0:
        return (
            jnp.zeros((3,) + shape, dtype=DATATYPE),
            jnp.zeros((1, lay.rho_words, 0), dtype=DATATYPE),
            jnp.zeros((lay.cdf_words, 0), dtype=DATATYPE),
            jnp.zeros((6, f2_w, 0), dtype=DATATYPE),
            jnp.zeros((3, 7, 0), dtype=DATATYPE),
            jnp.zeros((3, 7, 0), dtype=DATATYPE),
        )
    n6 = 6 * n
    packed_6n = sum_kernels.rho_packed_len(lay, n6)
    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay))
    r_flat, rho_out, cdf_out, f2_out, e7_out, re7_out = jax.ffi.ffi_call(
        "prix_step_radix4_sim_prg",
        (
            jax.ShapeDtypeStruct((3, n), DATATYPE),
            jax.ShapeDtypeStruct((1, lay.rho_words, packed_6n), DATATYPE),
            jax.ShapeDtypeStruct((lay.cdf_words, n6), DATATYPE),
            jax.ShapeDtypeStruct((6, f2_w, n), DATATYPE),
            jax.ShapeDtypeStruct((3, 7, n), DATATYPE),
            jax.ShapeDtypeStruct((3, 7, n), DATATYPE),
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
        jnp.int64(int(prg_id)),
        meta,
    )
    return (
        r_flat.reshape((3,) + shape),
        rho_out,
        cdf_out,
        f2_out,
        e7_out,
        re7_out,
    )


@prng_jit(
    static_argnames=(
        "n",
        "lut_size",
        "j_bits",
        "cmp_nbits",
        "k_cmp",
        "s_in",
        "with_x_mask",
        "chunk_bits",
        "is_rank0",
        "prg_id",
    )
)
def _sim_step_y0_gate_ffi_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    lut_size,
    j_bits,
    cmp_nbits,
    k_cmp,
    s_in,
    with_x_mask,
    chunk_bits,
    is_rank0,
    prg_id=0,
):
    """Fused PRG-CTR + Y0 gate correlation XLA FFI kernel on CPU."""
    from prix.step import sum_kernels

    n_i = int(n)
    s_sz = int(lut_size)
    j_i = int(j_bits)
    c_nb = int(cmp_nbits)
    k_c = int(k_cmp)
    s_in_i = int(s_in)
    wx = bool(with_x_mask)
    cb = int(chunk_bits)
    n_u = 3 if wx else 2
    n_sc = 7 if wx else 5
    base_words = 9 if wx else 7
    lay_cmp = sum_kernels.resolve_sum_layout_custom(
        c_nb,
        "ltz",
        k_masks=k_c,
        k_lut=3 * k_c,
        base_words=base_words,
        chunk_bits=cb,
    )
    width_c = lay_cmp.cdf_words + n_sc + 3 * k_c * lay_cmp.lut_words
    packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)
    if n_i == 0:
        r_z = jnp.zeros((0,), dtype=DATATYPE)
        e_z = jnp.zeros((0, s_sz), dtype=DATATYPE)
        u_z = jnp.zeros((n_u, 0), dtype=DATATYPE)
        rho_z = jnp.zeros((k_c, lay_cmp.rho_words, 0), dtype=DATATYPE)
        blk_z = jnp.zeros((width_c, 0), dtype=DATATYPE)
        return (
            r_z,
            e_z,
            u_z,
            rho_z,
            blk_z,
            (r_z if s_in_i > 0 else None),
            (r_z if s_in_i > 0 else None),
        )

    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    flags = jnp.asarray(
        [int(is_rank0), j_i, k_c, s_in_i, int(wx), int(prg_id)], dtype=DATATYPE
    )
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay_cmp))
    base_structs = (
        jax.ShapeDtypeStruct((n_i,), DATATYPE),
        jax.ShapeDtypeStruct((n_i, s_sz), DATATYPE),
        jax.ShapeDtypeStruct((n_u, n_i), DATATYPE),
        jax.ShapeDtypeStruct((k_c, lay_cmp.rho_words, packed_n), DATATYPE),
        jax.ShapeDtypeStruct((width_c, n_i), DATATYPE),
    )
    if s_in_i > 0:
        r_out, e_out, u_out, rho_out, blk_out, rm_out, bw_out = (
            jax.ffi.ffi_call(
                "prix_step_y0_gate_sim_prg_sin",
                base_structs
                + (
                    jax.ShapeDtypeStruct((n_i,), DATATYPE),
                    jax.ShapeDtypeStruct((n_i,), DATATYPE),
                ),
                vmap_method="sequential",
            )(
                k_loc,
                _offset_jax(c_loc),
                k_0,
                _offset_jax(c0),
                k_1,
                _offset_jax(c1),
                flags,
                meta,
            )
        )
        return r_out, e_out, u_out, rho_out, blk_out, rm_out, bw_out

    r_out, e_out, u_out, rho_out, blk_out = jax.ffi.ffi_call(
        "prix_step_y0_gate_sim_prg",
        base_structs,
        vmap_method="sequential",
    )(
        k_loc,
        _offset_jax(c_loc),
        k_0,
        _offset_jax(c0),
        k_1,
        _offset_jax(c1),
        flags,
        meta,
    )
    return r_out, e_out, u_out, rho_out, blk_out, None, None


@prng_jit(
    static_argnames=(
        "n",
        "j_depths",
        "lut_size",
        "cmp_nbits",
        "k_cmp",
        "chunk_bits",
        "is_rank0",
        "prg_id",
    )
)
def _sim_step_bior2r_ffi_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    j_depths,
    lut_size,
    cmp_nbits,
    k_cmp,
    chunk_bits,
    is_rank0,
    prg_id=0,
):
    """Fused PRG-CTR + 2-round Step bior LUT correlation XLA FFI kernel."""
    from prix.step import sum_kernels

    n_i = int(n)
    jd = tuple(int(j) for j in j_depths)
    k_wins = len(jd)
    s_sz = int(lut_size)
    act_j = [j for j in jd if j > 0]
    n_act = len(act_j)
    k_c = int(k_cmp)
    cb = int(chunk_bits)
    prg_i = int(prg_id)
    ctr_target = (
        "prix_chacha12_ctr_u64" if prg_i == 1 else "prix_aes128_ctr_u64"
    )
    lays_b = [
        sum_kernels.resolve_sum_layout_custom(
            j_k, "ars", k_masks=1, k_lut=3, base_words=6, chunk_bits=cb
        )
        for j_k in act_j
    ]
    lay_cmp = (
        sum_kernels.resolve_sum_layout(
            int(cmp_nbits), cb, kind="ltz", mode=f"multi_{k_c}"
        )
        if k_c > 0
        else None
    )
    cmp_mode = f"multi_{k_c}" if k_c > 0 else ""

    if n_i == 0:
        return (
            jnp.zeros((0,), dtype=DATATYPE),
            jnp.zeros((k_wins, 0, s_sz), dtype=DATATYPE),
            jnp.zeros((n_act, 3, 0), dtype=DATATYPE),
            tuple(
                jnp.zeros((1, lb.rho_words, 0), dtype=DATATYPE) for lb in lays_b
            ),
            tuple(
                jnp.zeros(
                    (lb.cdf_words + 3 * lb.lut_words + 3, 0), dtype=DATATYPE
                )
                for lb in lays_b
            ),
            (
                jnp.zeros((k_c, lay_cmp.rho_words, 0), dtype=DATATYPE)
                if lay_cmp is not None
                else None
            ),
            (
                jnp.zeros(
                    (sum_kernels.block_width(lay_cmp, cmp_mode), 0),
                    dtype=DATATYPE,
                )
                if lay_cmp is not None
                else None
            ),
        )

    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    cl_u = jax.lax.bitcast_convert_type(_offset_jax(c_loc), jnp.uint64)
    c0_u = jax.lax.bitcast_convert_type(_offset_jax(c0), jnp.uint64)
    c1_u = jax.lax.bitcast_convert_type(_offset_jax(c1), jnp.uint64)

    def _ctr_u64(key, off_u):
        return jax.lax.bitcast_convert_type(
            jax.ffi.ffi_call(
                ctr_target,
                jax.ShapeDtypeStruct((n_i,), DATATYPE),
                vmap_method="sequential",
            )(key, off_u),
            jnp.uint64,
        )

    def _ctr_u64_len(key, off_u, length: int):
        return jax.lax.bitcast_convert_type(
            jax.ffi.ffi_call(
                ctr_target,
                jax.ShapeDtypeStruct((length,), DATATYPE),
                vmap_method="sequential",
            )(key, off_u),
            jnp.uint64,
        )

    off = 0
    loc_off = 0
    r_diff = _ctr_u64(k_0, c0_u) - _ctr_u64(k_1, c1_u)
    if is_rank0:
        r_diff = r_diff + _ctr_u64(k_loc, cl_u)
    r_out = jax.lax.bitcast_convert_type(r_diff, DATATYPE)
    off += n_i
    loc_off += n_i

    e_wins = []
    for k_idx, j_k in enumerate(jd):
        ek_off = off + k_idx * n_i * s_sz
        ek = jax.ffi.ffi_call(
            "prix_one_hot_shifted_sim_prg",
            jax.ShapeDtypeStruct((n_i, s_sz), DATATYPE),
            vmap_method="sequential",
        )(
            k_loc,
            cl_u,
            k_0,
            c0_u + jnp.uint64(ek_off),
            k_1,
            c1_u + jnp.uint64(ek_off),
            jnp.asarray([int(is_rank0), int(j_k), prg_i], dtype=DATATYPE),
        )
        e_wins.append(ek)
    e_out = jnp.stack(e_wins, axis=0)
    off += k_wins * n_i * s_sz

    if n_act > 0:
        n_u = n_act * 3 * n_i
        u_diff = _ctr_u64_len(k_0, c0_u + jnp.uint64(off), n_u) - _ctr_u64_len(
            k_1, c1_u + jnp.uint64(off), n_u
        )
        if is_rank0:
            u_diff = u_diff + _ctr_u64_len(
                k_loc, cl_u + jnp.uint64(loc_off), n_u
            )
        u_out = jax.lax.bitcast_convert_type(u_diff, DATATYPE).reshape(
            n_act, 3, n_i
        )
        u_loc_base = loc_off
        off += n_u
        loc_off += n_u
    else:
        u_out = jnp.zeros((0, 3, n_i), dtype=DATATYPE)
        u_loc_base = loc_off

    rho_b_list = []
    bb_list = []
    for idx, (j_k, lay_b) in enumerate(zip(act_j, lays_b, strict=True)):
        width_b = lay_b.cdf_words + 3 * lay_b.lut_words + 3
        packed_n = sum_kernels.rho_packed_len(lay_b, n_i)
        n_rho_b = lay_b.rho_words * packed_n
        meta_b = jnp.asarray(sum_kernels._sum_layout_meta_np(lay_b))
        flags_b = jnp.asarray([int(is_rank0), int(j_k), prg_i], dtype=DATATYPE)
        rho_b, bb_b = jax.ffi.ffi_call(
            "prix_step_bior2r_borrow_sim_prg",
            (
                jax.ShapeDtypeStruct((1, lay_b.rho_words, packed_n), DATATYPE),
                jax.ShapeDtypeStruct((width_b, n_i), DATATYPE),
            ),
            vmap_method="sequential",
        )(
            k_loc,
            cl_u,
            cl_u + jnp.uint64(u_loc_base + idx * 3 * n_i),
            cl_u + jnp.uint64(loc_off),
            k_0,
            c0_u + jnp.uint64(off),
            c0_u + jnp.uint64(off + n_rho_b),
            k_1,
            c1_u + jnp.uint64(off),
            c1_u + jnp.uint64(off + n_rho_b),
            flags_b,
            meta_b,
        )
        rho_b_list.append(rho_b)
        bb_list.append(bb_b)
        off += n_rho_b + width_b * n_i
        loc_off += n_rho_b

    cmp_rho = None
    cmp_blk = None
    if lay_cmp is not None:
        width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
        packed_nc = sum_kernels.rho_packed_len(lay_cmp, n_i)
        n_rho_c = k_c * lay_cmp.rho_words * packed_nc
        meta_c = jnp.asarray(sum_kernels._sum_layout_meta_np(lay_cmp))
        flags_c = jnp.asarray([int(is_rank0), k_c, 0, prg_i], dtype=DATATYPE)
        cmp_rho, cmp_blk = jax.ffi.ffi_call(
            "prix_step_sum_split_sim_prg",
            (
                jax.ShapeDtypeStruct(
                    (k_c, lay_cmp.rho_words, packed_nc), DATATYPE
                ),
                jax.ShapeDtypeStruct((width_c, n_i), DATATYPE),
            ),
            vmap_method="sequential",
        )(
            k_loc,
            cl_u,
            cl_u + jnp.uint64(loc_off),
            k_0,
            c0_u + jnp.uint64(off),
            c0_u + jnp.uint64(off + n_rho_c),
            k_1,
            c1_u + jnp.uint64(off),
            c1_u + jnp.uint64(off + n_rho_c),
            flags_c,
            meta_c,
        )

    return (
        r_out,
        e_out,
        u_out,
        tuple(rho_b_list),
        tuple(bb_list),
        cmp_rho,
        cmp_blk,
    )


@prng_jit(
    static_argnames=(
        "n",
        "cmp_nbits",
        "k_thresh",
        "max_chunk_bits",
        "is_rank0",
    )
)
def _sim_step_spline_f2_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    cmp_nbits,
    k_thresh,
    max_chunk_bits,
    is_rank0,
):
    """Fused PRZS 3-round exact F2-Step Spline correlated randomness kernel."""
    from prix.step import spline as step_spline
    from prix.step import sum_kernels

    n_i = int(n)
    c_nb = int(cmp_nbits)
    k_t = int(k_thresh)
    mcb = int(max_chunk_bits)
    lay = step_spline.resolve_step_spline_f2_layout(c_nb, mcb)
    f2_b, f2_w1, per_w, n_f2w = step_spline.f2_spline_lut_packing(lay, k_t)
    packed_n = sum_kernels.rho_packed_len(lay, n_i)
    n_rho = k_t * lay.rho_words * packed_n
    if n_i == 0:
        return (
            jnp.zeros((0,), dtype=DATATYPE),
            jnp.zeros((lay.cdf_words, 0), dtype=DATATYPE),
            jnp.zeros((k_t, lay.rho_words, 0), dtype=DATATYPE),
            jnp.zeros((n_f2w, 0), dtype=DATATYPE),
            jnp.zeros((k_t, 0), dtype=DATATYPE),
            jnp.zeros((k_t, 0), dtype=DATATYPE),
        )

    c0_b = _offset_jax(c0)
    c1_b = _offset_jax(c1)
    cl_b = _offset_jax(c_loc)

    # Stream: [r (n), rho (n_rho), cdf (cdf_w*n), f2 (n_f2w*n), m (k_t*n), rm]
    cdf_off = n_i + n_rho
    f2_off = cdf_off + lay.cdf_words * n_i
    m_off = f2_off + n_f2w * n_i
    rm_off = m_off + k_t * n_i

    r_diff = _przs_diff_chunked(s0, c0_b, s1, c1_b, 0, n_i)
    u0_rc = _prg_raw_chunked(s0, c0_b + jnp.uint64(n_i), n_rho).reshape(
        k_t, lay.rho_words, packed_n
    )
    u1_rc = _prg_raw_chunked(s1, c1_b + jnp.uint64(n_i), n_rho).reshape(
        k_t, lay.rho_words, packed_n
    )
    slot_masks = jnp.asarray(
        [(1 << lk) - 1 for lk in lay.l_ks], dtype=jnp.uint64
    )[None, :, None]
    rho_diff = (
        sum_kernels.unpack_rho_jax(u0_rc, lay, n=n_i)
        - sum_kernels.unpack_rho_jax(u1_rc, lay, n=n_i)
    ) & slot_masks
    d_m = _przs_diff_chunked(
        s0, c0_b + jnp.uint64(m_off), s1, c1_b + jnp.uint64(m_off), 0, k_t * n_i
    ).reshape(k_t, n_i)
    d_rm = _przs_diff_chunked(
        s0,
        c0_b + jnp.uint64(rm_off),
        s1,
        c1_b + jnp.uint64(rm_off),
        0,
        k_t * n_i,
    ).reshape(k_t, n_i)

    if is_rank0:
        r_loc = _prg_raw_chunked(s_loc, cl_b, n_i)
        rho_loc = _prg_raw_chunked(
            s_loc, cl_b + jnp.uint64(n_i), n_rho
        ).reshape(k_t, lay.rho_words, packed_n)
        m_loc = _prg_raw_chunked(
            s_loc, cl_b + jnp.uint64(n_i + n_rho), k_t * n_i
        ).reshape(k_t, n_i) & jnp.int64(1)
        r_u = jax.lax.bitcast_convert_type(r_loc, jnp.uint64)
        rho_slots_loc = sum_kernels.unpack_rho_jax(rho_loc, lay, n=n_i)
        r_sh = r_diff + r_loc
        rho_sh = sum_kernels.pack_rho_jax(
            (rho_diff + rho_slots_loc) & slot_masks, lay
        )
        m_sh = d_m + m_loc
        rm_sh = d_rm - r_loc[None, :] * m_loc

        def _cdf_parts(row0, rows):
            ru_s = jax.lax.dynamic_slice_in_dim(r_u, row0, rows)
            plane0 = sum_kernels._build_plane0_words(ru_s, lay)
            return plane0, jnp.zeros((0, rows), dtype=DATATYPE)

        def _f2_parts(row0, rows):
            ru_s = jax.lax.dynamic_slice_in_dim(r_u, row0, rows)
            ms_s = jax.lax.dynamic_slice_in_dim(m_loc, row0, rows, axis=-1)
            rs_s = jax.lax.dynamic_slice_in_dim(
                rho_slots_loc, row0, rows, axis=-1
            )
            ru_rep = jnp.broadcast_to(ru_s[None, :], (k_t, rows)).reshape(-1)
            ms_u = jax.lax.bitcast_convert_type(ms_s.reshape(-1), jnp.uint64)
            rs_flat = rs_s.swapaxes(0, 1).reshape(len(lay.l_ks), k_t * rows)
            f2_raw = (
                sum_kernels.dealer_f2_lut_words_from_slots(
                    ru_rep, ms_u, rs_flat, lay
                )
                .reshape(f2_w1, k_t, rows)
                .swapaxes(0, 1)
            )
            packed = step_spline.pack_f2_spline_luts_jax(
                f2_raw, f2_b, per_w, n_f2w
            )
            return jax.lax.bitcast_convert_type(packed, DATATYPE)

    else:
        r_sh = r_diff
        rho_sh = sum_kernels.pack_rho_jax(rho_diff, lay)
        m_sh = d_m
        rm_sh = d_rm
        _cdf_parts = None
        _f2_parts = None

    cdf_sh = _przs_sum_block_chunked(
        s0, c0_b, s1, c1_b, cdf_off, n_i, lay.cdf_words, lay, _cdf_parts
    )
    f2_lut_sh = _przs_block_chunked(
        s0, c0_b, s1, c1_b, f2_off, n_i, n_f2w, n_f2w, _f2_parts
    )
    return r_sh, cdf_sh, rho_sh, f2_lut_sh, m_sh, rm_sh


@prng_jit(
    static_argnames=(
        "n",
        "cmp_nbits",
        "shift_idx",
        "k_thresh",
        "s_in",
        "max_chunk_bits",
        "is_rank0",
    )
)
def _sim_step_spline_2r_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    cmp_nbits,
    shift_idx,
    k_thresh,
    s_in,
    max_chunk_bits,
    is_rank0,
):
    """Fused PRZS 2-round prob Ring Step Spline correlated randomness."""
    from prix.step import spline as step_spline
    from prix.step import sum_kernels

    n_i = int(n)
    c_nb = int(cmp_nbits)
    sh_i = int(shift_idx)
    k_t = int(k_thresh)
    s_in_i = int(s_in)
    mcb = int(max_chunk_bits)
    k_scales = 3 if s_in_i > 0 else 2
    lay = step_spline.resolve_step_spline_2r_layout(c_nb, k_t, k_scales, mcb)
    width_c = lay.cdf_words + k_scales + k_t * k_scales * lay.lut_words
    packed_n = sum_kernels.rho_packed_len(lay, n_i)
    n_rho = k_t * lay.rho_words * packed_n
    if n_i == 0:
        z = jnp.zeros((0,), dtype=DATATYPE)
        return (
            z,
            jnp.zeros((k_t, lay.rho_words, 0), dtype=DATATYPE),
            jnp.zeros((width_c, 0), dtype=DATATYPE),
            (z if s_in_i > 0 else None),
            (z if s_in_i > 0 else None),
        )

    c0_b = _offset_jax(c0)
    c1_b = _offset_jax(c1)
    cl_b = _offset_jax(c_loc)

    # Stream: [r (n), rho (n_rho), blk (width_c*n), extra (2*n if s_in > 0)]
    rho_off = n_i
    blk_off = rho_off + n_rho
    extra_off = blk_off + width_c * n_i

    d_r = _przs_diff_chunked(s0, c0_b, s1, c1_b, 0, n_i)
    u0_rc = _prg_raw_chunked(s0, c0_b + jnp.uint64(rho_off), n_rho).reshape(
        k_t, lay.rho_words, packed_n
    )
    u1_rc = _prg_raw_chunked(s1, c1_b + jnp.uint64(rho_off), n_rho).reshape(
        k_t, lay.rho_words, packed_n
    )
    slot_masks = jnp.asarray(
        [(1 << lk) - 1 for lk in lay.l_ks], dtype=jnp.uint64
    )[None, :, None]
    rho_diff = (
        sum_kernels.unpack_rho_jax(u0_rc, lay, n=n_i)
        - sum_kernels.unpack_rho_jax(u1_rc, lay, n=n_i)
    ) & slot_masks

    if is_rank0:
        r_loc_raw = jax.lax.bitcast_convert_type(
            _prg_raw_chunked(s_loc, cl_b, n_i), jnp.uint64
        )
        r_u = (
            r_loc_raw & jnp.uint64((1 << (62 - s_in_i)) - 1)
            if s_in_i > 0
            else r_loc_raw
        )
        r_f = jax.lax.bitcast_convert_type(r_u, DATATYPE)
        r_out = d_r + r_f
        rho_loc = _prg_raw_chunked(
            s_loc, cl_b + jnp.uint64(n_i), n_rho
        ).reshape(k_t, lay.rho_words, packed_n)
        rho_slots_loc = sum_kernels.unpack_rho_jax(rho_loc, lay, n=n_i)
        rho_sh = sum_kernels.pack_rho_jax(
            (rho_diff + rho_slots_loc) & slot_masks, lay
        )
        if s_in_i > 0:
            ex_loc = jax.lax.bitcast_convert_type(
                _prg_raw_chunked(
                    s_loc, cl_b + jnp.uint64(n_i + n_rho), 2 * n_i
                ).reshape(2, n_i),
                jnp.uint64,
            )
            b_wrap_u = ex_loc[0] & jnp.uint64(1)
            r_lo_in_u = ex_loc[1] & jnp.uint64((1 << s_in_i) - 1)
        else:
            b_wrap_u = None
            r_lo_in_u = None

        c_mask_u = jnp.uint64((1 << c_nb) - 1)

        def _sp2r_parts(row0, rows):
            ru_s = jax.lax.dynamic_slice_in_dim(r_u, row0, rows)
            rs_s = jax.lax.dynamic_slice_in_dim(
                rho_slots_loc, row0, rows, axis=-1
            )
            ridx_s = (ru_s >> jnp.uint64(sh_i)) & c_mask_u
            plane0 = sum_kernels._build_plane0_words(ridx_s, lay)
            q = ((ridx_s >> jnp.uint64(c_nb - 1)) & jnp.uint64(1)).astype(
                DATATYPE
            )
            sign_q = 1 - 2 * q
            neg_r = -jax.lax.bitcast_convert_type(ru_s, DATATYPE)
            if s_in_i > 0:
                bw_s = jax.lax.bitcast_convert_type(
                    jax.lax.dynamic_slice_in_dim(b_wrap_u, row0, rows),
                    DATATYPE,
                )
                bw_v = bw_s << jnp.int64(62 - s_in_i)
                sc_list = (jnp.ones_like(q), neg_r, bw_v)
                sc_rows = [q, neg_r * q, bw_v * q]
            else:
                sc_list = (jnp.ones_like(q), neg_r)
                sc_rows = [q, neg_r * q]
            a_rows = [row[None, :] for row in sc_rows]
            sc_effs = tuple(sc * sign_q for sc in sc_list)
            if k_t > 8:

                def _lut_for_t(rs_t):
                    return jnp.concatenate(
                        [
                            sum_kernels._build_lut_rows(
                                rs_t[kb], lk, theta_k, False, scale=sc_eff
                            )
                            for sc_eff in sc_effs
                            for kb, (lk, theta_k) in enumerate(
                                zip(lay.l_ks, lay.theta_ks, strict=True)
                            )
                        ],
                        axis=0,
                    )

                lut_all = jax.vmap(_lut_for_t)(rs_s)
                a_rows.append(
                    lut_all.reshape(k_t * k_scales * lay.lut_words, rows)
                )
            else:
                for t in range(k_t):
                    for sc_eff in sc_effs:
                        for kb, (lk, theta_k) in enumerate(
                            zip(lay.l_ks, lay.theta_ks, strict=True)
                        ):
                            a_rows.append(
                                sum_kernels._build_lut_rows(
                                    rs_s[t, kb],
                                    lk,
                                    theta_k,
                                    False,
                                    scale=sc_eff,
                                )
                            )
            return plane0, jnp.concatenate(a_rows, axis=0)

    else:
        r_out = d_r
        rho_sh = sum_kernels.pack_rho_jax(rho_diff, lay)
        _sp2r_parts = None

    blk_sh = _przs_sum_block_chunked(
        s0, c0_b, s1, c1_b, blk_off, n_i, width_c, lay, _sp2r_parts
    )
    if s_in_i > 0:
        d_ex = _przs_diff_chunked(
            s0,
            c0_b + jnp.uint64(extra_off),
            s1,
            c1_b + jnp.uint64(extra_off),
            0,
            2 * n_i,
        ).reshape(2, n_i)
        if is_rank0:
            rmask_u = (
                (b_wrap_u << jnp.uint64(62))
                + (r_u << jnp.uint64(s_in_i))
                + r_lo_in_u
            )
            r_mask_out = d_ex[0] + jax.lax.bitcast_convert_type(
                rmask_u, DATATYPE
            )
            b_wrap_out = d_ex[1] + jax.lax.bitcast_convert_type(
                b_wrap_u, DATATYPE
            )
        else:
            r_mask_out = d_ex[0]
            b_wrap_out = d_ex[1]
    else:
        r_mask_out = None
        b_wrap_out = None

    return r_out, rho_sh, blk_sh, r_mask_out, b_wrap_out


@prng_jit(
    static_argnames=(
        "n",
        "cmp_nbits",
        "k_thresh",
        "max_chunk_bits",
        "is_rank0",
        "prg_id",
    )
)
def _sim_step_spline_f2_ffi_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    cmp_nbits,
    k_thresh,
    max_chunk_bits,
    is_rank0,
    prg_id=0,
):
    """Fused PRG-CTR + 3r exact F2-Step Spline XLA FFI kernel on CPU."""
    from prix.step import spline as step_spline
    from prix.step import sum_kernels

    n_i = int(n)
    c_nb = int(cmp_nbits)
    k_t = int(k_thresh)
    mcb = int(max_chunk_bits)
    lay = step_spline.resolve_step_spline_f2_layout(c_nb, mcb)
    f2_b, f2_w1, per_w, n_f2w = step_spline.f2_spline_lut_packing(lay, k_t)
    packed_n = sum_kernels.rho_packed_len(lay, n_i)
    if n_i == 0:
        return (
            jnp.zeros((0,), dtype=DATATYPE),
            jnp.zeros((lay.cdf_words, 0), dtype=DATATYPE),
            jnp.zeros((k_t, lay.rho_words, 0), dtype=DATATYPE),
            jnp.zeros((n_f2w, 0), dtype=DATATYPE),
            jnp.zeros((k_t, 0), dtype=DATATYPE),
            jnp.zeros((k_t, 0), dtype=DATATYPE),
        )
    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    flags = jnp.asarray(
        [int(is_rank0), k_t, f2_b, f2_w1, per_w, int(prg_id)], dtype=DATATYPE
    )
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_spline_f2_sim_prg",
        (
            jax.ShapeDtypeStruct((n_i,), DATATYPE),
            jax.ShapeDtypeStruct((lay.cdf_words, n_i), DATATYPE),
            jax.ShapeDtypeStruct((k_t, lay.rho_words, packed_n), DATATYPE),
            jax.ShapeDtypeStruct((n_f2w, n_i), DATATYPE),
            jax.ShapeDtypeStruct((k_t, n_i), DATATYPE),
            jax.ShapeDtypeStruct((k_t, n_i), DATATYPE),
        ),
        vmap_method="sequential",
    )(
        k_loc,
        _offset_jax(c_loc),
        k_0,
        _offset_jax(c0),
        k_1,
        _offset_jax(c1),
        flags,
        meta,
    )


@prng_jit(
    static_argnames=(
        "n",
        "cmp_nbits",
        "shift_idx",
        "k_thresh",
        "s_in",
        "max_chunk_bits",
        "is_rank0",
        "prg_id",
    )
)
def _sim_step_spline_2r_ffi_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    n,
    cmp_nbits,
    shift_idx,
    k_thresh,
    s_in,
    max_chunk_bits,
    is_rank0,
    prg_id=0,
):
    """Fused PRG-CTR + 2r prob Ring Step Spline XLA FFI kernel on CPU."""
    from prix.step import spline as step_spline
    from prix.step import sum_kernels

    n_i = int(n)
    c_nb = int(cmp_nbits)
    sh_i = int(shift_idx)
    k_t = int(k_thresh)
    s_in_i = int(s_in)
    mcb = int(max_chunk_bits)
    k_scales = 3 if s_in_i > 0 else 2
    lay = step_spline.resolve_step_spline_2r_layout(c_nb, k_t, k_scales, mcb)
    width_c = lay.cdf_words + k_scales + k_t * k_scales * lay.lut_words
    packed_n = sum_kernels.rho_packed_len(lay, n_i)
    if n_i == 0:
        z = jnp.zeros((0,), dtype=DATATYPE)
        return (
            z,
            jnp.zeros((k_t, lay.rho_words, 0), dtype=DATATYPE),
            jnp.zeros((width_c, 0), dtype=DATATYPE),
            (z if s_in_i > 0 else None),
            (z if s_in_i > 0 else None),
        )
    k_loc = jnp.stack(_key_jax(s_loc))
    k_0 = jnp.stack(_key_jax(s0))
    k_1 = jnp.stack(_key_jax(s1))
    flags = jnp.asarray(
        [int(is_rank0), sh_i, k_t, s_in_i, int(prg_id)], dtype=DATATYPE
    )
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay))
    base_structs = (
        jax.ShapeDtypeStruct((n_i,), DATATYPE),
        jax.ShapeDtypeStruct((k_t, lay.rho_words, packed_n), DATATYPE),
        jax.ShapeDtypeStruct((width_c, n_i), DATATYPE),
    )
    if s_in_i > 0:
        r_out, rho_sh, blk_sh, rm_out, bw_out = jax.ffi.ffi_call(
            "prix_step_spline_2r_sim_prg_sin",
            base_structs
            + (
                jax.ShapeDtypeStruct((n_i,), DATATYPE),
                jax.ShapeDtypeStruct((n_i,), DATATYPE),
            ),
            vmap_method="sequential",
        )(
            k_loc,
            _offset_jax(c_loc),
            k_0,
            _offset_jax(c0),
            k_1,
            _offset_jax(c1),
            flags,
            meta,
        )
        return r_out, rho_sh, blk_sh, rm_out, bw_out

    r_out, rho_sh, blk_sh = jax.ffi.ffi_call(
        "prix_step_spline_2r_sim_prg",
        base_structs,
        vmap_method="sequential",
    )(
        k_loc,
        _offset_jax(c_loc),
        k_0,
        _offset_jax(c0),
        k_1,
        _offset_jax(c1),
        flags,
        meta,
    )
    return r_out, rho_sh, blk_sh, None, None

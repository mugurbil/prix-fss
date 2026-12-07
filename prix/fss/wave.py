#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Grotto segment parities and Wave (PoPETs 2025) Haar / bior(5,3) LUTs."""

import os

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.diagnostics import ringprobe
from prix.encoder import to_jax
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_grotto_parities_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block_split
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _dpf_expand_full_tree_soa_xla
from prix.fss.primitives import _fss_eval_lanes
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _metal_chacha_grotto_parities_jax
from prix.fss.primitives import _pad_dpf_cw
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems
from prix.fss.truncation import dcf_eval_arith_jit
from prix.ring import _int8_digits
from prix.ring import _use_int8_matmul

_MAX_DPF_BITS = 64


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def _grotto_segment_parities_aes_jit(
    x_J: jnp.ndarray,
    z_lo: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    return _aes128_grotto_parities_jax(
        x_J, z_lo, s_init, cw_all, party_id, J, j_depth
    )


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _grotto_segment_parities_j0_xla_jit(
    x_J: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    party_id: int,
    J: int,
):
    """Fast path for `j_depth == 0` (SIGMA Haar LUTs, bior_tr): no low loop."""
    one32 = jnp.uint32(1)
    s0_lo = (s_init[0] & _SEED_MASK)[None, :]
    s0_hi = s_init[1][None, :]
    t0_32 = jnp.full(
        (1, x_J.shape[0]),
        jnp.asarray(party_id, dtype=jnp.uint32) & one32,
        dtype=jnp.uint32,
    )
    _, _, q = _dpf_expand_full_tree_soa_xla(
        s0_lo, s0_hi, t0_32, cw_all[:J, 0], cw_all[:J, 1], J
    )
    x_J_lo32, _ = _u64_to_u32_pair(x_J)
    two_J = 1 << J
    idx = (
        jnp.arange(two_J, dtype=jnp.uint32)[:, None]
        + (x_J_lo32[None, :] & jnp.uint32(two_J - 1))
    ) & jnp.uint32(two_J - 1)
    if J > 5:
        return jnp.take_along_axis(
            q.astype(jnp.bool_), idx.astype(jnp.int32), axis=0
        )
    return jnp.take_along_axis(q, idx.astype(jnp.int32), axis=0).astype(
        jnp.uint64
    )


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _grotto_segment_parities_xla_jit(
    x_J: jnp.ndarray,
    z_lo: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_pad: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth_i32: jnp.ndarray,
):
    zero = jnp.uint64(0)
    one32 = jnp.uint32(1)
    zero32 = jnp.uint32(0)
    rounds = _chacha_rounds()

    s0_lo = (s_init[0] & _SEED_MASK)[None, :]
    s0_hi = s_init[1][None, :]
    t0_32 = jnp.full(
        (1, x_J.shape[0]),
        jnp.asarray(party_id, dtype=jnp.uint32) & one32,
        dtype=jnp.uint32,
    )
    s_lo, s_hi, t_top32 = _dpf_expand_full_tree_soa_xla(
        s0_lo, s0_hi, t0_32, cw_pad[:J, 0], cw_pad[:J, 1], J
    )

    jd = jnp.asarray(j_depth_i32, dtype=jnp.int32)
    jd_u = jd.astype(jnp.uint32)
    z_lo32, z_hi32 = _u64_to_u32_pair(z_lo)
    x_J_lo32, _ = _u64_to_u32_pair(x_J)
    beta0 = jnp.zeros_like(t_top32)

    def low_body(k, carry):
        s_lo_k, s_hi_k, t32, beta32 = carry
        t_mask = zero - t32.astype(jnp.uint64)
        shift32 = (jd_u - one32 - k.astype(jnp.uint32)) & jnp.uint32(63)
        z_k32 = _bit_at_u32(z_lo32, z_hi32, shift32)[None, :]
        r_m32 = zero32 - z_k32
        l_m32 = ~r_m32

        w = _chacha_block_split(
            s_lo_k,
            s_hi_k,
            0x50524734,
            rounds,
            barrier=True,
            word_slice=slice(0, 10),
        )
        w_s_lo = (w[0] & l_m32) | (w[4] & r_m32)
        w_s_hi = (w[1] & l_m32) | (w[5] & r_m32)
        w_s2_lo = (w[2] & l_m32) | (w[6] & r_m32)
        w_s2_hi = (w[3] & l_m32) | (w[7] & r_m32)
        w_t = (w[8] & l_m32) | (w[9] & r_m32)

        s_nr_lo = _u64(w_s_lo, w_s_hi) & _SEED_MASK
        s_nr_hi = _u64(w_s2_lo, w_s2_hi)
        t_nr32 = w_t & one32

        cw_lvl = cw_pad[J + k]
        cw_lo = cw_lvl[0][None, :]
        cw_hi = cw_lvl[1][None, :]
        t_cw32 = (cw_lo.astype(jnp.uint32) >> z_k32) & one32

        s_next_lo = s_nr_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
        s_next_hi = s_nr_hi ^ (cw_hi & t_mask)
        t_next32 = t_nr32 ^ (t32 & t_cw32)
        beta_next32 = beta32 ^ ((one32 - z_k32) & (t32 ^ t_next32))
        return s_next_lo, s_next_hi, t_next32, beta_next32

    _, _, _, beta32 = jax.lax.fori_loop(
        jnp.int32(0), jd, low_body, (s_lo, s_hi, t_top32, beta0)
    )
    q = jnp.where(
        jd > jnp.int32(0),
        t_top32 ^ beta32 ^ jnp.roll(beta32, shift=-1, axis=0),
        t_top32,
    )

    two_J = 1 << J
    idx = (
        jnp.arange(two_J, dtype=jnp.uint32)[:, None]
        + (x_J_lo32[None, :] & jnp.uint32(two_J - 1))
    ) & jnp.uint32(two_J - 1)
    if J > 5:
        return jnp.take_along_axis(
            q.astype(jnp.bool_), idx.astype(jnp.int32), axis=0
        )
    return jnp.take_along_axis(q, idx.astype(jnp.int32), axis=0).astype(
        jnp.uint64
    )


def grotto_segment_parities_jit(
    x_J: jnp.ndarray,
    z_lo: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    """Evaluates `(J + j_depth)`-level DPF tree via Grotto segment parities.

    Uses deterministic truncation (`WaveHelloToPrivacy`, Section 3.3 & 5.1):
      1. Full-domain expansion of the top `J` levels to `2^J` nodes
         `(s_tree, t_tree)`.
      2. Prefix-parity evaluation along `z_lo = 2^j - 1 - x_lo` on the bottom
         `j_depth` levels producing `beta[m] = 1{m == r_J} * borrow_J` (in XOR
         sharing).
      3. Borrow-adjusted one-hot parity shares:
           q[m] = t_tree[m] ^ beta[m] ^ beta[(m + 1) mod 2^J]
         shifted cyclically by `x_J` so `p[i] = q[(i + x_J) mod 2^J]` is an
         exact binary share of `1{i == msb_J(a)}`.
    Returns `p` of shape `(2^J, N)` uint64 with values in `{0, 1}`.
    """
    if _use_aes_fss():
        return _grotto_segment_parities_aes_jit(
            x_J, z_lo, s_init, cw_all, int(party_id), int(J), int(j_depth)
        )
    if (
        _use_metal_fss()
        and int(J) <= 24
        and (1 << int(J)) * x_J.size >= metal_min_elems()
    ):
        return _metal_chacha_grotto_parities_jax(
            x_J, z_lo, s_init, cw_all, int(party_id), int(J), int(j_depth)
        )
    if int(j_depth) == 0:
        return _grotto_segment_parities_j0_xla_jit(
            x_J, s_init, cw_all, int(party_id), int(J)
        )
    return _grotto_segment_parities_xla_jit(
        x_J,
        z_lo,
        s_init,
        _pad_dpf_cw(cw_all),
        int(party_id),
        int(J),
        np.int32(j_depth),
    )


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _split_wave_open_jit(x_open: jnp.ndarray, J: int, j_depth_i32: jnp.ndarray):
    x_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
    two_J_mask = jnp.uint64((1 << J) - 1)
    jd_u = jnp.asarray(j_depth_i32, dtype=jnp.uint64)
    sh = jnp.minimum(jd_u, jnp.uint64(63))
    two_j_mask = jnp.where(
        jd_u >= jnp.uint64(64),
        ~jnp.uint64(0),
        (jnp.uint64(1) << sh) - jnp.uint64(1),
    )
    x_J = jnp.where(
        jd_u >= jnp.uint64(64),
        jnp.uint64(0),
        (x_u >> sh) & two_J_mask,
    )
    x_lo = x_u & two_j_mask
    z_lo = two_j_mask - x_lo
    return x_J, x_lo, z_lo


def _i64_binary_matmul(W: jnp.ndarray, p: jnp.ndarray, pid: jnp.ndarray):
    """Exact Z_{2^64} matmul of int64 `W` with 0/1 `p` (J <= 20)."""
    if _use_int8_matmul():
        # Split int64 `W` (..., M, S) into 8 balanced int8 digits in
        # [-128, 127]; since `p` (..., S, N) is binary {0, 1}, one
        # int8 x int8 -> int32 GEMM accumulates sums bounded by
        # 128 * S < 2^31 for all S < 2^24 (exact for J <= 20, zero FP64).
        # Zero-pad S (and N on GPU) to multiples of 4 so cuBLASLt IMMA
        # accepts K = 2^J + 2 (wave_full) and arbitrary N on Ada/Ampere GPUs.
        m_rows = int(W.shape[-2])
        s_dim = int(W.shape[-1])
        n_dim = int(p.shape[-1])
        W_d = jnp.concatenate(_int8_digits(W), axis=-2)
        p_i8 = p.astype(jnp.int8)
        pad_s = (-s_dim) % 4
        if pad_s:
            W_d = jnp.pad(W_d, [(0, 0)] * (W_d.ndim - 1) + [(0, pad_s)])
            p_pad = [(0, 0)] * p_i8.ndim
            p_pad[-2] = (0, pad_s)
            p_i8 = jnp.pad(p_i8, p_pad)
        pad_n = (-n_dim) % 4 if jax.default_backend() == "gpu" else 0
        if pad_n:
            p_i8 = jnp.pad(p_i8, [(0, 0)] * (p_i8.ndim - 1) + [(0, pad_n)])
        batch_dims = tuple(range(W.ndim - 2))
        acc = jax.lax.dot_general(
            W_d,
            p_i8,
            (((W.ndim - 1,), (p.ndim - 2,)), (batch_dims, batch_dims)),
            preferred_element_type=jnp.int32,
        )
        acc = acc.reshape(W.shape[:-2] + (8, m_rows, n_dim + pad_n))
        if pad_n:
            acc = acc[..., :n_dim]
        acc_u = jax.lax.bitcast_convert_type(acc.astype(jnp.int64), jnp.uint64)
        res_u = acc_u[..., 0, :, :]
        for i in range(1, 8):
            res_u = res_u + (acc_u[..., i, :, :] << jnp.uint64(8 * i))
        res = jax.lax.bitcast_convert_type(res_u, DATATYPE)
    else:
        # Split each int64 entry into unsigned 32-bit low and signed 32-bit
        # high limbs: max partial sum <= 2^32 * 2^J <= 2^52 < 2^53 (exact
        # in float64).
        p_f64 = p.astype(jnp.float64)
        W_lo = (W & jnp.int64(0xFFFFFFFF)).astype(jnp.float64)
        W_hi = (W >> jnp.int64(32)).astype(jnp.float64)
        lo = jnp.matmul(W_lo, p_f64).astype(DATATYPE)
        hi = jnp.matmul(W_hi, p_f64).astype(DATATYPE)
        res = lo + (hi << jnp.int64(32))
    return jnp.where(pid == 1, -res, res)


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _haar_r1_tail_jit(
    p: jnp.ndarray,
    lut: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
):
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    if lut.ndim == 2:
        K = int(lut.shape[0])
        W = jnp.stack([jnp.ones_like(lut), lut], axis=1)
        p_k = p.reshape(1 << J, K, -1).transpose(1, 0, 2)
        u_ip = _i64_binary_matmul(W, p_k, pid).transpose(1, 0, 2).reshape(2, -1)
        u_sh, ip_sh = u_ip[0], u_ip[1]
    elif J <= 5:
        p_i64 = p.astype(DATATYPE)
        v = jnp.where(pid == 0, p_i64, -p_i64)
        u_sh = jnp.sum(v, axis=0)
        ip_sh = jnp.sum(v * lut[:, None], axis=0)
    else:
        W = jnp.stack([jnp.ones_like(lut), lut], axis=0)
        u_ip = _i64_binary_matmul(W, p, pid)
        u_sh, ip_sh = u_ip[0], u_ip[1]
    return jnp.stack([u_sh + bvr_sh[0], ip_sh + bvr_sh[1]], axis=0)


def _scan_last_axis(eval_tile, per_elem, n: int, chunk: int, out_rows: int):
    """Scans `eval_tile` over `chunk`-sized tiles of the last axis in XLA."""
    if n <= chunk:
        return eval_tile(*per_elem)
    steps = -(-n // chunk)
    pad = steps * chunk - n

    def _tile_last(arr):
        if pad:
            arr = jnp.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, pad)])
        arr = arr.reshape(arr.shape[:-1] + (steps, chunk))
        return jnp.moveaxis(arr, -2, 0)

    tiles = tuple(_tile_last(a) for a in per_elem)

    def scan_body(_, xs):
        return None, eval_tile(*xs)

    _, out_t = jax.lax.scan(scan_body, None, tiles)
    return jnp.swapaxes(out_t, 0, 1).reshape(out_rows, steps * chunk)[:, :n]


@_fss_jit(static_argnames=("J", "j_depth", "chunk"), eager_aes=False)
def _wave_haar_r1_xla_jit(
    x_open: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    lut: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
    chunk: int,
):
    """Fused XLA Wave/SIGMA Haar LUT Round 1 scanning tiles via `lax.scan`."""
    n = int(x_open.shape[0])
    jd_i32 = np.int32(j_depth)

    def eval_tile(xo, s, cw, b):
        if j_depth == 0:
            x_J, _, _ = _split_wave_open_jit(xo, int(J), np.int32(0))
            p = _grotto_segment_parities_j0_xla_jit(x_J, s, cw, party_id, J)
        else:
            x_J, _, z_lo = _split_wave_open_jit(xo, int(J), jd_i32)
            p = _grotto_segment_parities_xla_jit(
                x_J, z_lo, s, cw, party_id, J, jd_i32
            )
        return _haar_r1_tail_jit(p, lut, b, party_id, J)

    return _scan_last_axis(
        eval_tile, (x_open, s_dpf, cw_dpf, bvr_sh), n, int(chunk), 2
    )


def _wave_haar_r1_jit(
    x_open: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    lut: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    """Evaluates Wave Haar LUT Round 1 via cached Grotto parities."""
    x_J, _, z_lo = _split_wave_open_jit(x_open, int(J), np.int32(j_depth))
    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, int(party_id), int(J), int(j_depth)
    )
    return _haar_r1_tail_jit(p, lut, bvr_sh, int(party_id), int(J))


@_fss_jit(eager_aes=False)
def _wave_haar_r2_jit(
    hat_both: jnp.ndarray, bvr_sh: jnp.ndarray, is_rank0: bool
):
    uu, ii = hat_both[0], hat_both[1]
    U_sh, IP_sh, C_sh = bvr_sh[0], bvr_sh[1], bvr_sh[2]
    return (
        uu * (jnp.where(is_rank0, ii, jnp.int64(0)) - IP_sh) - ii * U_sh + C_sh
    )


def _lut_chunk(size):
    """Returns elements per full-domain LUT kernel call.

    Evaluating a 2^J-entry table expands a (2^J, n) DPF domain plus multiple
    same-sized temporaries inside `grotto_segment_parities_jit`, so large n
    is processed in chunks (default budget 256 MiB on CPU/GPU; TPU caps
    `size * chunk <= _fss_eval_lanes()` so live ChaCha state fits in VMEM;
    `PRIX_LUT_MEM_MB` or `PRIX_LUT_CHUNK` override it).
    """
    v = os.environ.get("PRIX_LUT_CHUNK")
    if v:
        return max(1, int(v))
    mem_env = os.environ.get("PRIX_LUT_MEM_MB")
    if mem_env is None and jax.default_backend() == "tpu":
        return max(32, _fss_eval_lanes() // max(int(size), 1))
    budget = int(float(mem_env or "256") * (1 << 20))
    return max(256, budget // (128 * int(size)))


def _map_chunks(fn, n, chunk, per_elem, **static):
    """Applies fn(*per_elem, **static) over chunks of the last axis."""
    if n <= chunk or any(int(a.shape[-1]) != n for a in per_elem):
        return fn(*per_elem, **static)
    outs = []
    for i in range(0, n, chunk):
        sl = [a[..., i : i + chunk] for a in per_elem]
        rem = int(sl[0].shape[-1])
        if rem < chunk:
            pad_len = chunk - rem
            sl = [
                jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad_len)]) for a in sl
            ]
            outs.append(fn(*sl, **static)[..., :rem])
        else:
            outs.append(fn(*sl, **static))
    return jnp.concatenate(outs, axis=-1)


def _bior_coeffs(t0, t1, j_depth: int, s: int, base_j: int = None):
    """Returns `(c0, c1)` at output scale 2^(f + s) from a 2^(f + j) table.

    `c0 = t0 / 2^(j - s)` and `c1 = (t1 - t0) / 2^(2j - s)`, so that
    `c1 * x_lsb + c0` (with `x_lsb` in [0, 2^j)) is at scale 2^(f + s).
    `s = j` is exact for c0 (PriX's default); `s = 0` is Wave's Figure 6
    scaling `A_c0 = 2^(f - j/2) a_J`, `A_c1 = 2^(f - 3j/2) (a_J << 1 - a_J)`.
    `base_j` allows knot spacing 2^j while table values are scaled to
    2^(f + base_j).
    """
    bj = int(j_depth) if base_j is None else int(base_j)
    if s == bj:
        c0 = t0
    elif bj > s:
        sh0 = bj - s
        c0 = (t0 + jnp.int64(1 << (sh0 - 1))) >> jnp.int64(sh0)
    else:
        c0 = t0 << jnp.int64(s - bj)
    if int(j_depth) == 0:
        c1 = jnp.zeros_like(c0)
    else:
        sh1 = bj + int(j_depth) - s
        if sh1 > 0:
            c1 = (t1 - t0 + jnp.int64(1 << (sh1 - 1))) >> jnp.int64(sh1)
        elif sh1 == 0:
            c1 = t1 - t0
        else:
            c1 = (t1 - t0) << jnp.int64(-sh1)
    return c0, c1


def _bior_scale_params(j_depth: int, s: int, base_j: int = None):
    """Returns integer shift parameters for biorthogonal tail kernels."""
    bj = int(j_depth) if base_j is None else int(base_j)
    jd_i = int(j_depth)
    s_i = int(s)
    sh0 = np.int64(bj - s_i)
    sh1 = np.int64(0 if jd_i == 0 else bj + jd_i - s_i)
    zero_c1 = np.bool_(jd_i == 0)
    return sh0, sh1, zero_c1


def _shift_round_i64(x: jnp.ndarray, sh: jnp.ndarray) -> jnp.ndarray:
    """Exact integer shift-and-round by traced signed shift `sh` (zero FP64)."""
    sh_i = jnp.asarray(sh, dtype=DATATYPE)
    rsh = jnp.clip(sh_i, 0, 62)
    lsh = jnp.clip(-sh_i, 0, 62)
    half = jnp.int64(1) << jnp.clip(sh_i - jnp.int64(1), 0, 62)
    pos = (x + half) >> rsh
    neg = x << lsh
    return jnp.where(sh_i > 0, pos, jnp.where(sh_i < 0, neg, x))


def _bior_matmul_from_coeffs(p, c0, c1, party_id: int, J: int):
    """Computes `([u], [a_ip], [b_ip])` from segment parities and `(c0, c1)`."""
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    if c0.ndim == 2:
        K = int(c0.shape[0])
        W = jnp.stack([jnp.ones_like(c1), c1, c0], axis=1)
        p_k = p.reshape(1 << J, K, -1).transpose(1, 0, 2)
        u_a_b = (
            _i64_binary_matmul(W, p_k, pid).transpose(1, 0, 2).reshape(3, -1)
        )
        return u_a_b[0], u_a_b[1], u_a_b[2]
    if J <= 5:
        p_i64 = p.astype(DATATYPE)
        v = jnp.where(pid == 0, p_i64, -p_i64)
        u_sh = jnp.sum(v, axis=0)
        a_ip_sh = jnp.sum(v * c1[:, None], axis=0)
        b_ip_sh = jnp.sum(v * c0[:, None], axis=0)
        return u_sh, a_ip_sh, b_ip_sh
    W = jnp.stack([jnp.ones_like(c1), c1, c0], axis=0)
    u_a_b = _i64_binary_matmul(W, p, pid)
    return u_a_b[0], u_a_b[1], u_a_b[2]


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _bior_r1_tail_jit(
    p: jnp.ndarray,
    table_2d: jnp.ndarray,
    x_lo: jnp.ndarray,
    r_lo_sh: jnp.ndarray,
    borrow_sh: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    sh0: jnp.ndarray,
    sh1: jnp.ndarray,
    zero_c1: jnp.ndarray,
    j_depth_i32: jnp.ndarray,
    party_id: int,
    J: int,
):
    t0 = table_2d[..., 0, :]
    t1 = table_2d[..., 1, :]
    c0 = _shift_round_i64(t0, sh0)
    c1 = jnp.where(zero_c1, jnp.zeros_like(c0), _shift_round_i64(t1 - t0, sh1))
    u_sh, a_ip_sh, b_ip_sh = _bior_matmul_from_coeffs(p, c0, c1, party_id, J)
    sh = jnp.clip(jnp.asarray(j_depth_i32, dtype=DATATYPE), 0, 63)
    x_lsb_sh = r_lo_sh + ((jnp.int64(1) << sh) * borrow_sh)
    x_lsb_sh = jnp.where(
        jnp.asarray(party_id, dtype=jnp.int32) == 0,
        x_lsb_sh - jax.lax.bitcast_convert_type(x_lo, DATATYPE),
        x_lsb_sh,
    )
    return jnp.stack(
        [
            u_sh + bvr_sh[0],
            a_ip_sh + bvr_sh[1],
            b_ip_sh + bvr_sh[2],
            x_lsb_sh + bvr_sh[3],
        ],
        axis=0,
    )


@_fss_jit(static_argnames=("J", "j_depth", "chunk"), eager_aes=False)
def _wave_bior_r1_xla_jit(
    x_open: jnp.ndarray,
    r_lo_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    s_dcf: jnp.ndarray,
    cw_dcf: jnp.ndarray,
    v_cw_dcf: jnp.ndarray,
    g_cw_dcf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    sh0: jnp.ndarray,
    sh1: jnp.ndarray,
    zero_c1: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
    chunk: int,
):
    """Fused XLA Wave bior(5,3) LUT Round 1 scanning tiles via `lax.scan`."""
    from prix.fss.truncation import _dcf_eval_arith_xla_jit

    n = int(x_open.shape[0])
    jd_i32 = np.int32(j_depth)

    def eval_tile(xo, rl, sp, cw, sd, cwd, vd, gd, b):
        x_J, x_lo, z_lo = _split_wave_open_jit(xo, int(J), jd_i32)
        if j_depth == 0:
            p = _grotto_segment_parities_j0_xla_jit(x_J, sp, cw, party_id, J)
            borrow_sh = jnp.zeros(z_lo.shape, dtype=DATATYPE)
        else:
            p = _grotto_segment_parities_xla_jit(
                x_J, z_lo, sp, cw, party_id, J, jd_i32
            )
            if int(cwd.shape[0]) == 0:
                cwd_use = jnp.zeros((1,) + cwd.shape[1:], dtype=cwd.dtype)
                vd_use = jnp.zeros((1,) + vd.shape[1:], dtype=vd.dtype)
            else:
                cwd_use, vd_use = cwd, vd
            borrow_sh = _dcf_eval_arith_xla_jit(
                z_lo, sd, cwd_use, vd_use, gd, party_id, jd_i32
            )
        return _bior_r1_tail_jit(
            p,
            table_2d,
            x_lo,
            rl,
            borrow_sh,
            b,
            sh0,
            sh1,
            zero_c1,
            jd_i32,
            party_id,
            J,
        )

    return _scan_last_axis(
        eval_tile,
        (
            x_open,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            bvr_sh,
        ),
        n,
        int(chunk),
        4,
    )


def _wave_bior_r1_jit(
    x_open: jnp.ndarray,
    r_lo_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    s_dcf: jnp.ndarray,
    cw_dcf: jnp.ndarray,
    v_cw_dcf: jnp.ndarray,
    g_cw_dcf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
    s: int,
    base_j: int = None,
):
    """Evaluates Wave bior(5,3) LUT Round 1 with cached Grotto and DCF."""
    jd_i32 = np.int32(j_depth)
    x_J, x_lo, z_lo = _split_wave_open_jit(x_open, int(J), jd_i32)
    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, int(party_id), int(J), int(j_depth)
    )
    borrow_sh = dcf_eval_arith_jit(
        z_lo, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, int(party_id), int(j_depth)
    )
    sh0, sh1, zero_c1 = _bior_scale_params(j_depth, s, base_j=base_j)
    return _bior_r1_tail_jit(
        p,
        table_2d,
        x_lo,
        r_lo_sh,
        borrow_sh,
        bvr_sh,
        sh0,
        sh1,
        zero_c1,
        jd_i32,
        int(party_id),
        int(J),
    )


@_fss_jit(static_argnames=("J",), eager_aes=False)
def _bior_tr_r1_tail_jit(
    p: jnp.ndarray,
    table_2d: jnp.ndarray,
    x_lsb_sh: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    sh0: jnp.ndarray,
    sh1: jnp.ndarray,
    zero_c1: jnp.ndarray,
    party_id: int,
    J: int,
):
    t0 = table_2d[..., 0, :]
    t1 = table_2d[..., 1, :]
    c0 = _shift_round_i64(t0, sh0)
    c1 = jnp.where(zero_c1, jnp.zeros_like(c0), _shift_round_i64(t1 - t0, sh1))
    u_sh, a_ip_sh, b_ip_sh = _bior_matmul_from_coeffs(p, c0, c1, party_id, J)
    return jnp.stack(
        [
            u_sh + bvr_sh[0],
            a_ip_sh + bvr_sh[1],
            b_ip_sh + bvr_sh[2],
            x_lsb_sh + bvr_sh[3],
        ],
        axis=0,
    )


@_fss_jit(static_argnames=("J", "chunk"), eager_aes=False)
def _wave_bior_tr_r1_xla_jit(
    x_open: jnp.ndarray,
    x_lsb_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    sh0: jnp.ndarray,
    sh1: jnp.ndarray,
    zero_c1: jnp.ndarray,
    party_id: int,
    J: int,
    chunk: int,
):
    """Fused XLA sigma-indexed bior(5,3) LUT Round 1 via `lax.scan`."""
    n = int(x_open.shape[0])

    def eval_tile(xo, xl, sp, cw, b):
        x_J, _, _ = _split_wave_open_jit(xo, int(J), np.int32(0))
        p = _grotto_segment_parities_j0_xla_jit(x_J, sp, cw, party_id, J)
        return _bior_tr_r1_tail_jit(
            p, table_2d, xl, b, sh0, sh1, zero_c1, party_id, J
        )

    return _scan_last_axis(
        eval_tile, (x_open, x_lsb_sh, s_dpf, cw_dpf, bvr_sh), n, int(chunk), 4
    )


def _eval_haar_r1_chunked(
    x_open, s_dpf, cw_dpf, lut, bvr_sh, party_id, J, j_depth, chunk
):
    """Runs Haar LUT Round 1 via fused XLA `lax.scan` or AES/Metal chunks."""
    if not _use_aes_fss() and not _use_metal_fss():
        return _wave_haar_r1_xla_jit(
            x_open,
            s_dpf,
            cw_dpf,
            lut,
            bvr_sh,
            party_id,
            J,
            int(j_depth),
            int(chunk),
        )
    return _map_chunks(
        lambda xo, s, cw, b: _wave_haar_r1_jit(
            xo, s, cw, lut, b, party_id, J, j_depth
        ),
        int(x_open.shape[-1]),
        chunk,
        [x_open, s_dpf, cw_dpf, bvr_sh],
    )


def _eval_bior_r1_chunked(
    x_open,
    r_lo_sh,
    s_dpf,
    cw_dpf,
    s_dcf,
    cw_dcf,
    v_cw_dcf,
    g_cw_dcf,
    table_2d,
    bvr_sh,
    party_id,
    J,
    j_depth,
    s_out,
    chunk,
    base_j=None,
):
    """Runs bior(5,3) LUT Round 1 via fused XLA `lax.scan` or AES/Metal."""
    if not _use_aes_fss() and not _use_metal_fss():
        sh0, sh1, zero_c1 = _bior_scale_params(j_depth, s_out, base_j=base_j)
        return _wave_bior_r1_xla_jit(
            x_open,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            table_2d,
            bvr_sh,
            sh0,
            sh1,
            zero_c1,
            party_id,
            J,
            int(j_depth),
            int(chunk),
        )
    return _map_chunks(
        lambda xo, rl, sp, cw, sd, cwd, vd, gd, b: _wave_bior_r1_jit(
            xo,
            rl,
            sp,
            cw,
            sd,
            cwd,
            vd,
            gd,
            table_2d,
            b,
            party_id,
            J,
            j_depth,
            s_out,
            base_j=base_j,
        ),
        int(x_open.shape[-1]),
        chunk,
        [
            x_open,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            bvr_sh,
        ],
    )


def _eval_bior_tr_r1_chunked(
    x_open,
    x_lsb_sh,
    s_dpf,
    cw_dpf,
    table_2d,
    bvr_sh,
    party_id,
    J,
    j_depth,
    s_out,
    chunk,
):
    """Runs sigma-indexed bior(5,3) Round 1 via fused XLA `lax.scan`."""
    if not _use_aes_fss() and not _use_metal_fss():
        sh0, sh1, zero_c1 = _bior_scale_params(j_depth, s_out)
        return _wave_bior_tr_r1_xla_jit(
            x_open,
            x_lsb_sh,
            s_dpf,
            cw_dpf,
            table_2d,
            bvr_sh,
            sh0,
            sh1,
            zero_c1,
            party_id,
            J,
            int(chunk),
        )
    return _map_chunks(
        lambda xo, xl, sd, cw, b: _wave_bior_tr_r1_jit(
            xo, xl, sd, cw, table_2d, b, party_id, J, j_depth, s_out
        ),
        int(x_open.shape[-1]),
        chunk,
        [x_open, x_lsb_sh, s_dpf, cw_dpf, bvr_sh],
    )


def _wave_bior_tr_r1_jit(
    x_open: jnp.ndarray,
    x_lsb_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
    s: int,
):
    """Evaluates sigma-indexed Wave bior(5,3) LUT Round 1."""
    x_J, _, z_lo = _split_wave_open_jit(x_open, int(J), np.int32(0))
    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, int(party_id), int(J), 0
    )
    sh0, sh1, zero_c1 = _bior_scale_params(j_depth, s)
    return _bior_tr_r1_tail_jit(
        p,
        table_2d,
        x_lsb_sh,
        bvr_sh,
        sh0,
        sh1,
        zero_c1,
        int(party_id),
        int(J),
    )


@_fss_jit(eager_aes=False)
def _wave_bior_r2_jit(
    hat_4: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    is_rank0: bool,
):
    uu, aa, bb, xx = hat_4[0], hat_4[1], hat_4[2], hat_4[3]
    U_sh, A_sh, _, X_sh = bvr_sh[0], bvr_sh[1], bvr_sh[2], bvr_sh[3]
    AXmB_sh, UX_sh, UA_sh, UAXmB_sh = bvr_sh[4], bvr_sh[5], bvr_sh[6], bvr_sh[7]
    axb = aa * xx + bb
    return (
        uu
        * (
            jnp.where(is_rank0, axb, jnp.int64(0))
            - aa * X_sh
            - xx * A_sh
            + AXmB_sh
        )
        - axb * U_sh
        + aa * UX_sh
        + xx * UA_sh
        - UAXmB_sh
    )


_FIRST_ORDER_KINDS = ("bior", "spline_lut")


def _lut_scale_bits(j_depth: int) -> int:
    """Returns the extra first-order LUT output scale `s` (`lut_scale_bits`)."""
    s = getattr(cfg.encoder, "lut_scale_bits", None)
    s = int(j_depth) if s is None else int(s)
    if s < 0:
        raise ValueError(f"encoder.lut_scale_bits must be >= 0, got {s}")
    s = min(s, int(j_depth))
    f = int(cfg.encoder.precision_bits)
    if 0 < s < int(j_depth) and int(j_depth) > f:
        s = min(int(j_depth), s + 2 * (int(j_depth) - f))
    return s


def _lut_output(y_raw, s: int, shape, device):
    """First-order LUT output at scale 2^(f + s).

    With `s == 0` it is returned as is (Wave's two rounds); with
    `encoder.lut_defer_shift` it is returned at precision `f + s` so the next
    product's truncation removes the extra `s` bits; otherwise `>> s` runs via
    interactive truncation (+1 round).
    """
    from prix.array import Array
    from prix.array import Ptype

    f = int(cfg.encoder.precision_bits)
    defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
    y = Array.from_shares(
        y_raw.reshape(shape),
        precision=f + s if defer else f,
        device=device,
        ptype=Ptype.arithmetic,
    )
    if s == 0 or defer:
        return y
    y = y.trunc_pr(62, int(s))
    y.precision = f
    return y


def _lut_final_shift(hat_4, bvr_sh, s: int, is_rank0: bool, shape, device):
    """Returns the first-order LUT output as an `Array`."""
    y_raw = _wave_bior_r2_jit(hat_4, bvr_sh, is_rank0)
    return _lut_output(y_raw, s, shape, device)


def wave_haar_lut(x, lut, truncation=0):
    r"""Evaluates 2-round Wave Haar LUT (\Pi^{LUT-Haar}, Fig. 10 / `Haar.hpp`).

    - Round 1 (8 B/elem): open `x_open = r - a`, evaluate (J + j)-level Grotto
      DPF segment parities with deterministic truncation by `truncation` bits.
    - Round 2 (16 B/elem): Beaver multiplication `[u] * [ip]`.
    Total: 2 rounds, 24 B/elem.
    """
    ringprobe.record("lut_in", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    lut_jax = to_jax(lut, device=x.device, dtype=DATATYPE)
    size = int(lut_jax.shape[-1])
    J = int(round(np.log2(size)))
    if (1 << J) != size:
        raise ValueError(
            f"wave_haar_lut requires power-of-2 LUT size, got {size}"
        )
    j_depth = int(truncation)
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if lut_jax.ndim == 2:
        K = int(lut_jax.shape[0])
        if len(shape) == 0 or int(shape[0]) != K:
            raise ValueError(
                f"wave_haar_lut: got {K} tables, "
                f"but input leading dim {shape[:1]}"
            )
    else:
        lut_jax = lut_jax[None]
        K = 1
    if x_flat.size == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    dealer = get_dealer()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    chunk = _lut_chunk(size)
    n_per = int(x_flat.size) // K

    r_sh, s_dpf, cw_dpf, bvr_sh = dealer.generate_wave_key(
        shape, J=J, j_depth=j_depth, mode="haar", device=x.device
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        n_tot = int(x_flat.size)
        comm.get().all_reduce(_MetaShare((n_tot,), np.int64), op="sum")
        comm.get().all_reduce(_MetaShare((2, n_tot), np.int64), op="sum")
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    per_elem = [x_open, s_dpf, cw_dpf, bvr_sh]

    def _run_haar(elems, tbl):
        return _eval_haar_r1_chunked(
            elems[0],
            elems[1],
            elems[2],
            tbl,
            elems[3],
            party_id,
            J,
            j_depth,
            chunk,
        )

    if K == 1:
        hat_both_sh = _run_haar(per_elem, lut_jax[0])
    elif int(x_flat.size) <= chunk:
        hat_both_sh = _run_haar(per_elem, lut_jax)
    else:
        outs = []
        for k in range(K):
            sl = [a[..., k * n_per : (k + 1) * n_per] for a in per_elem]
            outs.append(_run_haar(sl, lut_jax[k]))
        hat_both_sh = jnp.concatenate(outs, axis=-1)
    hat_both = comm.get().all_reduce(hat_both_sh, op="sum")
    y_sh = _wave_haar_r2_jit(hat_both, bvr_sh, is_rank0)
    return Array.from_shares(
        y_sh.reshape(shape),
        precision=cfg.encoder.precision_bits,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def wave_bior_lut(x, luts, truncation):
    r"""Evaluates Wave Biorthogonal (5,3) LUT with a secure final shift.

    Implements \Pi^{LUT-bior(5,3)} (Figure 6 / `bior.hpp`):
      - Round 1 (8 B/elem): open `x_open = r - a`, evaluate (J + j)-level Grotto
        DPF segment parities for `([u], [a_ip], [b_ip])` and j-level arithmetic
        DCF for exact `[x_lsb]` (with `lut_indexing == 'sigma'`: SIGMA's
        Truncate-Reduce, then a J-level DPF).
      - Round 2 (32 B/elem): evaluate `[u * (a_ip * x_lsb + b_ip)]` via Wave's
        generalized Beaver 8-tuple (`beaver.cpp` / Appendix G).
      - Round 3 (8 B/elem): final `>> j` via [EGK+20] TruncPr. Wave shifts
        locally here instead, which PriX rejects as insecure.
    Total: 3 rounds, 48 B/elem (Wave as published: 2 rounds, 40 B/elem).
    """
    ringprobe.record("lut_in", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer
    import prix.fss as _fss

    luts_jax = to_jax(luts, device=x.device, dtype=DATATYPE)
    size = int(luts_jax.shape[-1])
    J = int(round(np.log2(size)))
    if (1 << J) != size:
        raise ValueError(
            f"wave_bior_lut requires power-of-2 LUT size, got {size}"
        )
    j_depth = int(truncation)
    if j_depth <= 0:
        raise ValueError(
            f"wave_bior_lut requires truncation > 0, got {j_depth}"
        )
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if luts_jax.ndim == 3:
        # Per-window tables: `luts` has shape (K, 2, size) and `x` has leading
        # dimension K; every element of window k is looked up in table k. All
        # windows share (J, j) and a single round of communication, while each
        # window evaluates its shared (2, size) table directly.
        K = int(luts_jax.shape[0])
        if len(shape) == 0 or int(shape[0]) != K:
            raise ValueError(
                f"wave_bior_lut: got {K} tables, "
                f"but input leading dim {shape[:1]}"
            )
    else:
        luts_jax = luts_jax[None]  # (1, 2, size): one shared table
        K = 1
    if x_flat.size == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    dealer = get_dealer()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    chunk = _lut_chunk(size)
    n_per = int(x_flat.size) // K
    s_out = _lut_scale_bits(j_depth)

    def _eval_windows(run_fn, per_elem):
        if K == 1:
            return run_fn(*per_elem, luts_jax[0])
        if int(x_flat.size) <= chunk:
            return run_fn(*per_elem, luts_jax)
        outs = []
        for k in range(K):
            sl = [a[..., k * n_per : (k + 1) * n_per] for a in per_elem]
            outs.append(run_fn(*sl, luts_jax[k]))
        return jnp.concatenate(outs, axis=-1)

    if cfg.encoder.lut_indexing == "sigma":
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        x_high_sh = _fss.sigma_tr_trunc(x, j_depth).share.reshape(-1)
        r_sh, s_dpf, cw_dpf, bvr_sh = dealer.generate_wave_key(
            shape, J=J, j_depth=0, mode="bior_tr", device=x.device
        )
        if is_symbolic_mode():
            n_tot = int(x_flat.size)
            comm.get().all_reduce(_MetaShare((n_tot,), np.int64), op="sum")
            comm.get().all_reduce(_MetaShare((4, n_tot), np.int64), op="sum")
            return _lut_output(
                _MetaShare((n_tot,), np.int64), s_out, shape, x.device
            )
        x_lsb_sh = x_flat - (x_high_sh << jnp.int64(j_depth))
        x_open = comm.get().all_reduce(r_sh - x_high_sh, op="sum")
        hat_4_sh = _eval_windows(
            lambda xo, xl, sd, cw, b, tbl: _eval_bior_tr_r1_chunked(
                xo, xl, sd, cw, tbl, b, party_id, J, j_depth, s_out, chunk
            ),
            [x_open, x_lsb_sh, s_dpf, cw_dpf, bvr_sh],
        )
        hat_4 = comm.get().all_reduce(hat_4_sh, op="sum")
        return _lut_final_shift(hat_4, bvr_sh, s_out, is_rank0, shape, x.device)

    (
        r_sh,
        r_lo_sh,
        s_dpf,
        cw_dpf,
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        bvr_sh,
    ) = dealer.generate_wave_key(
        shape, J=J, j_depth=j_depth, mode="bior", device=x.device
    )
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        n_tot = int(x_flat.size)
        comm.get().all_reduce(_MetaShare((n_tot,), np.int64), op="sum")
        comm.get().all_reduce(_MetaShare((4, n_tot), np.int64), op="sum")
        return _lut_output(
            _MetaShare((n_tot,), np.int64), s_out, shape, x.device
        )
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    hat_4_sh = _eval_windows(
        lambda xo, rl, sp, cw, sd, cwd, vd, gd, b, tbl: _eval_bior_r1_chunked(
            xo,
            rl,
            sp,
            cw,
            sd,
            cwd,
            vd,
            gd,
            tbl,
            b,
            party_id,
            J,
            j_depth,
            s_out,
            chunk,
        ),
        [
            x_open,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            bvr_sh,
        ],
    )
    hat_4 = comm.get().all_reduce(hat_4_sh, op="sum")
    return _lut_final_shift(hat_4, bvr_sh, s_out, is_rank0, shape, x.device)

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""2-party FSS (BGI16 full-domain arithmetic DPF) embedding table lookup."""

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_dpf_one_hot_eval_jax
from prix.fss.primitives import _aes128_dpf_one_hot_gen_jax
from prix.fss.primitives import _dpf_expand_full_tree_soa_xla
from prix.fss.primitives import _dpf_gen_tree_xla
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _metal_chacha_dpf_one_hot_eval_jax
from prix.fss.primitives import _metal_chacha_dpf_one_hot_gen_jax
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems
from prix.fss.primitives import seed_from_raw
from prix.random import _prg_raw

_MAX_EMBED_DPF_BITS = 30


def embed_dpf_bits(vocab_size: int) -> int:
    """Returns DPF tree depth `J = max(1, ceil(log2(vocab_size)))`."""
    v = int(vocab_size)
    if v < 1:
        raise ValueError(f"Embedding vocab_size must be >= 1, got {v}")
    j = max(1, (v - 1).bit_length())
    if j > _MAX_EMBED_DPF_BITS:
        raise ValueError(
            f"FSS embedding vocab_size {v} requires J={j} > "
            f"{_MAX_EMBED_DPF_BITS}"
        )
    return j


@_fss_jit(eager_aes=False)
def _dpf_one_hot_gen_xla_jit(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits_i32: jnp.ndarray,
):
    nb = jnp.asarray(nbits_i32, dtype=jnp.int32)
    s0_end, _, s1_end, t1_end, cw_buf = _dpf_gen_tree_xla(
        alpha, k0_0, k1_0, nb, nb, _MAX_EMBED_DPF_BITS
    )
    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    diff = one - s0_end[1] + s1_end[1]
    g_u = jnp.where(t1_end == one, zero - diff, diff)
    g_cw = jax.lax.bitcast_convert_type(g_u, DATATYPE)
    return cw_buf, g_cw


def dpf_one_hot_gen_jit(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits: int,
):
    """Generates `nbits`-level arithmetic-leaf DPF keys `(cw_all, g_cw)`.

    Uses the upper 64-bit lane `s_hi` of the final 128-bit leaf seeds as the
    pseudorandom arithmetic share mask, requiring a single 64-bit final group
    correction word `g_cw = (-1)^{t^(1)_alpha} (1 - s_hi^(0)_alpha +
    s_hi^(1)_alpha) mod 2^64` (Boyle-Gilboa-Ishai 2016, Sec. 3.2).
    """
    nb = int(nbits)
    if nb < 1 or nb > _MAX_EMBED_DPF_BITS:
        raise ValueError(
            f"dpf_one_hot_gen_jit requires 1 <= nbits <= "
            f"{_MAX_EMBED_DPF_BITS}, got {nb}"
        )
    if _use_aes_fss():
        return _aes128_dpf_one_hot_gen_jax(alpha, k0_0, k1_0, nb)
    if _use_metal_fss() and alpha.size >= metal_min_elems():
        return _metal_chacha_dpf_one_hot_gen_jax(alpha, k0_0, k1_0, nb)
    cw_buf, g_cw = _dpf_one_hot_gen_xla_jit(alpha, k0_0, k1_0, np.int32(nb))
    return cw_buf[:nb], g_cw


@_fss_jit(static_argnames=("J", "vocab_size"), eager_aes=False)
def _dpf_one_hot_eval_xla_jit(
    x_J: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_pad: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    J: int,
    vocab_size: int,
):
    one32 = jnp.uint32(1)
    zero = jnp.uint64(0)
    s0_lo = (s_init[0] & _SEED_MASK)[None, :]
    s0_hi = s_init[1][None, :]
    t0_32 = jnp.full(
        (1, x_J.shape[0]),
        jnp.asarray(party_id, dtype=jnp.uint32) & one32,
        dtype=jnp.uint32,
    )
    _, s_tree_hi, t_tree32 = _dpf_expand_full_tree_soa_xla(
        s0_lo, s0_hi, t0_32, cw_pad[:J, 0], cw_pad[:J, 1], J
    )

    g_u = jax.lax.bitcast_convert_type(g_cw, jnp.uint64)[None, :]
    val_u = s_tree_hi + jnp.where(t_tree32 == one32, g_u, zero)
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    signed_u = jnp.where(pid == 1, zero - val_u, val_u)
    leaves_i64 = jax.lax.bitcast_convert_type(signed_u, DATATYPE)

    two_J = 1 << J
    idx = (
        jnp.arange(vocab_size, dtype=jnp.uint32)[:, None]
        + (x_J.astype(jnp.uint32)[None, :] & jnp.uint32(two_J - 1))
    ) & jnp.uint32(two_J - 1)
    return jnp.take_along_axis(leaves_i64, idx.astype(jnp.int32), axis=0).T


def dpf_one_hot_eval_jit(
    x_J: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    J: int,
    vocab_size: int,
):
    """Evaluates full-domain `J`-level arithmetic DPF into `(N, vocab_size)`.

    For each element `j` and vocabulary index `i in [0, vocab_size)`, evaluates
    leaf `m = (i + x_J[j]) mod 2^J`. Because `x_J = (r - x) mod 2^J =
    (alpha - x) mod 2^J` and `0 <= i, x < vocab_size <= 2^J`, `m == alpha` iff
    `i == x`, producing exact Z_{2^64} additive shares of `1{i == x[j]}`.
    """
    j_i, v_i, pid = int(J), int(vocab_size), int(party_id)
    if _use_aes_fss():
        return _aes128_dpf_one_hot_eval_jax(
            x_J, s_init, cw_all, g_cw, pid, j_i, v_i
        )
    if _use_metal_fss() and x_J.size * v_i >= metal_min_elems():
        return _metal_chacha_dpf_one_hot_eval_jax(
            x_J, s_init, cw_all, g_cw, pid, j_i, v_i
        )
    return _dpf_one_hot_eval_xla_jit(
        x_J,
        s_init,
        cw_all,
        g_cw,
        pid,
        j_i,
        v_i,
    )


@_fss_jit(static_argnames=("shape",), eager_aes=False)
def _sim_dpf_embed_prep_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    J_i32,
    is_rank0: bool,
):
    """Generates DPF embedding mask shares and root seeds in SimulatedDealer."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    j_u = jnp.asarray(J_i32, dtype=jnp.uint64)
    sh = jnp.minimum(j_u, jnp.uint64(63))
    two_J_mask = (jnp.uint64(1) << sh) - jnp.uint64(1)

    glob_raw = _prg_raw(s_glob, c_glob, (5, n))
    r_i64 = glob_raw[0]
    r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
    alpha = r_u & two_J_mask
    k0_dpf = seed_from_raw(glob_raw[1], glob_raw[3])
    k1_dpf = seed_from_raw(glob_raw[2], glob_raw[4])
    s_dpf = jnp.where(is_rank0, k0_dpf, k1_dpf)

    p0 = _prg_raw(s0, c0, (1, n))
    p1 = _prg_raw(s1, c1, (1, n))
    r_sh = (p0[0] - p1[0]) + jnp.where(is_rank0, r_i64, jnp.int64(0))
    return alpha, k0_dpf, k1_dpf, r_sh, s_dpf


def _sim_dpf_embed_key_impl(
    c_glob, c0, c1, s_glob, s0, s1, shape, J: int, is_rank0: bool
):
    J_i = int(J)
    alpha, k0_dpf, k1_dpf, r_sh, s_dpf = _sim_dpf_embed_prep_jit(
        c_glob, c0, c1, s_glob, s0, s1, shape, np.int32(J_i), is_rank0
    )
    cw_dpf, g_cw = dpf_one_hot_gen_jit(alpha, k0_dpf, k1_dpf, J_i)
    return r_sh, s_dpf, cw_dpf, g_cw


_sim_dpf_embed_key_aes_jit = _fss_jit(
    _sim_dpf_embed_key_impl, static_argnames=("shape", "J"), eager_aes=False
)


def _sim_dpf_embed_key_jit(
    c_glob, c0, c1, s_glob, s0, s1, shape, J: int, is_rank0: bool
):
    """Generates `J`-level DPF embedding keys `(r_sh, s_dpf, cw_dpf, g_cw)`."""
    fn = (
        _sim_dpf_embed_key_aes_jit
        if _use_aes_fss()
        else _sim_dpf_embed_key_impl
    )
    return fn(c_glob, c0, c1, s_glob, s0, s1, shape, int(J), is_rank0)


def _embed_dpf_chunk(J: int) -> int:
    """Bounds per-chunk full-domain DPF working memory (~32-128 MB)."""
    # C AES-NI keeps tree scratch per-thread (16 * 2^J B), so only the `(chunk,
    # V)` int64 output buffer scales with `chunk`; XLA materializes `(2, 2^J,
    # chunk)` intermediates across all tokens in the chunk. On TPU, cap
    # `2^J * chunk <= _fss_eval_lanes()` so live ChaCha state fits in 32 MiB
    # VMEM; on GPU allow larger chunks to avoid excessive Python dispatches.
    if _use_aes_fss():
        budget = 1 << 23
    elif jax.default_backend() == "tpu":
        from prix.fss.primitives import _fss_eval_lanes

        return max(1, _fss_eval_lanes() >> int(J))
    elif jax.default_backend() != "cpu":
        budget = 1 << 23
    else:
        budget = 1 << 20
    return max(16, budget >> int(J))


def fss_embed(
    x, embed, return_one_hot: bool = False, encoded_table=None, _chunk=None
):
    """Evaluates 2-party FSS embedding lookup on integer-shared `x`.

    Args:
        x: Secret-shared integer `Array` (`precision == 0`) with indices in
            `[0, vocab_size)`.
        embed: Embedding table of shape `(vocab_size, embed_dim)`, either a
            secret-shared `Array` (2 online rounds: 1 DPF open + 1 Beaver
            matmul) or a public array (1 online round, 8 bytes/token total).
        return_one_hot: If True, also returns the `(N, vocab_size)`
            `precision=0` secret-shared one-hot matrix (for backward pass).
        encoded_table: Optional pre-encoded int64 `(vocab_size, embed_dim)`
            public table.

    Returns:
        Secret-shared `Array` of shape `x.size() + (embed_dim,)`, or
        `(output, one_hot)` when `return_one_hot=True`.
    """
    from prix.dealer import get_dealer
    from prix.protocols import _finish_embed_lookup
    from prix.protocols import _prepare_embed_lookup

    meta, empty = _prepare_embed_lookup(x, embed, return_one_hot)
    if meta is None:
        return empty
    _, vocab_size, _, _, _, n_elems = meta
    J = embed_dpf_bits(vocab_size)

    dealer = get_dealer()
    r_sh, s_dpf, cw_dpf, g_cw = dealer.generate_dpf_embed_key(
        (n_elems,), J, device=x.device
    )
    x_open = comm.get().all_reduce(r_sh - x.share.reshape(-1), op="sum")
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        return _finish_embed_lookup(
            n_elems,
            n_elems,
            None,
            embed,
            meta,
            x.device,
            return_one_hot=return_one_hot,
            encoded_table=encoded_table,
        )
    x_J = jax.lax.bitcast_convert_type(x_open, jnp.uint64) & jnp.uint64(
        (1 << J) - 1
    )
    party_id = comm.get().get_rank()
    chunk = int(_chunk) if _chunk is not None else _embed_dpf_chunk(J)

    def _eval_oh_chunk(s: int, e: int):
        if s == 0 and e == n_elems:
            return dpf_one_hot_eval_jit(
                x_J, s_dpf, cw_dpf, g_cw, party_id, J, vocab_size
            )
        return dpf_one_hot_eval_jit(
            x_J[s:e],
            s_dpf[:, s:e],
            cw_dpf[:, :, s:e],
            g_cw[s:e],
            party_id,
            J,
            vocab_size,
        )

    return _finish_embed_lookup(
        n_elems,
        chunk,
        _eval_oh_chunk,
        embed,
        meta,
        x.device,
        return_one_hot=return_one_hot,
        encoded_table=encoded_table,
    )

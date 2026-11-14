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
from prix.config import cfg
from prix.encoder import encode
from prix.encoder import replicated_device
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_dpf_one_hot_eval_jax
from prix.fss.primitives import _aes128_dpf_one_hot_gen_jax
from prix.fss.primitives import _cw_pack
from prix.fss.primitives import _cw_unpack
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _prg2
from prix.fss.primitives import _smask
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import seed_from_raw
from prix.random import _prg_raw
from prix.ring import _int64_matmul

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


def _pad_embed_dpf_cw(cw_all: jnp.ndarray) -> jnp.ndarray:
    """Pads embedding DPF correction words along axis 0 to 30 levels."""
    lvls = int(cw_all.shape[0])
    if lvls > _MAX_EMBED_DPF_BITS:
        raise ValueError(
            f"Embedding DPF levels {lvls} exceed {_MAX_EMBED_DPF_BITS}"
        )
    if lvls < _MAX_EMBED_DPF_BITS:
        pad = _MAX_EMBED_DPF_BITS - lvls
        cw_all = jnp.pad(cw_all, ((0, pad),) + ((0, 0),) * (cw_all.ndim - 1))
    return cw_all


@_fss_jit(static_argnames=("nbits",))
def _dpf_one_hot_gen_aes_jit(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits: int,
):
    return _aes128_dpf_one_hot_gen_jax(alpha, k0_0, k1_0, nbits)


@_fss_jit()
def _dpf_one_hot_gen_xla_jit(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits_i32: jnp.ndarray,
):
    s0 = _smask(k0_0, True)
    s1 = _smask(k1_0, True)
    t0 = jnp.zeros_like(alpha)
    t1 = jnp.ones_like(alpha)
    nb = jnp.asarray(nbits_i32, dtype=jnp.int32)
    cw_buf = jnp.zeros((_MAX_EMBED_DPF_BITS, 2) + alpha.shape, dtype=jnp.uint64)

    def body(i, carry):
        s0, t0, s1, t1, cw_buf = carry
        shift = jnp.minimum(
            (nb - jnp.int32(1) - i).astype(jnp.uint64), jnp.uint64(63)
        )
        alpha_i = (alpha >> shift) & jnp.uint64(1)
        s01 = jnp.stack([s0, s1], axis=1)
        sL, tL, sR, tR = _prg2(s01, True)
        s0L, s1L = sL[:, 0], sL[:, 1]
        s0R, s1R = sR[:, 0], sR[:, 1]
        t0L, t1L = tL[0], tL[1]
        t0R, t1R = tR[0], tR[1]

        go_right = alpha_i == jnp.uint64(1)
        s_lose_0 = jnp.where(go_right, s0L, s0R)
        s_lose_1 = jnp.where(go_right, s1L, s1R)
        s_cw = s_lose_0 ^ s_lose_1

        t_cw_L = t0L ^ t1L ^ alpha_i ^ jnp.uint64(1)
        t_cw_R = t0R ^ t1R ^ alpha_i
        cw_packed = _cw_pack(s_cw, t_cw_L, t_cw_R, True)

        s0_keep = jnp.where(go_right, s0R, s0L)
        s1_keep = jnp.where(go_right, s1R, s1L)
        t0_keep = jnp.where(go_right, t0R, t0L)
        t1_keep = jnp.where(go_right, t1R, t1L)
        t_cw_keep = jnp.where(go_right, t_cw_R, t_cw_L)

        s0_next = s0_keep ^ jnp.where(t0 == jnp.uint64(1), s_cw, jnp.uint64(0))
        s1_next = s1_keep ^ jnp.where(t1 == jnp.uint64(1), s_cw, jnp.uint64(0))
        t0_next = t0_keep ^ (t0 & t_cw_keep)
        t1_next = t1_keep ^ (t1 & t_cw_keep)
        cw_buf = cw_buf.at[i].set(cw_packed)
        return s0_next, t0_next, s1_next, t1_next, cw_buf

    s0_end, _, s1_end, t1_end, cw_buf = jax.lax.fori_loop(
        jnp.int32(0), nb, body, (s0, t0, s1, t1, cw_buf)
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
        return _dpf_one_hot_gen_aes_jit(alpha, k0_0, k1_0, nb)
    cw_buf, g_cw = _dpf_one_hot_gen_xla_jit(alpha, k0_0, k1_0, np.int32(nb))
    return cw_buf[:nb], g_cw


@_fss_jit(static_argnames=("party_id", "J", "vocab_size"))
def _dpf_one_hot_eval_aes_jit(
    x_J: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    J: int,
    vocab_size: int,
):
    return _aes128_dpf_one_hot_eval_jax(
        x_J, s_init, cw_all, g_cw, party_id, J, vocab_size
    )


@_fss_jit(static_argnames=("J", "vocab_size"))
def _dpf_one_hot_eval_xla_jit(
    x_J: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_pad: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    J: int,
    vocab_size: int,
):
    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    s_tree = _smask(s_init, True)[..., None, :]
    t_tree = jnp.full_like(
        x_J[None, :], jnp.asarray(party_id, dtype=jnp.uint64) & one
    )

    for lvl in range(J):
        sL, tL, sR, tR = _prg2(s_tree, True, barrier=True)
        s_cw, t_cw_L, t_cw_R = _cw_unpack(cw_pad[lvl][..., None, :], True)
        t_is_1 = t_tree == one
        sL_next = sL ^ jnp.where(t_is_1, s_cw, zero)
        sR_next = sR ^ jnp.where(t_is_1, s_cw, zero)
        tL_next = tL ^ (t_tree & t_cw_L)
        tR_next = tR ^ (t_tree & t_cw_R)
        s_tree = jnp.stack([sL_next, sR_next], axis=2).reshape(
            2, 1 << (lvl + 1), -1
        )
        t_tree = jnp.stack([tL_next, tR_next], axis=1).reshape(
            1 << (lvl + 1), -1
        )

    g_u = jax.lax.bitcast_convert_type(g_cw, jnp.uint64)[None, :]
    val_u = s_tree[1] + jnp.where(t_tree == one, g_u, zero)
    pid = jnp.asarray(party_id, dtype=jnp.int32)
    signed_u = jnp.where(pid == 1, zero - val_u, val_u)
    leaves_i64 = jax.lax.bitcast_convert_type(signed_u, DATATYPE)

    two_J = 1 << J
    idx = (
        jnp.arange(vocab_size, dtype=jnp.uint32)[:, None]
        + (x_J.astype(jnp.uint32)[None, :] & jnp.uint32(two_J - 1))
    ) & jnp.uint32(two_J - 1)
    picked = jnp.take_along_axis(leaves_i64, idx.astype(jnp.int32), axis=0)
    return picked.T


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
    if _use_aes_fss():
        return _dpf_one_hot_eval_aes_jit(
            x_J,
            s_init,
            cw_all,
            g_cw,
            int(party_id),
            int(J),
            int(vocab_size),
        )
    return _dpf_one_hot_eval_xla_jit(
        x_J,
        s_init,
        _pad_embed_dpf_cw(cw_all),
        g_cw,
        int(party_id),
        int(J),
        int(vocab_size),
    )


@_fss_jit(static_argnames=("shape",), eager_aes=False)
def _tfp_dpf_embed_prep_jit(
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
    """Generates DPF embedding mask shares and root seeds in TFP."""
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


def _tfp_dpf_embed_key_impl(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    J: int,
    is_rank0: bool,
):
    J_i = int(J)
    alpha, k0_dpf, k1_dpf, r_sh, s_dpf = _tfp_dpf_embed_prep_jit(
        c_glob, c0, c1, s_glob, s0, s1, shape, np.int32(J_i), is_rank0
    )
    cw_dpf, g_cw = dpf_one_hot_gen_jit(alpha, k0_dpf, k1_dpf, J_i)
    return r_sh, s_dpf, cw_dpf, g_cw


_tfp_dpf_embed_key_aes_jit = _fss_jit(
    _tfp_dpf_embed_key_impl,
    static_argnames=("shape", "J"),
    eager_aes=False,
)


def _tfp_dpf_embed_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    J: int,
    is_rank0: bool,
):
    """Generates `J`-level DPF embedding keys `(r_sh, s_dpf, cw_dpf, g_cw)`."""
    if _use_aes_fss():
        return _tfp_dpf_embed_key_aes_jit(
            c_glob, c0, c1, s_glob, s0, s1, shape, int(J), is_rank0
        )
    return _tfp_dpf_embed_key_impl(
        c_glob, c0, c1, s_glob, s0, s1, shape, int(J), is_rank0
    )


def _embed_dpf_chunk(J: int) -> int:
    """Bounds per-chunk full-domain DPF working memory (~32 MB)."""
    return max(16, (1 << 20) >> int(J))


def fss_embed(x, embed, return_one_hot: bool = False):
    """Evaluates 2-party FSS embedding lookup on integer-shared `x`.

    Args:
        x: Secret-shared integer `Array` (`precision == 0`) with indices in
            `[0, vocab_size)`.
        embed: Embedding table of shape `(vocab_size, embed_dim)`, either a
            secret-shared `Array` (2 online rounds: 1 DPF open + 1 Beaver
            matmul) or a public array (1 online round, 8 bytes/token total).
        return_one_hot: If True, also returns the `(N, vocab_size)`
            `precision=0` secret-shared one-hot matrix (for backward pass).

    Returns:
        Secret-shared `Array` of shape `x.size() + (embed_dim,)`, or
        `(output, one_hot)` when `return_one_hot=True`.
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer

    is_private_table = isinstance(embed, Array)
    embed_shape = embed.size() if is_private_table else np.shape(embed)
    if len(embed_shape) != 2:
        raise ValueError(
            f"Embedding table must be 2-D (vocab_size, embed_dim), "
            f"got shape {embed_shape}"
        )
    vocab_size = int(embed_shape[0])
    embed_dim = int(embed_shape[1])
    J = embed_dpf_bits(vocab_size)
    out_shape = x.size() + (embed_dim,)
    out_prec = (
        embed.precision if is_private_table else int(cfg.encoder.precision_bits)
    )

    n_elems = int(x.nelement())
    if n_elems == 0:
        empty_out = Array.from_shares(
            jnp.zeros(out_shape, dtype=DATATYPE),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_one_hot:
            empty_oh = Array.from_shares(
                jnp.zeros((0, vocab_size), dtype=DATATYPE),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return empty_out, empty_oh
        return empty_out

    dealer = get_dealer()
    r_sh, s_dpf, cw_dpf, g_cw = dealer.generate_dpf_embed_key(
        (n_elems,), J, device=x.device
    )
    x_flat = x.share.reshape(-1)
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    x_J = jax.lax.bitcast_convert_type(x_open, jnp.uint64) & jnp.uint64(
        (1 << J) - 1
    )

    party_id = comm.get().get_rank()
    chunk = _embed_dpf_chunk(J)

    if not is_private_table and not return_one_hot:
        embed_enc = encode(
            embed, precision=out_prec, device=replicated_device(x.device)
        )
        if n_elems <= chunk:
            oh_sh = dpf_one_hot_eval_jit(
                x_J, s_dpf, cw_dpf, g_cw, party_id, J, vocab_size
            )
            out_sh = _int64_matmul(oh_sh, embed_enc)
        else:
            parts = []
            for start in range(0, n_elems, chunk):
                end = min(start + chunk, n_elems)
                oh_c = dpf_one_hot_eval_jit(
                    x_J[start:end],
                    s_dpf[:, start:end],
                    cw_dpf[:, :, start:end],
                    g_cw[start:end],
                    party_id,
                    J,
                    vocab_size,
                )
                parts.append(_int64_matmul(oh_c, embed_enc))
            out_sh = jnp.concatenate(parts, axis=0)
        return Array.from_shares(
            out_sh.reshape(out_shape),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    if n_elems <= chunk:
        oh_sh = dpf_one_hot_eval_jit(
            x_J, s_dpf, cw_dpf, g_cw, party_id, J, vocab_size
        )
    else:
        oh_parts = []
        for start in range(0, n_elems, chunk):
            end = min(start + chunk, n_elems)
            oh_parts.append(
                dpf_one_hot_eval_jit(
                    x_J[start:end],
                    s_dpf[:, start:end],
                    cw_dpf[:, :, start:end],
                    g_cw[start:end],
                    party_id,
                    J,
                    vocab_size,
                )
            )
        oh_sh = jnp.concatenate(oh_parts, axis=0)

    oh = Array.from_shares(
        oh_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
    )
    if is_private_table:
        lookup = oh.matmul(embed)
    else:
        embed_enc = encode(
            embed, precision=out_prec, device=replicated_device(x.device)
        )
        lookup = Array.from_shares(
            _int64_matmul(oh_sh, embed_enc),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    out = lookup.reshape(out_shape)
    if return_one_hot:
        return out, oh
    return out

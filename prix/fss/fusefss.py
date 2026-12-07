#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""FuseFSS DMPF piecewise-polynomial gates (Ma, Li and Schmid, ICML 2026).

Implements FuseFSS's distributed multi-point function (DMPF) piecewise
polynomial gates in 2-party FSS over Z_{2^64}:
- `vdcf_gen_jit` / `vdcf_eval_jit`: Boyle et al. (2021) leaf-folded vector
  DCF for `beta * 1{u < alpha}` (`beta in Z_{2^64}^p`, `p <= 3`), evaluated at
  one public point per key.
- `dmpf_gen_jit`: for an `m`-piece polynomial partition `0 = b_0 < ... <
  b_{m-1} < 2^nbits`, shifts boundaries by the secret input mask `r_p`, sorts
  the `m` masked cutpoints `(b_j + r_p) mod 2^nbits` per element, re-centers
  each piece polynomial in powers of the public masked value `u_hat`, shares
  the top interval's coefficients `base`, and generates `m` vector-DCF keys per
  element carrying the step deltas `C_i - C_{i+1}` as secret payloads.
- `dmpf_eval_jit` / `dmpf_gate`: opens `x_hat = x + r` once (8 B/elem),
  evaluates the `m` vector DCFs at `u_hat`, sums shares of the active piece's
  coefficients, evaluates Horner's rule locally in Z_{2^64}, and truncates back
  to fixed-point precision `f` via interactive ARS / TruncPr.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.fss.primitives import _SEED_MASK
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_vdcf_eval_jax
from prix.fss.primitives import _aes128_vdcf_gen_jax
from prix.fss.primitives import _bit_at_u32
from prix.fss.primitives import _chacha_block
from prix.fss.primitives import _chacha_block_split
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _cw_pack
from prix.fss.primitives import _fss_eval_lanes
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _lane_select
from prix.fss.primitives import _metal_chacha_vdcf_eval_jax
from prix.fss.primitives import _metal_chacha_vdcf_gen_jax
from prix.fss.primitives import _smask
from prix.fss.primitives import _u64
from prix.fss.primitives import _u64_to_u32_pair
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems

VDCF_MAX_PAYLOAD = 3
_VCF_BASE_NONCE = 0x56434630  # Nonce base "VCF0" (internal children 0..1)
_VCF_LEAF_NONCE = 0x56434640  # Nonce base "VCF@" (packed leaves)


def vdcf_leaf_bits(nbits: int) -> int:
    """Number of trailing bits folded into the vector-DCF leaf table `g_cw`.

    Folding 2 bits (4-way leaf) when `nbits >= 2` eliminates one full internal
    tree level at zero extra key bytes for `p = 2` (64 B vs 32 + 32 B).
    """
    return 2 if int(nbits) >= 2 else 1


def vdcf_leaf_pack_bits(p: int, leaf_bits: int) -> int:
    """Log2 leaves per 512-bit ChaCha leaf block (`8/4/2` for `p=1/2/3`)."""
    max_pb = 3 if int(p) == 1 else (2 if int(p) == 2 else 1)
    return min(int(leaf_bits), max_pb)


def vdcf_cw_levels(nbits: int, leaf_bits: int | None = None) -> int:
    """Number of internal tree CW levels in a vector-DCF key."""
    nb = int(nbits)
    lb = vdcf_leaf_bits(nb) if leaf_bits is None else int(leaf_bits)
    return max(0, nb - lb)


def vdcf_n_leaves(nbits: int, leaf_bits: int | None = None) -> int:
    """Number of leaf entries per element in `g_cw` (`2^leaf_bits`)."""
    lb = vdcf_leaf_bits(nbits) if leaf_bits is None else int(leaf_bits)
    return 1 << lb


def _select_pow2(vals, idx_u32, n_bits: int):
    """Selects `vals[idx_u32]` from `2^n_bits` arrays without a gather."""
    cur = list(vals)
    for bit in range(int(n_bits)):
        cond = (idx_u32 & jnp.uint32(1 << bit)) != jnp.uint32(0)
        cur = [
            jnp.where(cond, cur[2 * i + 1], cur[2 * i])
            for i in range(len(cur) >> 1)
        ]
    return cur[0]


def _chacha_vdcf_child(
    seed, branch, barrier: bool = False, p: int = VDCF_MAX_PAYLOAD
):
    """Expand tree seeds `(2, ...)` to `(child_seed, child_t, child_v)`."""
    nonce = jnp.uint32(_VCF_BASE_NONCE) + jnp.asarray(branch, dtype=jnp.uint32)
    w = _chacha_block(
        seed,
        nonce,
        _chacha_rounds(),
        barrier=barrier,
        word_slice=slice(0, 6 + 2 * int(p)),
    )
    s = _lane_select(_u64(w[0], w[1]) & _SEED_MASK, _u64(w[2], w[3]))
    t = w[4].astype(jnp.uint64) & jnp.uint64(1)
    bc = functools.partial(jax.lax.bitcast_convert_type, new_dtype=DATATYPE)
    v = jnp.stack(
        [bc(_u64(w[6 + 2 * c], w[7 + 2 * c])) for c in range(int(p))],
        axis=-1,
    )
    return s, t, v


@_fss_jit(static_argnames=("nbits", "leaf_bits"), eager_aes=True)
def vdcf_gen_jit(
    alpha,
    beta,
    k0_0,
    k1_0,
    nbits: int,
    leaf_bits: int | None = None,
):
    """Generate leaf-folded vector-DCF keys for `beta * 1{x < alpha}`.

    Args:
        alpha: (M,) uint64 thresholds in `[0, 2^nbits)`.
        beta: (M, p) int64 payloads, `p <= VDCF_MAX_PAYLOAD`.
        k0_0: (2, M) party 0 root seeds.
        k1_0: (2, M) party 1 root seeds.
        nbits: input bit-width.
        leaf_bits: trailing bits folded into `g_cw` (`1..4`, default
            `vdcf_leaf_bits`).

    Returns:
        `(cw_all, v_cw_all, g_cw)` of shapes `(cw_lvls, 2, M)`,
        `(cw_lvls, M, p)`, and `(M, n_leaves, p)` where
        `cw_lvls = nbits - leaf_bits` and `n_leaves = 1 << leaf_bits`.
    """
    lb = vdcf_leaf_bits(nbits) if leaf_bits is None else int(leaf_bits)
    if not 1 <= lb <= min(4, int(nbits)):
        raise ValueError(
            f"leaf_bits must be in [1, min(4, nbits={nbits})], got {lb}"
        )
    if _use_aes_fss():
        return _aes128_vdcf_gen_jax(alpha, beta, k0_0, k1_0, nbits, lb)
    if _use_metal_fss() and alpha.size >= metal_min_elems():
        return _metal_chacha_vdcf_gen_jax(alpha, beta, k0_0, k1_0, nbits, lb)

    p = int(beta.shape[-1])
    rest = alpha.shape
    m_total = int(np.prod(rest)) if len(rest) > 0 else 1
    cw_lvls = int(nbits) - lb
    n_leaves = 1 << lb
    if m_total == 0:
        return (
            jnp.zeros((cw_lvls, 2) + rest, dtype=jnp.uint64),
            jnp.zeros((cw_lvls,) + rest + (p,), dtype=DATATYPE),
            jnp.zeros(rest + (n_leaves, p), dtype=DATATYPE),
        )

    def gen_tile(alpha_t, beta_t, k0_t, k1_t):
        s0 = _smask(k0_t, True)
        s1 = _smask(k1_t, True)
        t0 = jnp.zeros_like(alpha_t)
        t1 = jnp.ones_like(alpha_t)
        v_acc = jnp.zeros(beta_t.shape, dtype=DATATYPE)
        br = jnp.broadcast_to(
            jnp.array([0, 1], dtype=jnp.uint32).reshape(
                (1, 2) + (1,) * alpha_t.ndim
            ),
            (2, 2) + alpha_t.shape,
        )

        def scan_lanes(carry, shift):
            s0, t0, s1, t1, v_cur = carry
            alpha_i = (alpha_t >> shift) & jnp.uint64(1)
            go_right = alpha_i == jnp.uint64(1)
            gr = go_right[..., None]

            s_4 = jnp.broadcast_to(
                jnp.stack([s0, s1], axis=1)[:, :, None],
                (2, 2, 2) + alpha_t.shape,
            )
            s_ch, t_ch, v_ch = _chacha_vdcf_child(s_4, br, barrier=True, p=p)
            s0_l, s1_l = s_ch[:, 0, 0], s_ch[:, 1, 0]
            s0_r, s1_r = s_ch[:, 0, 1], s_ch[:, 1, 1]
            t0_l, t1_l = t_ch[0, 0], t_ch[1, 0]
            t0_r, t1_r = t_ch[0, 1], t_ch[1, 1]
            v0_l, v1_l = v_ch[0, 0], v_ch[1, 0]
            v0_r, v1_r = v_ch[0, 1], v_ch[1, 1]

            s_lose_0 = jnp.where(go_right, s0_l, s0_r)
            s_lose_1 = jnp.where(go_right, s1_l, s1_r)
            s_cw = s_lose_0 ^ s_lose_1

            t_cw_l = t0_l ^ t1_l ^ alpha_i ^ jnp.uint64(1)
            t_cw_r = t0_r ^ t1_r ^ alpha_i
            cw_packed = _cw_pack(s_cw, t_cw_l, t_cw_r, True)

            v0_lose = jnp.where(gr, v0_l, v0_r)
            v1_lose = jnp.where(gr, v1_l, v1_r)
            v0_keep = jnp.where(gr, v0_r, v0_l)
            v1_keep = jnp.where(gr, v1_r, v1_l)

            sign_t1 = jnp.where(
                t1 == jnp.uint64(1), jnp.int64(-1), jnp.int64(1)
            )[..., None]
            target_lose = alpha_i.astype(DATATYPE)[..., None] * beta_t
            v_cw = sign_t1 * (target_lose - v_cur - (v0_lose - v1_lose))
            v_next = v_cur + (v0_keep - v1_keep) + sign_t1 * v_cw

            s0_keep = jnp.where(go_right, s0_r, s0_l)
            s1_keep = jnp.where(go_right, s1_r, s1_l)
            t0_keep = jnp.where(go_right, t0_r, t0_l)
            t1_keep = jnp.where(go_right, t1_r, t1_l)
            t_cw_keep = jnp.where(go_right, t_cw_r, t_cw_l)

            s0_next = s0_keep ^ jnp.where(
                t0 == jnp.uint64(1), s_cw, jnp.uint64(0)
            )
            s1_next = s1_keep ^ jnp.where(
                t1 == jnp.uint64(1), s_cw, jnp.uint64(0)
            )
            t0_next = t0_keep ^ (t0 & t_cw_keep)
            t1_next = t1_keep ^ (t1 & t_cw_keep)
            return (s0_next, t0_next, s1_next, t1_next, v_next), (
                cw_packed,
                v_cw,
            )

        if cw_lvls > 0:
            shifts = jnp.arange(nbits - 1, lb - 1, -1, dtype=jnp.uint64)
            (s0_end, _, s1_end, t1_end, v_end_acc), (cw_t, vcw_t) = (
                jax.lax.scan(scan_lanes, (s0, t0, s1, t1, v_acc), shifts)
            )
        else:
            s0_end, s1_end, t1_end, v_end_acc = s0, s1, t1, v_acc
            cw_t = jnp.zeros((0, 2) + alpha_t.shape, dtype=jnp.uint64)
            vcw_t = jnp.zeros((0,) + alpha_t.shape + (p,), dtype=DATATYPE)

        pack_bits = vdcf_leaf_pack_bits(p, lb)
        per_blk = 1 << pack_bits
        n_blks = n_leaves >> pack_bits
        br_blk = jnp.broadcast_to(
            jnp.arange(n_blks, dtype=jnp.uint32).reshape(
                (1, n_blks) + (1,) * alpha_t.ndim
            ),
            (2, n_blks) + alpha_t.shape,
        )
        s_end_blk = jnp.broadcast_to(
            jnp.stack([s0_end, s1_end], axis=1)[:, :, None],
            (2, 2, n_blks) + alpha_t.shape,
        )
        w_leaf = _chacha_block(
            s_end_blk,
            jnp.uint32(_VCF_LEAF_NONCE) + br_blk,
            _chacha_rounds(),
            barrier=True,
            word_slice=slice(0, 2 * per_blk * p),
        )
        bc = functools.partial(jax.lax.bitcast_convert_type, new_dtype=DATATYPE)
        slot_vals = [
            jnp.stack(
                [
                    bc(
                        _u64(
                            w_leaf[2 * (slot * p + c)],
                            w_leaf[2 * (slot * p + c) + 1],
                        )
                    )
                    for c in range(p)
                ],
                axis=-1,
            )
            for slot in range(per_blk)
        ]
        v_end = jnp.stack(slot_vals, axis=2).reshape(
            (2, n_leaves) + alpha_t.shape + (p,)
        )
        d_leaf = v_end[0] - v_end[1]
        a_lo = alpha_t & jnp.uint64(n_leaves - 1)
        b_idx = jnp.arange(n_leaves, dtype=jnp.uint64).reshape(
            (n_leaves,) + (1,) * alpha_t.ndim
        )
        target = (b_idx < a_lo[None]).astype(DATATYPE)[..., None] * beta_t[None]
        sign_end = jnp.where(
            t1_end == jnp.uint64(1), jnp.int64(-1), jnp.int64(1)
        )[..., None]
        g_t = jnp.moveaxis(
            sign_end[None] * (target - v_end_acc[None] - d_leaf), 0, -2
        )
        return cw_t, vcw_t, g_t

    tile_m = max(1, _fss_eval_lanes() // 4)
    if m_total <= tile_m:
        return gen_tile(alpha, beta, k0_0, k1_0)

    # Tile along flattened keys so peak live ChaCha scratch stays bounded on
    # GPU/TPU even for multi-million-key FuseFSS DMPF layers.
    steps = -(-m_total // tile_m)
    pad = steps * tile_m - m_total
    a_f = jnp.pad(alpha.reshape(m_total), (0, pad)).reshape(steps, tile_m)
    b_f = jnp.pad(beta.reshape(m_total, p), ((0, pad), (0, 0))).reshape(
        steps, tile_m, p
    )
    k0_f = (
        jnp.pad(k0_0.reshape(2, m_total), ((0, 0), (0, pad)))
        .reshape(2, steps, tile_m)
        .swapaxes(0, 1)
    )
    k1_f = (
        jnp.pad(k1_0.reshape(2, m_total), ((0, 0), (0, pad)))
        .reshape(2, steps, tile_m)
        .swapaxes(0, 1)
    )

    def scan_tiles(_, xs):
        return None, gen_tile(*xs)

    _, (cw_s, vcw_s, g_s) = jax.lax.scan(
        scan_tiles, None, (a_f, b_f, k0_f, k1_f)
    )
    cw_all = (
        jnp.moveaxis(cw_s, 0, 2)
        .reshape(cw_lvls, 2, steps * tile_m)[:, :, :m_total]
        .reshape((cw_lvls, 2) + rest)
    )
    v_cw_all = (
        jnp.moveaxis(vcw_s, 0, 1)
        .reshape(cw_lvls, steps * tile_m, p)[:, :m_total, :]
        .reshape((cw_lvls,) + rest + (p,))
    )
    g_cw = g_s.reshape(steps * tile_m, n_leaves, p)[:m_total].reshape(
        rest + (n_leaves, p)
    )
    return cw_all, v_cw_all, g_cw


@_fss_jit(static_argnames=("nbits",), eager_aes=True)
def vdcf_eval_jit(x, s_init, cw_all, v_cw_all, g_cw, party_id: int, nbits: int):
    """Evaluate `M` vector-DCF keys at one point `x` `(M,)` uint64 each.

    Returns:
        `(M, p)` int64 additive shares of `beta * 1{x < alpha}`.
    """
    if _use_aes_fss():
        return _aes128_vdcf_eval_jax(
            x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits
        )
    if _use_metal_fss() and x.size >= metal_min_elems():
        return _metal_chacha_vdcf_eval_jax(
            x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits
        )

    p = int(g_cw.shape[-1])
    m_total = int(x.shape[0])
    if m_total == 0:
        return jnp.zeros((0, p), dtype=DATATYPE)

    n_leaves = int(g_cw.shape[1])
    leaf_bits = n_leaves.bit_length() - 1
    cw_lvls = int(nbits) - leaf_bits
    pack_bits = vdcf_leaf_pack_bits(p, leaf_bits)
    per_blk = 1 << pack_bits
    rounds = _chacha_rounds()
    one32 = jnp.uint32(1)
    zero = jnp.uint64(0)
    pid32 = jnp.asarray(party_id, dtype=jnp.int32)
    t0_32 = pid32.astype(jnp.uint32) & one32
    bc = functools.partial(jax.lax.bitcast_convert_type, new_dtype=DATATYPE)

    def eval_tile(x_t, s_lo_t, s_hi_t, cw0_t, cw1_t, vcw_t, gcw_t):
        mt = int(x_t.shape[0])
        s_lo = s_lo_t & _SEED_MASK
        s_hi = s_hi_t
        t32 = jnp.full((mt,), t0_32, dtype=jnp.uint32)
        accs = tuple(jnp.zeros((mt,), dtype=DATATYPE) for _ in range(p))
        x_lo32, x_hi32 = _u64_to_u32_pair(x_t)

        if cw_lvls > 0:
            shifts = jnp.arange(nbits - 1, leaf_bits - 1, -1, dtype=jnp.uint32)

            def eval_level(carry, inputs):
                s_lo_k, s_hi_k, t32_k, accs_k = carry
                sh, cw_lo, cw_hi, v_cw = inputs
                b_i32 = _bit_at_u32(x_lo32, x_hi32, sh)
                t_mask = zero - t32_k.astype(jnp.uint64)
                t_on = t32_k == one32
                nonce = jnp.uint32(_VCF_BASE_NONCE) + b_i32
                w = _chacha_block_split(
                    s_lo_k,
                    s_hi_k,
                    nonce,
                    rounds,
                    barrier=True,
                    word_slice=slice(0, 6 + 2 * p),
                )
                s_ch_lo = _u64(w[0], w[1]) & _SEED_MASK
                s_ch_hi = _u64(w[2], w[3])
                t_ch32 = w[4] & one32
                t_cw32 = (cw_lo.astype(jnp.uint32) >> b_i32) & one32
                s_next_lo = s_ch_lo ^ ((cw_lo & _SEED_MASK) & t_mask)
                s_next_hi = s_ch_hi ^ (cw_hi & t_mask)
                t_next32 = t_ch32 ^ (t32_k & t_cw32)
                accs_next = tuple(
                    accs_k[c]
                    + (
                        bc(_u64(w[6 + 2 * c], w[7 + 2 * c]))
                        + jnp.where(t_on, v_cw[:, c], jnp.int64(0))
                    )
                    for c in range(p)
                )
                return (s_next_lo, s_next_hi, t_next32, accs_next), None

            (s_lo, s_hi, t32, accs), _ = jax.lax.scan(
                eval_level,
                (s_lo, s_hi, t32, accs),
                (shifts, cw0_t, cw1_t, vcw_t),
            )

        b_lo = x_lo32 & jnp.uint32(n_leaves - 1)
        blk = b_lo >> jnp.uint32(pack_bits)
        slot = b_lo & jnp.uint32(per_blk - 1)
        w_leaf = _chacha_block_split(
            s_lo,
            s_hi,
            jnp.uint32(_VCF_LEAF_NONCE) + blk,
            rounds,
            barrier=True,
            word_slice=slice(0, 2 * per_blk * p),
        )
        t_on = t32 == one32
        outs = []
        for c in range(p):
            cands = [
                bc(_u64(w_leaf[2 * (sl * p + c)], w_leaf[2 * (sl * p + c) + 1]))
                for sl in range(per_blk)
            ]
            v_leaf = _select_pow2(cands, slot, pack_bits)
            g_sel = _select_pow2(
                [gcw_t[:, lb_i, c] for lb_i in range(n_leaves)],
                b_lo,
                leaf_bits,
            )
            out_c = accs[c] + (v_leaf + jnp.where(t_on, g_sel, jnp.int64(0)))
            outs.append(jnp.where(pid32 == 1, -out_c, out_c))
        return jnp.stack(outs, axis=-1)

    tile_m = _fss_eval_lanes()
    if m_total <= tile_m:
        return eval_tile(
            x, s_init[0], s_init[1], cw_all[:, 0], cw_all[:, 1], v_cw_all, g_cw
        )

    steps = -(-m_total // tile_m)
    pad = steps * tile_m - m_total
    x_s = jnp.pad(x, (0, pad)).reshape(steps, tile_m)
    s0_s = jnp.pad(s_init[0], (0, pad)).reshape(steps, tile_m)
    s1_s = jnp.pad(s_init[1], (0, pad)).reshape(steps, tile_m)
    cw0_s = jnp.swapaxes(
        jnp.pad(cw_all[:, 0], ((0, 0), (0, pad))).reshape(
            cw_lvls, steps, tile_m
        ),
        0,
        1,
    )
    cw1_s = jnp.swapaxes(
        jnp.pad(cw_all[:, 1], ((0, 0), (0, pad))).reshape(
            cw_lvls, steps, tile_m
        ),
        0,
        1,
    )
    vcw_s = jnp.swapaxes(
        jnp.pad(v_cw_all, ((0, 0), (0, pad), (0, 0))).reshape(
            cw_lvls, steps, tile_m, p
        ),
        0,
        1,
    )
    gcw_s = jnp.pad(g_cw, ((0, pad), (0, 0), (0, 0))).reshape(
        steps, tile_m, n_leaves, p
    )

    def scan_tiles(_, xs):
        return None, eval_tile(*xs)

    _, out_s = jax.lax.scan(
        scan_tiles, None, (x_s, s0_s, s1_s, cw0_s, cw1_s, vcw_s, gcw_s)
    )
    return out_s.reshape(steps * tile_m, p)[:m_total]


def _recenter_poly(q_coeffs, shift_s):
    """Expand `sum_k q_k * (u + s)^k` in powers of `u` in Z_{2^64}.

    Args:
        q_coeffs: `(..., p)` int64 coefficients in `(X - o)`.
        shift_s: `(...)` int64 shift `s` where `X - o = u + s (mod 2^64)`.

    Returns:
        `(..., p)` int64 coefficients in `u`.
    """
    p = q_coeffs.shape[-1]
    if p == 1:
        return q_coeffs
    q0 = q_coeffs[..., 0]
    q1 = q_coeffs[..., 1]
    if p == 2:
        c0 = q0 + q1 * shift_s
        return jnp.stack([c0, q1], axis=-1)
    q2 = q_coeffs[..., 2]
    c0 = q0 + q1 * shift_s + q2 * shift_s * shift_s
    c1 = q1 + jnp.int64(2) * q2 * shift_s
    return jnp.stack([c0, c1, q2], axis=-1)


@_fss_jit(static_argnames=("nbits", "poly_shift"), eager_aes=True)
def dmpf_gen_jit(
    r,
    k0_0,
    k1_0,
    b_starts,
    origins,
    q_coeffs,
    nbits: int,
    poly_shift: int = 0,
):
    """Dealer key generation for `N` FuseFSS `m`-cutpoint DMPF gates.

    Args:
        r: `(N,)` int64 input masks.
        k0_0: `(2, N * m)` uint64 party 0 DCF root seeds.
        k1_0: `(2, N * m)` uint64 party 1 DCF root seeds.
        b_starts: `(m,)` uint64 sorted piece starts `0 = b_0 < ... < b_{m-1}`.
        origins: `(m,)` int64 unsigned piece origins.
        q_coeffs: `(m, p)` int64 quantized polynomial coefficients around
          `origins`.
        nbits: DMPF comparison / polynomial bit-width `ell`.
        poly_shift: right shift `f_in - eff_poly` from input share scale.

    Returns:
        `(base, cw_all, v_cw_all, g_cw)` where `base` `(N, p)` is the top
        interval's coefficient vector (to be secret-shared) and `(cw_all,
        v_cw_all, g_cw)` are the `N * m` vector-DCF keys.
    """
    n_elems = r.shape[0]
    m_pieces = b_starts.shape[0]
    p = q_coeffs.shape[1]
    mask = jnp.uint64((1 << nbits) - 1) if nbits < 64 else ~jnp.uint64(0)
    two_ell = jnp.int64(1 << nbits) if nbits < 63 else jnp.int64(0)

    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    r_p_u = (r_u >> jnp.uint64(poly_shift)) & mask
    r_p_i = jax.lax.bitcast_convert_type(r_p_u, DATATYPE)

    # Masked cutpoints alpha_{n, j} = (b_j + r_{p, n}) mod 2^nbits, sorted per
    # element so 0 <= alpha_{(0)} < ... < alpha_{(m-1)} < 2^nbits.
    alpha_raw = (r_p_u[:, None] + b_starts[None, :]) & mask
    perm = jnp.argsort(alpha_raw, axis=1)
    alpha_sorted = jnp.take_along_axis(alpha_raw, perm, axis=1)

    q_sorted = q_coeffs[perm]  # (N, m, p)
    o_sorted = origins[perm]  # (N, m)
    wraps = alpha_sorted < r_p_u[:, None]  # u < r_p on I_{i+1}
    shift_sub = (
        jnp.where(wraps, two_ell, jnp.int64(0)) - r_p_i[:, None] - o_sorted
    )
    c_after = _recenter_poly(q_sorted, shift_sub)  # C_1 .. C_m: (N, m, p)

    # Initial sub-interval I_0 = [0, alpha_{(0)}): piece preceding perm[:, 0]
    # in cyclic order, always wrapped (u < alpha_{(0)} <= r_p when non-empty).
    j_wrap = (perm[:, 0] - 1) % m_pieces
    q_wrap = q_coeffs[j_wrap]  # (N, p)
    o_wrap = origins[j_wrap]  # (N,)
    c_zero = _recenter_poly(q_wrap, two_ell - r_p_i - o_wrap)[:, None, :]

    c_all = jnp.concatenate([c_zero, c_after], axis=1)  # (N, m + 1, p)
    deltas = c_all[:, :-1, :] - c_all[:, 1:, :]  # (N, m, p)
    base = c_after[:, -1, :]  # C_m: (N, p)

    cw_all, v_cw_all, g_cw = vdcf_gen_jit(
        alpha_sorted.reshape(n_elems * m_pieces),
        deltas.reshape(n_elems * m_pieces, p),
        k0_0,
        k1_0,
        nbits,
    )
    return base, cw_all, v_cw_all, g_cw


@_fss_jit(static_argnames=("m_pieces", "nbits", "poly_shift"), eager_aes=True)
def dmpf_eval_jit(
    x_hat,
    base_sh,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    party_id: int,
    m_pieces: int,
    nbits: int,
    poly_shift: int = 0,
):
    """Evaluate `N` `m`-cutpoint DMPF gates on opened `x_hat` `(N,)` int64."""
    n_elems = x_hat.shape[0]
    if n_elems == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    p = base_sh.shape[1]
    mask = jnp.uint64((1 << nbits) - 1) if nbits < 64 else ~jnp.uint64(0)
    bias_u64 = jnp.uint64(1) << jnp.uint64(poly_shift + nbits - 1)
    zh_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64) + bias_u64
    u_hat = (zh_u >> jnp.uint64(poly_shift)) & mask

    u_rep = jnp.repeat(u_hat, m_pieces)
    d = vdcf_eval_jit(u_rep, s_init, cw_all, v_cw_all, g_cw, party_id, nbits)
    e = base_sh + d.reshape(n_elems, m_pieces, p).sum(axis=1)

    u_i64 = jax.lax.bitcast_convert_type(u_hat, DATATYPE)
    y = e[:, -1]
    for k in range(p - 2, -1, -1):
        y = y * u_i64 + e[:, k]
    return y


# ------------------------------------------------------------------------------
# Public FuseFSS DMPF piece specifications.
# ------------------------------------------------------------------------------


def _gelu_ref(x):
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _silu_ref(x):
    return x / (1.0 + np.exp(-x))


def _sigmoid_ref(x):
    return 1.0 / (1.0 + np.exp(-x))


def _fit_uniform(fn, a, b, origin, degree, n_samples=64):
    """Uniform-grid least-squares fit of `fn` on `[a, b]` around `origin`."""
    if b <= a or degree == 0:
        return np.array([float(fn(0.5 * (a + b)))])
    xs = a + (b - a) * (np.arange(n_samples, dtype=np.float64) + 0.5) / float(
        n_samples
    )
    vander = np.vander(xs - origin, degree + 1, increasing=True)
    coef, _, _, _ = np.linalg.lstsq(vander, fn(xs), rcond=None)
    return coef


POWER_GATES = {
    "inv_sqrt": (-0.5, False, -10),
    "reciprocal": (-1.0, False, -6),
    "reciprocal_ge1": (-1.0, True, 0),
}


def _build_pieces(fn_name, params, eff_poly):
    """Return `[(start_real, origin_real, coef), ...]` for `fn_name`."""
    d = int(params["degree"])
    m_in = int(params["intervals"])
    bound = float(params["bound"])

    if fn_name in POWER_GATES:
        power, ge1, min_exp = POWER_GATES[fn_name]

        def fn(v):
            return np.power(v, power)

        x_min = 1.0 if ge1 else float(2.0**min_exp)
        x_max = max(bound, x_min * 2.0)
        pieces = [(-np.inf, 0.0, np.array([float(fn(x_min))]))]
        span = math.log2(x_max / x_min)
        prev_u = int(round(x_min * (1 << eff_poly)))
        prev_a = prev_u / float(1 << eff_poly)
        pieces.append((prev_a, prev_a, np.array([float(fn(x_min))])))
        # Replace placeholder at prev_a once first non-empty interval is added.
        pieces.pop()
        edges_u = [prev_u]
        for k in range(1, m_in + 1):
            b_val = x_min * (2.0 ** (span * k / float(m_in)))
            b_u = int(round(b_val * (1 << eff_poly)))
            if b_u > edges_u[-1]:
                edges_u.append(b_u)
        for u_lo, u_hi in zip(edges_u[:-1], edges_u[1:], strict=True):
            a = u_lo / float(1 << eff_poly)
            b = u_hi / float(1 << eff_poly)
            mid_u = (u_lo + u_hi) // 2
            origin = mid_u / float(1 << eff_poly)
            # Switch to linear on wide outer intervals where quantized z^2
            # underflows at the shared output scale.
            deg_piece = 1 if (b - a) > 64.0 and fn_name == "inv_sqrt" else d
            pieces.append(
                (a, origin, _fit_uniform(fn, a, b, origin, deg_piece))
            )
        hi_a = edges_u[-1] / float(1 << eff_poly)
        pieces.append((hi_a, hi_a, np.array([float(fn(hi_a))])))
        return pieces

    if fn_name in ("gelu", "silu", "erf", "sigmoid", "tanh"):
        if fn_name == "gelu":
            fn, tail_lo, tail_hi = (
                _gelu_ref,
                np.zeros(1),
                np.array([bound, 1.0]),
            )
        elif fn_name == "silu":
            fn, tail_lo, tail_hi = (
                _silu_ref,
                np.zeros(1),
                np.array([bound, 1.0]),
            )
        elif fn_name == "sigmoid":
            fn, tail_lo, tail_hi = _sigmoid_ref, np.zeros(1), np.array([1.0])
        elif fn_name == "erf":
            from scipy.special import erf

            fn, tail_lo, tail_hi = erf, np.array([-1.0]), np.array([1.0])
        else:
            fn, tail_lo, tail_hi = np.tanh, np.array([-1.0]), np.array([1.0])
        edges = np.linspace(-bound, bound, m_in + 1)
    elif fn_name == "exp":
        fn = np.exp
        edges = np.linspace(-bound, 0.0, m_in + 1)
        tail_lo = np.zeros(1)
        tail_hi = np.array([1.0])
    else:
        raise ValueError(f"no FuseFSS DMPF gate for {fn_name!r}")

    edges = np.unique(np.round(edges * (1 << eff_poly)) / (1 << eff_poly))
    lo, hi = float(edges[0]), float(edges[-1])
    pieces = [(-np.inf, lo, tail_lo)]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        origin = round(0.5 * (float(a) + float(b)) * (1 << eff_poly)) / (
            1 << eff_poly
        )
        pieces.append(
            (float(a), origin, _fit_uniform(fn, float(a), float(b), origin, d))
        )
    pieces.append((hi, hi, tail_hi))
    return pieces


SPEC_KEYS = (
    "degree",
    "intervals",
    "bound",
    "input_bits",
    "coeff_bits",
    "poly_bits",
)


def power_params(fn_name, fcfg, f):
    """DMPF parameters for `reciprocal`, `reciprocal_ge1`, and `inv_sqrt`."""
    power, ge1, min_exp = POWER_GATES[fn_name]
    f_int = int(f)
    poly_bits = int(getattr(fcfg, "dmpf_poly_bits", 16) or 16)
    eff_poly = min(f_int, poly_bits)
    max_log2 = 0 if ge1 else int(math.ceil(-power * (-min_exp)))
    scale = min(56, 58 - max_log2)
    return {
        "degree": 2,
        "intervals": int(getattr(fcfg, "dmpf_intervals", 36) or 36),
        "bound": float(2.0 ** int(fcfg.lut_max_bits)),
        "input_bits": int(fcfg.dmpf_input_bits),
        "coeff_bits": scale - 2 * eff_poly,
        "poly_bits": poly_bits,
    }


@functools.lru_cache(maxsize=64)
def _spec_cached(fn_name, items, precision_bits):
    params = dict(items)
    f = int(precision_bits)
    d = int(params["degree"])
    if not 1 <= d <= VDCF_MAX_PAYLOAD - 1:
        raise ValueError(
            f"functions.{fn_name}.dmpf_degree must be in [1, "
            f"{VDCF_MAX_PAYLOAD - 1}], got {d}"
        )
    in_bits = int(params["input_bits"])
    raw_pb = params.get("poly_bits")
    poly_bits = f if raw_pb is None else int(raw_pb)
    if poly_bits < 0:
        raise ValueError(f"dmpf_poly_bits must be >= 0, got {poly_bits}")
    eff_poly = min(f, poly_bits)
    nbits = eff_poly + in_bits + 1
    if nbits > 60 or f + in_bits + 1 > 64:
        raise ValueError(
            f"FuseFSS gate bit-width (f={f}, poly={eff_poly}, "
            f"input_bits={in_bits}) exceeds 64-bit ring"
        )
    scale = d * eff_poly + int(params["coeff_bits"])
    if scale > 60:
        raise ValueError(f"FuseFSS gate scale {scale} exceeds 60 bits")

    bias = 1 << (nbits - 1)
    starts, origins, coeffs = [], [], []
    for start, origin, coef in _build_pieces(fn_name, params, eff_poly):
        s_raw = (
            -bias
            if np.isinf(start)
            else int(round(float(start) * (1 << eff_poly)))
        )
        o_raw = int(round(float(origin) * (1 << eff_poly)))
        if not -bias <= s_raw < bias or not -bias <= o_raw < bias:
            raise ValueError(
                f"functions.{fn_name} piece exceeds 2^dmpf_input_bits"
            )
        row = [0] * (d + 1)
        for k, c in enumerate(coef[: d + 1]):
            row[k] = int(round(float(c) * 2.0 ** (scale - k * eff_poly)))
        starts.append(s_raw + bias)
        origins.append(o_raw + bias)
        coeffs.append(row)

    order = np.argsort(np.array(starts, dtype=np.uint64))
    starts = np.array(starts, dtype=np.uint64)[order]
    origins = np.array(origins, dtype=np.int64)[order]
    coeffs = np.array(coeffs, dtype=np.int64)[order]
    if int(starts[0]) != 0 or len(np.unique(starts)) != len(starts):
        raise ValueError(f"{fn_name}: invalid DMPF partition starts")
    poly_shift = f - eff_poly
    return starts, origins, coeffs, nbits, scale, poly_shift


def fusefss_spec(fn_name, params, precision_bits):
    """Return `(starts, origins, coeffs, nbits, scale, poly_shift)`."""
    items = tuple((k, params.get(k)) for k in SPEC_KEYS)
    return _spec_cached(fn_name, items, int(precision_bits))


def spec_args(fn_name, params, precision_bits):
    """Plain scalar tuple identifying a FuseFSS DMPF gate for the dealer."""
    f = int(precision_bits)
    pb = f if params.get("poly_bits") is None else int(params["poly_bits"])
    return (
        str(fn_name),
        int(params["degree"]),
        int(params["intervals"]),
        float(params["bound"]),
        int(params["input_bits"]),
        int(params["coeff_bits"]),
        f,
        pb,
    )


def spec_from_args(
    fn_name,
    degree,
    intervals,
    bound,
    input_bits,
    coeff_bits,
    f,
    poly_bits=None,
):
    """Inverse of `spec_args`: return `fusefss_spec` outputs."""
    pb = f if poly_bits is None else poly_bits
    params = {
        "degree": degree,
        "intervals": intervals,
        "bound": bound,
        "input_bits": input_bits,
        "coeff_bits": coeff_bits,
        "poly_bits": pb,
    }
    return fusefss_spec(fn_name, params, f)


def params_from_cfg(fcfg):
    """Read DMPF gate parameters from a `cfg.functions.<fn>` node."""
    return {k: getattr(fcfg, f"dmpf_{k}", None) for k in SPEC_KEYS}


def valid_upper_bound(fcfg, precision_bits):
    """Strict upper bound of the gate's exact input domain."""
    in_bits = int(fcfg.dmpf_input_bits)
    f = int(precision_bits)
    raw_pb = getattr(fcfg, "dmpf_poly_bits", None)
    eff_poly = f if raw_pb is None else min(f, int(raw_pb))
    delta = (1.0 / (1 << eff_poly)) if eff_poly < f else 0.0
    return float(2**in_bits) - delta


def fusefss_key_bits(n, m_pieces, p, nbits):
    """One party's key size in bits for `n` `m_pieces`-cutpoint DMPF gates."""
    cw_lvls = vdcf_cw_levels(nbits)
    n_leaves = vdcf_n_leaves(nbits)
    per_dcf = cw_lvls * 128 + (cw_lvls + n_leaves) * p * 64
    return n * (m_pieces * per_dcf + (1 + p) * 64)


def accepts_input_precision(params, p_in, f):
    """True if a DMPF gate can consume an input at precision `p_in` directly."""
    from prix.config import cfg

    p_in, f = int(p_in), int(f)
    if p_in == f:
        return True
    if p_in < f or cfg.encoder.truncation != "prob":
        return False
    pb = params.get("poly_bits")
    eff_poly = p_in if pb is None else min(p_in, int(pb))
    return (
        p_in + int(params["input_bits"]) + 1 <= 64
        and eff_poly + int(params["input_bits"]) + 1 <= 60
        and eff_poly < p_in
    )


_DMPF_MAX_DCFS = 1 << 16  # <= 65,536 DCFs (~50 MB) live in RAM at a time


def dmpf_gate(x, fn_name, params):
    """Evaluate FuseFSS `m`-cutpoint DMPF gate for `fn_name` on `Array` `x`."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.array import _to_base_precision
    from prix.config import cfg
    from prix.dealer import get_dealer

    comm.check_fss_parties()
    ws = comm.get().get_world_size()
    if ws != 2:
        raise ValueError(
            "FuseFSS DMPF gates (method: 'fusefss') are 2-party only, got "
            f"world_size={ws}."
        )
    f_out = int(cfg.encoder.precision_bits)
    if not accepts_input_precision(params, int(x.precision), f_out):
        x = _to_base_precision(x)
        if int(x.precision) < f_out:
            x = x.clone()
            x.encode_(f_out)
    f = int(x.precision)
    starts, _, coeffs, nbits, scale, poly_shift = fusefss_spec(
        fn_name, params, f
    )
    if poly_shift > 0 and cfg.encoder.truncation != "prob":
        raise ValueError(
            f"Reduced-precision FuseFSS DMPF gates (poly_shift={poly_shift}) "
            "locally shift the opened masked input and realize only Curl's "
            "cutoff-revealing functionality; set encoder.truncation='prob' or "
            f"set dmpf_poly_bits={f}."
        )
    if scale < f_out:
        raise ValueError(f"FuseFSS gate scale {scale} < precision {f_out}")
    shape = x.size()
    flat = x.share.reshape(-1)
    n_elems = int(flat.size)
    if n_elems == 0:
        out = x.clone()
        out.precision = f_out
        return out
    s_args = spec_args(fn_name, params, f)
    m_pieces = int(starts.shape[0])
    party_id = comm.get().get_rank()
    dealer = get_dealer()
    chunk_n = max(1, _DMPF_MAX_DCFS // m_pieces)
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        if n_elems <= chunk_n:
            dealer.generate_fusefss_key(tuple(shape), *s_args, device=x.device)
            comm.get().all_reduce(_MetaShare((n_elems,), np.int64), op="sum")
        else:
            dealer.generate_fusefss_key(
                tuple(shape), *s_args, step="mask", device=x.device
            )
            comm.get().all_reduce(_MetaShare((n_elems,), np.int64), op="sum")
            for off in range(0, n_elems, chunk_n):
                c_len = min(chunk_n, n_elems - off)
                dealer.generate_fusefss_key(
                    (c_len,),
                    *s_args,
                    step=("chunk", off, n_elems),
                    device=x.device,
                )
        out = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=f_out,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return out.trunc_pr(62, scale - f_out)

    if n_elems <= chunk_n:
        r_sh, base_sh, s_init, cw_all, v_cw_all, g_cw = (
            dealer.generate_fusefss_key(tuple(shape), *s_args, device=x.device)
        )
        x_hat = comm.get().all_reduce(flat + r_sh.reshape(-1), op="sum")
        y = dmpf_eval_jit(
            x_hat,
            base_sh,
            s_init,
            cw_all,
            v_cw_all,
            g_cw,
            party_id,
            m_pieces,
            nbits,
            poly_shift,
        )
    else:
        r_sh = dealer.generate_fusefss_key(
            tuple(shape), *s_args, step="mask", device=x.device
        )
        x_hat = comm.get().all_reduce(flat + r_sh.reshape(-1), op="sum")
        del r_sh
        y_parts = []
        for off in range(0, n_elems, chunk_n):
            c_len = min(chunk_n, n_elems - off)
            base_sh, s_init, cw_all, v_cw_all, g_cw = (
                dealer.generate_fusefss_key(
                    (c_len,),
                    *s_args,
                    step=("chunk", off, n_elems),
                    device=x.device,
                )
            )
            xh_c = x_hat[off : off + c_len]
            if c_len < chunk_n:
                pad_c = chunk_n - c_len
                pad_m = pad_c * m_pieces
                xh_c = jnp.pad(xh_c, (0, pad_c))
                base_sh = jnp.pad(base_sh, ((0, pad_c), (0, 0)))
                s_init = jnp.pad(s_init, ((0, 0), (0, pad_m)))
                cw_all = jnp.pad(cw_all, ((0, 0), (0, 0), (0, pad_m)))
                v_cw_all = jnp.pad(v_cw_all, ((0, 0), (0, pad_m), (0, 0)))
                g_cw = jnp.pad(g_cw, ((0, pad_m), (0, 0), (0, 0)))
            y_c = dmpf_eval_jit(
                xh_c,
                base_sh,
                s_init,
                cw_all,
                v_cw_all,
                g_cw,
                party_id,
                m_pieces,
                nbits,
                poly_shift,
            )
            y_parts.append(y_c[:c_len] if c_len < chunk_n else y_c)
            del base_sh, s_init, cw_all, v_cw_all, g_cw
        y = jnp.concatenate(y_parts, axis=0)
    out = Array.from_shares(
        y.reshape(shape),
        precision=f_out,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    return out.trunc_pr(62, scale - f_out)


def power_gate(x, fn_name, fcfg):
    """Evaluate FuseFSS's log-spaced DMPF gate for `reciprocal` / `inv_sqrt`."""
    from prix.config import cfg

    f = int(cfg.encoder.precision_bits)
    return dmpf_gate(x, fn_name, power_params(fn_name, fcfg, f))

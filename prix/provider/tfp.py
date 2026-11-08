#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Trusted First Party (simulated dealer) provider and fused PRG kernels."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import replicated_device
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.provider.base import TupleProvider
from prix.provider.base import _acct_fss_key
from prix.provider.base import _acct_preproc
from prix.provider.base import _check_trig_period
from prix.provider.base import _get_prng_offsets
from prix.provider.base import _place_tuple
from prix.provider.base import _przs_np
from prix.provider.base import _share_batch
from prix.provider.base import _share_batch_np
from prix.provider.base import _wrap_shares
from prix.provider.ring import _eval_ring_op
from prix.provider.ring import _int64_matmul
from prix.random import _sm64_raw
from prix.random import count_wraps
from prix.random import generate_kbit_random_tensor_np
from prix.random import generate_permutation
from prix.random import generate_random_ring_element
from prix.random import generate_random_ring_element_np
from prix.random import prng_jit


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _tfp_mul_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = a * b
        return diff_a + a, diff_b + b, diff_c + c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _tfp_matmul_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = _int64_matmul(a, b)
        return diff_a + a, diff_b + b, diff_c + c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("s0_shape", "c_shape", "is_rank0"))
def _tfp_linear_matmul_jit(
    w_plain, c_loc, c0, c1, s_loc, s0, s1, s0_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_c = diff_all[n0:].reshape(c_shape)
    if is_rank0:
        a = _sm64_raw(s_loc, c_loc, s0_shape)
        c = _int64_matmul(a, w_plain)
        return diff_a + a, diff_c + c
    return diff_a, diff_c


@prng_jit(static_argnames=("s0_shape", "c_shape", "is_rank0"))
def _tfp_linear_mul_jit(
    w_plain, c_loc, c0, c1, s_loc, s0, s1, s0_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_c = diff_all[n0:].reshape(c_shape)
    if is_rank0:
        a = _sm64_raw(s_loc, c_loc, s0_shape)
        c = a * w_plain
        return diff_a + a, diff_c + c
    return diff_a, diff_c


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_mul_triple_and_pre_jit(
    x_share, y_share, c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0
):
    diff = _sm64_raw(s0, c0, (3, *shape)) - _sm64_raw(s1, c1, (3, *shape))
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (2, *shape))
        a_sh = diff[0] + ab[0]
        b_sh = diff[1] + ab[1]
        c_sh = diff[2] + ab[0] * ab[1]
    else:
        a_sh, b_sh, c_sh = diff[0], diff[1], diff[2]
    ed_share = jnp.stack([x_share - a_sh, y_share - b_sh], axis=0)
    return ed_share, a_sh, b_sh, c_sh


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_square_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    diff = _sm64_raw(s0, c0, (2, *shape)) - _sm64_raw(s1, c1, (2, *shape))
    if is_rank0:
        r = _sm64_raw(s_loc, c_loc, shape)
        return diff[0] + r, diff[1] + (r * r)
    return diff[0], diff[1]


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_square_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0
):
    diff = _sm64_raw(s0, c0, (2, *shape)) - _sm64_raw(s1, c1, (2, *shape))
    if is_rank0:
        r = _sm64_raw(s_loc, c_loc, shape)
        r_sh = diff[0] + r
        r2_sh = diff[1] + (r * r)
    else:
        r_sh, r2_sh = diff[0], diff[1]
    return x_share - r_sh, r_sh, r2_sh


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _tfp_binary_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) ^ _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = a & b
        return diff_a ^ a, diff_b ^ b, diff_c ^ c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("shape", "k_rounds", "is_rank0"))
def _tfp_spk_triples_jit(
    c_loc, c0, c1, s_loc, s0, s1, shape, k_rounds, is_rank0
):
    a_shape = (k_rounds,) + shape
    b_shape = (k_rounds, 2) + shape
    n_a = int(np.prod(a_shape))
    n_b = int(np.prod(b_shape))
    tot = n_a + 2 * n_b
    diff_all = _sm64_raw(s0, c0, (tot,)) ^ _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n_a].reshape(a_shape)
    diff_b = diff_all[n_a : n_a + n_b].reshape(b_shape)
    diff_c = diff_all[n_a + n_b :].reshape(b_shape)
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (n_a + n_b,))
        a = ab[:n_a].reshape(a_shape)
        b = ab[n_a:].reshape(b_shape)
        c = a[:, None] & b
        return diff_a ^ a, diff_b ^ b, diff_c ^ c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("shape", "k_rounds", "is_rank0"))
def _tfp_ltz_rng_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, k_rounds, is_rank0
):
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    a_shape = (k_rounds,) + shape
    b_shape = (k_rounds, 2) + shape
    n_a = k_rounds * n
    n_b = k_rounds * 2 * n
    tot_bin = 3 * n + n_a + 2 * n_b
    tot_all = tot_bin + 2 * n

    u0 = _sm64_raw(s0, c0, (tot_all,))
    u1 = _sm64_raw(s1, c1, (tot_all,))
    diff_xor = u0 ^ u1
    diff_rA = (u0[tot_bin : tot_bin + n] - u1[tot_bin : tot_bin + n]).reshape(
        shape
    )
    diff_rB = diff_xor[tot_bin + n : tot_bin + 2 * n].reshape(shape)

    diff_a0 = diff_xor[:n].reshape(shape)
    diff_b0 = diff_xor[n : 2 * n].reshape(shape)
    diff_c0 = diff_xor[2 * n : 3 * n].reshape(shape)
    off = 3 * n
    diff_a = diff_xor[off : off + n_a].reshape(a_shape)
    diff_b = diff_xor[off + n_a : off + n_a + n_b].reshape(b_shape)
    diff_c = diff_xor[off + n_a + n_b : tot_bin].reshape(b_shape)

    if is_rank0:
        loc = _sm64_raw(s_loc, c_loc, (2 * n + n_a + n_b + n,))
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
def _tfp_b2a_rng_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    u0 = _sm64_raw(s0, c0, (2, *shape))
    u1 = _sm64_raw(s1, c1, (2, *shape))
    diff_a = u0[0] - u1[0]
    diff_b = u0[1] ^ u1[1]
    if is_rank0:
        r = _sm64_raw(s_loc, c_loc, shape) & jnp.int64(1)
        return diff_a + r, diff_b ^ r
    return diff_a, diff_b


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_wrap_rng_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    diff = _sm64_raw(s0, c0, (2, *shape)) - _sm64_raw(s1, c1, (2, *shape))
    if is_rank0:
        r_loc = _sm64_raw(s_loc, c_loc, shape)
        r0 = diff[0] + r_loc
        r1 = -diff[0]
        theta_r = ((r0 > 0) & (r1 > 0) & (r_loc < 0)).astype(DATATYPE) - (
            (r0 < 0) & (r1 < 0) & (r_loc > 0)
        ).astype(DATATYPE)
        return r0, diff[1] + theta_r
    return diff[0], diff[1]


@prng_jit(static_argnames=("t_shape", "lut_size", "is_rank0"))
def _tfp_one_hot_jit(c_loc, c0, c1, s_loc, s0, s1, t_shape, lut_size, is_rank0):
    n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
    oh_shape = (n_elem, lut_size)
    tot = n_elem + n_elem * lut_size
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_r = diff_all[:n_elem].reshape(t_shape)
    diff_oh = diff_all[n_elem:].reshape(oh_shape)
    if is_rank0:
        # The additive mask r must be (statistically) uniform over a range much
        # larger than |x| so that opening z = x - r hides x. We draw r uniformly
        # from [0, 2^61): this hides any |x| << 2^61 with statistical distance
        # |x| / 2^61, and since x - r never wraps mod 2^64, (x - r) mod lut_size
        # stays exact for every LUT size (power of two or not).
        r = _sm64_raw(s_loc, c_loc, t_shape) & jnp.int64((1 << 61) - 1)
        r_clear = r % jnp.int64(lut_size)
        r_share = diff_r + r
        oh_share = diff_oh.at[jnp.arange(n_elem), r_clear.reshape(-1)].add(1)
        return r_share, oh_share
    return diff_r, diff_oh


@prng_jit(static_argnames=("shape", "l_minus_m", "m", "is_rank0"))
def _tfp_egk_rng_jit(
    c_loc, c0, c1, s_loc, s0, s1, shape, l_minus_m, m, is_rank0
):
    diff = _sm64_raw(s0, c0, (3, *shape)) - _sm64_raw(s1, c1, (3, *shape))
    if is_rank0:
        loc = _sm64_raw(s_loc, c_loc, (3, *shape))
        r = loc[0] & jnp.int64((1 << l_minus_m) - 1)
        rp = loc[1] & jnp.int64((1 << m) - 1)
        b = loc[2] & jnp.int64(1)
        return diff[0] + r, diff[1] + rp, diff[2] + b
    return diff[0], diff[1], diff[2]


@prng_jit(static_argnames=("shape", "l_bits", "m", "is_rank0"))
def _tfp_egk_rng_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, l_bits, m, is_rank0
):
    l_minus_m = l_bits - m
    diff = _sm64_raw(s0, c0, (3, *shape)) - _sm64_raw(s1, c1, (3, *shape))
    if is_rank0:
        loc = _sm64_raw(s_loc, c_loc, (3, *shape))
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


@prng_jit(static_argnames=("n", "lay", "mode", "is_rank0"))
def _tfp_onehot_cmp_jit(c_loc, c0, c1, s_loc, s0, s1, n, lay, mode, is_rank0):
    from prix import onehot_cmp

    k_masks = 1
    if mode in ("ltz_abs_lt", "ltz_abs_lt_neg"):
        k_masks = 3
    elif str(mode).startswith("multi_"):
        k_masks = int(str(mode)[6:])
    is_vec_m = mode not in ("cmp", "relu")
    m_shape = (n, k_masks) if is_vec_m else (n,)

    if mode == "cmp":
        width = onehot_cmp.v2_material_width(lay, include_fused_relu=False)
    elif mode == "relu":
        width = onehot_cmp.v2_material_width(lay, include_fused_relu=True)
    elif mode == "ltz_abs_lt":
        width = onehot_cmp.v2_ltz_abs_lt_width(lay, with_neg=False)
    elif mode == "ltz_abs_lt_neg":
        width = onehot_cmp.v2_ltz_abs_lt_width(lay, with_neg=True)
    elif str(mode).startswith("multi_"):
        width = lay.total_words + k_masks * len(lay.monos)
    else:
        raise ValueError(f"Unknown onehot_cmp mode: {mode}")

    tw = lay.total_words
    tot = n * (1 + k_masks + width)
    a0, a1 = _sm64_raw(s0, c0, (tot,)), _sm64_raw(s1, c1, (tot,))
    d_r = (a0 - a1)[:n]
    d_m_flat = (a0 ^ a1)[n : n * (1 + k_masks)]
    d_m = d_m_flat.reshape(m_shape) if is_vec_m else d_m_flat
    blk0 = a0[n * (1 + k_masks) :].reshape(n, width)
    blk1 = a1[n * (1 + k_masks) :].reshape(n, width)
    d_blk = jnp.concatenate(
        [blk0[:, :tw] ^ blk1[:, :tw], blk0[:, tw:] - blk1[:, tw:]], axis=1
    )
    if is_rank0:
        rm = _sm64_raw(s_loc, c_loc, (n * (1 + k_masks),))
        r = rm[:n]
        m = rm[n:].reshape(m_shape) if is_vec_m else rm[n:]
        if mode == "cmp":
            val = onehot_cmp.cdf_dealer_material(
                r, m, lay, include_fused_relu=False
            )
        elif mode == "relu":
            val = onehot_cmp.cdf_dealer_material(
                r, m, lay, include_fused_relu=True
            )
        elif mode == "ltz_abs_lt":
            val = onehot_cmp.cdf_ltz_abs_lt_dealer_material(
                r, m, lay, with_neg=False
            )
        elif mode == "ltz_abs_lt_neg":
            val = onehot_cmp.cdf_ltz_abs_lt_dealer_material(
                r, m, lay, with_neg=True
            )
        elif str(mode).startswith("multi_"):
            val = onehot_cmp.cdf_multi_dealer_material(r, m, lay)
        else:
            raise ValueError(f"Unknown onehot_cmp mode: {mode}")
        blk = jnp.concatenate(
            [d_blk[:, :tw] ^ val[:, :tw], d_blk[:, tw:] + val[:, tw:]], axis=1
        )
        return d_r + r, d_m ^ m, blk
    return d_r, d_m, d_blk


@functools.partial(
    jax.jit,
    static_argnames=(
        "shape",
        "period_scaled",
        "period_f",
        "terms",
        "scale",
        "is_rank0",
    ),
)
def _tfp_trig_triple_jit(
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
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_t = diff_all[:n0].reshape(shape)
    diff_u = diff_all[n0 : n0 + n_uv].reshape(uv_shape)
    diff_v = diff_all[n0 + n_uv :].reshape(uv_shape)
    if is_rank0:
        # t is uniform over the whole ring, so delta = x - t is uniform
        # (perfect masking); the series only needs t mod P*2^f, which is
        # consistent because P*2^f divides 2^64.
        t = _sm64_raw(s_loc, c_loc, shape)
        t_mod = jnp.mod(t, jnp.int64(period_scaled)).astype(
            jnp.float32
        ) / jnp.float32(scale)
        ks = jnp.arange(1, terms + 1, dtype=jnp.float32) * jnp.float32(
            2.0 * np.pi / period_f
        )
        angles = jnp.tensordot(ks, t_mod, axes=0)
        u = jnp.round(jnp.sin(angles) * jnp.float32(scale)).astype(DATATYPE)
        v = jnp.round(jnp.cos(angles) * jnp.float32(scale)).astype(DATATYPE)
        return diff_t + t, diff_u + u, diff_v + v
    return diff_t, diff_u, diff_v


class TrustedFirstParty(TupleProvider):
    """Trusted First Party (party 0) provider for correlated randomness."""

    NAME = "TFP"

    def generate_additive_triple(
        self, size0, size1, op="mul", device=None, *args, **kwargs
    ):
        """Generate an arithmetic Beaver triple `(a, b, c = op(a, b))`."""
        s0, s1 = tuple(size0), tuple(size1)
        is_rank0 = self.rank == 0
        if op == "mul":
            c_shape = jnp.broadcast_shapes(s0, s1)
            _acct_preproc(
                64
                * (int(np.prod(s0)) + int(np.prod(s1)) + int(np.prod(c_shape)))
            )
            if use_fused_kernels():
                n0 = int(np.prod(s0)) if len(s0) > 0 else 1
                n1 = int(np.prod(s1)) if len(s1) > 0 else 1
                n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
                c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                    n0 + n1 + n2, n0 + n1 if is_rank0 else 0
                )
                shares = _tfp_mul_triple_jit(
                    c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
                )
                return _wrap_shares(
                    shares,
                    ("arithmetic", "arithmetic", "arithmetic"),
                    device=device,
                )
            if is_rank0:
                a_np = generate_random_ring_element_np(s0, device=device)
                b_np = generate_random_ring_element_np(s1, device=device)
                c_np = a_np * b_np
                tensors = [a_np, b_np, c_np]
            else:
                tensors = [None, None, None]
            return tuple(
                _share_batch_np(
                    tensors,
                    (s0, s1, c_shape),
                    ("arithmetic", "arithmetic", "arithmetic"),
                    device=device,
                )
            )

        if op == "matmul":
            c_shape = jnp.broadcast_shapes(s0[:-2], s1[:-2]) + (s0[-2], s1[-1])
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n1 = int(np.prod(s1)) if len(s1) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n1 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n1 + n2, n0 + n1 if is_rank0 else 0
            )
            shares = _tfp_matmul_triple_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
            )
            return _wrap_shares(
                shares,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )

        if is_rank0:
            dev_a = device[0] if isinstance(device, (tuple, list)) else device
            dev_b = device[1] if isinstance(device, (tuple, list)) else device
            a = generate_random_ring_element(s0, device=dev_a)
            b = generate_random_ring_element(s1, device=dev_b)
            c = _eval_ring_op(op, a, b, *args, **kwargs)
            tensors = [a, b, c]
            c_shape = c.shape
        else:
            tensors = [None, None, None]
            a_dummy = jnp.zeros(s0, dtype=DATATYPE)
            b_dummy = jnp.zeros(s1, dtype=DATATYPE)
            c_shape = _eval_ring_op(op, a_dummy, b_dummy, *args, **kwargs).shape
        shapes = (s0, s1, c_shape)
        _acct_preproc(64 * sum(int(np.prod(s)) for s in shapes))
        return tuple(
            _share_batch(
                tensors,
                shapes,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        )

    def square(self, size, device=None):
        """Generate a Beaver square tuple `(r, r^2)`."""
        shape = tuple(size)
        is_rank0 = self.rank == 0
        _acct_preproc(64 * 2 * int(np.prod(shape)))
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                2 * n, n if is_rank0 else 0
            )
            shares = _tfp_square_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )
        if is_rank0:
            r_np = generate_random_ring_element_np(shape, device=device)
            r2_np = r_np * r_np
            tensors = [r_np, r2_np]
        else:
            tensors = [None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (shape, shape),
                ("arithmetic", "arithmetic"),
                device=device,
            )
        )

    def generate_binary_triple(self, size0, size1, device=None):
        """Generate a binary Beaver triple `(a, b, a & b)`."""
        s0, s1 = tuple(size0), tuple(size1)
        c_shape = jnp.broadcast_shapes(s0, s1)
        is_rank0 = self.rank == 0
        _acct_preproc(
            64 * (int(np.prod(s0)) + int(np.prod(s1)) + int(np.prod(c_shape)))
        )
        if use_fused_kernels():
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n1 = int(np.prod(s1)) if len(s1) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n1 + n2, n0 + n1 if is_rank0 else 0
            )
            shares = _tfp_binary_triple_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("binary", "binary", "binary"), device=device
            )
        if is_rank0:
            a_np = generate_kbit_random_tensor_np(s0, device=device)
            b_np = generate_kbit_random_tensor_np(s1, device=device)
            c_np = a_np & b_np
            tensors = [a_np, b_np, c_np]
        else:
            tensors = [None, None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (s0, s1, c_shape),
                ("binary", "binary", "binary"),
                device=device,
            )
        )

    def generate_spk_triples(self, shape, k_rounds=6, device=None):
        """Generate batched binary triples for SPK prefix-AND evaluation."""
        s = tuple(shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(s)) if len(s) > 0 else 1
        n_a = k_rounds * n
        n_b = k_rounds * 2 * n
        _acct_preproc(64 * (n_a + 2 * n_b))
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n_a + 2 * n_b, (n_a + n_b) if is_rank0 else 0
        )
        a_sh, b_sh, c_sh = _tfp_spk_triples_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, s, k_rounds, is_rank0
        )
        return (
            to_jax(a_sh, device=device, dtype=DATATYPE),
            to_jax(b_sh, device=device, dtype=DATATYPE),
            to_jax(c_sh, device=device, dtype=DATATYPE),
        )

    def generate_ltz_rng_and_pre(self, x_share, k_rounds=6):
        """Generate LTZ preprocessing and precompute the masked input."""
        s = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(s)) if len(s) > 0 else 1
        n_a = k_rounds * n
        n_b = k_rounds * 2 * n
        tot_przs = 5 * n + n_a + 2 * n_b
        tot_loc = (3 * n + n_a + n_b) if is_rank0 else 0
        _acct_preproc(64 * tot_przs)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(tot_przs, tot_loc)
        return _tfp_ltz_rng_and_pre_jit(
            x_share, c_loc, c0, c1, s_loc, sd0, sd1, s, k_rounds, is_rank0
        )

    def generate_mul_triple_and_pre(self, x_share, y_share):
        """Generate a multiplication triple and precompute `(x - a, y - b)`."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        _acct_preproc(64 * 3 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            3 * n, 2 * n if is_rank0 else 0
        )
        return _tfp_mul_triple_and_pre_jit(
            x_share, y_share, c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
        )

    def square_and_pre(self, x_share):
        """Generate a square tuple and precompute `x - r`."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        _acct_preproc(64 * 2 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            2 * n, n if is_rank0 else 0
        )
        return _tfp_square_and_pre_jit(
            x_share, c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
        )

    def egk_rng_and_pre(self, x_share, l_bits, m):
        """Generate EGK truncation masks and precompute the masked input."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        # r (l_bits - m bits), r' (m bits), b (1 bit)
        _acct_preproc((int(l_bits) + 1) * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            3 * n, 3 * n if is_rank0 else 0
        )
        return _tfp_egk_rng_and_pre_jit(
            x_share,
            c_loc,
            c0,
            c1,
            s_loc,
            sd0,
            sd1,
            shape,
            int(l_bits),
            int(m),
            is_rank0,
        )

    def wrap_rng(self, size, device=None):
        """Generate a random ring element `r` and its wrap count `theta_r`."""
        from prix.array import Array

        num_parties = comm.get().get_world_size()
        if num_parties == 2:
            shape = tuple(size)
            is_rank0 = self.rank == 0
            _acct_preproc(64 * 2 * int(np.prod(shape)))
            if use_fused_kernels():
                n = int(np.prod(shape)) if len(shape) > 0 else 1
                c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                    2 * n, n if is_rank0 else 0
                )
                shares = _tfp_wrap_rng_jit(
                    c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
                )
                return _wrap_shares(
                    shares, ("arithmetic", "arithmetic"), device=device
                )
            diff_r = _przs_np(shape, "arithmetic")
            diff_theta = _przs_np(shape, "arithmetic")
            if is_rank0:
                r_loc = generate_random_ring_element_np(shape, device=device)
                r0 = diff_r + r_loc
                r1 = -diff_r
                theta_r = ((r0 > 0) & (r1 > 0) & (r_loc < 0)).astype(
                    np.int64
                ) - ((r0 < 0) & (r1 < 0) & (r_loc > 0)).astype(np.int64)
                shares = (r0, diff_theta + theta_r)
            else:
                shares = (diff_r, diff_theta)
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )

        if self.rank == 0:
            r = [
                generate_random_ring_element(size, device=device)
                for _ in range(num_parties)
            ]
            theta_r = count_wraps(r)
        else:
            r = None
            theta_r = jnp.zeros(size, dtype=DATATYPE)

        shares = comm.get().scatter(r, 0)
        r_shared = Array.from_shares(shares, precision=0, device=device)
        theta_r_shared = Array(theta_r, precision=0, src=0, device=device)
        return r_shared, theta_r_shared

    def B2A_rng(self, size, device=None):  # noqa: N802
        """Generate correlated arithmetic and binary shares of a random bit."""
        shape = tuple(size)
        is_rank0 = self.rank == 0
        _acct_preproc(65 * int(np.prod(shape)))  # 1 ring share + 1 binary share
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                2 * n, n if is_rank0 else 0
            )
            shares = _tfp_b2a_rng_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
            )
            return _wrap_shares(shares, ("arithmetic", "binary"), device=device)
        if is_rank0:
            r_np = generate_kbit_random_tensor_np(
                shape, bitlength=1, device=device
            )
            tensors = [r_np, r_np]
        else:
            tensors = [None, None]
        return tuple(
            _share_batch_np(
                tensors, (shape, shape), ("arithmetic", "binary"), device=device
            )
        )

    def generate_one_hot(self, tensor_size, lut_size, device=None):
        """Generate a random mask `r` and one-hot shares of `r mod lut_size`."""
        t_shape = tuple(tensor_size)
        n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
        lut_sz = int(lut_size)
        is_rank0 = self.rank == 0
        _acct_preproc(64 * (n_elem + n_elem * lut_sz))
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n_elem + n_elem * lut_sz, n_elem if is_rank0 else 0
        )
        r_sh, oh_sh = _tfp_one_hot_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, t_shape, lut_sz, is_rank0
        )
        return _wrap_shares(
            (r_sh, oh_sh),
            ("arithmetic", "arithmetic"),
            device=(device, replicated_device(device)),
        )

    def generate_onehot_cmp(
        self, n, kind, nbits, chunk_bits=0, mode="cmp", device=None
    ):
        """Generate one-hot comparison material for n elements.

        Returns the dealer material of `prix.onehot_cmp`: (r arithmetic,
        m binary, packed cdf|rest block).
        """
        from prix import onehot_cmp

        n = int(n)
        lay = onehot_cmp.resolve_v2_layout(kind, int(nbits), int(chunk_bits))
        k_masks = 1
        if mode in ("ltz_abs_lt", "ltz_abs_lt_neg"):
            k_masks = 3
        elif str(mode).startswith("multi_"):
            k_masks = int(str(mode)[6:])

        if mode == "cmp":
            width = onehot_cmp.v2_material_width(lay, include_fused_relu=False)
            bits = onehot_cmp.v2_preproc_bits(lay, n, False)
        elif mode == "relu":
            width = onehot_cmp.v2_material_width(lay, include_fused_relu=True)
            bits = onehot_cmp.v2_preproc_bits(lay, n, True)
        elif mode == "ltz_abs_lt":
            width = onehot_cmp.v2_ltz_abs_lt_width(lay, with_neg=False)
            bits = onehot_cmp.v2_ltz_abs_lt_preproc_bits(lay, n, False)
        elif mode == "ltz_abs_lt_neg":
            width = onehot_cmp.v2_ltz_abs_lt_width(lay, with_neg=True)
            bits = onehot_cmp.v2_ltz_abs_lt_preproc_bits(lay, n, True)
        elif str(mode).startswith("multi_"):
            width = lay.total_words + k_masks * len(lay.monos)
            bits = onehot_cmp.v2_multi_preproc_bits(lay, n, k_masks)
        else:
            raise ValueError(f"Unknown onehot_cmp mode: {mode}")

        is_rank0 = self.rank == 0
        _acct_preproc(bits)
        tot = n * (1 + k_masks + width)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            tot, n * (1 + k_masks) if is_rank0 else 0
        )
        shares = _tfp_onehot_cmp_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, n, lay, str(mode), is_rank0
        )
        return _wrap_shares(
            shares, ("arithmetic", "binary", "arithmetic"), device=device
        )

    def egk_trunc_pr_rng(self, size, l_bits, m, device=None):
        """Generate EGK probabilistic truncation masks `(r, r_prime, b)`."""
        shape = tuple(size)
        is_rank0 = self.rank == 0
        # r (l_bits - m bits), r' (m bits), b (1 bit)
        _acct_preproc((int(l_bits) + 1) * int(np.prod(shape)))
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                3 * n, 3 * n if is_rank0 else 0
            )
            shares = _tfp_egk_rng_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                shape,
                int(l_bits - m),
                int(m),
                is_rank0,
            )
            return _wrap_shares(
                shares,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        if is_rank0:
            r_np = generate_kbit_random_tensor_np(
                shape, bitlength=l_bits - m, device=device
            )
            rp_np = generate_kbit_random_tensor_np(
                shape, bitlength=m, device=device
            )
            b_np = generate_kbit_random_tensor_np(
                shape, bitlength=1, device=device
            )
            tensors = [r_np, rp_np, b_np]
        else:
            tensors = [None, None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (shape, shape, shape),
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        )

    def generate_permutation(self, tensor_size, device=None):
        """Generate a random permutation shared by all MPC parties."""
        # Shared by all MPC parties (via the jointly-seeded "global" generator)
        # but unknown to the TTP / Fission evaluators; fresh on every call.
        import prix

        gen = prix.generators.get("global")
        if gen is None:
            raise RuntimeError(
                "prix.init() must be called before generating permutations"
            )
        return generate_permutation(tensor_size, generator=gen, device=device)

    def generate_trig_triple(self, size, period, terms, device=None):
        """Generate trigonometric triple `(t, sin(k*t), cos(k*t))`."""
        shape = tuple(size)
        n0 = int(np.prod(shape)) if len(shape) > 0 else 1
        terms_int = int(terms)
        n_uv = terms_int * n0
        prec = int(cfg.encoder.precision_bits)
        scale = 1 << prec
        period_f = float(period)
        period_scaled = int(round(period_f * scale))
        _check_trig_period(period_scaled)
        is_rank0 = self.rank == 0
        _acct_preproc(64 * (n0 + 2 * n_uv))
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n0 + 2 * n_uv, n0 if is_rank0 else 0
        )
        shares = _tfp_trig_triple_jit(
            c_loc,
            c0,
            c1,
            s_loc,
            sd0,
            sd1,
            shape,
            period_scaled,
            period_f,
            terms_int,
            scale,
            is_rank0,
        )
        return _wrap_shares(
            shares,
            ("arithmetic", "arithmetic", "arithmetic"),
            device=device,
            precision=prec,
        )

    def generate_linear_triple(
        self,
        size0,
        size1,
        op="matmul",
        device=None,
        _w_plain=None,
        _wview=None,
        _dev_b=None,
        *args,
        _w_src=0,
        **kwargs,
    ):
        """Generate a static-weight linear correlation `(a, c = op(a, W))`.

        `W` is a model weight parameter of shape `size1`. Only `a` and `c` are
        shared; in the online phase, only `x - a` is opened (0 online bytes for
        W).

        The simulated dealer's role is played by the party that holds W in
        plaintext, rank `_w_src` (the public `src` of
        `.make_private(src=...)`); it draws `a` locally and adds a.W to its
        share of `c`. Every party must pass the same `_w_src`.
        """
        s0, s1 = tuple(size0), tuple(size1)
        # "is_rank0" below means "plays the dealer for this weight"
        # (the plaintext holder).
        is_rank0 = self.rank == int(_w_src or 0)
        dev_a = device[0] if isinstance(device, (tuple, list)) else device
        dev_b = _dev_b if _dev_b is not None else dev_a
        if op == "matmul":
            c_shape = jnp.broadcast_shapes(s0[:-2], s1[:-2]) + (s0[-2], s1[-1])
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n2, n0 if is_rank0 else 0
            )
            w_arg = (
                _w_plain
                if (is_rank0 and _w_plain is not None)
                else to_jax(
                    jnp.zeros(s1, dtype=DATATYPE), device=dev_b, dtype=DATATYPE
                )
            )
            shares = _tfp_linear_matmul_jit(
                w_arg, c_loc, c0, c1, s_loc, sd0, sd1, s0, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )

        if op == "mul":
            c_shape = jnp.broadcast_shapes(s0, s1)
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n2, n0 if is_rank0 else 0
            )
            w_arg = (
                _w_plain
                if (is_rank0 and _w_plain is not None)
                else to_jax(
                    jnp.zeros(s1, dtype=DATATYPE), device=dev_b, dtype=DATATYPE
                )
            )
            shares = _tfp_linear_mul_jit(
                w_arg, c_loc, c0, c1, s_loc, sd0, sd1, s0, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )

        if is_rank0:
            a = generate_random_ring_element(s0, device=dev_a)
            w_arg = (
                _w_plain
                if _w_plain is not None
                else to_jax(
                    jnp.zeros(s1, dtype=DATATYPE), device=dev_b, dtype=DATATYPE
                )
            )
            c = _eval_ring_op(op, a, w_arg, *args, **kwargs)
            tensors = [a, c]
            c_shape = c.shape
        else:
            tensors = [None, None]
            a_dummy = jnp.zeros(s0, dtype=DATATYPE)
            b_dummy = jnp.zeros(s1, dtype=DATATYPE)
            c_shape = _eval_ring_op(op, a_dummy, b_dummy, *args, **kwargs).shape
        return tuple(
            _share_batch(
                tensors,
                (s0, c_shape),
                ("arithmetic", "arithmetic"),
                device=device,
                src=int(_w_src or 0),
            )
        )

    def generate_dcf_key(self, size, nbits=63, mode="ltz", device=None):
        """Generate correlated FSS/DCF comparison keys and masks.

        Supports `mode` in ('ltz', 'relu', 'ltz_abs_lt', 'multi_<M>').
        """
        import prix
        from prix.fss import _tfp_dcf_key_jit
        from prix.fss import dpf_cw_levels
        from prix.fss import fss_prg_lanes

        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        lanes = fss_prg_lanes()
        dpf_lvls = dpf_cw_levels(int(nbits), True)
        if mode.startswith("multi_"):
            m_multi = int(mode.split("_")[1])
            s_glob, c_glob = g_glob.next_offset(
                (3 + m_multi + 2 * (lanes - 1)) * n
            )
            k_przs = 2 + 2 * m_multi
            _acct_fss_key(
                n,
                dpf_levels=dpf_lvls,
                ring_elems=1 + m_multi,
                bit_elems=1 + m_multi,
            )
        elif mode == "ltz":
            s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
            k_przs = 4
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=2, bit_elems=2)
        elif mode == "relu":
            s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
            k_przs = 5
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=2)
        elif mode == "ltz_abs_lt_b2a":
            s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
            k_przs = 6
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=3)
        else:
            s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
            k_przs = 7
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=4, bit_elems=3)

        s0, c0 = g0.next_offset(k_przs * n)
        s1, c1 = g1.next_offset(k_przs * n)
        outs = _tfp_dcf_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(nbits),
            str(mode),
            is_rank0,
            lanes,
        )
        return _place_tuple(outs, shape, device=device)

    def generate_sigma_tr_key(self, size, j_depth, device=None, with_msb=False):
        """Generate the key for SIGMA's 1-round faithful Truncate-Reduce.

        Includes shares of the mask `r` and of `r >> j_depth`, plus a
        single-path `j_depth`-level arithmetic DCF key for the carry
        `1{x_hat_lo < r_lo}`; with `with_msb`, also shares of MSB(r) for
        SIGMA's arithmetic right shift with input gap (`fss.sigma_ars_trunc`).
        """
        import prix
        from prix.fss import _tfp_sigma_tr_key_jit

        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        s_glob, c_glob = g_glob.next_offset(5 * n)
        k = 3 if with_msb else 2
        s0, c0 = g0.next_offset(k * n)
        s1, c1 = g1.next_offset(k * n)
        _acct_fss_key(
            n, dcf_levels=int(j_depth), ring_elems=k
        )  # j-level arithmetic DCF + (r, r_hi[, msb_r]) shares
        outs = _tfp_sigma_tr_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(j_depth),
            is_rank0,
            2,
            bool(with_msb),
        )
        return _place_tuple(outs, shape, device=device)

    def generate_spline_key(self, size, *spec, device=None):
        """Generate a FuseFSS spline-gate key (`prix.fss.spline`).

        `spec` is `prix.fss.spline.spec_args(...)`. Returns `(r_sh, rho_sh,
        s_init, cw_all, v_cw_all, g_cw)`: the input-mask share, the share of
        `rho = (1, -r, r^2, ...)`, this party's `n` vector-DCF root seeds and
        the correction words.
        """
        import prix
        from prix.fss import seed_from_raw
        from prix.fss import spline as fss_spline

        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        p = int(coeffs.shape[1])
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        s_glob, c_glob = g_glob.next_offset(5 * n)
        s0, c0 = g0.next_offset((1 + p) * n)
        s1, c1 = g1.next_offset((1 + p) * n)
        glob = _sm64_raw(s_glob, c_glob, (5, n))
        r = glob[0]
        k0 = seed_from_raw(glob[1], glob[2])
        k1 = seed_from_raw(glob[3], glob[4])
        shift, poly_shift, poly_nbits = fss_spline.poly_params_from_args(*spec)
        rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
            r, k0, k1, nbits, p, shift, poly_shift, poly_nbits
        )
        diff = _sm64_raw(s0, c0, (1 + p, n)) - _sm64_raw(s1, c1, (1 + p, n))
        if self.rank == 0:
            r_sh, rho_sh = diff[0] + r, diff[1:].T + rho
        else:
            r_sh, rho_sh = diff[0], diff[1:].T
        bits = fss_spline.spline_key_bits(n, p, nbits)
        _acct_preproc(bits, bits)
        s_init = k0 if self.rank == 0 else k1
        return _place_tuple(
            (r_sh.reshape(shape), rho_sh, s_init, cw_all, v_cw_all, g_cw),
            shape,
            device=device,
        )

    def generate_wave_key(
        self, size, J=5, j_depth=14, mode="bior", device=None
    ):
        """Generate correlated Wave FSS keys (`mode` in ('haar', 'bior')).

        - 'haar': (J + j_depth)-level DPF key + Beaver multiplication triple
          (U, IP, U*IP).
        - 'bior': (J + j_depth)-level DPF key + j_depth-level arithmetic DCF
          key + Generalized Beaver 8-tuple (U, A, B, X, A*X - B, U*X, U*A,
          U*(A*X - B)).
        """
        import prix
        from prix.fss import _tfp_wave_key_jit

        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        mode_s = str(mode)
        k_glob = 7 if mode_s == "haar" else (9 if mode_s == "bior_prob" else 13)
        k_przs = 4 if mode_s == "haar" else (9 if mode_s == "bior_prob" else 10)
        s_glob, c_glob = g_glob.next_offset(k_glob * n)
        s0, c0 = g0.next_offset(k_przs * n)
        s1, c1 = g1.next_offset(k_przs * n)
        # Key: DPF CWs (+ DCF CWs for 'bior') + mask share(s) + Beaver tuple
        # shares.
        if mode_s == "haar":
            _acct_fss_key(n, dpf_levels=int(J) + int(j_depth), ring_elems=4)
        elif mode_s == "bior_prob":
            _acct_fss_key(n, dpf_levels=int(J), ring_elems=9)
        else:
            _acct_fss_key(
                n,
                dpf_levels=int(J) + int(j_depth),
                dcf_levels=int(j_depth),
                ring_elems=10,
            )
        outs = _tfp_wave_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(J),
            int(j_depth),
            mode_s,
            is_rank0,
            2,
        )
        return _place_tuple(outs, shape, device=device)

    def generate_gated_wave_key(
        self,
        size,
        nbits=63,
        dcf_mode="ltz_abs_lt",
        J=5,
        j_depths=(14,),
        wave_mode="bior",
        device=None,
    ):
        """Generate correlated comparison and Wave FSS keys sharing one mask."""
        import prix
        from prix.fss import _tfp_gated_wave_key_jit
        from prix.fss import dpf_cw_levels
        from prix.fss import fss_prg_lanes

        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        lanes = fss_prg_lanes()
        dpf_lvls = dpf_cw_levels(int(nbits), True)
        dcf_s = str(dcf_mode)
        wmode = str(wave_mode)
        is_multi = dcf_s.startswith("multi_")
        m_multi = int(dcf_s.split("_")[1]) if is_multi else 0

        dcf_glob = (
            (3 + m_multi + 2 * (lanes - 1))
            if is_multi
            else (4 + 2 * (lanes - 1))
        )
        if is_multi:
            dcf_przs = 2 + 2 * m_multi
            ring_elems = 1 + m_multi
            bit_elems = 1 + m_multi
        elif dcf_s == "ltz":
            dcf_przs = 4
            ring_elems = 2
            bit_elems = 2
        elif dcf_s == "relu":
            dcf_przs = 5
            ring_elems = 3
            bit_elems = 2
        elif dcf_s == "ltz_abs_lt_b2a":
            dcf_przs = 6
            ring_elems = 3
            bit_elems = 3
        else:  # "ltz_abs_lt"
            dcf_przs = 7
            ring_elems = 4
            bit_elems = 3

        _acct_fss_key(
            n, dpf_levels=dpf_lvls, ring_elems=ring_elems, bit_elems=bit_elems
        )

        total_glob = dcf_glob
        total_przs = dcf_przs
        for jk_int in j_depths:
            jk = int(jk_int)
            if wmode == "haar" or jk == 0:
                total_glob += 6
                total_przs += 3
                _acct_fss_key(n, dpf_levels=int(J) + jk, ring_elems=4)
            else:
                total_glob += 12
                total_przs += 9
                _acct_fss_key(
                    n,
                    dpf_levels=int(J) + jk,
                    dcf_levels=jk,
                    ring_elems=10,
                )

        s_glob, c_glob = g_glob.next_offset(total_glob * n)
        s0, c0 = g0.next_offset(total_przs * n)
        s1, c1 = g1.next_offset(total_przs * n)

        outs = _tfp_gated_wave_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(nbits),
            dcf_s,
            int(J),
            tuple(int(x) for x in j_depths),
            wmode,
            is_rank0,
            lanes,
        )
        return _place_tuple(outs, shape, device=device)

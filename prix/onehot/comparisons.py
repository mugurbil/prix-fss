#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Online orchestration for 3-round and 2-round OneHot comparisons."""

import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.communicator.bits import reveal_packed_bits
from prix.config import cfg
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.encoder import DATATYPE
from prix.encoder import to_jax
from prix.onehot import kernels as onehot_kernels


def _resolve_f2_monos(f2_monos):
    if f2_monos is not None:
        return bool(f2_monos)
    from prix.comparisons import cmp_method

    return cmp_method() == "onehot_3r"


def _onehot_setup(x, kind, nbits=None, widen: bool = False, f2_monos=None):
    """Resolve layout, chunk_bits, f2_monos, shape, and element count."""
    if comm.get().get_world_size() < 2:
        raise ValueError(
            "mpc.cmp: onehot_3r / onehot_2r needs at least 2 computing parties"
        )
    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    if nbits is None:
        eff_bits = cfg_bits
    elif widen:
        eff_bits = min(64, int(nbits))
    else:
        eff_bits = min(cfg_bits, int(nbits))
    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    use_f2 = _resolve_f2_monos(f2_monos)
    lay = onehot_kernels.resolve_layout(
        kind, eff_bits, chunk_bits, f2_monos=use_f2
    )
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    return lay, chunk_bits, use_f2, shape, n


def onehot_cmp(x, kind, nbits=None, widen: bool = False, f2_monos=None):
    """Compute `[x < 0]` ('ltz') or `[x == 0]` ('eqz') via OneHot."""
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, use_f2, shape, n = _onehot_setup(
        x, kind, nbits=nbits, widen=widen, f2_monos=f2_monos
    )
    ringprobe.record("cmp", x.share)
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    dealer = get_dealer()
    r, m, blk = dealer.generate_onehot(
        n,
        kind,
        lay.nbits,
        chunk_bits,
        mode="cmp",
        f2_monos=use_f2,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e = reveal_packed_bits(
        onehot_kernels.cdf_masked_bits(c, blk.share, m.share, lay)
    )
    if use_f2:
        z_xor = onehot_kernels.f2_output_xor_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
        d_bit = onehot_kernels.extract_dabit_bit(m.share)
        u = reveal_packed_bits(z_xor ^ d_bit)
        d_off = lay.total_words + onehot_kernels.mono_words(lay)
        z = onehot_kernels.f2_b2a_finish(u, blk.share[:, d_off], is_rank0)
    else:
        z = onehot_kernels.cdf_output_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
    return Array.from_shares(
        z.reshape(shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def onehot_relu(x, return_ltz: bool = False, f2_monos=None):
    """Compute Beaver-free fused ReLU (3-round Pi_OneHot-3R or 2-round)."""
    from prix.array import Array
    from prix.array import Ptype

    ringprobe.record("cmp", x.share)
    lay, chunk_bits, use_f2, shape, n = _onehot_setup(
        x, "ltz", f2_monos=f2_monos
    )
    if n == 0:
        relu_arr = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_ltz:
            ltz_arr = Array.from_shares(
                jnp.zeros(shape, dtype=DATATYPE),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return relu_arr, ltz_arr
        return relu_arr

    dealer = get_dealer()
    r, m, blk = dealer.generate_onehot(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode="relu",
        f2_monos=use_f2,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e = reveal_packed_bits(
        onehot_kernels.cdf_masked_bits(c, blk.share, m.share, lay)
    )
    if use_f2:
        z_xor = onehot_kernels.f2_output_xor_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
        d_bit = onehot_kernels.extract_dabit_bit(m.share)
        u = reveal_packed_bits(z_xor ^ d_bit)
        d_off = lay.total_words + onehot_kernels.mono_words(lay)
        z, relu_sh, _ = onehot_kernels.f2_relu_finish(
            c,
            u,
            r.share,
            blk.share[:, d_off],
            blk.share[:, d_off + 1],
            x_flat,
            is_rank0,
        )
    else:
        z, relu_sh = onehot_kernels.cdf_relu_output_shares(
            c,
            e,
            blk.share,
            None,
            r.share,
            lay,
            is_rank0,
            x_share=x_flat,
            g_col_offset=lay.total_words,
        )
    relu_arr = Array.from_shares(
        relu_sh.reshape(shape),
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if return_ltz:
        ltz_arr = Array.from_shares(
            z.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return relu_arr, ltz_arr
    return relu_arr


def onehot_ltz_and_abs_lt(
    x, width, return_neg_part: bool = False, f2_monos=None
):
    """Compute `(x < 0, |x| < width[, x * (x < 0)])` sharing r and CDF."""
    from prix.array import Array
    from prix.array import Ptype

    ringprobe.record("cmp", x.share)
    lay, chunk_bits, use_f2, shape, n = _onehot_setup(
        x, "ltz", f2_monos=f2_monos
    )
    if n == 0:
        ltz_arr = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_neg_part:
            neg_arr = Array.from_shares(
                jnp.zeros(shape, dtype=DATATYPE),
                precision=x.precision,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return ltz_arr, check_arr, neg_arr
        return ltz_arr, check_arr

    mode = "ltz_abs_lt_neg" if return_neg_part else "ltz_abs_lt"
    dealer = get_dealer()
    r, m, blk = dealer.generate_onehot(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode=mode,
        f2_monos=use_f2,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    w_int = int(round(float(width) * (1 << x.precision)))
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e_3 = reveal_packed_bits(
        onehot_kernels.cdf_ltz_abs_lt_masked_bits(
            c, w_int, blk.share, m.share, lay
        )
    )
    if use_f2:
        w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
        w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
        z_xor_3 = onehot_kernels.f2_multi_output_xor_shares(
            [c, c - w_i64, c + w_m1],
            e_3,
            blk.share,
            lay,
            is_rank0,
            col_offset=lay.total_words,
        )
        d_bit_3 = onehot_kernels.extract_dabit_bit(m.share).T
        u_3 = reveal_packed_bits(z_xor_3 ^ d_bit_3)
        d_off = lay.total_words + 3 * onehot_kernels.mono_words(lay)
        z1 = onehot_kernels.f2_b2a_finish(
            u_3[1], blk.share[:, d_off + 1], is_rank0
        )
        z2 = onehot_kernels.f2_b2a_finish(
            u_3[2], blk.share[:, d_off + 2], is_rank0
        )
        check_sh = z1 - z2
        if return_neg_part:
            z0, _, neg_sh = onehot_kernels.f2_relu_finish(
                c,
                u_3[0],
                r.share,
                blk.share[:, d_off],
                blk.share[:, d_off + 3],
                x_flat,
                is_rank0,
            )
            return (
                Array.from_shares(
                    z0.reshape(shape),
                    precision=0,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                ),
                Array.from_shares(
                    check_sh.reshape(shape),
                    precision=0,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                ),
                Array.from_shares(
                    neg_sh.reshape(shape),
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                ),
            )
        z0 = onehot_kernels.f2_b2a_finish(u_3[0], blk.share[:, d_off], is_rank0)
        return (
            Array.from_shares(
                z0.reshape(shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                check_sh.reshape(shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
        )

    out = onehot_kernels.cdf_ltz_abs_lt_output_shares(
        c,
        w_int,
        e_3,
        blk.share,
        r.share,
        lay,
        is_rank0,
        with_neg=return_neg_part,
        col_offset=lay.total_words,
    )
    if return_neg_part:
        z0, check_sh, neg_sh = out
        return (
            Array.from_shares(
                z0.reshape(shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                check_sh.reshape(shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                neg_sh.reshape(shape),
                precision=x.precision,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
        )
    z0, check_sh = out
    return (
        Array.from_shares(
            z0.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        ),
        Array.from_shares(
            check_sh.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        ),
    )


def onehot_lt_multi(
    x,
    thresholds,
    thresholds_are_raw: bool = False,
    nbits=None,
    widen: bool = False,
    f2_monos=None,
):
    """Compute stacked `[x < t_0, ..., x < t_{K-1}]` sharing r and CDF."""
    from prix.array import Array
    from prix.array import Ptype

    ringprobe.record("cmp", x.share)
    lay, chunk_bits, use_f2, shape, n = _onehot_setup(
        x, "ltz", nbits=nbits, widen=widen, f2_monos=f2_monos
    )
    k = len(thresholds)
    if k == 0 or n == 0:
        return Array.from_shares(
            jnp.zeros((k,) + shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    if thresholds_are_raw:
        raw_t = [int(t) for t in thresholds]
    else:
        scale = float(1 << x.precision)
        raw_t = [int(round(float(t) * scale)) for t in thresholds]

    dealer = get_dealer()
    r, m, blk = dealer.generate_onehot(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode=f"multi_{k}",
        f2_monos=use_f2,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    c_list = [c - jnp.asarray(t, dtype=DATATYPE) for t in raw_t]
    e_k = reveal_packed_bits(
        onehot_kernels.cdf_multi_masked_bits(c_list, blk.share, m.share, lay)
    )
    if use_f2:
        z_xor_k = onehot_kernels.f2_multi_output_xor_shares(
            c_list,
            e_k,
            blk.share,
            lay,
            is_rank0,
            col_offset=lay.total_words,
        )
        d_bit_k = onehot_kernels.extract_dabit_bit(m.share).T
        u_k = reveal_packed_bits(z_xor_k ^ d_bit_k)
        d_off = lay.total_words + k * onehot_kernels.mono_words(lay)
        out_shares = onehot_kernels.f2_b2a_finish(
            u_k, blk.share[:, d_off : d_off + k].T, is_rank0
        )
    else:
        out_shares = onehot_kernels.cdf_multi_output_shares(
            c_list,
            e_k,
            blk.share,
            lay,
            is_rank0,
            col_offset=lay.total_words,
        )
    return Array.from_shares(
        out_shares.reshape((k,) + shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )

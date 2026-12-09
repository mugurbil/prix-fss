#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Online orchestration for 3-round, 2-round, and weighted-sum Step ops."""

import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.communicator.bits import reveal_packed_bits
from prix.communicator.bits import reveal_packed_mod
from prix.communicator.bits import reveal_packed_row_bits
from prix.config import cfg
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.encoder import DATATYPE
from prix.encoder import to_jax
from prix.step import kernels as step_kernels
from prix.step import sum_kernels

_STEP_AUTO_SUM_MIN_BITS = 32


def _resolve_f2_monos(f2_monos):
    if f2_monos is not None:
        return bool(f2_monos)
    from prix.comparisons import cmp_method

    return cmp_method() == "step_3r"


def _resolve_sum_mode(sum_mode, eff_bits: int):
    if sum_mode is not None:
        return bool(sum_mode)
    from prix.comparisons import cmp_method

    method = cmp_method()
    if method == "step_sum":
        return True
    if method == "step_auto":
        return eff_bits >= _STEP_AUTO_SUM_MIN_BITS
    return False


def _step_setup(
    x, kind, nbits=None, widen: bool = False, f2_monos=None, sum_mode=None
):
    """Resolve layout, chunk_bits, backend variant, shape, and element count."""
    if comm.get().get_world_size() < 2:
        raise ValueError(
            "mpc.cmp: step_auto / step_3r / step_2r / step_sum needs at least "
            "2 computing parties"
        )
    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    if nbits is None:
        eff_bits = cfg_bits
    elif widen:
        eff_bits = min(64, int(nbits))
    else:
        eff_bits = min(cfg_bits, int(nbits))
    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    use_sum = (
        False
        if (sum_mode is None and f2_monos)
        else _resolve_sum_mode(sum_mode, eff_bits)
    )
    use_f2 = (
        False if (f2_monos is None and use_sum) else _resolve_f2_monos(f2_monos)
    )
    if use_f2 and use_sum:
        raise ValueError("Step f2_monos and sum_mode cannot both be True")
    lay = (
        sum_kernels.resolve_sum_layout(eff_bits, chunk_bits, kind=kind)
        if use_sum
        else step_kernels.resolve_layout(
            kind, eff_bits, chunk_bits, f2_monos=use_f2
        )
    )
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    return lay, chunk_bits, use_f2, use_sum, shape, n


def step_cmp(
    x, kind, nbits=None, widen: bool = False, f2_monos=None, sum_mode=None
):
    """Compute `[x < 0]` ('ltz') or `[x == 0]` ('eqz') via Step."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    lay, chunk_bits, use_f2, use_sum, shape, n = _step_setup(
        x, kind, nbits=nbits, widen=widen, f2_monos=f2_monos, sum_mode=sum_mode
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
    if use_sum:
        r, rho, blk = dealer.generate_step_sum(
            n, kind, lay.nbits, chunk_bits, mode="cmp", device=x.device
        )
        if is_symbolic_mode():
            comm.get().all_reduce(_MetaShare((n,), np.int64))
            reveal_packed_mod(
                _MetaShare((len(lay.l_ks), n), np.int64), lay.l_ks
            )
            return Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
        is_rank0 = comm.get().get_rank() == 0
        x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
        c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
        s = reveal_packed_mod(
            sum_kernels.sum_masked_sums_wire(
                c, blk.share, rho.share, lay, is_rank0
            ),
            lay.l_ks,
            already_packed=True,
            prefix_shape=(n,),
        )
        z = sum_kernels.sum_output_share(c, s, blk.share, lay, is_rank0)
        return Array.from_shares(
            z.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    r, m, blk = dealer.generate_step(
        n,
        kind,
        lay.nbits,
        chunk_bits,
        mode="cmp",
        f2_monos=use_f2,
        device=x.device,
    )

    if is_symbolic_mode():
        comm.get().all_reduce(_MetaShare((n,), np.int64))
        reveal_packed_bits(_MetaShare((n, lay.nvars), np.int64))
        if use_f2:
            reveal_packed_bits(_MetaShare((n,), np.int64))
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e = reveal_packed_row_bits(
        step_kernels.cdf_masked_bits_wire(c, blk.share, m.share, lay),
        lay.nvars,
        already_packed=True,
        out_shape=(n,),
        out_u32=(lay.nvars <= 32),
    )
    if use_f2:
        z_xor = step_kernels.f2_output_xor_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
        d_bit = step_kernels.extract_dabit_bit(m.share)
        u = reveal_packed_bits(z_xor ^ d_bit)
        d_off = lay.total_words + step_kernels.mono_words(lay)
        z = step_kernels.f2_b2a_finish(u, blk.share[d_off], is_rank0)
    else:
        z = step_kernels.cdf_output_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
    return Array.from_shares(
        z.reshape(shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def step_relu(x, return_ltz: bool = False, f2_monos=None, sum_mode=None):
    """Compute Beaver-free fused ReLU via Step."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    ringprobe.record("cmp", x.share)
    lay, chunk_bits, use_f2, use_sum, shape, n = _step_setup(
        x, "ltz", f2_monos=f2_monos, sum_mode=sum_mode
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
    if use_sum:
        r, rho, blk = dealer.generate_step_sum(
            n, "ltz", lay.nbits, chunk_bits, mode="relu", device=x.device
        )
        if is_symbolic_mode():
            comm.get().all_reduce(_MetaShare((n,), np.int64))
            reveal_packed_mod(
                _MetaShare((len(lay.l_ks), n), np.int64), lay.l_ks
            )
            relu_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=x.precision,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            if return_ltz:
                ltz_arr = Array.from_shares(
                    _MetaShare(shape, np.int64),
                    precision=0,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
                return relu_arr, ltz_arr
            return relu_arr
        is_rank0 = comm.get().get_rank() == 0
        x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
        c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
        s = reveal_packed_mod(
            sum_kernels.sum_masked_sums_wire(
                c, blk.share, rho.share, lay, is_rank0
            ),
            lay.l_ks,
            already_packed=True,
            prefix_shape=(n,),
        )
        z, relu_sh = sum_kernels.sum_relu_output_shares(
            c, s, blk.share, r.share, lay, is_rank0, x_share=x_flat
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

    r, m, blk = dealer.generate_step(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode="relu",
        f2_monos=use_f2,
        device=x.device,
    )

    if is_symbolic_mode():
        comm.get().all_reduce(_MetaShare((n,), np.int64))
        reveal_packed_bits(_MetaShare((n, lay.nvars), np.int64))
        if use_f2:
            reveal_packed_bits(_MetaShare((n,), np.int64))
        relu_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_ltz:
            ltz_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return relu_arr, ltz_arr
        return relu_arr
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e = reveal_packed_row_bits(
        step_kernels.cdf_masked_bits_wire(c, blk.share, m.share, lay),
        lay.nvars,
        already_packed=True,
        out_shape=(n,),
        out_u32=(lay.nvars <= 32),
    )
    if use_f2:
        z_xor = step_kernels.f2_output_xor_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
        d_bit = step_kernels.extract_dabit_bit(m.share)
        u = reveal_packed_bits(z_xor ^ d_bit)
        d_off = lay.total_words + step_kernels.mono_words(lay)
        z, relu_sh, _ = step_kernels.f2_relu_finish(
            c,
            u,
            r.share,
            blk.share[d_off],
            blk.share[d_off + 1],
            x_flat,
            is_rank0,
        )
    else:
        z, relu_sh = step_kernels.cdf_relu_output_shares(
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


def step_ltz_and_abs_lt(
    x,
    width,
    return_neg_part: bool = False,
    f2_monos=None,
    nbits=None,
    sum_mode=None,
):
    """Compute `(x < 0, |x| < width[, x * (x < 0)])` sharing r and CDF.

    `nbits` narrows the comparison below `mpc.cmp_bits` (never widens).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    ringprobe.record("cmp", x.share)
    lay, chunk_bits, use_f2, use_sum, shape, n = _step_setup(
        x, "ltz", nbits=nbits, f2_monos=f2_monos, sum_mode=sum_mode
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
    if use_sum:
        r, rho, blk = dealer.generate_step_sum(
            n, "ltz", lay.nbits, chunk_bits, mode=mode, device=x.device
        )
        if is_symbolic_mode():
            comm.get().all_reduce(_MetaShare((n,), np.int64))
            reveal_packed_mod(
                _MetaShare((3, len(lay.l_ks), n), np.int64), lay.l_ks
            )
            ltz_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            check_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            if return_neg_part:
                neg_arr = Array.from_shares(
                    _MetaShare(shape, np.int64),
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
                return ltz_arr, check_arr, neg_arr
            return ltz_arr, check_arr
        is_rank0 = comm.get().get_rank() == 0
        w_int = int(round(float(width) * (1 << x.precision)))
        x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
        c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
        s_3 = reveal_packed_mod(
            sum_kernels.sum_ltz_abs_lt_masked_sums_wire(
                c, w_int, blk.share, rho.share, lay, is_rank0
            ),
            lay.l_ks,
            already_packed=True,
            prefix_shape=(3, n),
        )
        out = sum_kernels.sum_ltz_abs_lt_output_shares(
            c,
            w_int,
            s_3,
            blk.share,
            r.share,
            lay,
            is_rank0,
            with_neg=return_neg_part,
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

    r, m, blk = dealer.generate_step(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode=mode,
        f2_monos=use_f2,
        device=x.device,
    )

    if is_symbolic_mode():
        comm.get().all_reduce(_MetaShare((n,), np.int64))
        reveal_packed_bits(_MetaShare((3, n, lay.nvars), np.int64))
        if use_f2:
            reveal_packed_bits(_MetaShare((2, n), np.int64))
        ltz_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_neg_part:
            neg_arr = Array.from_shares(
                _MetaShare(shape, np.int64),
                precision=x.precision,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return ltz_arr, check_arr, neg_arr
        return ltz_arr, check_arr
    is_rank0 = comm.get().get_rank() == 0
    w_int = int(round(float(width) * (1 << x.precision)))
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e_3 = reveal_packed_row_bits(
        step_kernels.cdf_ltz_abs_lt_masked_bits_wire(
            c, w_int, blk.share, m.share, lay
        ),
        lay.nvars,
        already_packed=True,
        out_shape=(3, n),
        out_u32=(lay.nvars <= 32),
    )
    if use_f2:
        w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
        w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
        z_xor_3 = step_kernels.f2_multi_output_xor_shares(
            [c, c - w_i64, c + w_m1],
            e_3,
            blk.share,
            lay,
            is_rank0,
            col_offset=lay.total_words,
        )
        z_xor_2 = jnp.stack([z_xor_3[0], z_xor_3[1] ^ z_xor_3[2]], axis=0)
        d_bit_2 = step_kernels.extract_dabit_bit(m.share[:2])
        u_2 = reveal_packed_bits(z_xor_2 ^ d_bit_2)
        d_off = lay.total_words + 3 * step_kernels.mono_words(lay)
        check_sh = step_kernels.f2_b2a_finish(
            u_2[1], blk.share[d_off + 1], is_rank0
        )
        if return_neg_part:
            z0, _, neg_sh = step_kernels.f2_relu_finish(
                c,
                u_2[0],
                r.share,
                blk.share[d_off],
                blk.share[d_off + 2],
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
        z0 = step_kernels.f2_b2a_finish(u_2[0], blk.share[d_off], is_rank0)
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

    out = step_kernels.cdf_ltz_abs_lt_output_shares(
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


def step_lt_multi(
    x,
    thresholds,
    thresholds_are_raw: bool = False,
    nbits=None,
    widen: bool = False,
    f2_monos=None,
    sum_mode=None,
):
    """Compute stacked `[x < t_0, ..., x < t_{K-1}]` sharing r and CDF."""
    from prix.communicator.lockstep import drive

    return drive(
        step_lt_multi_gen(
            x,
            thresholds,
            thresholds_are_raw=thresholds_are_raw,
            nbits=nbits,
            widen=widen,
            f2_monos=f2_monos,
            sum_mode=sum_mode,
        )
    )


def step_lt_multi_gen(
    x,
    thresholds,
    thresholds_are_raw: bool = False,
    nbits=None,
    widen: bool = False,
    f2_monos=None,
    sum_mode=None,
):
    """Round generator for `step_lt_multi` (`prix.communicator.lockstep`).

    Yields one async handle per round (2 rounds, or 3 with `F_2` monomials).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    ringprobe.record("cmp", x.share)
    lay, chunk_bits, use_f2, use_sum, shape, n = _step_setup(
        x, "ltz", nbits=nbits, widen=widen, f2_monos=f2_monos, sum_mode=sum_mode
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
    if use_sum:
        r, rho, blk = dealer.generate_step_sum(
            n, "ltz", lay.nbits, chunk_bits, mode=f"multi_{k}", device=x.device
        )
        if is_symbolic_mode():
            yield comm.get().all_reduce(
                _MetaShare((n,), np.int64), async_op=True
            )
            yield reveal_packed_mod(
                _MetaShare((k, len(lay.l_ks), n), np.int64),
                lay.l_ks,
                async_op=True,
            )
            return Array.from_shares(
                _MetaShare((k,) + shape, np.int64),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
        is_rank0 = comm.get().get_rank() == 0
        x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
        c = yield comm.get().all_reduce(x_flat + r.share, async_op=True)
        c = to_jax(c, dtype=DATATYPE)
        offsets = jnp.asarray(raw_t, dtype=DATATYPE)
        s_k = yield reveal_packed_mod(
            sum_kernels.sum_multi_masked_sums_wire(
                c, offsets, blk.share, rho.share, lay, is_rank0
            ),
            lay.l_ks,
            async_op=True,
            already_packed=True,
            prefix_shape=(k, n),
        )
        out_shares = sum_kernels.sum_multi_output_shares_from_offsets(
            c, offsets, s_k, blk.share, lay, is_rank0
        )
        return Array.from_shares(
            out_shares.reshape((k,) + shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    r, m, blk = dealer.generate_step(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode=f"multi_{k}",
        f2_monos=use_f2,
        device=x.device,
    )

    if is_symbolic_mode():
        yield comm.get().all_reduce(_MetaShare((n,), np.int64), async_op=True)
        yield reveal_packed_bits(
            _MetaShare((k, n, lay.nvars), np.int64), async_op=True
        )
        if use_f2:
            yield reveal_packed_bits(
                _MetaShare((k, n), np.int64), async_op=True
            )
        return Array.from_shares(
            _MetaShare((k,) + shape, np.int64),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = yield comm.get().all_reduce(x_flat + r.share, async_op=True)
    c = to_jax(c, dtype=DATATYPE)
    offsets = jnp.asarray(raw_t, dtype=DATATYPE)
    e_k = yield reveal_packed_row_bits(
        step_kernels.cdf_multi_masked_bits_wire(
            c, offsets, blk.share, m.share, lay
        ),
        lay.nvars,
        async_op=True,
        already_packed=True,
        out_shape=(k, n),
        out_u32=(lay.nvars <= 32),
    )
    if use_f2:
        c_list = [c - jnp.asarray(t, dtype=DATATYPE) for t in raw_t]
        z_xor_k = step_kernels.f2_multi_output_xor_shares(
            c_list,
            e_k,
            blk.share,
            lay,
            is_rank0,
            col_offset=lay.total_words,
        )
        d_bit_k = step_kernels.extract_dabit_bit(m.share)
        u_k = yield reveal_packed_bits(z_xor_k ^ d_bit_k, async_op=True)
        d_off = lay.total_words + k * step_kernels.mono_words(lay)
        out_shares = step_kernels.f2_b2a_finish(
            u_k, blk.share[d_off : d_off + k], is_rank0
        )
    else:
        out_shares = step_kernels.cdf_multi_output_shares_from_offsets(
            c,
            offsets,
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

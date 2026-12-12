#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Online orchestration for 3-round, 2-round, and weighted-sum Step ops."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.communicator.bits import _mod_chunk_rows
from prix.communicator.bits import _pack_row_words_u64_block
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


def _resolve_f2_monos(f2_monos):
    if f2_monos is not None:
        return bool(f2_monos)
    from prix.comparisons import cmp_method

    return cmp_method() == "step_3r"


def _resolve_sum_mode(sum_mode):
    if sum_mode is not None:
        return bool(sum_mode)
    from prix.comparisons import cmp_method

    return cmp_method() == "step_sum"


@functools.partial(jax.jit, static_argnames=("dtype",))
def _add_and_cast_c_jit(x_flat, r_share, dtype):
    """Fused ``(x + r).astype(dtype)`` for low-bitwidth Round-1 openings."""
    return (x_flat + r_share).astype(dtype)


@functools.partial(jax.jit, static_argnames=("nbits", "chunk_rows"))
def _add_and_pack_c_jit(x_flat, r_share, nbits: int, chunk_rows: int):
    """Fused ``(x + r) mod 2^{nbits}`` packed into 1D int64 wire words."""
    c_u = jax.lax.bitcast_convert_type(x_flat + r_share, jnp.uint64)
    n = c_u.shape[0]
    if n == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if n <= chunk_rows:
        return _pack_row_words_u64_block(c_u, nbits)
    n_full = n // chunk_rows
    tail = n % chunk_rows
    n_main = n_full * chunk_rows
    _, ys = jax.lax.scan(
        lambda _, blk: (None, _pack_row_words_u64_block(blk, nbits)),
        None,
        c_u[:n_main].reshape((n_full, chunk_rows)),
    )
    out = ys.reshape((-1,))
    if tail > 0:
        out = jnp.concatenate(
            [out, _pack_row_words_u64_block(c_u[n_main:], nbits)], axis=0
        )
    return out


def _open_masked_c_symbolic(
    n: int, nbits: int, *, needs_full_ring: bool, async_op: bool = False
):
    """Record symbolic Round-1 communication matching `_open_masked_c`."""
    from prix.diagnostics.cost_model import _MetaShare

    if needs_full_ring or int(nbits) >= 64:
        return comm.get().all_reduce(
            _MetaShare((n,), np.int64), async_op=async_op
        )
    nb = int(nbits)
    if nb <= 8:
        return comm.get().all_reduce(
            _MetaShare((n,), np.uint8), async_op=async_op
        )
    if nb <= 16:
        return comm.get().all_reduce(
            _MetaShare((n,), np.uint16), async_op=async_op
        )
    if nb <= 32:
        return comm.get().all_reduce(
            _MetaShare((n,), np.uint32), async_op=async_op
        )
    return reveal_packed_mod(
        _MetaShare((1, n), np.int64), (nb,), async_op=async_op
    )


def _open_masked_c(
    x_flat,
    r_share,
    nbits: int,
    *,
    needs_full_ring: bool,
    async_op: bool = False,
):
    """Open Round-1 ``c = x + r``, packed to ``nbits`` when full ring unused."""
    from prix.communicator import AsyncCommHandle

    nb = int(nbits)
    if needs_full_ring or nb >= 64:
        if async_op:
            h = comm.get().all_reduce(x_flat + r_share, async_op=True)
            return AsyncCommHandle(
                lambda: to_jax(h.wait(), dtype=DATATYPE), h.is_completed
            )
        return to_jax(comm.get().all_reduce(x_flat + r_share), dtype=DATATYPE)

    if nb <= 32:
        dt = jnp.uint8 if nb <= 8 else (jnp.uint16 if nb <= 16 else jnp.uint32)
        msg = _add_and_cast_c_jit(x_flat, r_share, dt)
        if async_op:
            h = comm.get().all_reduce(msg, op="sum", async_op=True)
            return AsyncCommHandle(
                lambda: to_jax(h.wait(), dtype=DATATYPE), h.is_completed
            )
        return to_jax(comm.get().all_reduce(msg, op="sum"), dtype=DATATYPE)

    n = int(x_flat.shape[0])
    packed = _add_and_pack_c_jit(x_flat, r_share, nb, _mod_chunk_rows())
    if async_op:
        h = reveal_packed_mod(
            packed,
            (nb,),
            async_op=True,
            already_packed=True,
            prefix_shape=(n,),
        )
        return AsyncCommHandle(
            lambda: to_jax(h.wait()[0], dtype=DATATYPE), h.is_completed
        )
    opened = reveal_packed_mod(
        packed, (nb,), already_packed=True, prefix_shape=(n,)
    )
    return to_jax(opened[0], dtype=DATATYPE)


def _step_setup(
    x,
    kind,
    nbits=None,
    widen: bool = False,
    f2_monos=None,
    sum_mode=None,
    mode: str | None = None,
    chunk_bits: int | None = None,
):
    """Resolve layout, chunk_bits, backend variant, shape, and element count."""
    if comm.get().get_world_size() < 2:
        raise ValueError(
            "mpc.cmp: step_sum / step_2r / step_3r needs at least "
            "2 computing parties"
        )
    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    if nbits is None:
        eff_bits = cfg_bits
    elif widen:
        eff_bits = min(64, int(nbits))
    else:
        eff_bits = min(cfg_bits, int(nbits))
    eff_chunk_bits = (
        int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
        if chunk_bits is None
        else int(chunk_bits)
    )
    chunk_bits = eff_chunk_bits
    use_sum = (
        False
        if (sum_mode is None and f2_monos)
        else _resolve_sum_mode(sum_mode)
    )
    use_f2 = (
        False if (f2_monos is None and use_sum) else _resolve_f2_monos(f2_monos)
    )
    if use_f2 and use_sum:
        raise ValueError("Step f2_monos and sum_mode cannot both be True")
    lay = (
        sum_kernels.resolve_sum_layout(
            eff_bits, chunk_bits, kind=kind, mode=mode
        )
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
        x,
        kind,
        nbits=nbits,
        widen=widen,
        f2_monos=f2_monos,
        sum_mode=sum_mode,
        mode="cmp",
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
            _open_masked_c_symbolic(n, lay.nbits, needs_full_ring=False)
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
        c = _open_masked_c(x_flat, r.share, lay.nbits, needs_full_ring=False)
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
        _open_masked_c_symbolic(n, lay.nbits, needs_full_ring=False)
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
    c = _open_masked_c(x_flat, r.share, lay.nbits, needs_full_ring=False)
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


def step_relu(
    x, return_ltz: bool = False, f2_monos=None, sum_mode=None, nbits=None
):
    """Compute Beaver-free fused ReLU via Step."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    ringprobe.record("cmp", x.share)
    lay, chunk_bits, use_f2, use_sum, shape, n = _step_setup(
        x, "ltz", nbits=nbits, f2_monos=f2_monos, sum_mode=sum_mode, mode="relu"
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
    mode = "ltz_abs_lt_neg" if return_neg_part else "ltz_abs_lt"
    lay, chunk_bits, use_f2, use_sum, shape, n = _step_setup(
        x, "ltz", nbits=nbits, f2_monos=f2_monos, sum_mode=sum_mode, mode=mode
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

    dealer = get_dealer()
    if use_sum:
        r, rho, blk = dealer.generate_step_sum(
            n, "ltz", lay.nbits, chunk_bits, mode=mode, device=x.device
        )
        if is_symbolic_mode():
            _open_masked_c_symbolic(
                n, lay.nbits, needs_full_ring=bool(return_neg_part)
            )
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
        c = _open_masked_c(
            x_flat, r.share, lay.nbits, needs_full_ring=bool(return_neg_part)
        )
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
        _open_masked_c_symbolic(
            n, lay.nbits, needs_full_ring=bool(return_neg_part)
        )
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
    c = _open_masked_c(
        x_flat, r.share, lay.nbits, needs_full_ring=bool(return_neg_part)
    )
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
    chunk_bits: int | None = None,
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
            chunk_bits=chunk_bits,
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
    chunk_bits: int | None = None,
):
    """Round generator for `step_lt_multi` (`prix.communicator.lockstep`).

    Yields one async handle per round (2 rounds, or 3 with `F_2` monomials).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    ringprobe.record("cmp", x.share)
    k = len(thresholds)
    lay, chunk_bits, use_f2, use_sum, shape, n = _step_setup(
        x,
        "ltz",
        nbits=nbits,
        widen=widen,
        f2_monos=f2_monos,
        sum_mode=sum_mode,
        mode=f"multi_{k}" if k > 0 else "cmp",
        chunk_bits=chunk_bits,
    )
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
            yield _open_masked_c_symbolic(
                n, lay.nbits, needs_full_ring=False, async_op=True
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
        c = yield _open_masked_c(
            x_flat, r.share, lay.nbits, needs_full_ring=False, async_op=True
        )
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
        yield _open_masked_c_symbolic(
            n, lay.nbits, needs_full_ring=False, async_op=True
        )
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
    c = yield _open_masked_c(
        x_flat, r.share, lay.nbits, needs_full_ring=False, async_op=True
    )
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


@jax.jit
def _radix4_diff6_jit(d_hat):
    """Build `(6, n)` difference queries from `(3, n)` masked pairwise diffs."""
    return jnp.concatenate(
        [
            d_hat[0],
            d_hat[1],
            d_hat[2],
            d_hat[0] - d_hat[1],
            d_hat[0] - d_hat[2],
            d_hat[1] - d_hat[2],
        ],
        axis=0,
    )


# 28 ordered pairs (a, b) with 0 <= a < b <= 7:
# first (0, 1..7), then (a, b) for 1 <= a < b <= 7.
_RADIX8_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (a, b) for a in range(8) for b in range(a + 1, 8)
)
_RADIX8_PAIR_INDEX: dict[tuple[int, int], int] = {
    pair: idx for idx, pair in enumerate(_RADIX8_PAIRS)
}
_RADIX8_WIN_PAIRS: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        _RADIX8_PAIR_INDEX[(min(i, j), max(i, j))] for j in range(8) if j != i
    )
    for i in range(1, 8)
)
# Winner i requires b_{(j, i)} = [x_j < x_i] = 1 for j < i, and
# b_{(i, j)} = [x_i < x_j] = 0 for j > i.
_RADIX8_WIN_TARGET: tuple[int, ...] = tuple(
    sum((1 << bit_pos) for bit_pos in range(i)) for i in range(1, 8)
)


@jax.jit
def _radix8_diff_mask_jit(x0, x1, x2, x3, x4, x5, x6, x7, r_in_sh):
    f0 = x0.reshape(-1)
    xs = (x1, x2, x3, x4, x5, x6, x7)
    d_sh = jnp.stack([xi.reshape(-1) - f0 for xi in xs], axis=0)
    return d_sh + r_in_sh.reshape(7, -1)


@jax.jit
def _radix8_diff28_jit(d_hat):
    """Build `(28 * n,)` query diffs corresponding to `[x_a < x_b]`."""
    segs = [-d_hat[b - 1] for b in range(1, 8)]
    for a in range(1, 8):
        for b in range(a + 1, 8):
            segs.append(d_hat[a - 1] - d_hat[b - 1])
    return jnp.concatenate(segs, axis=0)


@jax.jit
def _radix8_priv_idx_jit(m28):
    """Compute `(7, n)` secret 7-bit winner keys from `(28, n)` mask bits."""
    m = m28 & jnp.int64(1)
    idxs = []
    for i in range(7):
        wp = _RADIX8_WIN_PAIRS[i]
        acc = m[wp[0]]
        for bit_pos in range(1, 7):
            acc = acc | (m[wp[bit_pos]] << jnp.int64(bit_pos))
        idxs.append(acc)
    return jnp.stack(idxs, axis=0)


@jax.jit
def _radix8_r2_combine_jit(
    x0_share,
    d_hat,
    r_in_sh,
    packed_h,
    e127_sh,
    re127_sh,
    is_rank0: bool,
):
    from prix.fss.comparisons import _unpack_bits_1d_jit

    n = int(d_hat.shape[1])
    h28 = _unpack_bits_1d_jit(packed_h, 28 * n).reshape(28, n)
    one_r0 = jnp.where(is_rank0, jnp.int64(1), jnp.int64(0))
    r_in_flat = r_in_sh.reshape(7, n)
    acc = x0_share.reshape(-1)
    for i in range(7):
        wp = _RADIX8_WIN_PAIRS[i]
        pub = h28[wp[0]]
        for bit_pos in range(1, 7):
            pub = pub | (h28[wp[bit_pos]] << jnp.int64(bit_pos))
        idx_i = pub ^ jnp.int64(_RADIX8_WIN_TARGET[i])
        in_tbl = idx_i < jnp.int64(127)
        safe_idx = jnp.minimum(idx_i, jnp.int64(126)).astype(jnp.int32)[None, :]
        w_i = jnp.where(
            in_tbl,
            jnp.take_along_axis(e127_sh[i], safe_idx, axis=0)[0],
            one_r0 - jnp.sum(e127_sh[i], axis=0),
        )
        rw_i = jnp.where(
            in_tbl,
            jnp.take_along_axis(re127_sh[i], safe_idx, axis=0)[0],
            r_in_flat[i] - jnp.sum(re127_sh[i], axis=0),
        )
        acc = acc + (w_i * d_hat[i] - rw_i)
    return acc.reshape(x0_share.shape)


def step_max_radix8(x0, x1, x2, x3, x4, x5, x6, x7, nbits=None):
    """Evaluate 3-round N-party Step F2 radix-8 max `max(x0..x7)`."""
    from prix import comparisons
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    shape = x0.size()
    xs = (x0, x1, x2, x3, x4, x5, x6, x7)
    if any(xi.size() != shape or xi.precision != x0.precision for xi in xs[1:]):
        return comparisons.max_pairwise(
            step_max_radix4(x0, x1, x2, x3, nbits=nbits),
            step_max_radix4(x4, x5, x6, x7, nbits=nbits),
            nbits=nbits,
        )
    if int(x0.nelement()) == 0:
        return x0.clone()

    for xi in xs:
        ringprobe.record("cmp", xi.share)

    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    nb = cfg_bits if nbits is None else min(cfg_bits, int(nbits))
    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    lay = sum_kernels.resolve_sum_f2_layout(nb, chunk_bits)
    n = int(x0.nelement())
    dealer = get_dealer()
    r_in, rho, cdf, f2_lut, e127, re127 = dealer.generate_step_radix8_max(
        shape, nb, chunk_bits, device=x0.device
    )

    if is_symbolic_mode():
        comm.get().all_reduce(_MetaShare((7, n), np.int64), op="sum")
        reveal_packed_mod(
            _MetaShare((len(lay.l_ks), 28 * n), np.int64), lay.l_ks
        )
        n_words = (28 * n + 63) // 64
        comm.get().all_reduce(_MetaShare((n_words,), np.int64), op="bxor")
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x0.precision,
            device=x0.device,
            ptype=Ptype.arithmetic,
        )

    is_rank0 = comm.get().get_rank() == 0
    d_hat = comm.get().all_reduce(
        _radix8_diff_mask_jit(
            x0.share,
            x1.share,
            x2.share,
            x3.share,
            x4.share,
            x5.share,
            x6.share,
            x7.share,
            r_in.share,
        ),
        op="sum",
    )
    c_flat = _radix8_diff28_jit(d_hat)
    s_flat = reveal_packed_mod(
        sum_kernels.sum_masked_sums_wire(
            c_flat, cdf.share, rho.share, lay, is_rank0
        ),
        lay.l_ks,
        already_packed=True,
        prefix_shape=(28 * n,),
    )
    s28 = s_flat.reshape(len(lay.l_ks), 28, n).swapaxes(0, 1)
    c28 = c_flat.reshape(28, n)
    bxor_packed = sum_kernels.sum_f2_output_xor_bits_packed(
        c28, s28, f2_lut.share, lay, is_rank0
    )
    packed_h = comm.get().all_reduce(bxor_packed, op="bxor")
    out_share = _radix8_r2_combine_jit(
        x0.share,
        d_hat,
        r_in.share,
        packed_h,
        e127.share,
        re127.share,
        is_rank0,
    )
    return Array.from_shares(
        out_share,
        precision=x0.precision,
        device=x0.device,
        ptype=Ptype.arithmetic,
    )


def step_max_radix4(x0, x1, x2, x3, nbits=None):
    """Evaluate 3-round N-party Step F2 radix-4 max `max(x0, x1, x2, x3)`."""
    from prix import comparisons
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.fss.comparisons import _radix4_diff_mask_jit
    from prix.fss.comparisons import _radix4_r2_combine_jit

    shape = x0.size()
    if (
        x1.size() != shape
        or x2.size() != shape
        or x3.size() != shape
        or x1.precision != x0.precision
        or x2.precision != x0.precision
        or x3.precision != x0.precision
    ):
        return comparisons.max_pairwise(
            comparisons.max_pairwise(x0, x1, nbits=nbits),
            comparisons.max_pairwise(x2, x3, nbits=nbits),
            nbits=nbits,
        )
    if int(x0.nelement()) == 0:
        return x0.clone()

    for xi in (x0, x1, x2, x3):
        ringprobe.record("cmp", xi.share)

    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    nb = cfg_bits if nbits is None else min(cfg_bits, int(nbits))
    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    lay = sum_kernels.resolve_sum_f2_layout(nb, chunk_bits)
    n = int(x0.nelement())
    dealer = get_dealer()
    r_in, rho, cdf, f2_lut, e7, re7 = dealer.generate_step_radix4_max(
        shape, nb, chunk_bits, device=x0.device
    )

    if is_symbolic_mode():
        comm.get().all_reduce(_MetaShare((3, n), np.int64), op="sum")
        reveal_packed_mod(
            _MetaShare((len(lay.l_ks), 6 * n), np.int64), lay.l_ks
        )
        n_words = (6 * n + 63) // 64
        comm.get().all_reduce(_MetaShare((n_words,), np.int64), op="bxor")
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x0.precision,
            device=x0.device,
            ptype=Ptype.arithmetic,
        )

    is_rank0 = comm.get().get_rank() == 0
    d_hat = comm.get().all_reduce(
        _radix4_diff_mask_jit(
            x0.share, x1.share, x2.share, x3.share, r_in.share
        ),
        op="sum",
    )
    c_flat = _radix4_diff6_jit(d_hat)
    s_flat = reveal_packed_mod(
        sum_kernels.sum_masked_sums_wire(
            c_flat, cdf.share, rho.share, lay, is_rank0
        ),
        lay.l_ks,
        already_packed=True,
        prefix_shape=(6 * n,),
    )
    s6 = s_flat.reshape(len(lay.l_ks), 6, n).swapaxes(0, 1)
    c6 = c_flat.reshape(6, n)
    bxor_packed = sum_kernels.sum_f2_output_xor_bits_packed(
        c6, s6, f2_lut.share, lay, is_rank0
    )
    packed_z = comm.get().all_reduce(bxor_packed, op="bxor")
    out_share = _radix4_r2_combine_jit(
        x0.share,
        d_hat,
        r_in.share,
        packed_z,
        e7.share,
        re7.share,
        shape,
        is_rank0,
    )
    return Array.from_shares(
        out_share,
        precision=x0.precision,
        device=x0.device,
        ptype=Ptype.arithmetic,
    )

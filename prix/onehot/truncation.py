#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Faithful N-party deterministic truncation (Pi_OneHot-ARS / 3R-ARS)."""

import jax
import jax.numpy as jnp

import prix.communicator as comm
from prix.communicator.bits import reveal_packed_bits
from prix.config import cfg
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.encoder import DATATYPE
from prix.encoder import to_jax
from prix.onehot import kernels as onehot_kernels

_ARS_GAP_BITS = 62


def _ars_single_finish(c, b_lo_sh, blk_sh, lay, m_i, is_rank0):
    """Extract `(r_hi, r_msb)` columns from `blk_sh` and finish ARS."""
    if lay.f2_monos:
        hi_col = lay.total_words + onehot_kernels.mono_words(lay) + 1
    else:
        hi_col = lay.total_words + len(lay.monos)
    return onehot_kernels.ars_finish(
        c,
        b_lo_sh,
        blk_sh[:, hi_col],
        blk_sh[:, hi_col + 1],
        m_i,
        is_rank0,
    )


def onehot_ars(
    x,
    shift: int,
    *,
    round_nearest: bool = True,
    f2_monos: bool = False,
):
    """Exact $N$-party faithful deterministic ARS via fused OneHot borrow.

    Computes `floor((x + 2^(m-1)) / 2^m)` (`round_nearest=True`) or exact
    `floor(x / 2^m)` (`round_nearest=False`) for signed `x` within the 1-bit
    MSB gap (`|x| < 2^62 - 2^(m-1)` for round-half-up, `|x| < 2^62` for floor).

    Reuses the Round-1 opening `c = (x + 2^62 [+ 2^(m-1)] + r) mod 2^64`
    directly for the $m$-bit unsigned borrow `1{(c mod 2^m) < (r mod 2^m)}`:
    - `f2_monos=False`: 2 rounds, `8 + (2C-1)/8` B/elem online (128 B storage
      and 8.375 B online at `m=16`).
    - `f2_monos=True`: 3 rounds (`F_2` + daBit), `8 + 2C/8` B/elem online
      (72.125 B storage and 8.75 B online at `m=16`).
    """
    from prix.array import Array
    from prix.array import Ptype

    ringprobe.record("trunc_egk", x.share)
    m_i = int(shift)
    if m_i <= 0:
        return x
    max_shift = 61 if round_nearest else 62
    if m_i > max_shift:
        raise ValueError(
            f"onehot_ars requires 0 < shift <= {max_shift}, got shift={m_i}"
        )
    shape = x.size()
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    n = int(x_flat.size)
    if n == 0:
        return x
    if comm.get().get_world_size() == 1:
        off = (1 << (m_i - 1)) if round_nearest else 0
        y_sh = jax.lax.shift_right_arithmetic(
            x.share + jnp.int64(off), jnp.int64(m_i)
        )
        return Array.from_shares(
            y_sh, precision=x.precision, device=x.device, ptype=Ptype.arithmetic
        )

    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    use_f2 = bool(f2_monos)
    lay = onehot_kernels.resolve_layout("ars", m_i, chunk_bits, f2_monos=use_f2)
    dealer = get_dealer()
    r, m_sh, blk = dealer.generate_onehot(
        n,
        "ars",
        m_i,
        chunk_bits,
        mode="ars",
        f2_monos=use_f2,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    offset = (1 << _ARS_GAP_BITS) + ((1 << (m_i - 1)) if round_nearest else 0)
    shifted = x_flat + jnp.int64(offset) if is_rank0 else x_flat
    c = to_jax(comm.get().all_reduce(shifted + r.share), dtype=DATATYPE)
    e = reveal_packed_bits(
        onehot_kernels.cdf_masked_bits(c, blk.share, m_sh.share, lay)
    )
    if use_f2:
        b_xor = onehot_kernels.f2_output_xor_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
        d_bit = onehot_kernels.extract_dabit_bit(m_sh.share)
        u = reveal_packed_bits(b_xor ^ d_bit)
        d_off = lay.total_words + onehot_kernels.mono_words(lay)
        b_lo = onehot_kernels.f2_b2a_finish(u, blk.share[:, d_off], is_rank0)
    else:
        b_lo = onehot_kernels.cdf_output_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
    y_flat = _ars_single_finish(c, b_lo, blk.share, lay, m_i, is_rank0)
    return Array.from_shares(
        y_flat.reshape(shape),
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def onehot_ars_batch(
    items,
    *,
    round_nearest: bool = True,
    f2_monos: bool = False,
):
    """Truncate `(x, m)` pairs together in 2 (or 3) rounds via OneHot-ARS."""
    from prix.array import Array
    from prix.array import Ptype

    if len(items) == 1:
        x0, m0 = items[0]
        return (
            onehot_ars(x0, m0, round_nearest=round_nearest, f2_monos=f2_monos),
        )

    if comm.get().get_world_size() == 1:
        outs = []
        for x, m in items:
            m_i = int(m)
            if m_i <= 0 or int(x.nelement()) == 0:
                outs.append(x)
                continue
            off = (1 << (m_i - 1)) if round_nearest else 0
            y_sh = jax.lax.shift_right_arithmetic(
                x.share + jnp.int64(off), jnp.int64(m_i)
            )
            outs.append(
                Array.from_shares(
                    y_sh,
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
            )
        return tuple(outs)

    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    use_f2 = bool(f2_monos)
    max_shift = 61 if round_nearest else 62
    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0

    msgs_r1 = []
    meta = []
    for x, m in items:
        ringprobe.record("trunc_egk", x.share)
        m_i = int(m)
        x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
        n_i = int(x_flat.size)
        if m_i <= 0 or n_i == 0:
            meta.append(("noop", x, None))
            continue
        if m_i > max_shift:
            raise ValueError(
                f"onehot_ars requires 0 < shift <= {max_shift}, got shift={m_i}"
            )
        lay = onehot_kernels.resolve_layout(
            "ars", m_i, chunk_bits, f2_monos=use_f2
        )
        r, m_sh, blk = dealer.generate_onehot(
            n_i,
            "ars",
            m_i,
            chunk_bits,
            mode="ars",
            f2_monos=use_f2,
            device=x.device,
        )
        offset = (1 << _ARS_GAP_BITS) + (
            (1 << (m_i - 1)) if round_nearest else 0
        )
        shifted = x_flat + jnp.int64(offset) if is_rank0 else x_flat
        msgs_r1.append(shifted + r.share)
        meta.append(("ars", x, (m_i, n_i, lay, m_sh, blk)))

    if not msgs_r1:
        return tuple(x for _, x, _ in meta)

    c_cat = to_jax(
        comm.get().all_reduce(jnp.concatenate(msgs_r1, axis=0), op="sum"),
        dtype=DATATYPE,
    )

    c_list = []
    r2_parts = []
    r1_off = 0
    for kind, _, info in meta:
        if kind == "noop":
            c_list.append(None)
            continue
        _, n_i, lay, m_sh, blk = info
        c_i = c_cat[r1_off : r1_off + n_i]
        r1_off += n_i
        c_list.append(c_i)
        r2_parts.append(
            onehot_kernels.cdf_masked_bits(
                c_i, blk.share, m_sh.share, lay
            ).reshape(-1)
        )

    e_cat = reveal_packed_bits(jnp.concatenate(r2_parts, axis=0))

    if use_f2:
        r3_parts = []
        r2_off = 0
        for (kind, _, info), c_i in zip(meta, c_list, strict=True):
            if kind == "noop":
                continue
            _, n_i, lay, m_sh, blk = info
            nb = n_i * lay.nvars
            e_i = e_cat[r2_off : r2_off + nb].reshape(n_i, lay.nvars)
            r2_off += nb
            b_xor = onehot_kernels.f2_output_xor_share(
                c_i, e_i, blk.share, lay, is_rank0, col_offset=lay.total_words
            )
            d_bit = onehot_kernels.extract_dabit_bit(m_sh.share)
            r3_parts.append(b_xor ^ d_bit)
        u_cat = reveal_packed_bits(jnp.concatenate(r3_parts, axis=0))

        outs = []
        r3_off = 0
        for (kind, x, info), c_i in zip(meta, c_list, strict=True):
            if kind == "noop":
                outs.append(x)
                continue
            m_i, n_i, lay, _, blk = info
            u_i = u_cat[r3_off : r3_off + n_i]
            r3_off += n_i
            d_off = lay.total_words + onehot_kernels.mono_words(lay)
            b_lo = onehot_kernels.f2_b2a_finish(
                u_i, blk.share[:, d_off], is_rank0
            )
            y_flat = _ars_single_finish(
                c_i, b_lo, blk.share, lay, m_i, is_rank0
            )
            outs.append(
                Array.from_shares(
                    y_flat.reshape(x.size()),
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
            )
        return tuple(outs)

    outs = []
    r2_off = 0
    for (kind, x, info), c_i in zip(meta, c_list, strict=True):
        if kind == "noop":
            outs.append(x)
            continue
        m_i, n_i, lay, _, blk = info
        nb = n_i * lay.nvars
        e_i = e_cat[r2_off : r2_off + nb].reshape(n_i, lay.nvars)
        r2_off += nb
        b_lo = onehot_kernels.cdf_output_share(
            c_i, e_i, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
        y_flat = _ars_single_finish(c_i, b_lo, blk.share, lay, m_i, is_rank0)
        outs.append(
            Array.from_shares(
                y_flat.reshape(x.size()),
                precision=x.precision,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
        )
    return tuple(outs)

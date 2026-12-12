#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Faithful N-party truncation (Pi_Trunc, Pi_Trunc^(3), and Pi^sum)."""

import jax
import jax.numpy as jnp

import prix.communicator as comm
from prix.communicator.bits import pack_mod_shares
from prix.communicator.bits import reveal_packed_bits
from prix.communicator.bits import reveal_packed_row_bits
from prix.communicator.bits import unpack_summed_mod_from_packed
from prix.config import cfg
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.encoder import DATATYPE
from prix.encoder import to_jax
from prix.step import kernels as step_kernels
from prix.step import sum_kernels
from prix.step import tele_kernels

_ARS_GAP_BITS = 62


@jax.jit
def _ars_r1_mask_jit(x_flat, r_share, offset_i64):
    """Fused Round-1 masking `(x_flat + offset) + r_share`."""
    return (x_flat + offset_i64) + r_share


def step_ars(
    x,
    shift: int,
    *,
    round_nearest: bool = True,
    f2_monos: bool = False,
    sum_mode: bool = False,
):
    """Exact $N$-party faithful deterministic ARS via fused Step borrow."""
    return step_ars_batch(
        [(x, shift)],
        round_nearest=round_nearest,
        f2_monos=f2_monos,
        sum_mode=sum_mode,
    )[0]


def step_ars_batch(
    items,
    *,
    round_nearest: bool = True,
    f2_monos: bool = False,
    sum_mode: bool = False,
):
    """Truncate `(x, m)` pairs together in 2 (or 3) rounds via Step-ARS."""
    from prix.communicator.lockstep import drive

    return drive(
        step_ars_batch_gen(
            items,
            round_nearest=round_nearest,
            f2_monos=f2_monos,
            sum_mode=sum_mode,
        )
    )


def step_ars_batch_gen(
    items,
    *,
    round_nearest: bool = True,
    f2_monos: bool = False,
    sum_mode: bool = False,
):
    """Round generator for `step_ars_batch` (`prix.communicator.lockstep`)."""
    from prix.array import Array
    from prix.array import Ptype

    if f2_monos and sum_mode:
        raise ValueError("step_ars cannot combine f2_monos and sum_mode")
    max_shift = 61 if round_nearest else 62
    for x, m in items:
        ringprobe.record("trunc_prob", x.share)
        if int(m) > max_shift:
            raise ValueError(
                f"step_ars requires 0 < shift <= {max_shift}, got shift={m}"
            )

    import numpy as np

    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if comm.get().get_world_size() == 1:
        outs = []
        for x, m in items:
            m_i = int(m)
            if m_i <= 0 or int(x.nelement()) == 0:
                outs.append(x)
                continue
            if is_symbolic_mode() or isinstance(x.share, _MetaShare):
                y_sh = _MetaShare(x.size(), np.int64)
            else:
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
    use_sum = bool(sum_mode)
    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0

    if is_symbolic_mode():
        total_r1 = 0
        total_r2 = 0
        sum_specs = []
        outs = []
        for x, m in items:
            m_i = int(m)
            n_i = int(x.nelement())
            if m_i <= 0 or n_i == 0:
                outs.append(x)
                continue
            if use_sum:
                lay = sum_kernels.resolve_sum_layout(
                    m_i, chunk_bits, kind="ars", mode="ars"
                )
                dealer.generate_step_sum(
                    n_i, "ars", m_i, chunk_bits, mode="ars", device=x.device
                )
                sum_specs.append((n_i, lay.l_ks, lay.r2_bits))
            else:
                lay = step_kernels.resolve_layout(
                    "ars", m_i, chunk_bits, f2_monos=use_f2
                )
                dealer.generate_step(
                    n_i,
                    "ars",
                    m_i,
                    chunk_bits,
                    mode="ars",
                    f2_monos=use_f2,
                    device=x.device,
                )
                total_r2 += n_i * lay.nvars
            total_r1 += n_i
            outs.append(
                Array.from_shares(
                    _MetaShare(x.size(), np.int64),
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
            )
        if total_r1 > 0:
            yield comm.get().all_reduce(
                _MetaShare((total_r1,), np.int64), op="sum", async_op=True
            )
            if use_sum:
                if len({l_ks for _, l_ks, _ in sum_specs}) == 1:
                    r2_bits_tot = sum(n_i * r2_b for n_i, _, r2_b in sum_specs)
                    r2_words = (r2_bits_tot + 63) // 64
                else:
                    r2_words = sum(
                        (n_i * r2_b + 63) // 64 for n_i, _, r2_b in sum_specs
                    )
                yield comm.get().all_gather(
                    _MetaShare((r2_words,), np.int64), async_op=True
                )
            else:
                yield reveal_packed_bits(
                    _MetaShare((total_r2,), np.int64), async_op=True
                )
                if use_f2:
                    yield reveal_packed_bits(
                        _MetaShare((total_r1,), np.int64), async_op=True
                    )
        return tuple(outs)

    msgs_r1 = []
    meta = []
    for x, m in items:
        m_i = int(m)
        x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
        n_i = int(x_flat.size)
        if m_i <= 0 or n_i == 0:
            meta.append(("noop", x, None))
            continue
        if use_sum:
            lay = sum_kernels.resolve_sum_layout(
                m_i, chunk_bits, kind="ars", mode="ars"
            )
            r, rho_sh, blk = dealer.generate_step_sum(
                n_i, "ars", m_i, chunk_bits, mode="ars", device=x.device
            )
            mask_sh = rho_sh
        else:
            lay = step_kernels.resolve_layout(
                "ars", m_i, chunk_bits, f2_monos=use_f2
            )
            r, mask_sh, blk = dealer.generate_step(
                n_i,
                "ars",
                m_i,
                chunk_bits,
                mode="ars",
                f2_monos=use_f2,
                device=x.device,
            )
        offset = (
            (1 << _ARS_GAP_BITS) + ((1 << (m_i - 1)) if round_nearest else 0)
            if is_rank0
            else 0
        )
        msgs_r1.append(_ars_r1_mask_jit(x_flat, r.share, jnp.int64(offset)))
        meta.append(("ars", x, (m_i, n_i, lay, mask_sh, blk)))

    if not msgs_r1:
        return tuple(x for _, x, _ in meta)

    r1_msg = (
        msgs_r1[0] if len(msgs_r1) == 1 else jnp.concatenate(msgs_r1, axis=0)
    )
    c_cat = yield comm.get().all_reduce(r1_msg, op="sum", async_op=True)
    c_cat = to_jax(c_cat, dtype=DATATYPE)

    n_active = len(msgs_r1)
    same_l_ks = (
        use_sum
        and len({info[2].l_ks for kind, _, info in meta if kind != "noop"}) == 1
    )
    c_list = []
    r2_parts = []
    r2_nvars = []
    r2_sum_items = []
    r1_off = 0
    for kind, _, info in meta:
        if kind == "noop":
            c_list.append(None)
            continue
        _, n_i, lay, m_sh, blk = info
        c_i = c_cat if n_active == 1 else c_cat[r1_off : r1_off + n_i]
        r1_off += n_i
        c_list.append(c_i)
        if use_sum:
            if n_active == 1 or not same_l_ks:
                r2_sum_items.append(
                    (
                        sum_kernels.sum_masked_sums_wire(
                            c_i, blk.share, m_sh.share, lay, is_rank0
                        ),
                        lay.l_ks,
                    )
                )
            else:
                s_i = sum_kernels.sum_masked_sums(
                    c_i, blk.share, m_sh.share, lay, is_rank0
                )
                r2_sum_items.append((s_i, lay.l_ks))
        else:
            if n_active == 1:
                r2_parts.append(
                    step_kernels.cdf_masked_bits_wire(
                        c_i, blk.share, m_sh.share, lay
                    )
                )
            else:
                r2_parts.append(
                    step_kernels.cdf_masked_bits_packed(
                        c_i, blk.share, m_sh.share, lay
                    )
                )
            r2_nvars.append(lay.nvars)

    if use_sum:
        if n_active == 1:
            packed_r2 = r2_sum_items[0][0]
        elif same_l_ks:
            packed_r2 = pack_mod_shares(
                jnp.concatenate([s_i for s_i, _ in r2_sum_items], axis=1),
                r2_sum_items[0][1],
            )
        else:
            packed_r2 = jnp.concatenate(
                [p_i for p_i, _ in r2_sum_items], axis=0
            )
        gathered = yield comm.get().all_gather(packed_r2, async_op=True)
        outs = []
        if same_l_ks and n_active > 1:
            l_ks0 = r2_sum_items[0][1]
            s_cat = unpack_summed_mod_from_packed(gathered, 0, (r1_off,), l_ks0)
            elem_off = 0
            for (kind, x, info), c_i in zip(meta, c_list, strict=True):
                if kind == "noop":
                    outs.append(x)
                    continue
                m_i, n_i, lay, _, blk = info
                s_i = s_cat[:, elem_off : elem_off + n_i]
                elem_off += n_i
                y_flat = sum_kernels.sum_ars_output_share(
                    c_i, s_i, blk.share, lay, jnp.int64(m_i), is_rank0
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
        w_off = 0
        for (kind, x, info), c_i in zip(meta, c_list, strict=True):
            if kind == "noop":
                outs.append(x)
                continue
            m_i, n_i, lay, _, blk = info
            w_i = (n_i * lay.r2_bits + 63) // 64
            g_slice = (
                gathered
                if n_active == 1
                else [g[w_off : w_off + w_i] for g in gathered]
            )
            w_off += w_i
            s_i = unpack_summed_mod_from_packed(g_slice, 0, (n_i,), lay.l_ks)
            y_flat = sum_kernels.sum_ars_output_share(
                c_i, s_i, blk.share, lay, jnp.int64(m_i), is_rank0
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

    same_nvars = len(set(r2_nvars)) == 1
    if n_active == 1:
        nv0 = r2_nvars[0]
        n0 = next(info[1] for kind, _, info in meta if kind != "noop")
        e_packed_cat = yield reveal_packed_row_bits(
            r2_parts[0],
            nv0,
            async_op=True,
            already_packed=True,
            out_shape=(n0,),
            out_u32=(nv0 <= 32),
        )
    elif same_nvars:
        nv0 = r2_nvars[0]
        e_packed_cat = yield reveal_packed_row_bits(
            jnp.concatenate(r2_parts, axis=0),
            nv0,
            async_op=True,
            out_u32=(nv0 <= 32),
        )
    else:
        e_cat = yield reveal_packed_bits(
            jnp.concatenate(
                [
                    step_kernels._unpack_nvars_u64(ep, nv).reshape(-1)
                    for ep, nv in zip(r2_parts, r2_nvars, strict=True)
                ],
                axis=0,
            ),
            async_op=True,
        )

    if use_f2:
        r3_parts = []
        r2_off = 0
        for (kind, _, info), c_i in zip(meta, c_list, strict=True):
            if kind == "noop":
                continue
            _, n_i, lay, m_sh, blk = info
            if same_nvars:
                e_i = (
                    e_packed_cat
                    if n_active == 1
                    else e_packed_cat[r2_off : r2_off + n_i]
                )
                r2_off += n_i
            else:
                nb = n_i * lay.nvars
                e_i = e_cat[r2_off : r2_off + nb].reshape(n_i, lay.nvars)
                r2_off += nb
            b_xor = step_kernels.f2_output_xor_share(
                c_i, e_i, blk.share, lay, is_rank0, col_offset=lay.total_words
            )
            d_bit = step_kernels.extract_dabit_bit(m_sh.share)
            r3_parts.append(b_xor ^ d_bit)
        r3_msg = (
            r3_parts[0]
            if len(r3_parts) == 1
            else jnp.concatenate(r3_parts, axis=0)
        )
        u_cat = yield reveal_packed_bits(r3_msg, async_op=True)

        outs = []
        r3_off = 0
        for (kind, x, info), c_i in zip(meta, c_list, strict=True):
            if kind == "noop":
                outs.append(x)
                continue
            m_i, n_i, lay, _, blk = info
            u_i = u_cat if n_active == 1 else u_cat[r3_off : r3_off + n_i]
            r3_off += n_i
            d_off = lay.total_words + step_kernels.mono_words(lay)
            y_flat = step_kernels.f2_b2a_ars_finish(
                c_i,
                u_i,
                blk.share[d_off],
                blk.share[d_off + 1],
                blk.share[d_off + 2],
                jnp.int64(m_i),
                is_rank0,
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
        if same_nvars:
            e_i = (
                e_packed_cat
                if n_active == 1
                else e_packed_cat[r2_off : r2_off + n_i]
            )
            r2_off += n_i
        else:
            nb = n_i * lay.nvars
            e_i = e_cat[r2_off : r2_off + nb].reshape(n_i, lay.nvars)
            r2_off += nb
        y_flat = step_kernels.cdf_ars_output_share(
            c_i, e_i, blk.share, lay, jnp.int64(m_i), is_rank0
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


def step_tele(x, shift: int, *, max_chunks: int = 16):
    """Unbiased 1-round $N$-party Telescoping-Step probabilistic ARS."""
    return step_tele_batch([(x, shift)], max_chunks=max_chunks)[0]


def step_tele_batch(items, *, max_chunks: int = 16):
    """Truncate `(x, m)` pairs together in 1 round via Telescoping-Step."""
    from prix.communicator.lockstep import drive

    return drive(step_tele_batch_gen(items, max_chunks=max_chunks))


def step_tele_batch_gen(items, *, max_chunks: int = 16):
    """Round generator for `step_tele_batch` (`prix.communicator.lockstep`)."""
    import numpy as np

    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    for x, m in items:
        ringprobe.record("trunc_prob", x.share)
        if int(m) > 62:
            raise ValueError(
                f"step_tele requires 0 < shift <= 62, got shift={m}"
            )

    if comm.get().get_world_size() == 1:
        outs = []
        for x, m in items:
            m_i = int(m)
            if m_i <= 0 or int(x.nelement()) == 0:
                outs.append(x)
                continue
            if is_symbolic_mode() or isinstance(x.share, _MetaShare):
                y_sh = _MetaShare(x.size(), np.int64)
            else:
                y_sh = jax.lax.shift_right_arithmetic(x.share, jnp.int64(m_i))
            outs.append(
                Array.from_shares(
                    y_sh,
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
            )
        return tuple(outs)

    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0

    if is_symbolic_mode():
        total_r1 = 0
        outs = []
        for x, m in items:
            m_i = int(m)
            n_i = int(x.nelement())
            if m_i <= 0 or n_i == 0:
                outs.append(x)
                continue
            dealer.generate_step_tele(
                n_i, m_i, max_chunks=int(max_chunks), device=x.device
            )
            total_r1 += n_i
            outs.append(
                Array.from_shares(
                    _MetaShare(x.size(), np.int64),
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
            )
        if total_r1 > 0:
            yield comm.get().all_reduce(
                _MetaShare((total_r1,), np.int64), op="sum", async_op=True
            )
        return tuple(outs)

    msgs_r1 = []
    meta = []
    for x, m in items:
        m_i = int(m)
        x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
        n_i = int(x_flat.size)
        if m_i <= 0 or n_i == 0:
            meta.append(("noop", x, None))
            continue
        lay = tele_kernels.resolve_tele_layout(m_i, max_chunks=int(max_chunks))
        r_sh, blk_sh = dealer.generate_step_tele(
            n_i, m_i, max_chunks=int(max_chunks), device=x.device
        )
        offset = (1 << _ARS_GAP_BITS) if is_rank0 else 0
        msgs_r1.append(_ars_r1_mask_jit(x_flat, r_sh.share, jnp.int64(offset)))
        meta.append(("tele", x, (n_i, lay, blk_sh)))

    if not msgs_r1:
        return tuple(x for _, x, _ in meta)

    n_active = len(msgs_r1)
    r1_msg = msgs_r1[0] if n_active == 1 else jnp.concatenate(msgs_r1, axis=0)
    c_cat = yield comm.get().all_reduce(r1_msg, op="sum", async_op=True)
    c_cat = to_jax(c_cat, dtype=DATATYPE)

    outs = []
    r1_off = 0
    for kind, x, info in meta:
        if kind == "noop":
            outs.append(x)
            continue
        n_i, lay, blk_sh = info
        c_i = c_cat if n_active == 1 else c_cat[r1_off : r1_off + n_i]
        r1_off += n_i
        y_flat = tele_kernels.tele_output_share(
            c_i, blk_sh.share, lay, is_rank0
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

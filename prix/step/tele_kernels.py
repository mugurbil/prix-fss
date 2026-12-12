#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""1-round N-party Telescoping-Step probabilistic truncation over Z_{2^64}."""

from dataclasses import dataclass
import functools

import jax
import jax.numpy as jnp
import numpy as np

from prix.runtime.csrc_loader import ensure_step_sum_ffi
from prix.runtime.csrc_loader import step_c_enabled
from prix.step.kernels import DATATYPE
from prix.step.kernels import _step_eval_chunk

__all__ = [
    "TeleLayout",
    "block_width",
    "dealer_material",
    "dealer_material_np",
    "preproc_bits",
    "resolve_tele_layout",
    "tele_output_share",
]


@dataclass(frozen=True)
class TeleLayout:
    """Layout parameters for 1-round Telescoping-Step truncation."""

    shift: int
    c_chunks: int
    chunks: tuple[int, ...]
    shifts: tuple[int, ...]
    row_offsets: tuple[int, ...]
    signs: tuple[int, ...]
    odd_mid_idx: int
    table_words: int
    width: int
    all_1bit: bool
    k_per: int
    n_u_words: int
    b_word: int
    b_bit: int


@functools.cache
def resolve_tele_layout(shift: int, max_chunks: int = 16) -> TeleLayout:
    """Resolve chunk and coin-packing layout for `(shift, max_chunks)`."""
    m = int(shift)
    mc = int(max_chunks)
    if not (1 <= m <= 62):
        raise ValueError(f"step_tele requires 1 <= shift <= 62, got {m}")
    if mc < 0:
        raise ValueError(f"max_chunks must be >= 0, got {mc}")

    if mc == 0:
        c_chunks = m
        chunks = (1,) * m
    else:
        c_chunks = min(mc, m)
        w_lo, rem = divmod(m, c_chunks)
        chunks = (w_lo,) * (c_chunks - rem) + (w_lo + 1,) * rem

    if max(chunks) > 12:
        raise ValueError(
            f"step_tele chunk width {max(chunks)} > 12 for shift={m}, "
            f"max_chunks={mc}"
        )

    shifts = []
    row_offsets = []
    bit_pos = 0
    row_pos = 0
    for w in chunks:
        shifts.append(bit_pos)
        row_offsets.append(row_pos)
        bit_pos += w
        row_pos += (1 << w) - 1

    if c_chunks == 1:
        signs = (1,)
        odd_mid_idx = -1
        k_per = 1
        n_u_words = 0
        b_word = -1
        b_bit = 0
    else:
        signs = (
            (1,)
            + tuple(1 if (h % 2 == 1) else -1 for h in range(1, c_chunks - 1))
            + (-1,)
        )
        odd_mid_idx = (
            c_chunks - 2 if (c_chunks >= 3 and c_chunks % 2 == 1) else -1
        )
        k_per = 64 // m
        n_u = c_chunks - 1
        base_w = (n_u + k_per - 1) // k_per
        if odd_mid_idx < 0:
            n_u_words = base_w
            b_word = -1
            b_bit = 0
        elif n_u % k_per != 0:
            n_u_words = base_w
            b_word = base_w - 1
            b_bit = (n_u % k_per) * m
        elif k_per * m < 64:
            n_u_words = base_w
            b_word = 0
            b_bit = 63
        else:
            n_u_words = base_w + 1
            b_word = base_w
            b_bit = 0

    return TeleLayout(
        shift=m,
        c_chunks=c_chunks,
        chunks=chunks,
        shifts=tuple(shifts),
        row_offsets=tuple(row_offsets),
        signs=signs,
        odd_mid_idx=odd_mid_idx,
        table_words=row_pos,
        width=2 + row_pos,
        all_1bit=all(w == 1 for w in chunks),
        k_per=k_per,
        n_u_words=n_u_words,
        b_word=b_word,
        b_bit=b_bit,
    )


def block_width(lay: TeleLayout) -> int:
    """Total 64-bit rows per element in SoA `blk` `(width, n)`."""
    return lay.width


def preproc_bits(lay: TeleLayout, n: int) -> int:
    """Dealer/storage preprocessing bits per party for `n` elements."""
    return int(n) * 64 * (1 + lay.width)


@functools.cache
def _tele_layout_meta_np(lay: TeleLayout) -> np.ndarray:
    """Pack `TeleLayout` into a read-only `int64` metadata vector for C."""
    vals = (
        [
            lay.shift,
            lay.c_chunks,
            lay.table_words,
            lay.odd_mid_idx,
            lay.k_per,
            lay.n_u_words,
            lay.b_word,
            lay.b_bit,
        ]
        + list(lay.chunks)
        + list(lay.shifts)
        + list(lay.row_offsets)
        + list(lay.signs)
    )
    arr = np.asarray(vals, dtype=np.int64)
    arr.setflags(write=False)
    return arr


def _tele_c_compatible(lay: TeleLayout) -> bool:
    return 1 <= lay.c_chunks <= 62 and max(lay.chunks) <= 12


def _tele_ffi_ok(lay: TeleLayout) -> bool:
    return (
        jax.default_backend() == "cpu"
        and step_c_enabled()
        and _tele_c_compatible(lay)
        and ensure_step_sum_ffi()
    )


def _add_mod_s_jax(q, rem, addend, s_u64):
    """Overflow-free `(q * S + rem) + addend` with `0 <= rem, addend < S`."""
    s = rem + addend
    carry = s >= s_u64
    rem_new = jnp.where(carry, s - s_u64, s)
    return q + carry.astype(DATATYPE), rem_new


def _sub_mod_s_jax(q, rem, subend, s_u64, mask_u64):
    """Overflow-free `(q * S + rem) - subend` with `0 <= rem, subend < S`."""
    bor = rem < subend
    rem_new = (rem - subend) & mask_u64
    return q - bor.astype(DATATYPE), rem_new


@functools.partial(jax.jit, static_argnames=("lay",))
def dealer_material(r, u_words, lay: TeleLayout):
    """Build cleartext SoA block `blk` `(lay.width, n)` in JAX."""
    n = r.shape[0]
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    r_hi = (r_u >> jnp.uint64(lay.shift)).astype(DATATYPE)
    r_msb = (r_u >> jnp.uint64(63)).astype(DATATYPE)
    if n == 0:
        return jnp.zeros((lay.width, 0), dtype=DATATYPE)

    if lay.c_chunks == 1:
        r0 = (r_u & jnp.uint64(1)).astype(DATATYPE)
        r_hi_tilde = r_hi + r0
        t_row = -r0
        return jnp.stack([r_hi_tilde, r_msb, t_row], axis=0)

    m_u = jnp.uint64(lay.shift)
    s_u = jnp.uint64(1) << m_u
    mask_u = s_u - jnp.uint64(1)
    u_u = jax.lax.bitcast_convert_type(u_words, jnp.uint64)

    us = [
        (u_u[idx // lay.k_per] >> jnp.uint64((idx % lay.k_per) * lay.shift))
        & mask_u
        for idx in range(lay.c_chunks - 1)
    ]
    if lay.odd_mid_idx >= 0:
        b_bit = (u_u[lay.b_word] >> jnp.uint64(lay.b_bit)) & jnp.uint64(1)
        mid_off = (s_u >> jnp.uint64(1)) - b_bit
    else:
        mid_off = None

    r_hi_tilde = r_hi
    rows = []
    for h in range(lay.c_chunks):
        w = lay.chunks[h]
        sh = lay.shifts[h]
        sgn = lay.signs[h]
        n_vals = 1 << w
        r_h = (r_u >> jnp.uint64(sh)) & jnp.uint64(n_vals - 1)
        vs = jnp.arange(n_vals, dtype=jnp.uint64)[:, None]
        q = -jnp.where(vs > r_h[None, :], jnp.int64(1), jnp.int64(0))
        rem = ((r_h[None, :] - vs) << jnp.uint64(sh)) & mask_u
        if h < lay.c_chunks - 1:
            q, rem = _add_mod_s_jax(q, rem, us[h][None, :], s_u)
        if h > 0:
            q, rem = _sub_mod_s_jax(q, rem, us[h - 1][None, :], s_u, mask_u)
        if h == lay.odd_mid_idx:
            q, rem = _add_mod_s_jax(q, rem, mid_off[None, :], s_u)
        t_h = q if sgn == 1 else (q + (rem != jnp.uint64(0)).astype(DATATYPE))
        t0 = t_h[0]
        r_hi_tilde = r_hi_tilde + t0
        rows.append(t_h[1:] - t0[None, :])

    return jnp.concatenate([r_hi_tilde[None, :], r_msb[None, :], *rows], axis=0)


def _add_mod_s_np(q, rem, addend, s_u64):
    s = rem + addend
    carry = s >= s_u64
    rem_new = np.where(carry, s - s_u64, s)
    return q + carry.astype(np.int64), rem_new


def _sub_mod_s_np(q, rem, subend, s_u64, mask_u64):
    bor = rem < subend
    rem_new = (rem - subend) & mask_u64
    return q - bor.astype(np.int64), rem_new


def dealer_material_np(r: np.ndarray, u_words: np.ndarray, lay: TeleLayout):
    """Build cleartext SoA block `blk` `(lay.width, n)` in NumPy."""
    n = r.shape[0]
    r_u = np.asarray(r, dtype=np.int64).view(np.uint64)
    r_hi = (r_u >> np.uint64(lay.shift)).astype(np.int64)
    r_msb = (r_u >> np.uint64(63)).astype(np.int64)
    out = np.empty((lay.width, n), dtype=np.int64)
    if n == 0:
        return out

    if lay.c_chunks == 1:
        r0 = (r_u & np.uint64(1)).astype(np.int64)
        with np.errstate(over="ignore"):
            out[0] = r_hi + r0
            out[1] = r_msb
            out[2] = -r0
        return out

    s_u = np.uint64(1) << np.uint64(lay.shift)
    mask_u = s_u - np.uint64(1)
    u_u = np.asarray(u_words, dtype=np.uint64)
    us = [
        (u_u[idx // lay.k_per] >> np.uint64((idx % lay.k_per) * lay.shift))
        & mask_u
        for idx in range(lay.c_chunks - 1)
    ]
    if lay.odd_mid_idx >= 0:
        b_bit = (u_u[lay.b_word] >> np.uint64(lay.b_bit)) & np.uint64(1)
        mid_off = (s_u >> np.uint64(1)) - b_bit
    else:
        mid_off = None

    with np.errstate(over="ignore"):
        r_hi_tilde = r_hi.copy()
        row_idx = 2
        for h in range(lay.c_chunks):
            w = lay.chunks[h]
            sh = lay.shifts[h]
            sgn = lay.signs[h]
            n_vals = 1 << w
            r_h = (r_u >> np.uint64(sh)) & np.uint64(n_vals - 1)
            vs = np.arange(n_vals, dtype=np.uint64)[:, None]
            q = -np.where(vs > r_h[None, :], np.int64(1), np.int64(0))
            rem = ((r_h[None, :] - vs) << np.uint64(sh)) & mask_u
            if h < lay.c_chunks - 1:
                q, rem = _add_mod_s_np(q, rem, us[h][None, :], s_u)
            if h > 0:
                q, rem = _sub_mod_s_np(q, rem, us[h - 1][None, :], s_u, mask_u)
            if h == lay.odd_mid_idx:
                q, rem = _add_mod_s_np(q, rem, mid_off[None, :], s_u)
            nz = (rem != np.uint64(0)).astype(np.int64)
            t_h = q if sgn == 1 else (q + nz)
            t0 = t_h[0]
            r_hi_tilde += t0
            n_ent = n_vals - 1
            out[row_idx : row_idx + n_ent] = t_h[1:] - t0[None, :]
            row_idx += n_ent
        out[0] = r_hi_tilde
        out[1] = r_msb
    return out


def _select_chunk_table(c_h, tbl_rows, w: int):
    """Select `tbl[c_h]` for `0 <= c_h < 2^w`, where `tbl[0] == 0`."""
    if w == 1:
        return tbl_rows[0] & (-(c_h & jnp.uint32(1)).astype(DATATYPE))
    if w == 2:
        b0 = (c_h & jnp.uint32(1)) != 0
        b1 = (c_h & jnp.uint32(2)) != 0
        lo = jnp.where(b0, tbl_rows[0], jnp.int64(0))
        hi = jnp.where(b0, tbl_rows[2], tbl_rows[1])
        return jnp.where(b1, hi, lo)
    if w == 3:
        b0 = (c_h & jnp.uint32(1)) != 0
        b1 = (c_h & jnp.uint32(2)) != 0
        b2 = (c_h & jnp.uint32(4)) != 0
        p0 = jnp.where(b0, tbl_rows[0], jnp.int64(0))
        p1 = jnp.where(b0, tbl_rows[2], tbl_rows[1])
        p2 = jnp.where(b0, tbl_rows[4], tbl_rows[3])
        p3 = jnp.where(b0, tbl_rows[6], tbl_rows[5])
        lo = jnp.where(b1, p1, p0)
        hi = jnp.where(b1, p3, p2)
        return jnp.where(b2, hi, lo)
    idx = jnp.where(
        c_h > jnp.uint32(0),
        (c_h - jnp.uint32(1)).astype(jnp.int32),
        jnp.int32(0),
    )
    picked = jnp.take_along_axis(tbl_rows, idx[None, :], axis=0)[0]
    return jnp.where(c_h != jnp.uint32(0), picked, jnp.int64(0))


def _tele_output_core(c, blk_share, lay: TeleLayout, is_rank0: bool):
    """Unjitted core: compute Round-1 Telescoping output share on `(n,)`."""
    c_u = jax.lax.bitcast_convert_type(c, jnp.uint64)
    n = c.shape[0]
    if lay.all_1bit:
        t_sum = jnp.zeros((n,), dtype=DATATYPE)
        for h in range(lay.c_chunks):
            bit = ((c_u >> jnp.uint64(h)) & jnp.uint64(1)).astype(DATATYPE)
            t_sum = t_sum + (blk_share[2 + h] & (-bit))
    else:
        c_lo = c_u.astype(jnp.uint32)
        c_hi_u32 = (c_u >> jnp.uint64(32)).astype(jnp.uint32)
        t_sum = jnp.zeros((n,), dtype=DATATYPE)
        for h in range(lay.c_chunks):
            w = lay.chunks[h]
            sh = lay.shifts[h]
            r_off = 2 + lay.row_offsets[h]
            n_entries = (1 << w) - 1
            if sh + w <= 32:
                c_h = ((c_lo >> jnp.uint32(sh)) if sh else c_lo) & jnp.uint32(
                    n_entries
                )
            elif sh >= 32:
                s32 = sh - 32
                c_h = (
                    (c_hi_u32 >> jnp.uint32(s32)) if s32 else c_hi_u32
                ) & jnp.uint32(n_entries)
            else:
                c_h = (
                    (c_lo >> jnp.uint32(sh)) | (c_hi_u32 << jnp.uint32(32 - sh))
                ) & jnp.uint32(n_entries)
            t_sum = t_sum + _select_chunk_table(
                c_h, blk_share[r_off : r_off + n_entries], w
            )

    not_msb = jnp.int64(1) - (c_u >> jnp.uint64(63)).astype(DATATYPE)
    w_scale = jnp.int64(1) << jnp.int64(64 - lay.shift)
    y = -blk_share[0] + (w_scale * not_msb) * blk_share[1] - t_sum
    if is_rank0:
        y = (
            y
            + (c_u >> jnp.uint64(lay.shift)).astype(DATATYPE)
            - (jnp.int64(1) << jnp.int64(62 - lay.shift))
        )
    return y


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _tele_output_block(c, blk_share, lay: TeleLayout, is_rank0: bool):
    return _tele_output_core(c, blk_share, lay, is_rank0)


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0", "chunk_size"))
def _tele_output_chunked(
    c, blk_share, lay: TeleLayout, is_rank0: bool, chunk_size: int
):
    n = c.shape[0]
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    if n_full > 0:
        blk_in = (
            blk_share[:, :n_main]
            .reshape((lay.width, n_full, chunk_size))
            .swapaxes(0, 1)
        )
        xs = (c[:n_main].reshape((n_full, chunk_size)), blk_in)

        def step(_carry, item):
            cb, bb = item
            return None, _tele_output_core(cb, bb, lay, is_rank0)

        _, ys = jax.lax.scan(step, None, xs)
        out = ys.reshape((n_main,))
    else:
        out = jnp.zeros((0,), dtype=DATATYPE)
    if tail > 0:
        res = _tele_output_core(
            c[n_main:], blk_share[:, n_main:], lay, is_rank0
        )
        out = jnp.concatenate([out, res], axis=0) if n_full > 0 else res
    return out


@functools.partial(jax.jit, static_argnames=("lay", "is_rank0"))
def _tele_output_ffi(c, blk_share, lay: TeleLayout, is_rank0: bool):
    meta = jnp.asarray(_tele_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_tele_eval",
        jax.ShapeDtypeStruct((c.shape[0],), DATATYPE),
        vmap_method="sequential",
    )(c, blk_share, jnp.int64(is_rank0), meta)


def tele_output_share(c, blk_share, lay: TeleLayout, is_rank0: bool):
    """Evaluate 1-round Telescoping-Step truncation output share on `(n,)`."""
    if c.shape[0] == 0:
        return jnp.zeros((0,), dtype=DATATYPE)
    if _tele_ffi_ok(lay):
        return _tele_output_ffi(c, blk_share, lay, is_rank0)
    chunk_size = _step_eval_chunk()
    if chunk_size <= 0 or c.shape[0] <= chunk_size:
        return _tele_output_block(c, blk_share, lay, is_rank0)
    return _tele_output_chunked(c, blk_share, lay, is_rank0, chunk_size)

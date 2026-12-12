#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""N-party perfectly secure binary (F_2) embedding lookup protocol.

Replaces N-party ``O(n * V)`` ring one-hot masks and ``O(n * V)`` matrix
multiplications with:

1. Bit-packed binary one-hot vectors over ``V_pad = 2^B`` where
   ``B = max(1, (V - 1).bit_length())`` (eliminating non-power-of-two ``% V``
   wrap-around in both ``f2`` and ``arithmetic`` modes), packed into ``B`` bits
   on Round 1.
2. Public fixed-point bit-width bounding via ``cfg.mpc.embed_int_bits``
   (``k = min(64, max(2, precision_bits + embed_int_bits))`` when integer-bound
   is set, else ``k = 64``), shifting signed values into unsigned ``[0, 2^k)``
   and contracting via a local F_2 XOR-dot (CPU C/OpenMP 4-Russians XLA FFI
   kernel or chunked bit-sliced ``int8`` matmul in XLA).
3. Static private weights masked in F_2 (the dealer only holds uniform F_2 mask
   ``B_xor``; each party holds ``E_bits ^ B_xor`` or ``B_xor_i``), requiring 1
   extra bit-packed round (``n * ceil(V / 64) * 8`` bytes) instead of
   ``n * V * 8`` bytes for arithmetic triples.
4. Output-only B2A conversion into ``Z_{2^{k+1}}`` (using non-straddling packed
   additive shares) followed by a 1-round linear MSB lift to ``Z_{2^64}`` (or
   optional 1-round direct ``Z_{2^64}`` B2A when ``cfg.mpc.embed_b2a`` is
   ``"direct"``).
"""

import ctypes
import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.communicator.bits import reveal_packed_mod
from prix.communicator.bits import reveal_packed_row_bits
from prix.config import cfg
from prix.dealer.base import _weight_registry
from prix.dealer.base import resolve_wview
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import encode
from prix.encoder import replicated_device
from prix.encoder import to_jax
from prix.runtime.csrc_loader import _get_aes_lib
from prix.runtime.csrc_loader import ensure_step_sum_ffi
from prix.runtime.csrc_loader import step_c_enabled

_F2_XOR_DOT_CHUNK_ELEMS = (
    1 << 24
)  # Cap unpacked (chunk, V) int8 staging ~16 MiB
_KBITS_CACHE: dict = {}


def embed_pad_bits(vocab_size: int) -> tuple[int, int]:
    """Return ``(B, V_pad)`` with ``V_pad = 2^B >= max(2, vocab_size)``."""
    v = int(vocab_size)
    if v < 1:
        raise ValueError(f"Embedding vocab_size must be >= 1, got {vocab_size}")
    b = max(1, (v - 1).bit_length())
    return b, 1 << b


def embed_k_bits(out_prec: int) -> int:
    """Return bit width ``k`` for ``f2`` embedding table encodings."""
    ib = getattr(cfg.mpc, "embed_int_bits", 4)
    if ib is None:
        return 64
    ib_i = int(ib)
    if ib_i < 1:
        raise ValueError(
            f"cfg.mpc.embed_int_bits must be >= 1 or None, got {ib!r}"
        )
    return min(64, max(2, int(out_prec) + ib_i))


def embed_use_lift(k_bits: int) -> bool:
    """Return whether ``f2`` uses Z_{2^{k+1}} B2A + 1-round linear MSB lift."""
    raw = getattr(cfg.mpc, "embed_b2a", "lift")
    mode = str(raw).strip().lower()
    if mode not in ("lift", "direct"):
        raise ValueError(
            f"Unknown cfg.mpc.embed_b2a {raw!r}; expected 'lift' or 'direct'"
        )
    return mode == "lift" and int(k_bits) <= 62


@functools.cache
def b2a_slot_layout(
    k_bits: int, m_bits: int
) -> tuple[int, tuple[tuple[int, int, int], ...]]:
    """Pack B2A bit lanes of widths ``m_bits - b`` into 64-bit words.

    Uses first-fit decreasing with zero cross-word straddling. Returns
    ``(n_words, slots)`` where ``slots[b] = (word_idx, bit_off, width_b)``.
    """
    k = int(k_bits)
    m = int(m_bits)
    if not (1 <= k <= m <= 64):
        raise ValueError(f"Invalid B2A slot dimensions k_bits={k}, m_bits={m}")
    widths = [m - b for b in range(k)]
    order = sorted(range(k), key=lambda b: (-widths[b], b))
    used: list[int] = []
    placed: list[tuple[int, int, int] | None] = [None] * k
    for b in order:
        w = widths[b]
        for wi, u in enumerate(used):
            if u + w <= 64:
                placed[b] = (wi, u, w)
                used[wi] = u + w
                break
        else:
            placed[b] = (len(used), 0, w)
            used.append(w)
    return len(used), tuple(placed)  # type: ignore[arg-type]


def f2_embed_preproc_bits(
    n_tokens: int,
    vocab_size: int,
    embed_dim: int,
    k_bits: int,
    private: bool,
    use_lift: bool,
) -> int:
    """Return per-party correlated-randomness bits for an ``f2`` lookup."""
    b_bits, v_pad = embed_pad_bits(vocab_size)
    k = int(k_bits)
    m = (k + 1) if use_lift else 64
    b2a_arith_bits = sum(m - b for b in range(k))
    lift_bits = (64 + (64 - m)) if use_lift else 0
    oh_bits = b_bits + v_pad + (int(vocab_size) if private else 0)
    return int(n_tokens) * (
        oh_bits + int(embed_dim) * (k + b2a_arith_bits + lift_bits)
    )


def f2_embed_online_bytes(
    n_tokens: int,
    vocab_size: int,
    embed_dim: int,
    k_bits: int,
    private: bool,
    use_lift: bool,
) -> tuple[int, int]:
    """Return ``(rounds, bytes_per_party)`` for ``f2`` at ``ws == 2``."""
    n = int(n_tokens)
    v = int(vocab_size)
    d = int(embed_dim)
    k = int(k_bits)
    b_bits, _ = embed_pad_bits(v)
    w_v_act = (v + 63) // 64
    r1 = ((n * b_bits + 63) // 64) * 8
    r2_priv = (n * w_v_act * 8) if private else 0
    r_b2a = ((n * d * k + 63) // 64) * 8
    r_lift = (((n * d * (k + 1) + 63) // 64) * 8) if use_lift else 0
    rounds = 1 + (1 if private else 0) + 1 + (1 if use_lift else 0)
    return rounds, r1 + r2_priv + r_b2a + r_lift


def pack_b2a_lanes_np(
    r_bit_u64: np.ndarray,
    other_raw_u64_list: list[np.ndarray],
    k_bits: int,
    m_bits: int,
) -> np.ndarray:
    """Build party 0's lane-packed B2A shares for ``OnlineDealerServer``."""
    n_words, slots = b2a_slot_layout(k_bits, m_bits)
    n_out = int(r_bit_u64.shape[0])
    out = np.zeros((n_words, n_out), dtype=np.uint64)
    if n_out == 0:
        return out.view(np.int64)
    with np.errstate(over="ignore", under="ignore"):
        for b, (wi, bo, wb) in enumerate(slots):
            mask_b = (
                np.uint64((1 << wb) - 1)
                if wb < 64
                else np.uint64(0xFFFFFFFFFFFFFFFF)
            )
            val_b = (r_bit_u64 >> np.uint64(b)) & np.uint64(1)
            sum_others = np.zeros((n_out,), dtype=np.uint64)
            bo_u = np.uint64(bo)
            for raw in other_raw_u64_list:
                sum_others = (
                    sum_others + ((raw[wi] >> bo_u) & mask_b)
                ) & mask_b
            lane_0 = (val_b - sum_others) & mask_b
            out[wi] |= lane_0 << bo_u
    return out.view(np.int64)


def sim_b2a_lanes_np(
    r_bit_loc_u64: np.ndarray,
    u0_u64: np.ndarray,
    u1_u64: np.ndarray,
    k_bits: int,
    m_bits: int,
    is_holder: bool,
) -> np.ndarray:
    """Build one party's lane-packed B2A share via pairwise PRZS."""
    n_words, slots = b2a_slot_layout(k_bits, m_bits)
    n_out = int(u0_u64.shape[1])
    out = np.zeros((n_words, n_out), dtype=np.uint64)
    if n_out == 0:
        return out.view(np.int64)
    with np.errstate(over="ignore", under="ignore"):
        for b, (wi, bo, wb) in enumerate(slots):
            mask_b = (
                np.uint64((1 << wb) - 1)
                if wb < 64
                else np.uint64(0xFFFFFFFFFFFFFFFF)
            )
            bo_u = np.uint64(bo)
            l0 = (u0_u64[wi] >> bo_u) & mask_b
            l1 = (u1_u64[wi] >> bo_u) & mask_b
            if is_holder:
                val_b = (r_bit_loc_u64 >> np.uint64(b)) & np.uint64(1)
                lane = (l0 - l1 + val_b) & mask_b
            else:
                lane = (l0 - l1) & mask_b
            out[wi] |= lane << bo_u
    return out.view(np.int64)


def _check_embed_range_bounds(mn: int, mx: int, k_bits: int) -> None:
    lo = -(1 << (k_bits - 1))
    hi = (1 << (k_bits - 1)) - 1
    if mn < lo or mx > hi:
        raise ValueError(
            f"Embedding weight encoded values [{mn}, {mx}] exceed signed "
            f"{k_bits}-bit range [{lo}, {hi}]; increase "
            f"cfg.mpc.embed_int_bits (or set cfg.mpc.embed_int_bits=None "
            f"for 64-bit)"
        )


def encode_embed_kbits_np(enc_i64: np.ndarray, k_bits: int) -> np.ndarray:
    """Bias and cast ``int64`` encoded table entries to ``k_bits`` unsigned."""
    k = int(k_bits)
    arr = np.asarray(enc_i64, dtype=np.int64)
    if k == 64:
        return np.ascontiguousarray(arr.view(np.uint64))
    if arr.size > 0:
        _check_embed_range_bounds(int(arr.min()), int(arr.max()), k)
    bias = 1 << (k - 1)
    mask = (1 << k) - 1
    with np.errstate(over="ignore"):
        u = (arr.view(np.uint64) + np.uint64(bias)) & np.uint64(mask)
    if k <= 32:
        return np.ascontiguousarray(u.astype(np.uint32))
    return np.ascontiguousarray(u)


@functools.partial(jax.jit, static_argnames=("k_bits",))
def _bias_shift_kbits_jit(enc_i64, k_bits: int):
    k = int(k_bits)
    if k == 64:
        return jax.lax.bitcast_convert_type(enc_i64, jnp.uint64)
    bias = jnp.uint64(1 << (k - 1))
    mask = jnp.uint64((1 << k) - 1)
    u = (jax.lax.bitcast_convert_type(enc_i64, jnp.uint64) + bias) & mask
    return u.astype(jnp.uint32) if k <= 32 else u


def encode_embed_kbits(enc_i64, k_bits: int):
    """Bias and cast ``int64`` encoded table ``enc_i64`` to ``k_bits`` JAX."""
    from prix.diagnostics.cost_model import _MetaShare

    k = int(k_bits)
    dt = jnp.uint32 if k <= 32 else jnp.uint64
    if isinstance(enc_i64, _MetaShare):
        return _MetaShare(enc_i64.shape, np.dtype(dt))
    if isinstance(enc_i64, jax.Array) and enc_i64.dtype == dt:
        if k < 64:
            return enc_i64 & dt((1 << k) - 1)
        return enc_i64
    if isinstance(enc_i64, jax.Array) and not isinstance(
        enc_i64, jax.core.Tracer
    ):
        dev = getattr(enc_i64, "sharding", None) or enc_i64.device
        key = (id(enc_i64), k, dev)
        cached = _KBITS_CACHE.get(key)
        if cached is not None and cached[0] is enc_i64:
            return cached[1]
    enc_j = (
        jnp.asarray(enc_i64, dtype=DATATYPE)
        if not isinstance(enc_i64, jax.Array)
        else enc_i64
    )
    if k < 64 and enc_j.size > 0:
        _check_embed_range_bounds(int(jnp.min(enc_j)), int(jnp.max(enc_j)), k)
    out = _bias_shift_kbits_jit(enc_j, k)
    if isinstance(enc_i64, jax.Array) and not isinstance(
        enc_i64, jax.core.Tracer
    ):
        dev = getattr(enc_i64, "sharding", None) or enc_i64.device
        key = (id(enc_i64), k, dev)
        if len(_KBITS_CACHE) >= 64:
            _KBITS_CACHE.clear()
        _KBITS_CACHE[key] = (enc_i64, out)
    return out


@functools.partial(jax.jit, static_argnames=("v_pad", "vocab_size"))
def shift_f2_one_hot_jit(oh_r_i64, c_u32, v_pad: int, vocab_size: int):
    """Cyclically shift bit-packed ``(n, W_V)`` masks right by ``c_u32``.

    Bits ``0 <= u < vocab_size`` in output equal bit ``(u - c) & (v_pad - 1)``
    of ``oh_r_i64``. Trailing bits ``>= vocab_size`` in the last word are
    masked to zero so ``Delta_e = oh_x ^ a`` has zero unused high bits.
    """
    w_v_act = (vocab_size + 63) // 64
    if oh_r_i64.shape[0] == 0:
        return jnp.zeros((0, w_v_act), dtype=DATATYPE)
    u64 = jax.lax.bitcast_convert_type(oh_r_i64, jnp.uint64)
    tail_bits = vocab_size & 63
    tail_mask = jnp.uint64((1 << tail_bits) - 1) if tail_bits else None
    if v_pad < 64:
        mask = jnp.uint64((1 << v_pad) - 1)
        v = u64[:, 0] & mask
        sh = c_u32.astype(jnp.uint64) & jnp.uint64(v_pad - 1)
        rsh = jnp.where(sh == 0, jnp.uint64(0), jnp.uint64(v_pad) - sh)
        rot = jnp.where(sh == 0, v, ((v << sh) | (v >> rsh)) & mask)[:, None]
    else:
        w_v = v_pad >> 6
        c_i32 = c_u32.astype(jnp.int32)
        ws = c_i32 >> 6
        bs = (c_u32.astype(jnp.uint64) & jnp.uint64(63))[:, None]
        rbs = jnp.where(bs == 0, jnp.uint64(0), jnp.uint64(64) - bs)
        w_idx = jnp.arange(w_v_act, dtype=jnp.int32)[None, :]
        w0 = (w_idx - ws[:, None]) & jnp.int32(w_v - 1)
        w1 = (w_idx - ws[:, None] - 1) & jnp.int32(w_v - 1)
        v0 = jnp.take_along_axis(u64, w0, axis=1)
        v1 = jnp.take_along_axis(u64, w1, axis=1)
        rot = jnp.where(bs == 0, v0, (v0 << bs) | (v1 >> rbs))
    if tail_mask is not None:
        rot = rot.at[:, -1].set(rot[:, -1] & tail_mask)
    return jax.lax.bitcast_convert_type(rot, DATATYPE)


def _f2_xor_dot_ffi_ok(*arrs) -> bool:
    if jax.default_backend() != "cpu" or not step_c_enabled():
        return False
    for a in arrs:
        if isinstance(getattr(a, "sharding", None), jax.sharding.NamedSharding):
            return False
    return ensure_step_sum_ffi()


@functools.partial(jax.jit, static_argnames=("k_bits",))
def _f2_xor_dot_cpu_ffi_jit(oh_bits_i64, table_kbits, k_bits: int):
    n_tokens = int(oh_bits_i64.shape[0])
    embed_dim = int(table_kbits.shape[1])
    out_dt = jnp.uint32 if k_bits <= 32 else jnp.uint64
    if n_tokens == 0 or embed_dim == 0:
        return jnp.zeros((n_tokens, embed_dim), dtype=out_dt)
    target = (
        "prix_f2_embed_xor_dot_u32"
        if k_bits <= 32
        else "prix_f2_embed_xor_dot_u64"
    )
    return jax.ffi.ffi_call(
        target,
        jax.ShapeDtypeStruct((n_tokens, embed_dim), out_dt),
        vmap_method="sequential",
    )(
        jnp.asarray(oh_bits_i64, dtype=DATATYPE),
        jnp.asarray(table_kbits, dtype=out_dt),
    )


@functools.partial(jax.jit, static_argnames=("vocab_size", "k_bits"))
def _f2_xor_dot_jax_block(
    oh_bits_i64, table_kbits, vocab_size: int, k_bits: int
):
    n_tokens = int(oh_bits_i64.shape[0])
    embed_dim = int(table_kbits.shape[1])
    out_dt = jnp.uint32 if k_bits <= 32 else jnp.uint64
    if n_tokens == 0 or embed_dim == 0 or vocab_size == 0:
        return jnp.zeros((n_tokens, embed_dim), dtype=out_dt)
    oh_u64 = jax.lax.bitcast_convert_type(oh_bits_i64, jnp.uint64)
    w_v = int(oh_bits_i64.shape[1])
    bit_shifts = jnp.arange(64, dtype=jnp.uint64)[None, None, :]
    bits = (
        ((oh_u64[:, :, None] >> bit_shifts) & jnp.uint64(1))
        .reshape(n_tokens, w_v * 64)[:, :vocab_size]
        .astype(jnp.int8)
    )
    tbl = jnp.asarray(table_kbits, dtype=out_dt)

    def step(acc, b):
        e_b = ((tbl >> b) & out_dt(1)).astype(jnp.int8)
        dot_b = jnp.matmul(bits, e_b, preferred_element_type=jnp.int32) & 1
        return acc | (dot_b.astype(out_dt) << b), None

    init = jnp.zeros((n_tokens, embed_dim), dtype=out_dt)
    acc, _ = jax.lax.scan(step, init, jnp.arange(k_bits, dtype=out_dt))
    return acc


def f2_xor_dot(oh_bits_i64, table_kbits, vocab_size: int, k_bits: int):
    """Contract ``(n, W_V_active)`` packed bits with ``(V, D)`` over F_2."""
    k = int(k_bits)
    v = int(vocab_size)
    if _f2_xor_dot_ffi_ok(oh_bits_i64, table_kbits):
        return _f2_xor_dot_cpu_ffi_jit(oh_bits_i64, table_kbits, k)
    n_tokens = int(oh_bits_i64.shape[0])
    embed_dim = int(table_kbits.shape[1])
    out_dt = jnp.uint32 if k <= 32 else jnp.uint64
    if n_tokens == 0 or embed_dim == 0 or v == 0:
        return jnp.zeros((n_tokens, embed_dim), dtype=out_dt)
    chunk = max(1, _F2_XOR_DOT_CHUNK_ELEMS // max(1, v))
    if n_tokens <= chunk:
        return _f2_xor_dot_jax_block(oh_bits_i64, table_kbits, v, k)
    return jnp.concatenate(
        [
            _f2_xor_dot_jax_block(
                oh_bits_i64[s : min(s + chunk, n_tokens)], table_kbits, v, k
            )
            for s in range(0, n_tokens, chunk)
        ],
        axis=0,
    )


def f2_xor_dot_np(
    oh_bits_i64: np.ndarray,
    table_kbits: np.ndarray,
    vocab_size: int,
    k_bits: int,
) -> np.ndarray:
    """Host NumPy F_2 XOR-dot using the OpenMP C kernel when enabled."""
    k = int(k_bits)
    v = int(vocab_size)
    n_tokens = int(oh_bits_i64.shape[0])
    embed_dim = int(table_kbits.shape[1])
    out_dt = np.uint32 if k <= 32 else np.uint64
    if n_tokens == 0 or embed_dim == 0 or v == 0:
        return np.zeros((n_tokens, embed_dim), dtype=out_dt)
    w_v = int(oh_bits_i64.shape[1])
    oh_c = np.ascontiguousarray(oh_bits_i64.view(np.uint64))
    tbl_c = np.ascontiguousarray(table_kbits, dtype=out_dt)

    if step_c_enabled():
        lib = _get_aes_lib()
        if lib and lib is not False:
            out = np.empty((n_tokens, embed_dim), dtype=out_dt)
            if k <= 32:
                rc = lib.prix_f2_embed_xor_dot_u32(
                    oh_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    tbl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    n_tokens,
                    v,
                    w_v,
                    embed_dim,
                )
            else:
                rc = lib.prix_f2_embed_xor_dot_u64(
                    oh_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    tbl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    n_tokens,
                    v,
                    w_v,
                    embed_dim,
                )
            if rc != 0:
                raise RuntimeError(f"prix_f2_embed_xor_dot failed (rc={rc})")
            return out

    shifts = np.arange(64, dtype=np.uint64)[None, None, :]
    bits = (
        ((oh_c[:, :, None] >> shifts) & np.uint64(1))
        .reshape(n_tokens, w_v * 64)[:, :v]
        .astype(np.float64)
    )
    out = np.zeros((n_tokens, embed_dim), dtype=out_dt)
    for b in range(k):
        e_b = ((tbl_c >> out_dt(b)) & out_dt(1)).astype(np.float64)
        dot_b = (bits @ e_b).astype(np.uint64) & np.uint64(1)
        out |= dot_b.astype(out_dt) << out_dt(b)
    return out


@functools.partial(jax.jit, static_argnames=("k_bits", "m_bits", "is_rank0"))
def f2_b2a_assemble_jit(
    u_flat, b2a_packed, k_bits: int, m_bits: int, is_rank0: bool
):
    """Assemble ``Z_{2^{m_bits}}`` shares of ``Y'`` from ``u = Y' ^ r_bit``."""
    n_out = int(u_flat.shape[0])
    _, slots = b2a_slot_layout(k_bits, m_bits)
    u_u64 = u_flat.astype(jnp.uint64)
    b2a_u64 = jax.lax.bitcast_convert_type(b2a_packed, jnp.uint64)
    acc = u_u64 if is_rank0 else jnp.zeros((n_out,), dtype=jnp.uint64)
    for b, (wi, bo, wb) in enumerate(slots):
        mask_b = (
            jnp.uint64((1 << wb) - 1)
            if wb < 64
            else jnp.uint64(0xFFFFFFFFFFFFFFFF)
        )
        s_b = (b2a_u64[wi] >> jnp.uint64(bo)) & mask_b
        u_b = (u_u64 >> jnp.uint64(b)) & jnp.uint64(1)
        signed = jnp.where(u_b == 1, jnp.uint64(0) - s_b, s_b)
        acc = acc + (signed << jnp.uint64(b))
    if m_bits < 64:
        acc = acc & jnp.uint64((1 << m_bits) - 1)
    return jax.lax.bitcast_convert_type(acc, DATATYPE)


@functools.partial(jax.jit, static_argnames=("k_bits", "is_rank0"))
def f2_linear_lift_jit(c_y, r_lift, r_lift_msb, k_bits: int, is_rank0: bool):
    """Exact 1-round linear MSB lift from ``Z_{2^{k+1}}`` to ``Z_{2^64}``."""
    m = int(k_bits) + 1
    bias = jnp.uint64(1 << (int(k_bits) - 1))
    c_u = c_y.astype(jnp.uint64)
    wrap_ind = jnp.uint64(1) - ((c_u >> jnp.uint64(m - 1)) & jnp.uint64(1))
    r_u = jax.lax.bitcast_convert_type(r_lift, jnp.uint64)
    rm_u = jax.lax.bitcast_convert_type(r_lift_msb, jnp.uint64)
    base = (c_u - bias) if is_rank0 else jnp.uint64(0)
    out_u = base - r_u + ((wrap_ind * rm_u) << jnp.uint64(m))
    return jax.lax.bitcast_convert_type(out_u, DATATYPE)


def _base_wids(wview) -> list[str]:
    wid, chain = wview
    if wid == "__cat__":
        _, subviews = chain[0][1]
        out: list[str] = []
        for sv in subviews:
            out.extend(_base_wids(sv))
        return out
    return [wid]


def _cached_sim_xor_share(
    embed,
    w_plain,
    vocab_size: int,
    embed_dim: int,
    k_bits: int,
    w_src: int,
    device,
):
    """Return XOR share for `SimulatedDealer` (owner encodes E; others 0)."""
    is_holder = comm.get().get_rank() == w_src
    out_dt = jnp.uint32 if k_bits <= 32 else jnp.uint64
    if not is_holder:
        return to_jax(
            jnp.zeros((vocab_size, embed_dim), dtype=out_dt),
            device=device,
            dtype=out_dt,
        )
    if w_plain is None:
        w_plain = to_jax(
            jnp.zeros((vocab_size, embed_dim), dtype=DATATYPE),
            device=device,
            dtype=DATATYPE,
        )
    cache = getattr(embed, "__dict__", {}).get("_sim_f2_cache")
    if (
        cache is not None
        and cache[0] is w_plain
        and cache[1] == k_bits
        and cache[2] == device
    ):
        return cache[3]
    enc_k = to_jax(
        encode_embed_kbits(w_plain, k_bits), device=device, dtype=out_dt
    )
    try:
        object.__setattr__(
            embed, "_sim_f2_cache", (w_plain, k_bits, device, enc_k)
        )
    except Exception:  # noqa: BLE001
        pass
    return enc_k


def f2_embed(
    x,
    embed,
    *,
    encoded_table=None,
    encoded_kbits=None,
):
    """Evaluate the N-party F_2 embedding on secret-shared indices `x`."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.dealer import get_dealer
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.protocols import _arithmetic_embed
    from prix.protocols import _prepare_embed_lookup
    from prix.protocols import _unscale_embed_indices
    from prix.protocols import masked_weights_active

    meta, empty = _prepare_embed_lookup(x, embed, return_one_hot=False)
    if meta is None:
        return empty

    is_private, vocab_size, embed_dim, out_shape, out_prec, n_elems = meta
    if is_private and (
        not masked_weights_active()
        or not getattr(embed, "_is_parameter", False)
        or getattr(embed, "_wview", None) is None
    ):
        return _arithmetic_embed(
            x,
            embed,
            return_one_hot=False,
            encoded_table=encoded_table,
        )

    x_idx = _unscale_embed_indices(x, False)
    k_bits = embed_k_bits(out_prec)
    use_lift = embed_use_lift(k_bits)
    b_bits, v_pad = embed_pad_bits(vocab_size)
    dev_rep = replicated_device(x.device)
    x_flat = x_idx.flatten()

    if comm.get().get_world_size() == 1:
        idx = x_flat.share & jnp.int64(v_pad - 1)
        if is_private:
            if is_symbolic_mode():
                out_sh = _MetaShare(out_shape, np.int64)
            else:
                tbl = (
                    embed.share
                    if not isinstance(embed.share, _MetaShare)
                    else jnp.zeros((vocab_size, embed_dim), dtype=DATATYPE)
                )
                out_sh = tbl[idx].reshape(out_shape)
        else:
            if encoded_table is not None:
                tbl = encoded_table
            else:
                tbl = encode(embed, precision=out_prec, device=dev_rep)
            if k_bits < 64 and tbl.size > 0 and not is_symbolic_mode():
                _check_embed_range_bounds(
                    int(jnp.min(tbl)), int(jnp.max(tbl)), k_bits
                )
            out_sh = (
                _MetaShare(out_shape, np.int64)
                if is_symbolic_mode()
                else tbl[idx].reshape(out_shape)
            )
        if isinstance(x.device, jax.sharding.NamedSharding) and not isinstance(
            out_sh, _MetaShare
        ):
            out_sh = to_jax(
                out_sh,
                device=adapt_sharding(x.device, out_shape),
                dtype=DATATYPE,
            )
        return Array.from_shares(
            out_sh, precision=out_prec, device=x.device, ptype=Ptype.arithmetic
        )

    dealer = get_dealer()
    c_mod = comm.get()
    is_rank0 = c_mod.get_rank() == 0
    m_bits = (k_bits + 1) if use_lift else 64
    n_out = n_elems * embed_dim
    out_dt = jnp.uint32 if k_bits <= 32 else jnp.uint64

    if is_private:
        w_src = int(getattr(embed, "_w_src", 0) or 0)
        w_plain = getattr(embed, "_plain_encoded", None)
        wview = getattr(embed, "_wview", None)
        (
            r,
            oh_r,
            a_bits,
            c_xor_rbit,
            b2a_packed,
            r_lift,
            r_lift_msb,
        ) = dealer.generate_f2_embed_private(
            n_elems,
            vocab_size,
            embed_dim,
            k_bits,
            use_lift=use_lift,
            device=dev_rep,
            _w_plain=w_plain,
            _wview=wview,
            _w_src=w_src,
        )
        # Round 1: open (x - r) mod V_pad packed to B bits.
        c = reveal_packed_mod(
            ((x_flat.share - r) & jnp.int64(v_pad - 1))[None, :],
            (b_bits,),
        )[0]
        if is_symbolic_mode():
            w_v_act = (vocab_size + 63) // 64
            c_mod.all_reduce(
                _MetaShare((n_elems, w_v_act), np.int64), op="bxor"
            )
            reveal_packed_row_bits(_MetaShare((n_out,), np.int64), k_bits)
            if use_lift:
                reveal_packed_mod(_MetaShare((1, n_out), np.int64), (m_bits,))
            return Array.from_shares(
                _MetaShare(out_shape, np.int64),
                precision=out_prec,
                device=x.device,
                ptype=Ptype.arithmetic,
            )

        wid, chain = wview
        reg = _weight_registry()
        leaf_wids = _base_wids(wview)
        if all(
            w_id in reg and k_bits in reg[w_id]["xor_e_share"]
            for w_id in leaf_wids
        ):
            xor_e_share = resolve_wview(
                wid, chain, lambda w_id: reg[w_id]["xor_e_share"][k_bits]
            )
        else:
            xor_e_share = _cached_sim_xor_share(
                embed, w_plain, vocab_size, embed_dim, k_bits, w_src, dev_rep
            )
        xor_e_share = to_jax(xor_e_share, device=dev_rep, dtype=out_dt)

        oh_x = shift_f2_one_hot_jit(oh_r, c, v_pad, vocab_size)
        # Round 2: open packed delta_e = oh_x ^ a.
        delta_e = c_mod.all_reduce(oh_x ^ a_bits, op="bxor")
        y_dot = f2_xor_dot(delta_e, xor_e_share, vocab_size, k_bits)
        y_masked = (y_dot ^ c_xor_rbit).reshape(-1)
    else:
        (
            r,
            oh_r,
            r_bit,
            b2a_packed,
            r_lift,
            r_lift_msb,
        ) = dealer.generate_f2_embed_public(
            n_elems,
            vocab_size,
            embed_dim,
            k_bits,
            use_lift=use_lift,
            device=dev_rep,
        )
        # Round 1: open (x - r) mod V_pad packed to B bits.
        c = reveal_packed_mod(
            ((x_flat.share - r) & jnp.int64(v_pad - 1))[None, :],
            (b_bits,),
        )[0]
        if is_symbolic_mode():
            reveal_packed_row_bits(_MetaShare((n_out,), np.int64), k_bits)
            if use_lift:
                reveal_packed_mod(_MetaShare((1, n_out), np.int64), (m_bits,))
            return Array.from_shares(
                _MetaShare(out_shape, np.int64),
                precision=out_prec,
                device=x.device,
                ptype=Ptype.arithmetic,
            )

        if encoded_kbits is not None:
            table_kbits = to_jax(encoded_kbits, device=dev_rep, dtype=out_dt)
        else:
            enc_tbl = (
                to_jax(encoded_table, device=dev_rep, dtype=DATATYPE)
                if encoded_table is not None
                else encode(embed, precision=out_prec, device=dev_rep)
            )
            table_kbits = encode_embed_kbits(enc_tbl, k_bits)

        oh_x = shift_f2_one_hot_jit(oh_r, c, v_pad, vocab_size)
        y_dot = f2_xor_dot(oh_x, table_kbits, vocab_size, k_bits)
        y_masked = y_dot.reshape(-1) ^ r_bit

    # Round 2 (public) / Round 3 (private): open packed Y' ^ r_bit (k bits).
    u = reveal_packed_row_bits(y_masked, k_bits, out_u32=(k_bits <= 32))
    y_m = f2_b2a_assemble_jit(u, b2a_packed, k_bits, m_bits, is_rank0)
    if use_lift:
        mask_m = jnp.int64((1 << m_bits) - 1)
        # Round 3 (public) / Round 4 (private): open (Y' + r_lift) mod 2^{k+1}.
        c_y = reveal_packed_mod(((y_m + r_lift) & mask_m)[None, :], (m_bits,))[
            0
        ]
        out_sh = f2_linear_lift_jit(c_y, r_lift, r_lift_msb, k_bits, is_rank0)
    else:
        out_sh = (
            (y_m - jnp.int64(1 << (k_bits - 1)))
            if (is_rank0 and k_bits < 64)
            else y_m
        )
    out_sh = out_sh.reshape(out_shape)
    if isinstance(x.device, jax.sharding.NamedSharding):
        out_sh = to_jax(
            out_sh,
            device=adapt_sharding(x.device, out_shape),
            dtype=DATATYPE,
        )
    return Array.from_shares(
        out_sh, precision=out_prec, device=x.device, ptype=Ptype.arithmetic
    )

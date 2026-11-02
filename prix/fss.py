#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Function Secret Sharing (FSS) protocols for 2-party MPC in PriX. All PRG trees are evaluated as
fused XLA kernels over whole tensors; keys come from the provider (`TFP` simulated dealer or
`TTP`). Module map:

Comparisons (SIGMA, PoPETs 2024):
  - `dpf_gen_jit` / `dpf_eval_lt_jit`: DPF key generation and 1-word-per-level prefix
    comparison `1{z < alpha}` (divergence-bit identity, no per-level value correction words).
  - `fss_msb_eval_jit`, `fss_msb_eval_3way_jit`: signed MSB / DReLU and the single-key 3-way
    interval test `(x < 0, |x| < w)` from one opened `x_hat = x + r_in`.
  - `reveal_packed_bits`: 64-to-1 bit-packed B2A reveal (0.125 B / element).
  - `fss_ltz`, `fss_relu`, `fss_max_pairwise`, `fss_ltz_and_abs_lt`: 2-round comparison
    protocols; ReLU fuses `b * x` into the B2A round via the preprocessed `w = rA * r_in`.
  - `get_fss_nbits`: effective comparison bit-width (`cfg.mpc.fss_bits`, SIGMA Sec. 5.4.1).

Truncation:
  - `dcf_gen_arith_jit` / `dcf_eval_arith_jit`: single-path arithmetic DCF.
  - `sigma_tr_trunc`: SIGMA's 1-round faithful Truncate-Reduce (Theorem 4), for LUT indexing.
  - `sigma_ars_trunc`: SIGMA's arithmetic right shift with input gap, for products.

Wavelet look-up tables (Wave, PoPETs 2025):
  - `grotto_segment_parities_jit`: (J + j)-level Grotto DPF with exact bin truncation.
  - `wave_haar_lut`: 2-round Haar (0th-order) LUT, 24 B / element.
  - `wave_bior_lut`: 2-round bior(5,3) (1st-order) LUT, 40 B / element, with three indexing
    variants selected by `cfg.encoder.lut_indexing`: "wave" (Grotto DPF + DCF), "wave_prob"
    (local probabilistic split) and "sigma" (Truncate-Reduce + J-level DPF, 3 rounds).
    Accepts per-window table stacks `(K, 2, size)` for range-extended evaluations.

Dealer (TFP) key generation: `_tfp_dcf_key_jit`, `_tfp_wave_key_jit`, `_tfp_sigma_tr_key_jit`;
preprocessing bytes are accounted through `prix.provider._acct_fss_key`.
"""

import ctypes
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np

from prix import ringprobe
import prix.communicator as comm
from prix.config import cfg
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.random import _require_aes
from prix.random import _sm64_raw
from prix.random import check_aes_rc

DATATYPE = jnp.int64

_BIT_SHIFTS_U64 = jnp.arange(64, dtype=jnp.uint64)


@jax.jit
def _pack_bits_1d_jit(padded_u64):
    """Packs a 1D uint64 array of length M (multiple of 64) with {0,1} values into M//64 uint64s."""
    blocks = (padded_u64 & jnp.uint64(1)).reshape(-1, 64)
    shifted = blocks << _BIT_SHIFTS_U64[None, :]
    packed = jnp.bitwise_or.reduce(shifted, axis=1)
    return jax.lax.bitcast_convert_type(packed, DATATYPE)


@functools.partial(jax.jit, static_argnames=("n_orig",))
def _unpack_bits_1d_jit(packed_i64, n_orig: int):
    """Unpacks a 1D int64 array of packed bits into n_orig int64 values in {0, 1}."""
    packed_u64 = jax.lax.bitcast_convert_type(packed_i64, jnp.uint64)
    bits_2d = (packed_u64[:, None] >> _BIT_SHIFTS_U64[None, :]) & jnp.uint64(1)
    return bits_2d.reshape(-1)[:n_orig].astype(DATATYPE)


def pack_bits(bit_share):
    """Packs an arbitrary-shape {0, 1} int64 JAX array into a 64x smaller 1D int64 array."""
    flat = jnp.asarray(bit_share, dtype=DATATYPE).reshape(-1)
    n = flat.shape[0]
    if n == 0:
        return flat
    rem = n % 64
    if rem != 0:
        flat = jnp.pad(flat, (0, 64 - rem))
    return _pack_bits_1d_jit(jax.lax.bitcast_convert_type(flat, jnp.uint64))


def unpack_bits(packed_i64, shape):
    """Unpacks a 1D packed int64 array back to `shape` with values in {0, 1}."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    if n == 0:
        return jnp.zeros(shape, dtype=DATATYPE)
    flat = _unpack_bits_1d_jit(packed_i64, n)
    return flat.reshape(shape)


def reveal_packed_bits(bit_share):
    """Reveals a binary-shared {0, 1} tensor using 64-to-1 bit-packed all_reduce(op='bxor')."""
    shape = bit_share.shape
    packed = pack_bits(bit_share)
    revealed_packed = comm.get().all_reduce(packed, op="bxor")
    return unpack_bits(revealed_packed, shape)


@jax.jit
def _prg2_u64(seeds: jnp.ndarray):
    """Vectorized 2-output PRG mapping each 62-bit seed in `seeds` (uint64) to
    `(sL, tL, sR, tR)` using two rounds of SplitMix64 mixing.
    Clears bits 0 and 1 of `sL, sR` so each level's correction word
    `(s_cw, t_cw_L, t_cw_R)` packs into a single 64-bit word.
    """
    z1 = seeds + jnp.uint64(0x9E3779B97F4A7C15)
    z1 = (z1 ^ (z1 >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
    z1 = (z1 ^ (z1 >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB)
    z1 = z1 ^ (z1 >> jnp.uint64(31))

    z2 = seeds + jnp.uint64(0x3C6EF372FE94F82A)
    z2 = (z2 ^ (z2 >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
    z2 = (z2 ^ (z2 >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB)
    z2 = z2 ^ (z2 >> jnp.uint64(31))

    tL = z1 & jnp.uint64(1)
    tR = z2 & jnp.uint64(1)
    mask = ~jnp.uint64(3)
    sL = z1 & mask
    sR = z2 & mask
    return sL, tL, sR, tR


# ------------------------------------------------------------------------------
# 128-bit seeds with a ChaCha PRG (`cfg.mpc.fss_prg = "chacha"`).
#
# Seeds and correction words then carry a leading lane axis of size 2, `(lo, hi)`, so a seed
# is 128 bits as in SIGMA/Grotto/Wave (lambda = 128). The two control bits of every level live
# in bits 0 and 1 of the `lo` lane, exactly as in the 64-bit layout. Whether an array carries
# lanes is a static property of its shape (`seed.ndim == ref.ndim + 1`), so the evaluation
# kernels below serve both layouts without extra arguments, and the 64-bit SplitMix64 path is
# bit-for-bit unchanged.
#
# The PRG is one ChaCha block (RFC 8439 round function, 128-bit-key "expand 16-byte k"
# constants) keyed by the seed, with a fixed counter/nonce per use for domain separation; its
# 512-bit output supplies `sL, sR` (2 x 128 bits), `tL, tR` and the DCF payloads `vL, vR`.
# The round count is `cfg.mpc.fss_prg_rounds` (default 12), read when a kernel is first traced.
# ------------------------------------------------------------------------------
_SEED_MASK = ~jnp.uint64(3)
_TAU = (0x61707865, 0x3120646E, 0x79622D36, 0x6B206574)  # "expand 16-byte k"

# ------------------------------------------------------------------------------
# FSS tree-PRG selection (`cfg.mpc.fss_prg`), resolved to one concrete tag:
#   "aes128-ni"  fixed-key AES-128 in Matyas-Meyer-Oseas mode, MMO_K(x) = AES_K(x) ^ x (a
#                correlation-robust hash; `csrc/aes_prng.c`), 128-bit seeds;
#   "chacha<r>"  one ChaCha block with r in {8, 12, 20} rounds, 128-bit seeds;
#   "splitmix64" 62-bit seeds and an invertible mixer: NOT a PRG (a party can recover the other
#                party's DPF key from the correction words); debugging only, refused by
#                prix.init / the TTP / the dealer unless `cfg.mpc.allow_insecure_prng`.
#   "auto" (default): "aes128-ni" on the CPU backend with AES-NI, else "chacha<fss_prg_rounds>".
# Explicitly requesting AES when the AES-NI library is unavailable raises (no silent fallback);
# on a non-CPU backend an explicit AES request runs the C kernels through host callbacks.
# ------------------------------------------------------------------------------
_FSS_PRG_ALIASES = {
    "auto": "auto",
    "aes": "aes128-ni",
    "aes128": "aes128-ni",
    "aes_ni": "aes128-ni",
    "aes-ni": "aes128-ni",
    "aes128-ni": "aes128-ni",
    "aes128_ni": "aes128-ni",
    "chacha": "chacha",
    "chacha8": "chacha8",
    "chacha12": "chacha12",
    "chacha20": "chacha20",
    "splitmix64": "splitmix64",
    "splitmix": "splitmix64",
}
_CHACHA_ROUNDS_OK = (8, 12, 20)


def _fss_prg_name() -> str:
    return str(getattr(cfg.mpc, "fss_prg", "auto")).strip().lower()


def _cfg_chacha_rounds() -> int:
    r = int(getattr(cfg.mpc, "fss_prg_rounds", 12))
    if r not in _CHACHA_ROUNDS_OK:
        raise ValueError(
            f"cfg.mpc.fss_prg_rounds must be one of {_CHACHA_ROUNDS_OK}, got {r}"
        )
    return r


def resolve_fss_prg_tag(raw=None, agreed: bool = True) -> str:
    """Resolves a `cfg.mpc.fss_prg` value (default: the current one) to a concrete tag."""
    from prix import random as _rnd

    name = str(raw).strip().lower() if raw is not None else _fss_prg_name()
    if name not in _FSS_PRG_ALIASES:
        raise ValueError(
            f"unknown cfg.mpc.fss_prg {raw!r}; expected one of {sorted(set(_FSS_PRG_ALIASES.values()))}"
        )
    name = _FSS_PRG_ALIASES[name]
    if name == "auto":
        if agreed and _rnd._AGREED.get("fss_prg"):
            return _rnd._AGREED["fss_prg"]
        if _rnd._backend_is_cpu() and _rnd.aes_available():
            return "aes128-ni"
        return f"chacha{_cfg_chacha_rounds()}"
    if name == "chacha":
        return f"chacha{_cfg_chacha_rounds()}"
    if name == "aes128-ni" and not _rnd.aes_available():
        raise RuntimeError(
            "cfg.mpc.fss_prg requests AES-128 but the AES-NI library is unavailable "
            f"({_rnd._AES_ERROR or 'unknown reason'}); use fss_prg: 'chacha12' or 'auto'"
        )
    if name == "splitmix64":
        _rnd.warn_once(
            ("fss_prg", name),
            "cfg.mpc.fss_prg = 'splitmix64' is NOT a PRG (62-bit seeds, invertible mixer): a party "
            "can recover the other party's DPF key and the masked inputs; debugging only.",
        )
    return name


def fss_prg_tag() -> str:
    """The concrete FSS tree-PRG tag in effect now."""
    return resolve_fss_prg_tag()


_fss_prg_tag = fss_prg_tag  # backwards-compatible name


def _use_aes_fss() -> bool:
    return fss_prg_tag() == "aes128-ni"


def _fss_jit(fn=None, *, static_argnames=(), eager_aes: bool = True):
    """`jax.jit` wrapper with one compiled variant per resolved (FSS PRG, stream PRG) tag pair, so
    changing `cfg.mpc.fss_prg` / `fss_prg_rounds` / `prng` always re-traces.
    With `eager_aes=True`, AES active and concrete (non-traced) arguments, runs `f` directly so
    the C AES-NI kernels read the buffers without `pure_callback` copies. Use it only for
    evaluation kernels whose body is dominated by one C call: kernels that also do a lot of
    XLA work (the dealer key generators) must keep `eager_aes=False`, otherwise every jnp op of
    their body is dispatched one by one.
    """
    import types

    from prix.random import prng_tag

    def deco(f):
        cache = {}

        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            if (
                eager_aes
                and _use_aes_fss()
                and (not args or not isinstance(args[0], jax.core.Tracer))
            ):
                return f(*args, **kwargs)
            tag = (fss_prg_tag(), prng_tag())
            jf = cache.get(tag)
            if jf is None:
                name = f"{f.__name__}_{tag[0]}_{tag[1]}".replace("-", "_")
                f_copy = types.FunctionType(
                    f.__code__,
                    f.__globals__,
                    name,
                    f.__defaults__,
                    f.__closure__,
                )
                jf = jax.jit(f_copy, static_argnames=static_argnames)
                cache[tag] = jf
            return jf(*args, **kwargs)

        return wrapper

    return deco(fn) if fn is not None else deco


def fss_prg_lanes():
    """2 if FSS seeds are 128-bit (ChaCha or AES-128 PRG), else 1 (62-bit SplitMix64 seeds)."""
    return 1 if fss_prg_tag() == "splitmix64" else 2


def _chacha_rounds():
    tag = fss_prg_tag()
    if tag.startswith("chacha"):
        return int(tag[len("chacha") :])
    return _cfg_chacha_rounds()


def _rotl32(x, n):
    return (x << jnp.uint32(n)) | (x >> jnp.uint32(32 - n))


def _chacha_core(init, rounds: int):
    """ChaCha block function (RFC 8439 Sec. 2.3) on 16 uint32 state words; returns 16 words."""
    x = list(init)

    def qr(a, b, c, d):
        x[a] = x[a] + x[b]
        x[d] = _rotl32(x[d] ^ x[a], 16)  # noqa: E702
        x[c] = x[c] + x[d]
        x[b] = _rotl32(x[b] ^ x[c], 12)  # noqa: E702
        x[a] = x[a] + x[b]
        x[d] = _rotl32(x[d] ^ x[a], 8)  # noqa: E702
        x[c] = x[c] + x[d]
        x[b] = _rotl32(x[b] ^ x[c], 7)  # noqa: E702

    for _ in range(rounds // 2):
        qr(0, 4, 8, 12)
        qr(1, 5, 9, 13)
        qr(2, 6, 10, 14)
        qr(3, 7, 11, 15)  # noqa: E702
        qr(0, 5, 10, 15)
        qr(1, 6, 11, 12)
        qr(2, 7, 8, 13)
        qr(3, 4, 9, 14)  # noqa: E702
    return [xi + ii for xi, ii in zip(x, init)]


def _chacha_block(seed, nonce: int, rounds: int):
    """One ChaCha block keyed by 128-bit seeds `seed` of shape (2, ...) uint64 (`lo`, `hi`).
    Returns the 16 output words (uint32 arrays of shape `seed.shape[1:]`).
    """
    lo, hi = seed[0] & _SEED_MASK, seed[1]
    k = [
        lo.astype(jnp.uint32),
        (lo >> jnp.uint64(32)).astype(jnp.uint32),
        hi.astype(jnp.uint32),
        (hi >> jnp.uint64(32)).astype(jnp.uint32),
    ]
    z = jnp.zeros_like(k[0])
    init = (
        [z + jnp.uint32(c) for c in _TAU]
        + k
        + k
        + [z, z + jnp.uint32(nonce), z, z]
    )
    return _chacha_core(init, rounds)


def _u64(w_lo, w_hi):
    return w_lo.astype(jnp.uint64) | (w_hi.astype(jnp.uint64) << jnp.uint64(32))


def _lane_select(lo, hi):
    """Builds a (2, ...) lane array from `lo`, `hi` with a select (fuses; `jnp.stack` does not)."""
    lane = jax.lax.broadcasted_iota(jnp.int32, (2,) + lo.shape, 0)
    return jnp.where(lane == 0, lo[None], hi[None])


def _is_lane0(a):
    return jax.lax.broadcasted_iota(jnp.int32, a.shape, 0) == 0


def _chacha_prg4(seed, barrier: bool = False):
    """(sL, tL, vL, sR, tR, vR) from one ChaCha block; sL/sR are (2, ...) 128-bit seeds."""
    w = _chacha_block(seed, 0x50524734, _chacha_rounds())  # nonce "PRG4"
    if barrier:
        # Top-level (non-loop) use: materialise the 16 words once, otherwise XLA re-computes
        # the cipher inside every consumer fusion (~90x slower). Inside `fori_loop` bodies the
        # barrier is ~4x slower than letting XLA fuse, so it is off there.
        w = jax.lax.optimization_barrier(w)
    sL = _lane_select(_u64(w[0], w[1]) & _SEED_MASK, _u64(w[2], w[3]))
    sR = _lane_select(_u64(w[4], w[5]) & _SEED_MASK, _u64(w[6], w[7]))
    tL = (w[8] & jnp.uint32(1)).astype(jnp.uint64)
    tR = (w[9] & jnp.uint32(1)).astype(jnp.uint64)
    vL = jax.lax.bitcast_convert_type(_u64(w[10], w[11]), DATATYPE)
    vR = jax.lax.bitcast_convert_type(_u64(w[12], w[13]), DATATYPE)
    return sL, tL, vL, sR, tR, vR


def _lanes(seed, ref) -> bool:
    """Static: True if `seed` carries the leading (lo, hi) lane axis relative to `ref`."""
    return seed.ndim == ref.ndim + 1


def _lane0(a, lanes: bool):
    return a[0] if lanes else a


def _smask(seed, lanes: bool):
    """Clears the two control-bit positions (bits 0, 1 of the `lo` lane)."""
    return (
        jnp.where(_is_lane0(seed), seed & _SEED_MASK, seed)
        if lanes
        else seed & _SEED_MASK
    )


def _cw_pack(s_cw, t_cw_L, t_cw_R, lanes: bool):
    tb = t_cw_L | (t_cw_R << jnp.uint64(1))
    return jnp.where(_is_lane0(s_cw), s_cw | tb, s_cw) if lanes else s_cw | tb


def _cw_unpack(cw, lanes: bool):
    """Returns `(s_cw, t_cw_L, t_cw_R)` from a packed per-level correction word."""
    lo = _lane0(cw, lanes)
    return (
        _smask(cw, lanes),
        lo & jnp.uint64(1),
        (lo >> jnp.uint64(1)) & jnp.uint64(1),
    )


def _c_u64(arr, shape=None):
    a = np.asarray(arr)
    if a.dtype != np.uint64 or not a.flags.c_contiguous:
        a = np.ascontiguousarray(a, dtype=np.uint64)
    return a.reshape(shape) if shape is not None and a.shape != shape else a


def _c_i64(arr, shape=None):
    a = np.asarray(arr)
    if a.dtype != np.int64 or not a.flags.c_contiguous:
        a = np.ascontiguousarray(a, dtype=np.int64)
    return a.reshape(shape) if shape is not None and a.shape != shape else a


def _aes128_prg2_jax(seed):
    rest = seed.shape[1:]
    n = int(np.prod(rest)) if len(rest) > 0 else 1

    def _cb(s_np):
        lib = _require_aes()
        s = _c_u64(s_np, (2, n))
        sL = np.empty((2, n), dtype=np.uint64)
        tL = np.empty((n,), dtype=np.uint64)
        sR = np.empty((2, n), dtype=np.uint64)
        tR = np.empty((n,), dtype=np.uint64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        lib.prix_aes128_prg2(
            s.ctypes.data_as(u64_p),
            sL.ctypes.data_as(u64_p),
            tL.ctypes.data_as(u64_p),
            sR.ctypes.data_as(u64_p),
            tR.ctypes.data_as(u64_p),
            ctypes.c_size_t(n),
        )
        return (
            sL.reshape((2,) + rest),
            tL.reshape(rest),
            sR.reshape((2,) + rest),
            tR.reshape(rest),
        )

    if not isinstance(seed, jax.core.Tracer):
        return tuple(jnp.asarray(r) for r in _cb(seed))
    sh_s = jax.ShapeDtypeStruct((2,) + rest, jnp.uint64)
    sh_t = jax.ShapeDtypeStruct(rest, jnp.uint64)
    return jax.pure_callback(
        _cb, (sh_s, sh_t, sh_s, sh_t), seed, vmap_method="sequential"
    )


def _aes128_prg4_jax(seed):
    rest = seed.shape[1:]
    n = int(np.prod(rest)) if len(rest) > 0 else 1

    def _cb(s_np):
        lib = _require_aes()
        s = _c_u64(s_np, (2, n))
        sL = np.empty((2, n), dtype=np.uint64)
        tL = np.empty((n,), dtype=np.uint64)
        vL = np.empty((n,), dtype=np.int64)
        sR = np.empty((2, n), dtype=np.uint64)
        tR = np.empty((n,), dtype=np.uint64)
        vR = np.empty((n,), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        lib.prix_aes128_prg4(
            s.ctypes.data_as(u64_p),
            sL.ctypes.data_as(u64_p),
            tL.ctypes.data_as(u64_p),
            vL.ctypes.data_as(i64_p),
            sR.ctypes.data_as(u64_p),
            tR.ctypes.data_as(u64_p),
            vR.ctypes.data_as(i64_p),
            ctypes.c_size_t(n),
        )
        return (
            sL.reshape((2,) + rest),
            tL.reshape(rest),
            vL.reshape(rest),
            sR.reshape((2,) + rest),
            tR.reshape(rest),
            vR.reshape(rest),
        )

    if not isinstance(seed, jax.core.Tracer):
        return tuple(jnp.asarray(r) for r in _cb(seed))
    sh_s = jax.ShapeDtypeStruct((2,) + rest, jnp.uint64)
    sh_t = jax.ShapeDtypeStruct(rest, jnp.uint64)
    sh_v = jax.ShapeDtypeStruct(rest, DATATYPE)
    return jax.pure_callback(
        _cb,
        (sh_s, sh_t, sh_v, sh_s, sh_t, sh_v),
        seed,
        vmap_method="sequential",
    )


def _aes128_dpf_gen_jax(alpha, k0_0, k1_0, nbits: int):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1

    def _cb(a_np, k0_np, k1_np):
        lib = _require_aes()
        a = _c_u64(a_np, (n,))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((nbits, 2, n), dtype=np.uint64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        check_aes_rc(
            lib.prix_aes128_dpf_gen(
                a.ctypes.data_as(u64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits),
            ),
            "prix_aes128_dpf_gen",
        )
        return cw.reshape((nbits, 2) + rest)

    if not isinstance(alpha, jax.core.Tracer):
        return jnp.asarray(_cb(alpha, k0_0, k1_0))
    sh_cw = jax.ShapeDtypeStruct((nbits, 2) + rest, jnp.uint64)
    return jax.pure_callback(
        _cb, sh_cw, alpha, k0_0, k1_0, vmap_method="sequential"
    )


def _aes128_dpf_eval_lt_jax(x, s_init, cw_all, party_id: int, nbits: int):
    orig_shape = x.shape
    if x.ndim == 2 and s_init.ndim == 3 and s_init.shape[1] == 1:
        m_queries = int(x.shape[0])
        n_elems = int(x.shape[1])
        x_in = x
        s_in = s_init[:, 0, :]
        cw_in = cw_all[:, :, 0, :]
    else:
        m_queries = 1
        n_elems = int(np.prod(orig_shape)) if len(orig_shape) > 0 else 1
        x_in = x if x.shape == (1, n_elems) else x.reshape(1, n_elems)
        target_s = (2,) + orig_shape
        target_cw = (nbits, 2) + orig_shape
        s_b = (
            s_init
            if s_init.shape == target_s
            else jnp.broadcast_to(s_init, target_s)
        )
        cw_b = (
            cw_all
            if cw_all.shape == target_cw
            else jnp.broadcast_to(cw_all, target_cw)
        )
        s_in = s_b if s_b.shape == (2, n_elems) else s_b.reshape(2, n_elems)
        cw_in = (
            cw_b
            if cw_b.shape == (nbits, 2, n_elems)
            else cw_b.reshape(nbits, 2, n_elems)
        )

    def _cb(x_np, s_np, cw_np):
        lib = _require_aes()
        xc = _c_u64(x_np)
        sc = _c_u64(s_np)
        cwc = _c_u64(cw_np)
        out = np.empty((m_queries, n_elems), dtype=np.uint64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        check_aes_rc(
            lib.prix_aes128_dpf_eval_lt(
                xc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                out.ctypes.data_as(u64_p),
                ctypes.c_size_t(m_queries),
                ctypes.c_size_t(n_elems),
                ctypes.c_int(party_id),
                ctypes.c_int(nbits),
            ),
            "prix_aes128_dpf_eval_lt",
        )
        return out.reshape(orig_shape)

    if not isinstance(x, jax.core.Tracer):
        return jnp.asarray(_cb(x_in, s_in, cw_in))
    sh_out = jax.ShapeDtypeStruct(orig_shape, jnp.uint64)
    return jax.pure_callback(
        _cb, sh_out, x_in, s_in, cw_in, vmap_method="sequential"
    )


def _aes128_dcf_gen_arith_jax(alpha, k0_0, k1_0, nbits: int):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1

    def _cb(a_np, k0_np, k1_np):
        lib = _require_aes()
        a = _c_u64(a_np, (n,))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((nbits, 2, n), dtype=np.uint64)
        vcw = np.empty((nbits, n), dtype=np.int64)
        gcw = np.empty((n,), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_aes_rc(
            lib.prix_aes128_dcf_gen_arith(
                a.ctypes.data_as(u64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p),
                vcw.ctypes.data_as(i64_p),
                gcw.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits),
            ),
            "prix_aes128_dcf_gen_arith",
        )
        return (
            cw.reshape((nbits, 2) + rest),
            vcw.reshape((nbits,) + rest),
            gcw.reshape(rest),
        )

    if not isinstance(alpha, jax.core.Tracer):
        return tuple(jnp.asarray(r) for r in _cb(alpha, k0_0, k1_0))
    sh_cw = jax.ShapeDtypeStruct((nbits, 2) + rest, jnp.uint64)
    sh_vcw = jax.ShapeDtypeStruct((nbits,) + rest, DATATYPE)
    sh_gcw = jax.ShapeDtypeStruct(rest, DATATYPE)
    return jax.pure_callback(
        _cb,
        (sh_cw, sh_vcw, sh_gcw),
        alpha,
        k0_0,
        k1_0,
        vmap_method="sequential",
    )


def _aes128_dcf_eval_arith_jax(
    x, s_init, cw_all, v_cw_all, g_cw, party_id: int, nbits: int
):
    rest = x.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1

    def _cb(x_np, s_np, cw_np, vcw_np, gcw_np):
        lib = _require_aes()
        xc = _c_u64(x_np, (n,))
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (nbits, 2, n))
        vcwc = _c_i64(vcw_np, (nbits, n))
        gcwc = _c_i64(gcw_np, (n,))
        out = np.empty((n,), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_aes_rc(
            lib.prix_aes128_dcf_eval_arith(
                xc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                vcwc.ctypes.data_as(i64_p),
                gcwc.ctypes.data_as(i64_p),
                out.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(party_id),
                ctypes.c_int(nbits),
            ),
            "prix_aes128_dcf_eval_arith",
        )
        return out.reshape(rest)

    if not isinstance(x, jax.core.Tracer):
        return jnp.asarray(_cb(x, s_init, cw_all, v_cw_all, g_cw))
    sh_out = jax.ShapeDtypeStruct(rest, DATATYPE)
    return jax.pure_callback(
        _cb, sh_out, x, s_init, cw_all, v_cw_all, g_cw, vmap_method="sequential"
    )


def _aes128_grotto_parities_jax(
    x_J, z_lo, s_init, cw_all, party_id: int, J: int, j_depth: int
):
    n = int(x_J.size)
    two_J = 1 << J
    use_bool = J > 5
    out_dtype = jnp.bool_ if use_bool else jnp.uint64

    def _cb(xj_np, zlo_np, s_np, cw_np):
        lib = _require_aes()
        xjc = _c_u64(xj_np, (n,))
        zloc = _c_u64(zlo_np, (n,))
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (J + j_depth, 2, n))
        out = np.empty((two_J, n), dtype=(np.bool_ if use_bool else np.uint64))
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        check_aes_rc(
            lib.prix_aes128_grotto_parities(
                xjc.ctypes.data_as(u64_p),
                zloc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_size_t(n),
                ctypes.c_int(party_id),
                ctypes.c_int(J),
                ctypes.c_int(j_depth),
                ctypes.c_int(1 if use_bool else 0),
            ),
            "prix_aes128_grotto_parities",
        )
        return out

    if not isinstance(x_J, jax.core.Tracer):
        return jnp.asarray(_cb(x_J, z_lo, s_init, cw_all))
    sh_out = jax.ShapeDtypeStruct((two_J, n), out_dtype)
    return jax.pure_callback(
        _cb, sh_out, x_J, z_lo, s_init, cw_all, vmap_method="sequential"
    )


def _prg2(seed, lanes: bool, barrier: bool = False):
    if lanes:
        if _use_aes_fss():
            return _aes128_prg2_jax(seed)
        sL, tL, _, sR, tR, _ = _chacha_prg4(seed, barrier)
        return sL, tL, sR, tR
    return _prg2_u64(seed)


def seed_from_raw(raw_lo, raw_hi=None):
    """Root seed from raw int64/uint64 randomness: (n,) for SplitMix64, (2, n) with `raw_hi`."""
    lo = jax.lax.bitcast_convert_type(raw_lo, jnp.uint64) & _SEED_MASK
    if raw_hi is None:
        return lo
    return jnp.stack(
        [lo, jax.lax.bitcast_convert_type(raw_hi, jnp.uint64)], axis=0
    )


def cw_from_i64(cw_i64):
    return jax.lax.bitcast_convert_type(cw_i64, jnp.uint64)


@_fss_jit(static_argnames=("nbits",))
def dpf_gen_jit(
    alpha: jnp.ndarray, k0_0: jnp.ndarray, k1_0: jnp.ndarray, nbits: int = 63
):
    """Vectorized DPF key generation for prefix comparison `< alpha` on `nbits`-bit unsigned inputs.
    Returns `cw_all` of shape `(nbits, N)` uint64 where each level packs
    `s_cw | t_cw_L | (t_cw_R << 1)` into a single 64-bit word.
    """
    lanes = _lanes(k0_0, alpha)
    if lanes:
        if _use_aes_fss():
            return _aes128_dpf_gen_jax(alpha, k0_0, k1_0, nbits)
        s0 = _smask(k0_0, True)
        s1 = _smask(k1_0, True)
        t0 = jnp.zeros_like(alpha)
        t1 = jnp.ones_like(alpha)

        def scan_lanes(carry, shift):
            s0, t0, s1, t1 = carry
            alpha_i = (alpha >> shift) & jnp.uint64(1)
            s0L, t0L, s0R, t0R = _prg2(s0, True)
            s1L, t1L, s1R, t1R = _prg2(s1, True)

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

            s0_next = s0_keep ^ jnp.where(
                t0 == jnp.uint64(1), s_cw, jnp.uint64(0)
            )
            s1_next = s1_keep ^ jnp.where(
                t1 == jnp.uint64(1), s_cw, jnp.uint64(0)
            )
            t0_next = t0_keep ^ (t0 & t_cw_keep)
            t1_next = t1_keep ^ (t1 & t_cw_keep)
            return (s0_next, t0_next, s1_next, t1_next), cw_packed

        shifts = jnp.arange(nbits - 1, -1, -1, dtype=jnp.uint64)
        _, cw_all = jax.lax.scan(scan_lanes, (s0, t0, s1, t1), shifts)
        return cw_all

    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    seed_mask = ~jnp.uint64(3)
    clear_bit1 = ~jnp.uint64(2)
    c_L = jnp.uint64(0x9E3779B97F4A7C15)
    c_R = jnp.uint64(0x3C6EF372FE94F82A)
    m1 = jnp.uint64(0xBF58476D1CE4E5B9)
    m2 = jnp.uint64(0x94D049BB133111EB)

    st0 = k0_0 & seed_mask
    st1 = (k1_0 & seed_mask) | one

    def mix2(s):
        z1 = s + c_L
        z1 = (z1 ^ (z1 >> jnp.uint64(30))) * m1
        z1 = (z1 ^ (z1 >> jnp.uint64(27))) * m2
        z1 = (z1 ^ (z1 >> jnp.uint64(31))) & clear_bit1
        z2 = s + c_R
        z2 = (z2 ^ (z2 >> jnp.uint64(30))) * m1
        z2 = (z2 ^ (z2 >> jnp.uint64(27))) * m2
        z2 = (z2 ^ (z2 >> jnp.uint64(31))) & clear_bit1
        return z1, z2

    def scan_body(carry, shift):
        st0, st1 = carry
        alpha_i = (alpha >> shift) & one
        r_mask = zero - alpha_i
        l_mask = ~r_mask

        st0L, st0R = mix2(st0 & seed_mask)
        st1L, st1R = mix2(st1 & seed_mask)

        st_lose = ((st0L ^ st1L) & r_mask) | ((st0R ^ st1R) & l_mask)
        s_cw = st_lose & seed_mask
        t_cw_L = ((st0L ^ st1L) & one) ^ alpha_i ^ one
        t_cw_R = ((st0R ^ st1R) & one) ^ alpha_i
        cw_packed = s_cw | t_cw_L | (t_cw_R << one)

        t_cw_keep = ((t_cw_L & l_mask) | (t_cw_R & r_mask)) & one
        cw_keep = s_cw | t_cw_keep
        st0_keep = (st0L & l_mask) | (st0R & r_mask)
        st1_keep = (st1L & l_mask) | (st1R & r_mask)

        st0_next = st0_keep ^ (cw_keep & (zero - (st0 & one)))
        st1_next = st1_keep ^ (cw_keep & (zero - (st1 & one)))
        return (st0_next, st1_next), cw_packed

    shifts = jnp.arange(nbits - 1, -1, -1, dtype=jnp.uint64)
    _, cw_all = jax.lax.scan(scan_body, (st0, st1), shifts)
    return cw_all


@_fss_jit(static_argnames=("party_id", "nbits"))
def dpf_eval_lt_jit(
    x: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
):
    """Vectorized DPF prefix-comparison evaluation returning a binary (XOR) share
    in `{0, 1}` of `1{x < alpha}` for `nbits`-bit unsigned integer `x`.
    """
    lanes = _lanes(s_init, x)
    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    seed_mask = ~jnp.uint64(3)

    if lanes:
        if _use_aes_fss():
            return _aes128_dpf_eval_lt_jax(x, s_init, cw_all, party_id, nbits)
        s0_lo = jnp.broadcast_to(s_init[0] & seed_mask, x.shape) | jnp.uint64(
            party_id & 1
        )
        s0_hi = jnp.broadcast_to(s_init[1], x.shape)
        st = jnp.stack([s0_lo, s0_hi], axis=0)

        def body(i, st):
            lo = st[0]
            t = lo & one
            acc_bit1 = lo & jnp.uint64(2)
            shift = jnp.uint64(nbits - 1 - i)
            x_i = (x >> shift) & one
            r_mask = zero - x_i
            l_mask = ~r_mask
            t_mask = zero - t

            w = _chacha_block(st, 0x50524734, _chacha_rounds())
            l_m32 = l_mask.astype(jnp.uint32)
            r_m32 = r_mask.astype(jnp.uint32)
            w_s_lo = (w[0] & l_m32) | (w[4] & r_m32)
            w_s_hi = (w[1] & l_m32) | (w[5] & r_m32)
            w_s2_lo = (w[2] & l_m32) | (w[6] & r_m32)
            w_s2_hi = (w[3] & l_m32) | (w[7] & r_m32)
            w_t = (w[8] & l_m32) | (w[9] & r_m32)

            s_nr_lo = _u64(w_s_lo, w_s_hi) & seed_mask
            s_nr_hi = _u64(w_s2_lo, w_s2_hi)
            t_nr = (w_t & jnp.uint32(1)).astype(jnp.uint64)

            cw_lo = cw_all[i, 0]
            cw_hi = cw_all[i, 1]
            s_cw_lo = cw_lo & seed_mask
            t_cw = (cw_lo >> x_i) & one

            s_next_lo = s_nr_lo ^ (s_cw_lo & t_mask)
            s_next_hi = s_nr_hi ^ (cw_hi & t_mask)
            t_next = t_nr ^ (t & t_cw)

            new_acc_bit1 = acc_bit1 ^ (((one - x_i) & (t ^ t_next)) << one)
            st_next_lo = s_next_lo | new_acc_bit1 | t_next
            return jnp.stack([st_next_lo, s_next_hi], axis=0)

        st_final = jax.lax.fori_loop(0, nbits, body, st)
        return (st_final[0] >> one) & one

    clear_bit1 = ~jnp.uint64(2)
    c_L = jnp.uint64(0x9E3779B97F4A7C15)
    m1 = jnp.uint64(0xBF58476D1CE4E5B9)
    m2 = jnp.uint64(0x94D049BB133111EB)

    st = jnp.broadcast_to(s_init & seed_mask, x.shape) | jnp.uint64(
        party_id & 1
    )
    acc = jnp.zeros_like(x)
    for i in range(nbits):
        t = st & one
        x_i = (x >> jnp.uint64(nbits - 1 - i)) & one
        z = (st & seed_mask) + (c_L << x_i)
        z = (z ^ (z >> jnp.uint64(30))) * m1
        z = (z ^ (z >> jnp.uint64(27))) * m2
        z = z ^ (z >> jnp.uint64(31))

        cw = cw_all[i]
        cw_aligned = (cw & seed_mask) | ((cw >> x_i) & one)
        st_next = (z & clear_bit1) ^ (cw_aligned & (zero - t))
        acc = acc ^ ((one - x_i) & (st ^ st_next))
        st = st_next
    return acc & one


@_fss_jit(static_argnames=("party_id", "nbits"))
def fss_msb_eval_jit(
    x_hat_i64: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    msb_r_sh: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
):
    """Evaluates the signed 2's complement MSB / DReLU (`x < 0`) from opened
    `x_hat = x + r_in` using SIGMA's Lemma 1 identity:
      MSB_n(x) = MSB_n(x_hat) ^ MSB_n(-r_in) ^ 1{ (~x_hat mod 2^(n-1)) < (-r_in mod 2^(n-1)) }
    """
    x_hat_u = jax.lax.bitcast_convert_type(x_hat_i64.reshape(-1), jnp.uint64)
    low_mask = (
        (jnp.uint64(1) << jnp.uint64(nbits)) - jnp.uint64(1)
        if nbits < 64
        else ~jnp.uint64(0)
    )
    z = (~x_hat_u) & low_mask
    lt_sh = dpf_eval_lt_jit(z, s_init, cw_all, party_id, nbits)
    msb_xhat = (x_hat_u >> jnp.uint64(nbits)) & jnp.uint64(1)
    out_sh = lt_sh ^ msb_r_sh
    if party_id == 1:
        out_sh = out_sh ^ msb_xhat
    return out_sh.astype(DATATYPE).reshape(x_hat_i64.shape)


@_fss_jit(static_argnames=("party_id", "nbits"))
def fss_msb_eval_3way_jit(
    x_hat_i64: jnp.ndarray,
    w_int: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    msb_r_sh: jnp.ndarray,
    party_id: int,
    nbits: int = 63,
):
    """Evaluates 3 shifted comparisons on the SAME DPF key and the SAME opened `x_hat = x + r_in`:
      1. `x < 0`           at `x_hat`
      2. `x - w < 0`       at `x_hat - w`
      3. `x + w - 1 < 0`   at `x_hat + w - 1` (which is `x <= -w`)
    Returns binary shares `(ltz_bin, check_bin)` of `(1{x < 0}, 1{|x| < w})` stacked
    along axis 0 with shape `(2, *x_hat.shape)`.
    """
    orig_shape = x_hat_i64.shape
    xh0 = jax.lax.bitcast_convert_type(x_hat_i64.reshape(-1), jnp.uint64)
    w_u = jax.lax.bitcast_convert_type(jnp.int64(w_int), jnp.uint64)
    xh1 = xh0 - w_u
    xh2 = xh0 + w_u - jnp.uint64(1)

    low_mask = (
        (jnp.uint64(1) << jnp.uint64(nbits)) - jnp.uint64(1)
        if nbits < 64
        else ~jnp.uint64(0)
    )
    z_all = (~jnp.stack([xh0, xh1, xh2], axis=0)) & low_mask
    lanes = _lanes(s_init, xh0)
    s_b = s_init[:, None, :] if lanes else s_init[None, :]
    cw_b = cw_all[:, :, None, :] if lanes else cw_all[:, None, :]
    acc_all = dpf_eval_lt_jit(z_all, s_b, cw_b, party_id, nbits)
    acc0, acc1, acc2 = acc_all[0], acc_all[1], acc_all[2]

    b0 = acc0 ^ msb_r_sh
    # Notice: in b1 ^ b2, msb_r_sh XORs with itself and cancels out!
    b_check = acc1 ^ acc2
    if party_id == 1:
        msb0 = (xh0 >> jnp.uint64(nbits)) & jnp.uint64(1)
        msb1 = (xh1 >> jnp.uint64(nbits)) & jnp.uint64(1)
        msb2 = (xh2 >> jnp.uint64(nbits)) & jnp.uint64(1)
        b0 = b0 ^ msb0
        b_check = b_check ^ msb1 ^ msb2

    return jnp.stack(
        [
            b0.astype(DATATYPE).reshape(orig_shape),
            b_check.astype(DATATYPE).reshape(orig_shape),
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _b2a_combine_jit(rA_share, z, is_rank0: bool):
    res = rA_share * (jnp.int64(1) - jnp.int64(2) * z)
    return (res + z) if is_rank0 else res


@jax.jit
def _drelu_mul_combine_jit(x_share, x_hat, rA_share, w_share, z):
    """Given opened `x_hat = x + r_in` (Round 1) and opened `z = b ^ rB` (Round 2),
    computes additive shares of `relu(x) = x - b * x` in 0 extra rounds:
      (b * x)_i = z * x_i + (1 - 2*z) * (rA_i * x_hat - w_i)
    where `w = rA * r_in (mod 2^64)`.
    """
    bx_share = z * x_share + (jnp.int64(1) - jnp.int64(2) * z) * (
        rA_share * x_hat - w_share
    )
    return x_share - bx_share


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _ltz_abs_lt_combine_jit(
    x_share, x_hat, rA_share, w_share, z_both, is_rank0: bool
):
    """Reconstructs arithmetic shares of `(ltz, check, neg_part = ltz * x)` from the
    single 2-bit-per-element B2A reveal `z_both = [z_ltz, z_check]`.
    """
    z0, z1 = z_both[0], z_both[1]
    rA0, rA1 = rA_share[0], rA_share[1]
    sign0 = jnp.int64(1) - jnp.int64(2) * z0
    sign1 = jnp.int64(1) - jnp.int64(2) * z1
    ltz_sh = rA0 * sign0 + jnp.where(is_rank0, z0, jnp.int64(0))
    check_sh = rA1 * sign1 + jnp.where(is_rank0, z1, jnp.int64(0))
    neg_part_sh = z0 * x_share + sign0 * (rA0 * x_hat - w_share)
    return ltz_sh, check_sh, neg_part_sh


@_fss_jit(
    static_argnames=("shape", "nbits", "mode", "is_rank0", "lanes"),
    eager_aes=False,  # one fused program; the AES C kernels run through pure_callback
)
def _tfp_dcf_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    nbits: int,
    mode: str,
    is_rank0: bool,
    lanes: int = 1,
):
    """Vectorized, JIT-compiled TFP dealer generating correlated FSS/DCF keys
    and B2A / DReLU-mul masks without inter-party communication.
    """
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    glob_raw = _sm64_raw(s_glob, c_glob, (4 + 2 * (lanes - 1), n))
    r_in = glob_raw[0]
    k0_0 = seed_from_raw(glob_raw[1], glob_raw[4] if lanes == 2 else None)
    k1_0 = seed_from_raw(glob_raw[2], glob_raw[5] if lanes == 2 else None)
    r_bits = glob_raw[3]

    neg_r_u = jax.lax.bitcast_convert_type(-r_in, jnp.uint64)
    low_mask = (
        (jnp.uint64(1) << jnp.uint64(nbits)) - jnp.uint64(1)
        if nbits < 64
        else ~jnp.uint64(0)
    )
    alpha = neg_r_u & low_mask
    msb_r = (neg_r_u >> jnp.uint64(nbits)) & jnp.uint64(1)
    cw_all = dpf_gen_jit(alpha, k0_0, k1_0, nbits)
    s_init = k0_0 if is_rank0 else k1_0

    if mode == "ltz":
        p0 = _sm64_raw(s0, c0, (4, n))
        p1 = _sm64_raw(s1, c1, (4, n))
        diff_a = p0[:2] - p1[:2]
        diff_b = (p0[2:] ^ p1[2:]) & jnp.int64(1)
        r0 = r_bits & jnp.int64(1)
        if is_rank0:
            r_in_sh = (diff_a[0] + r_in).reshape(shape)
            rA_sh = (diff_a[1] + r0).reshape(shape)
            msb_r_sh = (
                jax.lax.bitcast_convert_type(diff_b[0], jnp.uint64) ^ msb_r
            )
            rB_sh = (diff_b[1] ^ r0).reshape(shape)
        else:
            r_in_sh = diff_a[0].reshape(shape)
            rA_sh = diff_a[1].reshape(shape)
            msb_r_sh = jax.lax.bitcast_convert_type(diff_b[0], jnp.uint64)
            rB_sh = diff_b[1].reshape(shape)
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh
    elif mode == "relu":
        p0 = _sm64_raw(s0, c0, (5, n))
        p1 = _sm64_raw(s1, c1, (5, n))
        diff_a = p0[:3] - p1[:3]
        diff_b = (p0[3:] ^ p1[3:]) & jnp.int64(1)
        r0 = r_bits & jnp.int64(1)
        w = r0 * r_in
        if is_rank0:
            r_in_sh = (diff_a[0] + r_in).reshape(shape)
            rA_sh = (diff_a[1] + r0).reshape(shape)
            w_sh = (diff_a[2] + w).reshape(shape)
            msb_r_sh = (
                jax.lax.bitcast_convert_type(diff_b[0], jnp.uint64) ^ msb_r
            )
            rB_sh = (diff_b[1] ^ r0).reshape(shape)
        else:
            r_in_sh = diff_a[0].reshape(shape)
            rA_sh = diff_a[1].reshape(shape)
            w_sh = diff_a[2].reshape(shape)
            msb_r_sh = jax.lax.bitcast_convert_type(diff_b[0], jnp.uint64)
            rB_sh = diff_b[1].reshape(shape)
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh
    else:
        p0 = _sm64_raw(s0, c0, (7, n))
        p1 = _sm64_raw(s1, c1, (7, n))
        diff_a = p0[:4] - p1[:4]
        diff_b = (p0[4:] ^ p1[4:]) & jnp.int64(1)
        r0 = r_bits & jnp.int64(1)
        r1 = (r_bits >> jnp.int64(1)) & jnp.int64(1)
        r_pair = jnp.stack([r0, r1], axis=0)
        w0 = r0 * r_in
        if is_rank0:
            r_in_sh = (diff_a[0] + r_in).reshape(shape)
            rA_sh = (diff_a[1:3] + r_pair).reshape((2,) + shape)
            w_sh = (diff_a[3] + w0).reshape(shape)
            msb_r_sh = (
                jax.lax.bitcast_convert_type(diff_b[0], jnp.uint64) ^ msb_r
            )
            rB_sh = (diff_b[1:3] ^ r_pair).reshape((2,) + shape)
        else:
            r_in_sh = diff_a[0].reshape(shape)
            rA_sh = diff_a[1:3].reshape((2,) + shape)
            w_sh = diff_a[3].reshape(shape)
            msb_r_sh = jax.lax.bitcast_convert_type(diff_b[0], jnp.uint64)
            rB_sh = diff_b[1:3].reshape((2,) + shape)
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh


def get_fss_nbits():
    """Returns the bit-width `nbits = fss_bits - 1` used for DCF prefix comparisons."""
    fss_bits = int(getattr(cfg.mpc, "fss_bits", 64))
    return max(16, min(63, fss_bits - 1))


def fss_ltz(x):
    """2-round FSS comparison `x < 0` (DReLU):
    - Round 1: open `x_hat = x + r_in` (8 B/elem), evaluate DPF locally.
    - Round 2: open bit-packed `z = b ^ rB` (0.125 B/elem), reconstruct `b` in Z_{2^64}.
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    provider = get_default_provider()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0

    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh = provider.generate_dcf_key(
        x.size(), nbits=nbits, mode="ltz", device=x.device
    )
    x_hat = comm.get().all_reduce(x.share + r_in_sh, op="sum")
    b_sh = fss_msb_eval_jit(x_hat, s_init, cw_all, msb_r_sh, party_id, nbits)
    z = reveal_packed_bits(b_sh ^ rB_sh)
    out_share = _b2a_combine_jit(rA_sh, z, is_rank0)
    return Array.from_shares(
        out_share, precision=0, device=x.device, ptype=Ptype.arithmetic
    )


def fss_relu(x):
    """2-round fused FSS ReLU (`x * (x >= 0)`):
    - Round 1: open `x_hat = x + r_in` (8 B/elem), evaluate DPF locally for `b = 1{x < 0}`.
    - Round 2: open bit-packed `z = b ^ rB` (0.125 B/elem), locally compute `x - b * x`
      using preprocessed `w = rA * r_in` (0 extra rounds, 0 Beaver multiplications).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    provider = get_default_provider()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0

    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh = (
        provider.generate_dcf_key(
            x.size(), nbits=nbits, mode="relu", device=x.device
        )
    )
    x_hat = comm.get().all_reduce(x.share + r_in_sh, op="sum")
    b_sh = fss_msb_eval_jit(x_hat, s_init, cw_all, msb_r_sh, party_id, nbits)
    z = reveal_packed_bits(b_sh ^ rB_sh)
    out_share = _drelu_mul_combine_jit(x.share, x_hat, rA_sh, w_sh, z)
    return Array.from_shares(
        out_share,
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def fss_max_pairwise(x, y):
    """2-round pairwise maximum `max(x, y) = y + ReLU(x - y)` using fused FSS ReLU.
    Costs 2 rounds and 8.125 B/elem (vs. 9 rounds and 232 B/elem in GMW+Beaver).
    """
    return y + fss_relu(x - y)


def fss_ltz_and_abs_lt(x, width, return_neg_part=False):
    """2-round multi-comparison computing `(x < 0, |x| < width)` (and optionally
    `neg_part = (x < 0) * x`) using a SINGLE DPF key and a SINGLE opened `x_hat = x + r_in`:
      - Round 1: open `x_hat = x + r_in` (8 B/elem), evaluate DPF at `x_hat`, `x_hat - w`,
        and `x_hat + w - 1`.
      - Round 2: open 2 bit-packed B2A bits (0.25 B/elem), reconstruct `ltz`, `check`,
        and `neg_part = ltz * x`.
    """
    ringprobe.record("cmp", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    provider = get_default_provider()
    nbits = get_fss_nbits()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0

    w_int = int(round(float(width) * (1 << x.precision)))
    r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh = (
        provider.generate_dcf_key(
            x.size(), nbits=nbits, mode="ltz_abs_lt", device=x.device
        )
    )
    x_hat = comm.get().all_reduce(x.share + r_in_sh, op="sum")
    b_both = fss_msb_eval_3way_jit(
        x_hat, w_int, s_init, cw_all, msb_r_sh, party_id, nbits
    )
    z_both = reveal_packed_bits(b_both ^ rB_sh)
    ltz_sh, check_sh, neg_part_sh = _ltz_abs_lt_combine_jit(
        x.share, x_hat, rA_sh, w_sh, z_both, is_rank0
    )
    ltz_arr = Array.from_shares(
        ltz_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
    )
    check_arr = Array.from_shares(
        check_sh, precision=0, device=x.device, ptype=Ptype.arithmetic
    )
    if return_neg_part:
        neg_part_arr = Array.from_shares(
            neg_part_sh,
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return ltz_arr, check_arr, neg_part_arr
    return ltz_arr, check_arr


# ==============================================================================
# Wave (PoPETs 2025) Wavelet LUT Protocols using Function Secret Sharing (FSS):
#   - \Pi^{LUT-Haar}      (Figure 10 / Haar.hpp): 2 rounds, 24 B/elem
#   - \Pi^{LUT-bior(5,3)} (Figure 6  / bior.hpp): 2 rounds, 40 B/elem
# ==============================================================================


@jax.jit
def _prg4_u64(seeds: jnp.ndarray):
    """Vectorized 4-output PRG mapping each 62-bit seed in `seeds` (uint64) to
    `(sL, tL, vL, sR, tR, vR)` for Boyle et al. arithmetic DCF over Z_{2^64}.
    """
    sL, tL, sR, tR = _prg2_u64(seeds)
    z3 = seeds + jnp.uint64(0x6A09E667F3BCC908)
    z3 = (z3 ^ (z3 >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
    z3 = (z3 ^ (z3 >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB)
    vL = jax.lax.bitcast_convert_type(z3 ^ (z3 >> jnp.uint64(31)), DATATYPE)

    z4 = seeds + jnp.uint64(0xBB67AE8584CAA73B)
    z4 = (z4 ^ (z4 >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
    z4 = (z4 ^ (z4 >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB)
    vR = jax.lax.bitcast_convert_type(z4 ^ (z4 >> jnp.uint64(31)), DATATYPE)
    return sL, tL, vL, sR, tR, vR


def _prg4(seed, lanes: bool):
    if lanes:
        if _use_aes_fss():
            return _aes128_prg4_jax(seed)
        return _chacha_prg4(seed)
    return _prg4_u64(seed)


def _convert_g_lanes(seed, lanes: bool):
    if lanes:
        if _use_aes_fss():
            _, _, vL, _, _, _ = _aes128_prg4_jax(_smask(seed, True))
            return vL
        w = _chacha_block(
            _smask(seed, True), 0x47525043, _chacha_rounds()
        )  # nonce "CPRG"
        return jax.lax.bitcast_convert_type(_u64(w[0], w[1]), DATATYPE)
    return _convert_g(seed)


@jax.jit
def _convert_g(seeds: jnp.ndarray):
    """Maps a 62-bit seed to an arithmetic group element in Z_{2^64}."""
    z = (seeds & ~jnp.uint64(3)) + jnp.uint64(0x510E527FADE682D1)
    z = (z ^ (z >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB)
    return jax.lax.bitcast_convert_type(z ^ (z >> jnp.uint64(31)), DATATYPE)


@_fss_jit(static_argnames=("nbits",))
def dcf_gen_arith_jit(
    alpha: jnp.ndarray, k0_0: jnp.ndarray, k1_0: jnp.ndarray, nbits: int
):
    """Boyle et al. (2021) arithmetic-output DCF key generation for `< alpha` with payload
    `beta = 1` in Z_{2^64} (`WaveHelloToPrivacy/experiments/include/dcf.hpp`).
    Returns `(cw_all, v_cw_all, g_cw)`.
    """
    lanes = _lanes(k0_0, alpha)
    if lanes:
        if _use_aes_fss():
            return _aes128_dcf_gen_arith_jax(alpha, k0_0, k1_0, nbits)
        s0 = _smask(k0_0, True)
        s1 = _smask(k1_0, True)
        t0 = jnp.zeros_like(alpha)
        t1 = jnp.ones_like(alpha)
        V = jnp.zeros(alpha.shape, dtype=DATATYPE)

        def scan_lanes(carry, shift):
            s0, t0, s1, t1, V = carry
            alpha_i = (alpha >> shift) & jnp.uint64(1)
            go_right = alpha_i == jnp.uint64(1)

            s0L, t0L, v0L, s0R, t0R, v0R = _prg4(s0, True)
            s1L, t1L, v1L, s1R, t1R, v1R = _prg4(s1, True)

            s_lose_0 = jnp.where(go_right, s0L, s0R)
            s_lose_1 = jnp.where(go_right, s1L, s1R)
            s_cw = s_lose_0 ^ s_lose_1

            t_cw_L = t0L ^ t1L ^ alpha_i ^ jnp.uint64(1)
            t_cw_R = t0R ^ t1R ^ alpha_i
            cw_packed = _cw_pack(s_cw, t_cw_L, t_cw_R, True)

            v0_lose = jnp.where(go_right, v0L, v0R)
            v1_lose = jnp.where(go_right, v1L, v1R)
            v0_keep = jnp.where(go_right, v0R, v0L)
            v1_keep = jnp.where(go_right, v1R, v1L)

            sign_t1 = jnp.where(
                t1 == jnp.uint64(1), jnp.int64(-1), jnp.int64(1)
            )
            target_lose = alpha_i.astype(DATATYPE)
            v_cw = sign_t1 * (target_lose - V - (v0_lose - v1_lose))
            V_next = V + (v0_keep - v1_keep) + sign_t1 * v_cw

            s0_keep = jnp.where(go_right, s0R, s0L)
            s1_keep = jnp.where(go_right, s1R, s1L)
            t0_keep = jnp.where(go_right, t0R, t0L)
            t1_keep = jnp.where(go_right, t1R, t1L)
            t_cw_keep = jnp.where(go_right, t_cw_R, t_cw_L)

            s0_next = s0_keep ^ jnp.where(
                t0 == jnp.uint64(1), s_cw, jnp.uint64(0)
            )
            s1_next = s1_keep ^ jnp.where(
                t1 == jnp.uint64(1), s_cw, jnp.uint64(0)
            )
            t0_next = t0_keep ^ (t0 & t_cw_keep)
            t1_next = t1_keep ^ (t1 & t_cw_keep)
            return (s0_next, t0_next, s1_next, t1_next, V_next), (
                cw_packed,
                v_cw,
            )

        shifts = jnp.arange(nbits - 1, -1, -1, dtype=jnp.uint64)
        (_, _, _, t1_end, V_end), (cw_all, v_cw_all) = jax.lax.scan(
            scan_lanes, (s0, t0, s1, t1, V), shifts
        )
        sign_t1_end = jnp.where(
            t1_end == jnp.uint64(1), jnp.int64(-1), jnp.int64(1)
        )
        g_cw = sign_t1_end * (-V_end)
        return cw_all, v_cw_all, g_cw

    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    seed_mask = ~jnp.uint64(3)
    clear_bit1 = ~jnp.uint64(2)
    c_L = jnp.uint64(0x9E3779B97F4A7C15)
    c_R = jnp.uint64(0x3C6EF372FE94F82A)
    c_vL = jnp.uint64(0x6A09E667F3BCC908)
    c_vR = jnp.uint64(0xBB67AE8584CAA73B)
    m1 = jnp.uint64(0xBF58476D1CE4E5B9)
    m2 = jnp.uint64(0x94D049BB133111EB)

    st0 = k0_0 & seed_mask
    st1 = (k1_0 & seed_mask) | one
    V_u = jnp.zeros_like(alpha)

    def mix1(s, c):
        z = s + c
        z = (z ^ (z >> jnp.uint64(30))) * m1
        z = (z ^ (z >> jnp.uint64(27))) * m2
        return z ^ (z >> jnp.uint64(31))

    def scan_body(carry, shift):
        st0, st1, V_u = carry
        alpha_i = (alpha >> shift) & one
        r_mask = zero - alpha_i
        l_mask = ~r_mask

        s0 = st0 & seed_mask
        s1 = st1 & seed_mask
        st0L = mix1(s0, c_L) & clear_bit1
        st0R = mix1(s0, c_R) & clear_bit1
        st1L = mix1(s1, c_L) & clear_bit1
        st1R = mix1(s1, c_R) & clear_bit1

        v0L = mix1(s0, c_vL)
        v0R = mix1(s0, c_vR)
        v1L = mix1(s1, c_vL)
        v1R = mix1(s1, c_vR)

        st_lose = ((st0L ^ st1L) & r_mask) | ((st0R ^ st1R) & l_mask)
        s_cw = st_lose & seed_mask
        t_cw_L = ((st0L ^ st1L) & one) ^ alpha_i ^ one
        t_cw_R = ((st0R ^ st1R) & one) ^ alpha_i
        cw_packed = s_cw | t_cw_L | (t_cw_R << one)

        dL = v0L - v1L
        dR = v0R - v1R
        d_lose = (dL & r_mask) | (dR & l_mask)
        d_keep = (dL & l_mask) | (dR & r_mask)

        raw_vcw = alpha_i - V_u - d_lose
        t1_mask = zero - (st1 & one)
        v_cw_u = (raw_vcw ^ t1_mask) - t1_mask
        V_next = d_keep - d_lose + alpha_i

        t_cw_keep = ((t_cw_L & l_mask) | (t_cw_R & r_mask)) & one
        cw_keep = s_cw | t_cw_keep
        st0_keep = (st0L & l_mask) | (st0R & r_mask)
        st1_keep = (st1L & l_mask) | (st1R & r_mask)

        st0_next = st0_keep ^ (cw_keep & (zero - (st0 & one)))
        st1_next = st1_keep ^ (cw_keep & t1_mask)
        return (st0_next, st1_next, V_next), (
            cw_packed,
            jax.lax.bitcast_convert_type(v_cw_u, DATATYPE),
        )

    shifts = jnp.arange(nbits - 1, -1, -1, dtype=jnp.uint64)
    (_, st1_end, V_end), (cw_all, v_cw_all) = jax.lax.scan(
        scan_body, (st0, st1, V_u), shifts
    )
    t1_end_mask = zero - (st1_end & one)
    neg_V = zero - V_end
    g_cw_u = (neg_V ^ t1_end_mask) - t1_end_mask
    return cw_all, v_cw_all, jax.lax.bitcast_convert_type(g_cw_u, DATATYPE)


@_fss_jit(static_argnames=("party_id", "nbits"))
def dcf_eval_arith_jit(
    x: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    v_cw_all: jnp.ndarray,
    g_cw: jnp.ndarray,
    party_id: int,
    nbits: int,
):
    """Evaluates the Boyle et al. arithmetic DCF on `x`, returning an additive share in Z_{2^64}
    such that `share_0 + share_1 = 1{x < alpha} (mod 2^64)`.
    """
    lanes = _lanes(s_init, x)
    if lanes:
        if _use_aes_fss():
            return _aes128_dcf_eval_arith_jax(
                x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits
            )
        s = _smask(s_init, True)
        t = jnp.full_like(x, jnp.uint64(party_id))
        acc = jnp.zeros(x.shape, dtype=DATATYPE)
        sign = jnp.int64(-1 if party_id == 1 else 1)

        def body(i, carry):
            s, t, acc = carry
            shift = jnp.uint64(nbits - 1 - i)
            x_i = (x >> shift) & jnp.uint64(1)
            go_right = x_i == jnp.uint64(1)

            sL, tL, vL, sR, tR, vR = _prg4(s, True)
            s_cw, t_cw_L, t_cw_R = _cw_unpack(cw_all[i], True)
            v_cw = v_cw_all[i]

            s_next_raw = jnp.where(go_right, sR, sL)
            t_next_raw = jnp.where(go_right, tR, tL)
            v_raw = jnp.where(go_right, vR, vL)
            t_cw = jnp.where(go_right, t_cw_R, t_cw_L)

            acc = acc + sign * (
                v_raw + jnp.where(t == jnp.uint64(1), v_cw, jnp.int64(0))
            )
            s_next = s_next_raw ^ jnp.where(
                t == jnp.uint64(1), s_cw, jnp.uint64(0)
            )
            t_next = t_next_raw ^ (t & t_cw)
            return s_next, t_next, acc

        _, t_end, acc = jax.lax.fori_loop(0, nbits, body, (s, t, acc))
        acc = acc + sign * jnp.where(t_end == jnp.uint64(1), g_cw, jnp.int64(0))
        return acc

    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    seed_mask = ~jnp.uint64(3)
    clear_bit1 = ~jnp.uint64(2)
    c_L = jnp.uint64(0x9E3779B97F4A7C15)
    c_v_l = jnp.uint64(0x6A09E667F3BCC908)
    c_v_xor = jnp.uint64(0x6A09E667F3BCC908 ^ 0xBB67AE8584CAA73B)
    m1 = jnp.uint64(0xBF58476D1CE4E5B9)
    m2 = jnp.uint64(0x94D049BB133111EB)

    st = (s_init & seed_mask) | jnp.uint64(party_id & 1)
    acc = jnp.zeros_like(x)
    v_cw_u = jax.lax.bitcast_convert_type(v_cw_all, jnp.uint64)
    g_cw_u = jax.lax.bitcast_convert_type(g_cw, jnp.uint64)

    for i in range(nbits):
        t_mask = zero - (st & one)
        x_i = (x >> jnp.uint64(nbits - 1 - i)) & one
        s_masked = st & seed_mask

        zs = s_masked + (c_L << x_i)
        zs = (zs ^ (zs >> jnp.uint64(30))) * m1
        zs = (zs ^ (zs >> jnp.uint64(27))) * m2
        zs = zs ^ (zs >> jnp.uint64(31))

        zv = s_masked + (c_v_l ^ ((zero - x_i) & c_v_xor))
        zv = (zv ^ (zv >> jnp.uint64(30))) * m1
        zv = (zv ^ (zv >> jnp.uint64(27))) * m2
        v_raw = zv ^ (zv >> jnp.uint64(31))

        cw = cw_all[i]
        cw_aligned = (cw & seed_mask) | ((cw >> x_i) & one)
        st = (zs & clear_bit1) ^ (cw_aligned & t_mask)
        acc = acc + v_raw + (v_cw_u[i] & t_mask)

    acc = acc + (g_cw_u & (zero - (st & one)))
    out = jax.lax.bitcast_convert_type(acc, DATATYPE)
    return -out if party_id == 1 else out


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def grotto_segment_parities_jit(
    x_J: jnp.ndarray,
    z_lo: jnp.ndarray,
    s_init: jnp.ndarray,
    cw_all: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    """Evaluates the `(J + j_depth)`-level DPF tree using Grotto's segment-parity algorithm
    with deterministic truncation (`WaveHelloToPrivacy`, Section 3.3 & 5.1):
      1. Full-domain expansion of the top `J` levels to `2^J` nodes `(s_tree, t_tree)`.
      2. Prefix-parity evaluation along `z_lo = 2^j - 1 - x_lo` on the bottom `j_depth`
         levels producing `beta[m] = 1{m == r_J} * borrow_J` (in XOR sharing).
      3. Borrow-adjusted one-hot parity shares:
           q[m] = t_tree[m] ^ beta[m] ^ beta[(m + 1) mod 2^J]
         shifted cyclically by `x_J` so `p[i] = q[(i + x_J) mod 2^J]` is an exact binary
         share of `1{i == msb_J(a)}`.
    Returns `p` of shape `(2^J, N)` uint64 with values in `{0, 1}`.
    """
    lanes = _lanes(s_init, x_J)
    if lanes:
        if _use_aes_fss():
            return _aes128_grotto_parities_jax(
                x_J, z_lo, s_init, cw_all, party_id, J, j_depth
            )
        s_tree = _smask(s_init, True)[..., None, :]
        t_tree = jnp.full_like(x_J[None, :], jnp.uint64(party_id))

        for lvl in range(J):
            sL, tL, sR, tR = _prg2(s_tree, True, barrier=True)
            s_cw, t_cw_L, t_cw_R = _cw_unpack(cw_all[lvl][..., None, :], True)

            t_is_1 = t_tree == jnp.uint64(1)
            sL_next = sL ^ jnp.where(t_is_1, s_cw, jnp.uint64(0))
            sR_next = sR ^ jnp.where(t_is_1, s_cw, jnp.uint64(0))
            tL_next = tL ^ (t_tree & t_cw_L)
            tR_next = tR ^ (t_tree & t_cw_R)

            s_tree = jnp.stack([sL_next, sR_next], axis=2).reshape(
                2, 1 << (lvl + 1), -1
            )
            t_tree = jnp.stack([tL_next, tR_next], axis=1).reshape(
                1 << (lvl + 1), -1
            )

        t_top = t_tree
        if j_depth > 0:
            beta = jnp.zeros_like(t_tree)

            def low_body(k, carry):
                s_cur, t_cur, beta_cur = carry
                shift = jnp.uint64(j_depth - 1 - k)
                z_k = ((z_lo >> shift) & jnp.uint64(1))[None, :]
                sL, tL, sR, tR = _prg2(s_cur, True)
                s_cw, t_cw_L, t_cw_R = _cw_unpack(
                    cw_all[J + k][..., None, :], True
                )

                go_right = z_k == jnp.uint64(1)
                s_nr = jnp.where(go_right, sR, sL)
                t_nr = jnp.where(go_right, tR, tL)
                t_cw = jnp.where(go_right, t_cw_R, t_cw_L)

                s_next = s_nr ^ jnp.where(
                    t_cur == jnp.uint64(1), s_cw, jnp.uint64(0)
                )
                t_next = t_nr ^ (t_cur & t_cw)
                beta_next = beta_cur ^ (
                    (jnp.uint64(1) - z_k) & (t_cur ^ t_next)
                )
                return s_next, t_next, beta_next

            _, _, beta = jax.lax.fori_loop(
                0, j_depth, low_body, (s_tree, t_tree, beta)
            )
            q = t_top ^ beta ^ jnp.roll(beta, shift=-1, axis=0)
        else:
            q = t_top

        two_J = 1 << J
        idx = (
            jnp.arange(two_J, dtype=jnp.uint64)[:, None]
            + (x_J[None, :] & jnp.uint64(two_J - 1))
        ) & jnp.uint64(two_J - 1)
        if J > 5:
            return jnp.take_along_axis(
                q.astype(jnp.bool_), idx.astype(jnp.int32), axis=0
            )
        return jnp.take_along_axis(q, idx.astype(jnp.int32), axis=0)

    one = jnp.uint64(1)
    zero = jnp.uint64(0)
    seed_mask = ~jnp.uint64(3)
    clear_bit1 = ~jnp.uint64(2)
    c_L = jnp.uint64(0x9E3779B97F4A7C15)
    c_R = jnp.uint64(0x3C6EF372FE94F82A)
    m1 = jnp.uint64(0xBF58476D1CE4E5B9)
    m2 = jnp.uint64(0x94D049BB133111EB)

    st_tree = (s_init & seed_mask)[None, :] | jnp.uint64(party_id & 1)

    for lvl in range(J):
        s_in = st_tree & seed_mask
        t_in = st_tree & one

        z1 = s_in + c_L
        z1 = (z1 ^ (z1 >> jnp.uint64(30))) * m1
        z1 = (z1 ^ (z1 >> jnp.uint64(27))) * m2
        z1 = z1 ^ (z1 >> jnp.uint64(31))

        z2 = s_in + c_R
        z2 = (z2 ^ (z2 >> jnp.uint64(30))) * m1
        z2 = (z2 ^ (z2 >> jnp.uint64(27))) * m2
        z2 = z2 ^ (z2 >> jnp.uint64(31))

        cw = cw_all[lvl][None, :]
        if j_depth == 0 and lvl == J - 1:
            tL_next = (z1 & one) ^ (t_in & (cw & one))
            tR_next = (z2 & one) ^ (t_in & ((cw >> one) & one))
            t_top = jnp.stack([tL_next, tR_next], axis=1).reshape(1 << J, -1)
        else:
            t_mask = zero - t_in
            cw_L = cw & clear_bit1
            cw_R = (cw & seed_mask) | ((cw >> one) & one)
            stL_next = (z1 & clear_bit1) ^ (cw_L & t_mask)
            stR_next = (z2 & clear_bit1) ^ (cw_R & t_mask)
            st_tree = jnp.stack([stL_next, stR_next], axis=1).reshape(
                1 << (lvl + 1), -1
            )

    if j_depth > 0:
        t_top = st_tree & one
        st_cur = st_tree
        beta = jnp.zeros_like(st_tree)
        for k in range(j_depth):
            t_cur = st_cur & one
            z_k = ((z_lo >> jnp.uint64(j_depth - 1 - k)) & one)[None, :]
            z = (st_cur & seed_mask) + (c_L << z_k)
            z = (z ^ (z >> jnp.uint64(30))) * m1
            z = (z ^ (z >> jnp.uint64(27))) * m2
            z = z ^ (z >> jnp.uint64(31))

            cw = cw_all[J + k][None, :]
            cw_aligned = (cw & seed_mask) | ((cw >> z_k) & one)
            st_next = (z & clear_bit1) ^ (cw_aligned & (zero - t_cur))
            beta = beta ^ ((one - z_k) & (st_cur ^ st_next))
            st_cur = st_next
        q = (t_top ^ beta ^ jnp.roll(beta, shift=-1, axis=0)) & one
    else:
        q = t_top

    two_J = 1 << J
    idx = (
        jnp.arange(two_J, dtype=jnp.int32)[:, None]
        + (x_J[None, :].astype(jnp.int32) & jnp.int32(two_J - 1))
    ) & jnp.int32(two_J - 1)
    if J > 5:
        return jnp.take_along_axis(q.astype(jnp.bool_), idx, axis=0)
    return jnp.take_along_axis(q, idx, axis=0)


@_fss_jit(
    static_argnames=("shape", "J", "j_depth", "mode", "is_rank0", "lanes"),
    eager_aes=False,  # one fused program; the AES C kernels run through pure_callback
)
def _tfp_wave_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    J: int,
    j_depth: int,
    mode: str,
    is_rank0: bool,
    lanes: int = 1,
):
    """Vectorized, JIT-compiled TFP dealer generating correlated Wave FSS keys:
    - `mode == 'haar'`: (J + j_depth)-level DPF key + Beaver multiplication triple (U, IP, U*IP).
    - `mode == 'bior'`: (J + j_depth)-level DPF key + j_depth-level arithmetic DCF key +
      Generalized Beaver 8-tuple (U, A, B, X, A*X - B, U*X, U*A, U*(A*X - B)).
    """
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    two_J_mask = jnp.uint64((1 << J) - 1)
    two_j_mask = (
        jnp.uint64((1 << j_depth) - 1) if j_depth > 0 else jnp.uint64(0)
    )

    if mode == "haar":
        glob_raw = _sm64_raw(s_glob, c_glob, (5 + 2 * (lanes - 1), n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[5] if lanes == 2 else None)
        k1_dpf = seed_from_raw(glob_raw[2], glob_raw[6] if lanes == 2 else None)
        U = glob_raw[3]
        IP = glob_raw[4]
        C = U * IP

        r_J = (r_u >> jnp.uint64(j_depth)) & two_J_mask
        if j_depth > 0:
            r_lo = r_u & two_j_mask
            alpha_lo = two_j_mask - r_lo
            alpha_full = (r_J << jnp.uint64(j_depth)) | alpha_lo
        else:
            alpha_full = r_J

        cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J + j_depth)
        s_dpf = k0_dpf if is_rank0 else k1_dpf

        p0 = _sm64_raw(s0, c0, (4, n))
        p1 = _sm64_raw(s1, c1, (4, n))
        diff = p0 - p1
        if is_rank0:
            r_sh = diff[0] + r_i64
            bvr_sh = diff[1:4] + jnp.stack([U, IP, C], axis=0)
        else:
            r_sh = diff[0]
            bvr_sh = diff[1:4]
        return r_sh, s_dpf, cw_dpf, bvr_sh
    elif mode == "bior_prob":
        glob_raw = _sm64_raw(s_glob, c_glob, (7 + 2 * (lanes - 1), n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[7] if lanes == 2 else None)
        k1_dpf = seed_from_raw(glob_raw[2], glob_raw[8] if lanes == 2 else None)
        U = glob_raw[3]
        A = glob_raw[4]
        B = glob_raw[5]
        X = glob_raw[6]
        AXmB = A * X - B
        UX = U * X
        UA = U * A
        UAXmB = U * AXmB

        r_J = r_u & two_J_mask
        cw_dpf = dpf_gen_jit(r_J, k0_dpf, k1_dpf, J)
        s_dpf = k0_dpf if is_rank0 else k1_dpf

        p0 = _sm64_raw(s0, c0, (9, n))
        p1 = _sm64_raw(s1, c1, (9, n))
        diff = p0 - p1
        bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
        if is_rank0:
            r_sh = diff[0] + r_i64
            bvr_sh = diff[1:9] + bvr_plain
        else:
            r_sh = diff[0]
            bvr_sh = diff[1:9]
        return r_sh, s_dpf, cw_dpf, bvr_sh
    else:
        glob_raw = _sm64_raw(s_glob, c_glob, (9 + 4 * (lanes - 1), n))
        r_i64 = glob_raw[0]
        r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
        k0_dpf = seed_from_raw(glob_raw[1], glob_raw[9] if lanes == 2 else None)
        k1_dpf = seed_from_raw(
            glob_raw[2], glob_raw[10] if lanes == 2 else None
        )
        k0_dcf = seed_from_raw(
            glob_raw[3], glob_raw[11] if lanes == 2 else None
        )
        k1_dcf = seed_from_raw(
            glob_raw[4], glob_raw[12] if lanes == 2 else None
        )
        U = glob_raw[5]
        A = glob_raw[6]
        B = glob_raw[7]
        X = glob_raw[8]
        AXmB = A * X - B
        UX = U * X
        UA = U * A
        UAXmB = U * AXmB

        r_J = (r_u >> jnp.uint64(j_depth)) & two_J_mask
        r_lo = r_u & two_j_mask
        alpha_lo = two_j_mask - r_lo
        alpha_full = (r_J << jnp.uint64(j_depth)) | alpha_lo

        cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J + j_depth)
        cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
            alpha_lo, k0_dcf, k1_dcf, j_depth
        )
        s_dpf = k0_dpf if is_rank0 else k1_dpf
        s_dcf = k0_dcf if is_rank0 else k1_dcf

        p0 = _sm64_raw(s0, c0, (10, n))
        p1 = _sm64_raw(s1, c1, (10, n))
        diff = p0 - p1
        r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
        bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
        if is_rank0:
            r_sh = diff[0] + r_i64
            r_lo_sh = diff[1] + r_lo_i64
            bvr_sh = diff[2:10] + bvr_plain
        else:
            r_sh = diff[0]
            r_lo_sh = diff[1]
            bvr_sh = diff[2:10]
        return (
            r_sh,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            bvr_sh,
        )


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def _wave_haar_r1_jit(
    x_open: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    lut: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    x_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
    two_J_mask = jnp.uint64((1 << J) - 1)
    x_J = (x_u >> jnp.uint64(j_depth)) & two_J_mask
    if j_depth > 0:
        two_j_mask = jnp.uint64((1 << j_depth) - 1)
        z_lo = two_j_mask - (x_u & two_j_mask)
    else:
        z_lo = jnp.zeros_like(x_u)

    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, party_id, J, j_depth
    )
    if lut.ndim == 2:
        K = int(lut.shape[0])
        W_f64 = jnp.stack([jnp.ones_like(lut), lut], axis=1).astype(jnp.float64)
        if party_id == 1:
            W_f64 = -W_f64
        p_k = p.reshape(1 << J, K, -1).transpose(1, 0, 2).astype(jnp.float64)
        u_ip = (
            jnp.matmul(W_f64, p_k)
            .astype(DATATYPE)
            .transpose(1, 0, 2)
            .reshape(2, -1)
        )
        u_sh, ip_sh = u_ip[0], u_ip[1]
    elif J <= 5:
        v = p.astype(DATATYPE) if party_id == 0 else -p.astype(DATATYPE)
        u_sh = jnp.sum(v, axis=0)
        ip_sh = jnp.sum(v * lut[:, None], axis=0)
    else:
        W_f64 = jnp.stack([jnp.ones_like(lut), lut], axis=0).astype(jnp.float64)
        if party_id == 1:
            W_f64 = -W_f64
        u_ip = jnp.matmul(W_f64, p.astype(jnp.float64)).astype(DATATYPE)
        u_sh, ip_sh = u_ip[0], u_ip[1]
    return jnp.stack([u_sh + bvr_sh[0], ip_sh + bvr_sh[1]], axis=0)


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _wave_haar_r2_jit(
    hat_both: jnp.ndarray, bvr_sh: jnp.ndarray, is_rank0: bool
):
    uu, ii = hat_both[0], hat_both[1]
    U_sh, IP_sh, C_sh = bvr_sh[0], bvr_sh[1], bvr_sh[2]
    if is_rank0:
        return uu * (ii - IP_sh) - ii * U_sh + C_sh
    return -uu * IP_sh - ii * U_sh + C_sh


def _lut_chunk(size):
    """Elements per full-domain LUT kernel call. Evaluating a 2^J-entry table expands an
    (2^J, n) DPF domain plus a few same-sized temporaries, so large n is processed in chunks
    (default budget 1 GiB per call; PRIX_LUT_MEM_MB or PRIX_LUT_CHUNK override it).
    """
    v = os.environ.get("PRIX_LUT_CHUNK")
    if v:
        return max(1, int(v))
    budget = int(float(os.environ.get("PRIX_LUT_MEM_MB", "1024")) * (1 << 20))
    return max(256, budget // (16 * int(size)))


def _map_chunks(fn, n, chunk, per_elem, **static):
    """fn(*per_elem, **static) over chunks of the elements (the last axis of every array)."""
    if n <= chunk or any(int(a.shape[-1]) != n for a in per_elem):
        return fn(*per_elem, **static)
    outs = []
    for i in range(0, n, chunk):
        sl = [a[..., i : i + chunk] for a in per_elem]
        rem = int(sl[0].shape[-1])
        if rem < chunk:
            pad_len = chunk - rem
            sl = [
                jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad_len)]) for a in sl
            ]
            outs.append(fn(*sl, **static)[..., :rem])
        else:
            outs.append(fn(*sl, **static))
    return jnp.concatenate(outs, axis=-1)


def _bior_inner_products(p, table, party_id: int, J: int, j_depth: int):
    """Computes `([u], [a_ip], [b_ip])` from segment parities `p` and `(2, 2^J)` or `(K, 2, 2^J)` `table`."""
    if table.ndim == 3:
        K = int(table.shape[0])
        c0 = table[:, 0, :]
        c1 = jnp.round(
            (table[:, 1, :] - table[:, 0, :]) / float(1 << j_depth)
        ).astype(DATATYPE)
        W_f64 = jnp.stack([jnp.ones_like(c1), c1, c0], axis=1).astype(
            jnp.float64
        )
        if party_id == 1:
            W_f64 = -W_f64
        p_k = p.reshape(1 << J, K, -1).transpose(1, 0, 2).astype(jnp.float64)
        u_a_b = (
            jnp.matmul(W_f64, p_k)
            .astype(DATATYPE)
            .transpose(1, 0, 2)
            .reshape(3, -1)
        )
        return u_a_b[0], u_a_b[1], u_a_b[2]
    c0 = table[0]
    c1 = jnp.round((table[1] - table[0]) / float(1 << j_depth)).astype(DATATYPE)
    if J <= 5:
        v = p.astype(DATATYPE) if party_id == 0 else -p.astype(DATATYPE)
        u_sh = jnp.sum(v, axis=0)
        a_ip_sh = jnp.sum(v * c1[:, None], axis=0)
        b_ip_sh = jnp.sum(v * c0[:, None], axis=0)
        return u_sh, a_ip_sh, b_ip_sh
    W_f64 = jnp.stack([jnp.ones_like(c1), c1, c0], axis=0).astype(jnp.float64)
    if party_id == 1:
        W_f64 = -W_f64
    u_a_b = jnp.matmul(W_f64, p.astype(jnp.float64)).astype(DATATYPE)
    return u_a_b[0], u_a_b[1], u_a_b[2]


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def _wave_bior_r1_jit(
    x_open: jnp.ndarray,
    r_lo_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    s_dcf: jnp.ndarray,
    cw_dcf: jnp.ndarray,
    v_cw_dcf: jnp.ndarray,
    g_cw_dcf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    x_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
    two_J_mask = jnp.uint64((1 << J) - 1)
    two_j_mask = jnp.uint64((1 << j_depth) - 1)
    x_J = (x_u >> jnp.uint64(j_depth)) & two_J_mask
    x_lo = x_u & two_j_mask
    z_lo = two_j_mask - x_lo

    p = grotto_segment_parities_jit(
        x_J, z_lo, s_dpf, cw_dpf, party_id, J, j_depth
    )
    u_sh, a_ip_sh, b_ip_sh = _bior_inner_products(
        p, table_2d, party_id, J, j_depth
    )

    borrow_sh = dcf_eval_arith_jit(
        z_lo, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, party_id, j_depth
    )
    x_lsb_sh = r_lo_sh + (jnp.int64(1 << j_depth) * borrow_sh)
    if party_id == 0:
        x_lsb_sh = x_lsb_sh - jax.lax.bitcast_convert_type(x_lo, DATATYPE)

    return jnp.stack(
        [
            u_sh + bvr_sh[0],
            a_ip_sh + bvr_sh[1],
            b_ip_sh + bvr_sh[2],
            x_lsb_sh + bvr_sh[3],
        ],
        axis=0,
    )


@_fss_jit(static_argnames=("party_id", "J", "j_depth"))
def _wave_bior_prob_r1_jit(
    x_open: jnp.ndarray,
    x_lsb_sh: jnp.ndarray,
    s_dpf: jnp.ndarray,
    cw_dpf: jnp.ndarray,
    table_2d: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    party_id: int,
    J: int,
    j_depth: int,
):
    x_u = jax.lax.bitcast_convert_type(x_open, jnp.uint64)
    two_J_mask = jnp.uint64((1 << J) - 1)
    x_J = x_u & two_J_mask
    z_lo = jnp.zeros_like(x_u)

    p = grotto_segment_parities_jit(x_J, z_lo, s_dpf, cw_dpf, party_id, J, 0)
    u_sh, a_ip_sh, b_ip_sh = _bior_inner_products(
        p, table_2d, party_id, J, j_depth
    )

    return jnp.stack(
        [
            u_sh + bvr_sh[0],
            a_ip_sh + bvr_sh[1],
            b_ip_sh + bvr_sh[2],
            x_lsb_sh + bvr_sh[3],
        ],
        axis=0,
    )


@functools.partial(jax.jit, static_argnames=("j_depth", "is_rank0", "shift"))
def _wave_bior_r2_jit(
    hat_4: jnp.ndarray,
    bvr_sh: jnp.ndarray,
    j_depth: int,
    is_rank0: bool,
    shift: bool = True,
):
    uu, aa, bb, xx = hat_4[0], hat_4[1], hat_4[2], hat_4[3]
    U_sh, A_sh, B_sh, X_sh = bvr_sh[0], bvr_sh[1], bvr_sh[2], bvr_sh[3]
    AXmB_sh, UX_sh, UA_sh, UAXmB_sh = bvr_sh[4], bvr_sh[5], bvr_sh[6], bvr_sh[7]
    axb = aa * xx + bb
    if is_rank0:
        y_raw = (
            uu * (axb - aa * X_sh - xx * A_sh + AXmB_sh)
            - axb * U_sh
            + aa * UX_sh
            + xx * UA_sh
            - UAXmB_sh
        )
    else:
        y_raw = (
            uu * (-aa * X_sh - xx * A_sh + AXmB_sh)
            - axb * U_sh
            + aa * UX_sh
            + xx * UA_sh
            - UAXmB_sh
        )
    if not shift:
        return y_raw
    return y_raw >> jnp.int64(j_depth)


def _lut_shift_mode():
    mode = str(getattr(cfg.encoder, "lut_shift", "exact"))
    if mode not in ("exact", "local"):
        raise ValueError(
            f"encoder.lut_shift must be 'exact' or 'local', got {mode!r}"
        )
    return mode


def _bior_final_shift(
    hat_4, bvr_sh, j_depth: int, is_rank0: bool, shape, device
):
    """Final `>> j` of the bior LUT output y_raw = u * (a * x_lsb + b), which is at scale 2^(f + j).

    `encoder.lut_shift == "local"` (Wave's `bior.hpp`): each party shifts its own share. That
    is a local (probabilistic) truncation: the result is off by 2^(64 - j) whenever the two
    shares wrap, which happens with probability ~|y_raw| / 2^64 per element (~2^-20 for a
    range-extended inv_sqrt window at x ~ 2^-16, ~2^-26 at x ~ 1, 2^-37 for GeLU), i.e. far
    above a 2^-40 statistical failure bound (audit 2027 numerics #17).

    `encoder.lut_shift == "exact"` (default): the shift is a secure truncation
    (`Array.egk_trunc_pr`, which is [EGK+20] TruncPr, or SIGMA's faithful ARS under
    `trunc_pr: sigma_ars`). It never wraps for |y_raw| < 2^61 (TruncPr: result within 1 ULP;
    ARS: exact floor). Cost: +1 online round and +8 B/elem per bior LUT, plus the TruncPr
    pair (or a j-level DCF for ARS) per element in preprocessing.
    """
    from prix.array import Array
    from prix.array import Ptype

    if _lut_shift_mode() == "local":
        if not ringprobe.ENABLED or int(j_depth) == 0:
            return _wave_bior_r2_jit(hat_4, bvr_sh, j_depth, is_rank0)
        y_raw = _wave_bior_r2_jit(hat_4, bvr_sh, j_depth, is_rank0, shift=False)
        y = y_raw >> jnp.int64(j_depth)  # identical to the in-kernel shift
        ringprobe.record_trunc_outcome(
            ringprobe.trunc_tag("trunc_lut_shift"),
            y_raw,
            y,
            int(j_depth),
            bits=True,
        )
        return y
    y_raw = _wave_bior_r2_jit(hat_4, bvr_sh, j_depth, is_rank0, shift=False)
    y = Array.from_shares(
        y_raw.reshape(shape),
        precision=cfg.encoder.precision_bits,
        device=device,
        ptype=Ptype.arithmetic,
    )
    return y.egk_trunc_pr(62, int(j_depth)).share.reshape(-1)


@_fss_jit(
    static_argnames=("shape", "j_depth", "is_rank0", "lanes", "with_msb"),
    eager_aes=False,
)
def _tfp_sigma_tr_key_jit(
    c_glob,
    c0,
    c1,
    s_glob,
    s0,
    s1,
    shape,
    j_depth: int,
    is_rank0: bool,
    lanes: int = 1,
    with_msb: bool = False,
):
    """Vectorized, JIT-compiled TFP dealer for SIGMA's 1-round faithful Truncate-Reduce
    (Pi^TR_{n,f}, Theorem 4 / Wave Figure 5): generates mask `r_tr`, its high/low shares,
    and a single-path `j_depth`-level arithmetic DCF key for `1{x_hat_lo < r_lo}`.
    """
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    two_j_mask = jnp.uint64((1 << j_depth) - 1)
    glob_raw = _sm64_raw(s_glob, c_glob, (3 + 2 * (lanes - 1), n))
    r_i64 = glob_raw[0]
    r_u = jax.lax.bitcast_convert_type(r_i64, jnp.uint64)
    k0_dcf = seed_from_raw(glob_raw[1], glob_raw[3] if lanes == 2 else None)
    k1_dcf = seed_from_raw(glob_raw[2], glob_raw[4] if lanes == 2 else None)

    r_lo = r_u & two_j_mask
    r_hi_i64 = jax.lax.bitcast_convert_type(
        r_u >> jnp.uint64(j_depth), DATATYPE
    )
    cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
        r_lo, k0_dcf, k1_dcf, j_depth
    )
    s_dcf = k0_dcf if is_rank0 else k1_dcf

    k = 3 if with_msb else 2
    p0 = _sm64_raw(s0, c0, (k, n))
    p1 = _sm64_raw(s1, c1, (k, n))
    diff = p0 - p1
    if is_rank0:
        r_sh = diff[0] + r_i64
        r_hi_sh = diff[1] + r_hi_i64
    else:
        r_sh = diff[0]
        r_hi_sh = diff[1]
    if not with_msb:
        return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf
    msb_r = jax.lax.bitcast_convert_type(r_u >> jnp.uint64(63), DATATYPE)
    msb_sh = diff[2] + msb_r if is_rank0 else diff[2]
    return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh


@_fss_jit(static_argnames=("party_id", "j_depth"))
def _sigma_tr_eval_jit(
    x_hat: jnp.ndarray,
    r_hi_sh: jnp.ndarray,
    s_dcf: jnp.ndarray,
    cw_dcf: jnp.ndarray,
    v_cw_dcf: jnp.ndarray,
    g_cw_dcf: jnp.ndarray,
    party_id: int,
    j_depth: int,
):
    x_hat_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64)
    two_j_mask = jnp.uint64((1 << j_depth) - 1)
    x_hat_lo = x_hat_u & two_j_mask
    x_hat_hi = jax.lax.bitcast_convert_type(
        x_hat_u >> jnp.uint64(j_depth), DATATYPE
    )
    carry_sh = dcf_eval_arith_jit(
        x_hat_lo, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, party_id, j_depth
    )
    if party_id == 0:
        return x_hat_hi - r_hi_sh - carry_sh
    return -r_hi_sh - carry_sh


def sigma_tr_trunc(x, truncation: int):
    """SIGMA's 1-round faithful Truncate-Reduce (Pi^TR_{n,f}, Theorem 4):
    truncates `x` by `truncation` bits using 1 online round (8 B/elem) and a single-path
    `truncation`-level arithmetic DCF evaluation (`truncation` PRG calls). Keys come from the
    active provider (`TFP` simulated dealer or `TTP`); the result is exact modulo 2^(64 - j),
    which is all its consumers (LUT bin indices, `x - 2^j * x_high`) require.
    """
    ringprobe.record("sigma_tr", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    j_depth = int(truncation)
    if j_depth <= 0:
        return x
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if int(x_flat.size) == 0:
        return x
    party_id = comm.get().get_rank()
    r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf = (
        get_default_provider().generate_sigma_tr_key(
            shape, j_depth=j_depth, device=x.device
        )
    )
    x_hat = comm.get().all_reduce(x_flat + r_sh.reshape(-1), op="sum")
    msb_sh = _sigma_tr_eval_jit(
        x_hat,
        r_hi_sh.reshape(-1),
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        party_id,
        j_depth,
    )
    return Array.from_shares(
        msb_sh.reshape(shape),
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


_ARS_GAP_BITS = 62  # inputs must satisfy |x| < 2^62 (SIGMA's "ARS with gap"); TruncPr needs |x| < 2^61


@_fss_jit(static_argnames=("party_id", "f"))
def _sigma_ars_eval_jit(
    x_hat,
    r_hi_sh,
    msb_r_sh,
    s_dcf,
    cw_dcf,
    v_cw_dcf,
    g_cw_dcf,
    party_id: int,
    f: int,
):
    """Faithful arithmetic right shift by `f` of x, from the opened x_hat = (x + 2^62) + r:
      floor((x + 2^62) / 2^f) = (x_hat >> f) - (r >> f) - 1{x_hat_lo < r_lo} + 2^(64-f) * w,
    where the wrap bit w = MSB(r) * (1 - MSB(x_hat)) is linear in the shares of MSB(r) because
    x + 2^62 lies in [0, 2^63) (the input gap). Subtracting 2^(62-f) gives floor(x / 2^f).
    """
    tr = _sigma_tr_eval_jit(
        x_hat, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, party_id, f
    )
    x_hat_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64)
    not_msb = (jnp.uint64(1) - (x_hat_u >> jnp.uint64(63))).astype(DATATYPE)
    out = tr + (jnp.int64(1) << jnp.int64(64 - f)) * msb_r_sh * not_msb
    if party_id == 0:
        out = out - (jnp.int64(1) << jnp.int64(_ARS_GAP_BITS - f))
    return out


def sigma_ars_trunc(x, truncation: int):
    """SIGMA's faithful truncation for fixed-point products (ARS with an input gap): 1 online round
    (8 B/elem), a `truncation`-level arithmetic DCF and shares of (r, r >> f, MSB(r)) per element.
    Exact floor(x / 2^f) for |x| < 2^62, unlike [EGK+20] TruncPr, which is off by one LSB with
    some probability. Selected with `encoder.trunc_pr: "sigma_ars"` (the `sigma` preset).
    """
    ringprobe.record(
        "trunc_egk", x.share
    )  # same correctness bound site as TruncPr for the ring probe
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    f = int(truncation)
    if f <= 0:
        return x
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if int(x_flat.size) == 0:
        return x
    party_id = comm.get().get_rank()
    r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh = (
        get_default_provider().generate_sigma_tr_key(
            shape, j_depth=f, device=x.device, with_msb=True
        )
    )
    shifted = (
        x_flat + jnp.int64(1 << _ARS_GAP_BITS) if party_id == 0 else x_flat
    )
    x_hat = comm.get().all_reduce(shifted + r_sh.reshape(-1), op="sum")
    y = _sigma_ars_eval_jit(
        x_hat,
        r_hi_sh.reshape(-1),
        msb_sh.reshape(-1),
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        party_id,
        f,
    )
    return Array.from_shares(
        y.reshape(shape),
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def wave_haar_lut(x, lut, truncation=0, probabilistic=None):
    r"""2-round Wave Haar LUT evaluation (\Pi^{LUT-Haar}, Figure 10 / `Haar.hpp`):
      - Round 1 (8 B/elem): open `x_open = r - a`, evaluate (J + j)-level Grotto DPF
        segment parities with deterministic truncation by `truncation` bits (or J-level
        DPF if `probabilistic=True` / `lut_indexing == 'wave_prob'`).
      - Round 2 (16 B/elem): Beaver multiplication `[u] * [ip]`.
    Total: 2 rounds, 24 B/elem.
    """
    ringprobe.record("lut_in", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    if probabilistic is None:
        probabilistic = cfg.encoder.lut_indexing == "wave_prob"

    lut_jax = to_jax(lut, device=x.device, dtype=DATATYPE)
    size = int(lut_jax.shape[-1])
    J = int(round(np.log2(size)))
    if (1 << J) != size:
        raise ValueError(
            f"wave_haar_lut requires power-of-2 LUT size, got {size}"
        )
    j_depth = int(truncation)
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if lut_jax.ndim == 2:
        K = int(lut_jax.shape[0])
        if len(shape) == 0 or int(shape[0]) != K:
            raise ValueError(
                f"wave_haar_lut: got {K} tables but input leading dimension {shape[:1]}"
            )
    else:
        lut_jax = lut_jax[None]
        K = 1
    if x_flat.size == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    provider = get_default_provider()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    chunk = _lut_chunk(size)
    n_per = int(x_flat.size) // K

    if probabilistic and j_depth > 0:
        x_flat = x_flat >> jnp.int64(j_depth)
        if is_rank0:
            x_flat = x_flat + jnp.int64(1)
        j_depth = 0

    r_sh, s_dpf, cw_dpf, bvr_sh = provider.generate_wave_key(
        shape, J=J, j_depth=j_depth, mode="haar", device=x.device
    )
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    per_elem = [x_open, s_dpf, cw_dpf, bvr_sh]
    if K == 1:
        hat_both_sh = _map_chunks(
            lambda xo, s, cw, b: _wave_haar_r1_jit(
                xo, s, cw, lut_jax[0], b, party_id, J, j_depth
            ),
            n_per,
            chunk,
            per_elem,
        )
    elif int(x_flat.size) <= chunk:
        hat_both_sh = _wave_haar_r1_jit(
            x_open, s_dpf, cw_dpf, lut_jax, bvr_sh, party_id, J, j_depth
        )
    else:
        outs = []
        for k in range(K):
            sl = [a[..., k * n_per : (k + 1) * n_per] for a in per_elem]
            outs.append(
                _map_chunks(
                    lambda xo, s, cw, b, tbl=lut_jax[k]: _wave_haar_r1_jit(
                        xo, s, cw, tbl, b, party_id, J, j_depth
                    ),
                    n_per,
                    chunk,
                    sl,
                )
            )
        hat_both_sh = jnp.concatenate(outs, axis=-1)
    hat_both = comm.get().all_reduce(hat_both_sh, op="sum")
    y_sh = _wave_haar_r2_jit(hat_both, bvr_sh, is_rank0)
    return Array.from_shares(
        y_sh.reshape(shape),
        precision=cfg.encoder.precision_bits,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def wave_bior_lut(x, luts, truncation, probabilistic=None):
    r"""2-round Wave Biorthogonal (5,3) LUT evaluation (\Pi^{LUT-bior(5,3)}, Figure 6 / `bior.hpp`):
      - Round 1 (8 B/elem): open `x_open = r - a`, evaluate (J + j)-level Grotto DPF
        segment parities for `([u], [a_ip], [b_ip])` and j-level arithmetic DCF for
        exact `[x_lsb]` (or J-level DPF with local probabilistic truncation if
        `probabilistic=True` / `lut_indexing == 'wave_prob'`).
      - Round 2 (32 B/elem): evaluate `[u * (a_ip * x_lsb + b_ip)]` via Wave's
        generalized Beaver 8-tuple (`beaver.cpp` / Appendix G).
    Total: 2 rounds, 40 B/elem (vs. 4 rounds, 40 B/elem in Curl).
    """
    ringprobe.record("lut_in", x.share)
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    if probabilistic is None:
        probabilistic = cfg.encoder.lut_indexing == "wave_prob"

    luts_jax = to_jax(luts, device=x.device, dtype=DATATYPE)
    size = int(luts_jax.shape[-1])
    J = int(round(np.log2(size)))
    if (1 << J) != size:
        raise ValueError(
            f"wave_bior_lut requires power-of-2 LUT size, got {size}"
        )
    j_depth = int(truncation)
    if j_depth <= 0:
        raise ValueError(
            f"wave_bior_lut requires truncation > 0, got {j_depth}"
        )
    shape = x.size()
    x_flat = x.share.reshape(-1)
    if luts_jax.ndim == 3:
        # Per-window tables: `luts` has shape (K, 2, size) and `x` has leading dimension K; every
        # element of window k is looked up in table k. All windows share (J, j) and a single round
        # of communication, while each window evaluates its shared (2, size) table directly.
        K = int(luts_jax.shape[0])
        if len(shape) == 0 or int(shape[0]) != K:
            raise ValueError(
                f"wave_bior_lut: got {K} tables but input leading dimension {shape[:1]}"
            )
    else:
        luts_jax = luts_jax[None]  # (1, 2, size): one shared table
        K = 1
    if x_flat.size == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    provider = get_default_provider()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    chunk = _lut_chunk(size)
    n_per = int(x_flat.size) // K

    def _eval_windows(fn_r1, per_elem):
        if K == 1:
            return _map_chunks(
                lambda *args: fn_r1(*args, luts_jax[0]),
                n_per,
                chunk,
                per_elem,
            )
        if int(x_flat.size) <= chunk:
            return fn_r1(*per_elem, luts_jax)
        outs = []
        for k in range(K):
            sl = [a[..., k * n_per : (k + 1) * n_per] for a in per_elem]
            outs.append(
                _map_chunks(
                    lambda *args, tbl=luts_jax[k]: fn_r1(*args, tbl),
                    n_per,
                    chunk,
                    sl,
                )
            )
        return jnp.concatenate(outs, axis=-1)

    if probabilistic or cfg.encoder.lut_indexing == "sigma":
        if cfg.encoder.lut_indexing == "sigma" and not probabilistic:
            x_high_sh = sigma_tr_trunc(x, j_depth).share.reshape(-1)
            x_lsb_sh = x_flat - (x_high_sh << jnp.int64(j_depth))
        else:
            x_high_sh = x_flat >> jnp.int64(j_depth)
            x_lsb_sh = x_flat & jnp.int64((1 << j_depth) - 1)
            if is_rank0:
                x_high_sh = x_high_sh + jnp.int64(1)
                x_lsb_sh = x_lsb_sh - jnp.int64(1 << j_depth)
        r_sh, s_dpf, cw_dpf, bvr_sh = provider.generate_wave_key(
            shape, J=J, j_depth=0, mode="bior_prob", device=x.device
        )
        x_open = comm.get().all_reduce(r_sh - x_high_sh, op="sum")
        hat_4_sh = _eval_windows(
            lambda xo, xl, s, cw, b, tbl: _wave_bior_prob_r1_jit(
                xo, xl, s, cw, tbl, b, party_id, J, j_depth
            ),
            [x_open, x_lsb_sh, s_dpf, cw_dpf, bvr_sh],
        )
        hat_4 = comm.get().all_reduce(hat_4_sh, op="sum")
        y_sh = _bior_final_shift(
            hat_4, bvr_sh, j_depth, is_rank0, shape, x.device
        )
        return Array.from_shares(
            y_sh.reshape(shape),
            precision=cfg.encoder.precision_bits,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    (
        r_sh,
        r_lo_sh,
        s_dpf,
        cw_dpf,
        s_dcf,
        cw_dcf,
        v_cw_dcf,
        g_cw_dcf,
        bvr_sh,
    ) = provider.generate_wave_key(
        shape, J=J, j_depth=j_depth, mode="bior", device=x.device
    )
    x_open = comm.get().all_reduce(r_sh - x_flat, op="sum")
    hat_4_sh = _eval_windows(
        lambda xo, rl, s, cw, sd, cwd, vd, gd, b, tbl: _wave_bior_r1_jit(
            xo, rl, s, cw, sd, cwd, vd, gd, tbl, b, party_id, J, j_depth
        ),
        [
            x_open,
            r_lo_sh,
            s_dpf,
            cw_dpf,
            s_dcf,
            cw_dcf,
            v_cw_dcf,
            g_cw_dcf,
            bvr_sh,
        ],
    )
    hat_4 = comm.get().all_reduce(hat_4_sh, op="sum")
    y_sh = _bior_final_shift(hat_4, bvr_sh, j_depth, is_rank0, shape, x.device)
    return Array.from_shares(
        y_sh.reshape(shape),
        precision=cfg.encoder.precision_bits,
        device=x.device,
        ptype=Ptype.arithmetic,
    )

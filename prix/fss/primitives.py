#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""FSS tree-PRGs (AES-128-NI, ChaCha) and C/Metal bindings."""

import ctypes
import functools

import jax
import jax.numpy as jnp
import numpy as np

from prix.config import cfg
from prix.runtime.csrc_loader import _require_aes
from prix.runtime.csrc_loader import check_aes_rc
from prix.runtime.csrc_loader import ensure_aes_fss_ffi
from prix.runtime.metal_loader import _require_metal
from prix.runtime.metal_loader import check_metal_rc
from prix.runtime.metal_loader import metal_active
from prix.runtime.metal_loader import metal_min_elems  # noqa: F401

DATATYPE = jnp.int64


# ------------------------------------------------------------------------------
# 128-bit seeds with a ChaCha or AES-NI PRG.
#
# Seeds and correction words carry a leading lane axis of size 2, `(lo, hi)`,
# so a seed is 128 bits as in SIGMA/Grotto/Wave (lambda = 128). The two control
# bits of every level live in bits 0 and 1 of the `lo` lane.
#
# The PRG is one ChaCha block (RFC 8439 round function, 128-bit-key
# "expand 16-byte k" constants) or hardware AES-NI.
# ------------------------------------------------------------------------------
_SEED_MASK = np.uint64(0xFFFFFFFFFFFFFFFC)
_SEED_MASK_U32 = np.uint32(0xFFFFFFFC)
_TAU = (0x61707865, 0x3120646E, 0x79622D36, 0x6B206574)  # "expand 16-byte k"

# ------------------------------------------------------------------------------
# FSS tree-PRG selection (`cfg.mpc.fss_prg`), resolved to one concrete tag:
#   "aes128-ni"  fixed-key AES-128 in Matyas-Meyer-Oseas mode,
#                MMO_K(x) = AES_K(x) ^ x (a correlation-robust hash;
#                `csrc/aes_prng.c`), 128-bit seeds;
#   "chacha<r>"  one ChaCha block with r in {12, 20} rounds, 128-bit seeds;
#   "auto" (default): "aes128-ni" on the CPU backend with AES-NI, else
#   "chacha<fss_prg_rounds>". Explicitly requesting AES when the AES-NI library
#   is unavailable raises (no silent fallback); on a non-CPU backend an
#   explicit AES request runs the C kernels through host callbacks.
# ------------------------------------------------------------------------------
_FSS_PRG_ALIASES = {
    "auto": "auto",
    "aes": "aes128-ni",
    "aes128": "aes128-ni",
    "aes128-ni": "aes128-ni",
    "chacha": "chacha",
    "chacha12": "chacha12",
    "chacha20": "chacha20",
}
_CHACHA_ROUNDS_OK = (12, 20)


def _fss_prg_name() -> str:
    return str(getattr(cfg.mpc, "fss_prg", "auto")).strip().lower()


def _cfg_chacha_rounds() -> int:
    r = int(getattr(cfg.mpc, "fss_prg_rounds", 12))
    if r not in _CHACHA_ROUNDS_OK:
        raise ValueError(
            "cfg.mpc.fss_prg_rounds must be one of "
            f"{_CHACHA_ROUNDS_OK}, got {r}"
        )
    return r


def resolve_fss_prg_tag(raw=None, agreed: bool = True) -> str:
    """Resolves a `cfg.mpc.fss_prg` value to a concrete tag."""
    from prix import random as _rnd
    from prix.runtime import csrc_loader

    name = str(raw).strip().lower() if raw is not None else _fss_prg_name()
    if name not in _FSS_PRG_ALIASES:
        expected = sorted(set(_FSS_PRG_ALIASES.values()))
        raise ValueError(
            f"unknown cfg.mpc.fss_prg {raw!r}; expected one of {expected}"
        )
    name = _FSS_PRG_ALIASES[name]
    if name == "auto":
        if agreed and _rnd._AGREED.get("fss_prg"):
            return _rnd._AGREED["fss_prg"]
        if _rnd._host_aes_preferred() and csrc_loader.aes_available():
            return "aes128-ni"
        return f"chacha{_cfg_chacha_rounds()}"
    if name == "chacha":
        return f"chacha{_cfg_chacha_rounds()}"
    if name == "aes128-ni" and not csrc_loader.aes_available():
        err = csrc_loader._AES_ERROR or "unknown reason"
        raise RuntimeError(
            "cfg.mpc.fss_prg requests AES-128 but the AES-NI library is "
            f"unavailable ({err}); use fss_prg: 'chacha12' or 'auto'"
        )
    return name


def fss_prg_tag() -> str:
    """The concrete FSS tree-PRG tag in effect now."""
    return resolve_fss_prg_tag()


def _use_aes_fss() -> bool:
    return fss_prg_tag() == "aes128-ni"


def _use_metal_fss() -> bool:
    return metal_active() and fss_prg_tag() in ("chacha12", "chacha20")


def _fss_jit(fn=None, *, static_argnames=(), eager_aes: bool = True):
    """`jax.jit` wrapper keyed by resolved `(fss_prg, prng, metal)` tags.

    Changing `cfg.mpc.fss_prg` / `fss_prg_rounds` / `prng` or Metal offload
    always re-traces. With `eager_aes=True`, AES or Metal active and concrete
    (non-traced) arguments, runs `f` directly so native kernels read buffers
    without `pure_callback` copies. Use it only for evaluation kernels whose
    body is dominated by one native call: kernels that also do a lot of XLA
    work (the dealer key generators) must keep `eager_aes=False`, otherwise
    every jnp op of their body is dispatched one by one.
    """
    import threading
    import types

    from prix.random import prng_tag
    from prix.runtime.jit import _has_tracer
    from prix.runtime.jit import _locked_jit_call
    from prix.runtime.jit import _static_spec

    def deco(f):
        cache = {}
        seen = {}
        cache_lock = threading.Lock()
        static_spec = _static_spec(f, static_argnames)

        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            if eager_aes and _use_aes_fss() and not _has_tracer(args, kwargs):
                return f(*args, **kwargs)
            tag = (fss_prg_tag(), prng_tag(), metal_active())
            with cache_lock:
                jf = cache.get(tag)
                if jf is None:
                    m_sfx = "_mtl" if tag[2] else ""
                    name = f"{f.__name__}_{tag[0]}_{tag[1]}{m_sfx}".replace(
                        "-", "_"
                    )
                    f_copy = types.FunctionType(
                        f.__code__,
                        f.__globals__,
                        name,
                        f.__defaults__,
                        f.__closure__,
                    )
                    jf = jax.jit(f_copy, static_argnames=static_argnames)
                    cache[tag] = jf
                    seen[tag] = {
                        "seen": set(),
                        "last_csz": 0,
                        "lock": threading.Lock(),
                    }
                state = seen[tag]
            return _locked_jit_call(jf, state, static_spec, args, kwargs)

        wrapper._cache = cache
        return wrapper

    return deco(fn) if fn is not None else deco


def fss_prg_lanes():
    """Returns 2 for 128-bit seeds (ChaCha/AES-128)."""
    return 2


def _chacha_rounds():
    tag = fss_prg_tag()
    if tag.startswith("chacha"):
        return int(tag[len("chacha") :])
    return _cfg_chacha_rounds()


def _rotl32(x, n):
    return (x << jnp.uint32(n)) | (x >> jnp.uint32(32 - n))


def _chacha_core(init, rounds: int, *, looped: bool = False):
    """ChaCha block function (RFC 8439 Sec. 2.3) on 16 uint32 state words.

    When `looped=True`, iterates double-rounds through `jax.lax.fori_loop` so
    XLA:CPU cannot strip `optimization_barrier` and clone the cipher into
    every output-word fusion.
    """

    def _double_round(state):
        x = list(state)

        def qr(a, b, c, d):
            x[a] = x[a] + x[b]
            x[d] = _rotl32(x[d] ^ x[a], 16)
            x[c] = x[c] + x[d]
            x[b] = _rotl32(x[b] ^ x[c], 12)
            x[a] = x[a] + x[b]
            x[d] = _rotl32(x[d] ^ x[a], 8)
            x[c] = x[c] + x[d]
            x[b] = _rotl32(x[b] ^ x[c], 7)

        qr(0, 4, 8, 12)
        qr(1, 5, 9, 13)
        qr(2, 6, 10, 14)
        qr(3, 7, 11, 15)
        qr(0, 5, 10, 15)
        qr(1, 6, 11, 12)
        qr(2, 7, 8, 13)
        qr(3, 4, 9, 14)
        return x

    if looped:
        x = jax.lax.fori_loop(
            0,
            rounds // 2,
            lambda _, st: tuple(_double_round(st)),
            tuple(init),
        )
    else:
        x = list(init)
        for _ in range(rounds // 2):
            x = _double_round(x)
    return [xi + ii for xi, ii in zip(x, init, strict=True)]


def _chacha_block_u32(
    k0,
    k1,
    k2,
    k3,
    nonce: int,
    rounds: int,
    *,
    barrier: bool = False,
    word_slice: slice | None = None,
):
    """Evaluates one ChaCha block keyed by 4 `uint32` words `(k0..k3)`."""
    k0m = k0 & jnp.uint32(_SEED_MASK_U32)
    k = [k0m, k1, k2, k3]
    z = jnp.zeros_like(k0m)
    init = (
        [z + jnp.uint32(c) for c in _TAU]
        + k
        + k
        + [z, z + jnp.asarray(nonce, dtype=jnp.uint32), z, z]
    )
    looped = barrier and jax.default_backend() == "cpu"
    w = _chacha_core(init, rounds, looped=looped)
    if word_slice is not None:
        w = w[word_slice]
    if barrier and not looped:
        w = jax.lax.optimization_barrier(w)
    return w


def _chacha_block_split(
    lo,
    hi,
    nonce: int,
    rounds: int,
    *,
    barrier: bool = False,
    word_slice: slice | None = None,
):
    """Evaluates one ChaCha block keyed by split 128-bit seeds `(lo, hi)`."""
    lo_u = jnp.asarray(lo, dtype=jnp.uint64)
    hi_u = jnp.asarray(hi, dtype=jnp.uint64)
    return _chacha_block_u32(
        lo_u.astype(jnp.uint32),
        (lo_u >> jnp.uint64(32)).astype(jnp.uint32),
        hi_u.astype(jnp.uint32),
        (hi_u >> jnp.uint64(32)).astype(jnp.uint32),
        nonce,
        rounds,
        barrier=barrier,
        word_slice=word_slice,
    )


def _chacha_block(
    seed,
    nonce: int,
    rounds: int,
    *,
    barrier: bool = False,
    word_slice: slice | None = None,
):
    """Evaluates one ChaCha block keyed by 128-bit seeds `seed`.

    Returns the 16 output words (or `word_slice` thereof) as uint32 arrays of
    shape `seed.shape[1:]`. When `barrier=True`, prevents XLA from cloning the
    cipher into each consumer fusion: on CPU this uses a `fori_loop` over
    double-rounds (since XLA:CPU strips `optimization_barrier` before
    elementwise fusion); on GPU/TPU it uses `jax.lax.optimization_barrier`.
    """
    return _chacha_block_split(
        seed[0],
        seed[1],
        nonce,
        rounds,
        barrier=barrier,
        word_slice=word_slice,
    )


def _u64(w_lo, w_hi):
    return w_lo.astype(jnp.uint64) | (w_hi.astype(jnp.uint64) << jnp.uint64(32))


def _u64_to_u32_pair(a):
    """Splits a uint64/int64 array into `(lo32, hi32)` uint32 arrays."""
    a_u = jax.lax.bitcast_convert_type(jnp.asarray(a), jnp.uint64)
    return a_u.astype(jnp.uint32), (a_u >> jnp.uint64(32)).astype(jnp.uint32)


def _bit_at_u32(x_lo32, x_hi32, shift):
    """Extracts bit `shift` (in `[0, 63]`) from `(lo32, hi32)` as uint32."""
    if isinstance(shift, int):
        if shift < 32:
            if shift == 0:
                return x_lo32 & jnp.uint32(1)
            return (x_lo32 >> jnp.uint32(shift)) & jnp.uint32(1)
        sh = shift - 32
        if sh == 0:
            return x_hi32 & jnp.uint32(1)
        return (x_hi32 >> jnp.uint32(sh)) & jnp.uint32(1)
    sh = jnp.asarray(shift, dtype=jnp.uint32)
    word = jnp.where(sh >= jnp.uint32(32), x_hi32, x_lo32)
    return (word >> (sh & jnp.uint32(31))) & jnp.uint32(1)


def _lane_select(lo, hi):
    """Builds a (2, ...) lane array from `lo`, `hi` with a select."""
    lane = jax.lax.broadcasted_iota(jnp.int32, (2,) + lo.shape, 0)
    return jnp.where(lane == 0, lo[None], hi[None])


def _is_lane0(a):
    return jax.lax.broadcasted_iota(jnp.int32, a.shape, 0) == 0


def _chacha_prg4(seed, barrier: bool = False):
    """Returns `(sL, tL, vL, sR, tR, vR)` from one ChaCha block."""
    w = _chacha_block(
        seed, 0x50524734, _chacha_rounds(), barrier=barrier
    )  # nonce "PRG4"
    sL = _lane_select(_u64(w[0], w[1]) & _SEED_MASK, _u64(w[2], w[3]))
    sR = _lane_select(_u64(w[4], w[5]) & _SEED_MASK, _u64(w[6], w[7]))
    tL = (w[8] & jnp.uint32(1)).astype(jnp.uint64)
    tR = (w[9] & jnp.uint32(1)).astype(jnp.uint64)
    vL = jax.lax.bitcast_convert_type(_u64(w[10], w[11]), DATATYPE)
    vR = jax.lax.bitcast_convert_type(_u64(w[12], w[13]), DATATYPE)
    return sL, tL, vL, sR, tR, vR


def _lanes(seed, ref) -> bool:
    """Returns True if `seed` carries the leading lane axis vs `ref`."""
    return seed.ndim == ref.ndim + 1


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


def _aes_out(out, ref):
    sh = getattr(ref, "sharding", None)
    if sh is not None and len(jax.local_devices()) > 1:
        if isinstance(sh, jax.sharding.NamedSharding):
            sh = jax.sharding.NamedSharding(
                sh.mesh, jax.sharding.PartitionSpec()
            )
        if isinstance(out, tuple):
            return tuple(jax.device_put(r, sh) for r in out)
        return jax.device_put(out, sh)
    if isinstance(out, tuple):
        return tuple(jnp.asarray(r) for r in out)
    return jnp.asarray(out)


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
        return _aes_out(_cb(seed), seed)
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
        return _aes_out(_cb(seed), seed)
    sh_s = jax.ShapeDtypeStruct((2,) + rest, jnp.uint64)
    sh_t = jax.ShapeDtypeStruct(rest, jnp.uint64)
    sh_v = jax.ShapeDtypeStruct(rest, DATATYPE)
    return jax.pure_callback(
        _cb,
        (sh_s, sh_t, sh_v, sh_s, sh_t, sh_v),
        seed,
        vmap_method="sequential",
    )


def _aes128_dpf_gen_jax(
    alpha, k0_0, k1_0, nbits: int, early_term: bool = False
):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    cw_levels = (nbits - 6) if (early_term and nbits >= 8) else nbits

    def _cb(a_np, k0_np, k1_np):
        lib = _require_aes()
        a = _c_u64(a_np, (n,))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((cw_levels, 2, n), dtype=np.uint64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        if early_term and nbits >= 8:
            check_aes_rc(
                lib.prix_aes128_dpf_gen_et(
                    a.ctypes.data_as(u64_p),
                    k0.ctypes.data_as(u64_p),
                    k1.ctypes.data_as(u64_p),
                    cw.ctypes.data_as(u64_p),
                    ctypes.c_size_t(n),
                    ctypes.c_int(nbits),
                ),
                "prix_aes128_dpf_gen_et",
            )
        else:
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
        return cw.reshape((cw_levels, 2) + rest)

    if not isinstance(alpha, jax.core.Tracer):
        return _aes_out(_cb(alpha, k0_0, k1_0), alpha)
    sh_cw = jax.ShapeDtypeStruct((cw_levels, 2) + rest, jnp.uint64)
    return jax.pure_callback(
        _cb, sh_cw, alpha, k0_0, k1_0, vmap_method="sequential"
    )


def _aes128_dpf_eval_lt_jax(
    x,
    s_init,
    cw_all,
    party_id: int,
    nbits: int,
    early_term: bool = False,
    shared_prefix: bool = False,
):
    orig_shape = x.shape
    cw_levels = (nbits - 6) if (early_term and nbits >= 8) else nbits
    if (
        x.ndim == 2
        and s_init.ndim == 3
        and s_init.shape[1] == 1
        and s_init.shape[2] == x.shape[1]
        and cw_all.ndim == 4
        and cw_all.shape[2] == 1
        and cw_all.shape[3] == x.shape[1]
    ):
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
        target_cw = (cw_levels, 2) + orig_shape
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
            if cw_b.shape == (cw_levels, 2, n_elems)
            else cw_b.reshape(cw_levels, 2, n_elems)
        )

    def _cb(x_np, s_np, cw_np, pid_np):
        lib = _require_aes()
        pid_i = int(np.asarray(pid_np).item())
        xc = _c_u64(x_np)
        sc = _c_u64(s_np)
        cwc = _c_u64(cw_np)
        out = np.empty((m_queries, n_elems), dtype=np.uint64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        if early_term and nbits >= 8:
            check_aes_rc(
                lib.prix_aes128_dpf_eval_lt_et(
                    xc.ctypes.data_as(u64_p),
                    sc.ctypes.data_as(u64_p),
                    cwc.ctypes.data_as(u64_p),
                    out.ctypes.data_as(u64_p),
                    ctypes.c_size_t(m_queries),
                    ctypes.c_size_t(n_elems),
                    ctypes.c_int(pid_i),
                    ctypes.c_int(nbits),
                ),
                "prix_aes128_dpf_eval_lt_et",
            )
        else:
            name = (
                "prix_aes128_dpf_eval_lt_shared"
                if shared_prefix and m_queries > 1
                else "prix_aes128_dpf_eval_lt"
            )
            check_aes_rc(
                getattr(lib, name)(
                    xc.ctypes.data_as(u64_p),
                    sc.ctypes.data_as(u64_p),
                    cwc.ctypes.data_as(u64_p),
                    out.ctypes.data_as(u64_p),
                    ctypes.c_size_t(m_queries),
                    ctypes.c_size_t(n_elems),
                    ctypes.c_int(pid_i),
                    ctypes.c_int(nbits),
                ),
                name,
            )
        return out.reshape(orig_shape)

    if not any(
        isinstance(v, jax.core.Tracer) for v in (x, s_init, cw_all, party_id)
    ):
        return _aes_out(_cb(x_in, s_in, cw_in, party_id), x)
    sh_out = jax.ShapeDtypeStruct(orig_shape, jnp.uint64)
    return jax.pure_callback(
        _cb,
        sh_out,
        x_in,
        s_in,
        cw_in,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _aes128_dcf_gen_arith_jax(alpha, k0_0, k1_0, nbits: int):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    nbits_i = int(nbits)
    cw_lvls = max(0, nbits_i - 3)
    n_leaves = 8
    if n == 0:
        return (
            jnp.zeros((cw_lvls, 2) + rest, dtype=jnp.uint64),
            jnp.zeros((cw_lvls,) + rest, dtype=DATATYPE),
            jnp.zeros((n_leaves,) + rest, dtype=DATATYPE),
        )

    def _cb(a_np, k0_np, k1_np):
        lib = _require_aes()
        a = _c_u64(a_np, (n,))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((cw_lvls, 2, n), dtype=np.uint64)
        vcw = np.empty((cw_lvls, n), dtype=np.int64)
        gcw = np.empty((n_leaves, n), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_aes_rc(
            lib.prix_aes128_dcf_gen_arith(
                a.ctypes.data_as(u64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p) if cw_lvls > 0 else None,
                vcw.ctypes.data_as(i64_p) if cw_lvls > 0 else None,
                gcw.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits_i),
            ),
            "prix_aes128_dcf_gen_arith",
        )
        return (
            cw.reshape((cw_lvls, 2) + rest),
            vcw.reshape((cw_lvls,) + rest),
            gcw.reshape((n_leaves,) + rest),
        )

    if not isinstance(alpha, jax.core.Tracer):
        return _aes_out(_cb(alpha, k0_0, k1_0), alpha)
    if jax.default_backend() == "cpu" and ensure_aes_fss_ffi():
        cw_f, vcw_f, gcw_f = jax.ffi.ffi_call(
            "prix_aes128_dcf_gen_arith",
            (
                jax.ShapeDtypeStruct((cw_lvls, 2, n), jnp.uint64),
                jax.ShapeDtypeStruct((cw_lvls, n), DATATYPE),
                jax.ShapeDtypeStruct((n_leaves, n), DATATYPE),
            ),
            vmap_method="sequential",
        )(
            jnp.reshape(alpha, (n,)).astype(jnp.uint64),
            jnp.reshape(k0_0, (2, n)).astype(jnp.uint64),
            jnp.reshape(k1_0, (2, n)).astype(jnp.uint64),
            jnp.int64(nbits_i),
        )
        return (
            cw_f.reshape((cw_lvls, 2) + rest),
            vcw_f.reshape((cw_lvls,) + rest),
            gcw_f.reshape((n_leaves,) + rest),
        )
    sh_cw = jax.ShapeDtypeStruct((cw_lvls, 2) + rest, jnp.uint64)
    sh_vcw = jax.ShapeDtypeStruct((cw_lvls,) + rest, DATATYPE)
    sh_gcw = jax.ShapeDtypeStruct((n_leaves,) + rest, DATATYPE)
    return jax.pure_callback(
        _cb,
        (sh_cw, sh_vcw, sh_gcw),
        alpha,
        k0_0,
        k1_0,
        vmap_method="sequential",
    )


def _aes128_dcf_eval_arith_common(
    x,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    party_id,
    nbits: int,
    *,
    r_hi=None,
    msb_r=None,
    trunc_mode: int = 0,
):
    rest = x.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    nbits_i = int(nbits)
    cw_lvls = max(0, nbits_i - 3)
    n_leaves = 8
    if n == 0:
        return jnp.zeros(rest, dtype=DATATYPE)

    def _cb(*cb_args):
        if trunc_mode == 0:
            x_np, s_np, cw_np, vcw_np, gcw_np, pid_np = cb_args
        elif trunc_mode == 1:
            x_np, rhi_np, s_np, cw_np, vcw_np, gcw_np, pid_np = cb_args
        else:
            x_np, rhi_np, msb_np, s_np, cw_np, vcw_np, gcw_np, pid_np = cb_args
        lib = _require_aes()
        pid_i = int(np.asarray(pid_np).item())
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (cw_lvls, 2, n))
        vcwc = _c_i64(vcw_np, (cw_lvls, n))
        gcwc = _c_i64(gcw_np, (n_leaves, n))
        out = np.empty((n,), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        cw_p = cwc.ctypes.data_as(u64_p) if cw_lvls > 0 else None
        vcw_p = vcwc.ctypes.data_as(i64_p) if cw_lvls > 0 else None
        if trunc_mode == 0:
            xc = _c_u64(x_np, (n,))
            check_aes_rc(
                lib.prix_aes128_dcf_eval_arith(
                    xc.ctypes.data_as(u64_p),
                    sc.ctypes.data_as(u64_p),
                    cw_p,
                    vcw_p,
                    gcwc.ctypes.data_as(i64_p),
                    out.ctypes.data_as(i64_p),
                    ctypes.c_size_t(n),
                    ctypes.c_int(pid_i),
                    ctypes.c_int(nbits_i),
                ),
                "prix_aes128_dcf_eval_arith",
            )
        elif trunc_mode == 1:
            xhc = _c_i64(x_np, (n,))
            rhc = _c_i64(rhi_np, (n,))
            check_aes_rc(
                lib.prix_aes128_sigma_tr_eval(
                    xhc.ctypes.data_as(i64_p),
                    rhc.ctypes.data_as(i64_p),
                    sc.ctypes.data_as(u64_p),
                    cw_p,
                    vcw_p,
                    gcwc.ctypes.data_as(i64_p),
                    out.ctypes.data_as(i64_p),
                    ctypes.c_size_t(n),
                    ctypes.c_int(pid_i),
                    ctypes.c_int(nbits_i),
                ),
                "prix_aes128_sigma_tr_eval",
            )
        else:
            xhc = _c_i64(x_np, (n,))
            rhc = _c_i64(rhi_np, (n,))
            msbc = _c_i64(msb_np, (n,))
            check_aes_rc(
                lib.prix_aes128_sigma_ars_eval(
                    xhc.ctypes.data_as(i64_p),
                    rhc.ctypes.data_as(i64_p),
                    msbc.ctypes.data_as(i64_p),
                    sc.ctypes.data_as(u64_p),
                    cw_p,
                    vcw_p,
                    gcwc.ctypes.data_as(i64_p),
                    out.ctypes.data_as(i64_p),
                    ctypes.c_size_t(n),
                    ctypes.c_int(pid_i),
                    ctypes.c_int(nbits_i),
                ),
                "prix_aes128_sigma_ars_eval",
            )
        return out.reshape(rest)

    extra = ()
    if trunc_mode == 1:
        extra = (r_hi,)
    elif trunc_mode == 2:
        extra = (r_hi, msb_r)
    inputs = (x, *extra, s_init, cw_all, v_cw_all, g_cw, party_id)
    if not any(isinstance(v, jax.core.Tracer) for v in inputs):
        out_arr = _cb(x, *extra, s_init, cw_all, v_cw_all, g_cw, party_id)
        return _aes_out(out_arr, x)
    if jax.default_backend() == "cpu" and ensure_aes_fss_ffi():
        target = (
            "prix_aes128_dcf_eval_arith",
            "prix_aes128_sigma_tr_eval",
            "prix_aes128_sigma_ars_eval",
        )[trunc_mode]
        x_arg = (
            jnp.reshape(x, (n,)).astype(jnp.uint64)
            if trunc_mode == 0
            else jnp.reshape(jax.lax.bitcast_convert_type(x, DATATYPE), (n,))
        )
        extra_args = tuple(jnp.reshape(v, (n,)).astype(DATATYPE) for v in extra)
        out_f = jax.ffi.ffi_call(
            target,
            jax.ShapeDtypeStruct((n,), DATATYPE),
            vmap_method="sequential",
        )(
            x_arg,
            *extra_args,
            jnp.reshape(s_init, (2, n)).astype(jnp.uint64),
            jnp.reshape(cw_all, (cw_lvls, 2, n)).astype(jnp.uint64),
            jnp.reshape(v_cw_all, (cw_lvls, n)).astype(DATATYPE),
            jnp.reshape(g_cw, (n_leaves, n)).astype(DATATYPE),
            jnp.asarray(party_id, dtype=jnp.int64),
            jnp.int64(nbits_i),
        )
        return out_f.reshape(rest)
    sh_out = jax.ShapeDtypeStruct(rest, DATATYPE)
    return jax.pure_callback(
        _cb,
        sh_out,
        x,
        *extra,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _aes128_dcf_eval_arith_jax(
    x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits: int
):
    return _aes128_dcf_eval_arith_common(
        x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits, trunc_mode=0
    )


def _aes128_sigma_tr_eval_jax(
    x_hat, r_hi_sh, s_init, cw_all, v_cw_all, g_cw, party_id, j_depth: int
):
    return _aes128_dcf_eval_arith_common(
        x_hat,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        party_id,
        j_depth,
        r_hi=r_hi_sh,
        trunc_mode=1,
    )


def _aes128_sigma_ars_eval_jax(
    x_hat,
    r_hi_sh,
    msb_r_sh,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    party_id,
    f: int,
):
    return _aes128_dcf_eval_arith_common(
        x_hat,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        party_id,
        f,
        r_hi=r_hi_sh,
        msb_r=msb_r_sh,
        trunc_mode=2,
    )


def _aes128_vdcf_gen_jax(
    alpha, beta, k0_0, k1_0, nbits: int, leaf_bits: int | None = None
):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    p = int(beta.shape[-1])
    lb = (2 if int(nbits) >= 2 else 1) if leaf_bits is None else int(leaf_bits)
    cw_lvls = int(nbits) - lb
    n_leaves = 1 << lb

    def _cb(a_np, b_np, k0_np, k1_np):
        lib = _require_aes()
        a = _c_u64(a_np, (n,))
        b = _c_i64(b_np, (n, p))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((cw_lvls, 2, n), dtype=np.uint64)
        vcw = np.empty((cw_lvls, n, p), dtype=np.int64)
        gcw = np.empty((n, n_leaves, p), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_aes_rc(
            lib.prix_aes128_vdcf_gen(
                a.ctypes.data_as(u64_p),
                b.ctypes.data_as(i64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p) if cw_lvls > 0 else None,
                vcw.ctypes.data_as(i64_p) if cw_lvls > 0 else None,
                gcw.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits),
                ctypes.c_int(p),
                ctypes.c_int(lb),
            ),
            "prix_aes128_vdcf_gen",
        )
        return (
            cw.reshape((cw_lvls, 2) + rest),
            vcw.reshape((cw_lvls,) + rest + (p,)),
            gcw.reshape(rest + (n_leaves, p)),
        )

    if not isinstance(alpha, jax.core.Tracer):
        return _aes_out(_cb(alpha, beta, k0_0, k1_0), alpha)
    sh_cw = jax.ShapeDtypeStruct((cw_lvls, 2) + rest, jnp.uint64)
    sh_vcw = jax.ShapeDtypeStruct((cw_lvls,) + rest + (p,), DATATYPE)
    sh_gcw = jax.ShapeDtypeStruct(rest + (n_leaves, p), DATATYPE)
    return jax.pure_callback(
        _cb,
        (sh_cw, sh_vcw, sh_gcw),
        alpha,
        beta,
        k0_0,
        k1_0,
        vmap_method="sequential",
    )


def _aes128_vdcf_eval_jax(
    x, s_init, cw_all, v_cw_all, g_cw, party_id: int, nbits: int
):
    p = int(g_cw.shape[-1])
    n_leaves = int(g_cw.shape[1])
    leaf_bits = n_leaves.bit_length() - 1
    cw_lvls = int(nbits) - leaf_bits
    if x.ndim == 2:
        m_queries, n_elems = int(x.shape[0]), int(x.shape[1])
        is_2d = True
    else:
        n_elems = int(g_cw.shape[0])
        m_queries = int(x.shape[0]) // n_elems if n_elems > 0 else 0
        is_2d = False

    if m_queries == 0 or n_elems == 0:
        out_shape = x.shape + (p,)
        return jnp.zeros(out_shape, dtype=DATATYPE)

    def _cb(x_np, s_np, cw_np, vcw_np, g_np, pid_np):
        lib = _require_aes()
        pid_i = int(np.asarray(pid_np).item())
        xc = _c_u64(x_np, (m_queries, n_elems))
        sc = _c_u64(s_np, (2, n_elems))
        cwc = _c_u64(cw_np, (cw_lvls, 2, n_elems))
        vcwc = _c_i64(vcw_np, (cw_lvls, n_elems, p))
        gc = _c_i64(g_np, (n_elems, n_leaves, p))
        out = np.empty((m_queries, n_elems, p), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_aes_rc(
            lib.prix_aes128_vdcf_eval(
                xc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p) if cw_lvls > 0 else None,
                vcwc.ctypes.data_as(i64_p) if cw_lvls > 0 else None,
                gc.ctypes.data_as(i64_p),
                out.ctypes.data_as(i64_p),
                ctypes.c_size_t(m_queries),
                ctypes.c_size_t(n_elems),
                ctypes.c_int(p),
                ctypes.c_int(pid_i),
                ctypes.c_int(nbits),
                ctypes.c_int(leaf_bits),
            ),
            "prix_aes128_vdcf_eval",
        )
        if is_2d:
            return out
        return out.reshape((m_queries * n_elems, p))

    if not any(
        isinstance(v, jax.core.Tracer)
        for v in (x, s_init, cw_all, v_cw_all, g_cw, party_id)
    ):
        return _aes_out(_cb(x, s_init, cw_all, v_cw_all, g_cw, party_id), x)
    sh_out = jax.ShapeDtypeStruct(x.shape + (p,), DATATYPE)
    return jax.pure_callback(
        _cb,
        sh_out,
        x,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _aes128_spline_eval_jax(
    x_hat,
    rho_sh,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    starts,
    W,
    W_lo,
    W_hi,
    a_last,
    party_id: int,
    nbits: int,
    index_shift: int,
    poly_shift: int = 0,
    poly_nbits: int = 64,
):
    n_elems = int(x_hat.shape[0])
    m_starts = int(starts.shape[0])
    p = int(rho_sh.shape[-1])
    n_leaves = int(g_cw.shape[1])
    leaf_bits = n_leaves.bit_length() - 1
    cw_lvls = int(nbits) - leaf_bits

    if n_elems == 0:
        return jnp.zeros_like(x_hat)

    def _cb(
        xh_np,
        rho_np,
        s_np,
        cw_np,
        vcw_np,
        g_np,
        st_np,
        w_np,
        wlo_np,
        whi_np,
        al_np,
        pid_np,
    ):
        lib = _require_aes()
        pid_i = int(np.asarray(pid_np).item())
        xh = _c_i64(xh_np, (n_elems,))
        rho = _c_i64(rho_np, (n_elems, p))
        s = _c_u64(s_np, (2, n_elems))
        cw = _c_u64(cw_np, (cw_lvls, 2, n_elems))
        vcw = _c_i64(vcw_np, (cw_lvls, n_elems, p))
        gc = _c_i64(g_np, (n_elems, n_leaves, p))
        st = _c_u64(st_np, (m_starts,))
        w = _c_i64(w_np, (m_starts, p, p))
        w_lo = _c_i64(wlo_np, (m_starts, p, p))
        w_hi = _c_i64(whi_np, (m_starts, p, p))
        al = _c_i64(al_np, (p, p))
        out_y = np.empty((n_elems,), dtype=np.int64)

        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_aes_rc(
            lib.prix_aes128_spline_eval(
                xh.ctypes.data_as(i64_p),
                rho.ctypes.data_as(i64_p),
                s.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p) if cw_lvls > 0 else None,
                vcw.ctypes.data_as(i64_p) if cw_lvls > 0 else None,
                gc.ctypes.data_as(i64_p),
                st.ctypes.data_as(u64_p),
                w.ctypes.data_as(i64_p),
                w_lo.ctypes.data_as(i64_p),
                w_hi.ctypes.data_as(i64_p),
                al.ctypes.data_as(i64_p),
                out_y.ctypes.data_as(i64_p),
                ctypes.c_size_t(m_starts),
                ctypes.c_size_t(n_elems),
                ctypes.c_int(p),
                ctypes.c_int(pid_i),
                ctypes.c_int(nbits),
                ctypes.c_int(leaf_bits),
                ctypes.c_int(index_shift),
                ctypes.c_int(poly_shift),
                ctypes.c_int(poly_nbits),
            ),
            "prix_aes128_spline_eval",
        )
        return out_y

    if not any(
        isinstance(v, jax.core.Tracer)
        for v in (
            x_hat,
            rho_sh,
            s_init,
            cw_all,
            v_cw_all,
            g_cw,
            starts,
            W,
            W_lo,
            W_hi,
            a_last,
            party_id,
        )
    ):
        return _aes_out(
            _cb(
                x_hat,
                rho_sh,
                s_init,
                cw_all,
                v_cw_all,
                g_cw,
                starts,
                W,
                W_lo,
                W_hi,
                a_last,
                party_id,
            ),
            x_hat,
        )
    sh_out = jax.ShapeDtypeStruct((n_elems,), DATATYPE)
    return jax.pure_callback(
        _cb,
        sh_out,
        x_hat,
        rho_sh,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        starts,
        W,
        W_lo,
        W_hi,
        a_last,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _aes128_grotto_parities_jax(
    x_J, z_lo, s_init, cw_all, party_id: int, J: int, j_depth: int
):
    n = int(x_J.size)
    two_J = 1 << J
    use_bool = J > 5
    out_dtype = jnp.bool_ if use_bool else jnp.uint64

    def _cb(xj_np, zlo_np, s_np, cw_np, pid_np):
        lib = _require_aes()
        pid_i = int(np.asarray(pid_np).item())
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
                ctypes.c_int(pid_i),
                ctypes.c_int(J),
                ctypes.c_int(j_depth),
                ctypes.c_int(1 if use_bool else 0),
            ),
            "prix_aes128_grotto_parities",
        )
        return out

    if not any(
        isinstance(v, jax.core.Tracer)
        for v in (x_J, z_lo, s_init, cw_all, party_id)
    ):
        return _aes_out(_cb(x_J, z_lo, s_init, cw_all, party_id), x_J)
    sh_out = jax.ShapeDtypeStruct((two_J, n), out_dtype)
    return jax.pure_callback(
        _cb,
        sh_out,
        x_J,
        z_lo,
        s_init,
        cw_all,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _aes128_grotto_window_parities_jax(
    e_val, s_init, cw_all, party_id: int, nbits: int, J: int, j_depth: int
):
    n = int(e_val.shape[0])
    two_J = 1 << J
    use_bool = J > 5
    out_dtype = jnp.bool_ if use_bool else jnp.uint64

    def _cb(e_np, s_np, cw_np, pid_np):
        lib = _require_aes()
        pid_i = int(np.asarray(pid_np).item())
        ec = _c_u64(e_np, (n,))
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (nbits, 2, n))
        out = np.empty((two_J, n), dtype=(np.bool_ if use_bool else np.uint64))
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        check_aes_rc(
            lib.prix_aes128_grotto_window_parities(
                ec.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_size_t(n),
                ctypes.c_int(pid_i),
                ctypes.c_int(nbits),
                ctypes.c_int(J),
                ctypes.c_int(j_depth),
                ctypes.c_int(1 if use_bool else 0),
            ),
            "prix_aes128_grotto_window_parities",
        )
        return out

    if not any(
        isinstance(v, jax.core.Tracer)
        for v in (e_val, s_init, cw_all, party_id)
    ):
        return _aes_out(_cb(e_val, s_init, cw_all, party_id), e_val)
    sh_out = jax.ShapeDtypeStruct((two_J, n), out_dtype)
    return jax.pure_callback(
        _cb,
        sh_out,
        e_val,
        s_init,
        cw_all,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _aes128_dpf_one_hot_gen_jax(alpha, k0_0, k1_0, nbits: int):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1

    def _cb(a_np, k0_np, k1_np):
        lib = _require_aes()
        a = _c_u64(a_np, (n,))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((nbits, 2, n), dtype=np.uint64)
        gcw = np.empty((n,), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_aes_rc(
            lib.prix_aes128_dpf_one_hot_gen(
                a.ctypes.data_as(u64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p),
                gcw.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits),
            ),
            "prix_aes128_dpf_one_hot_gen",
        )
        return (
            cw.reshape((nbits, 2) + rest),
            gcw.reshape(rest),
        )

    if not any(isinstance(v, jax.core.Tracer) for v in (alpha, k0_0, k1_0)):
        return _aes_out(_cb(alpha, k0_0, k1_0), alpha)
    sh_cw = jax.ShapeDtypeStruct((nbits, 2) + rest, jnp.uint64)
    sh_gcw = jax.ShapeDtypeStruct(rest, DATATYPE)
    return jax.pure_callback(
        _cb,
        (sh_cw, sh_gcw),
        alpha,
        k0_0,
        k1_0,
        vmap_method="sequential",
    )


def _aes128_dpf_one_hot_eval_jax(
    x_J, s_init, cw_all, g_cw, party_id: int, J: int, vocab_size: int
):
    n = int(x_J.size)
    v = int(vocab_size)

    def _cb(xj_np, s_np, cw_np, gcw_np, pid_np):
        lib = _require_aes()
        pid_i = int(np.asarray(pid_np).item())
        xjc = _c_u64(xj_np, (n,))
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (J, 2, n))
        gcwc = _c_i64(gcw_np, (n,))
        out = np.empty((n, v), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_aes_rc(
            lib.prix_aes128_dpf_one_hot_eval(
                xjc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                gcwc.ctypes.data_as(i64_p),
                out.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(pid_i),
                ctypes.c_int(J),
                ctypes.c_size_t(v),
            ),
            "prix_aes128_dpf_one_hot_eval",
        )
        return out

    if not any(
        isinstance(v_in, jax.core.Tracer)
        for v_in in (x_J, s_init, cw_all, g_cw, party_id)
    ):
        return _aes_out(_cb(x_J, s_init, cw_all, g_cw, party_id), x_J)
    sh_out = jax.ShapeDtypeStruct((n, v), DATATYPE)
    return jax.pure_callback(
        _cb,
        sh_out,
        x_J,
        s_init,
        cw_all,
        g_cw,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


# ------------------------------------------------------------------------------
# Metal GPU ChaCha12/20 FSS wrappers (mirror `_aes128_*_jax`)
# ------------------------------------------------------------------------------


def _metal_chacha_dpf_gen_jax(
    alpha, k0_0, k1_0, nbits: int, early_term: bool = False
):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    cw_levels = (nbits - 6) if (early_term and nbits >= 8) else nbits
    rounds = _chacha_rounds()

    def _cb(a_np, k0_np, k1_np):
        lib = _require_metal()
        a = _c_u64(a_np, (n,))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((cw_levels, 2, n), dtype=np.uint64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        check_metal_rc(
            lib.prix_metal_chacha_dpf_gen(
                a.ctypes.data_as(u64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits),
                ctypes.c_int(1 if early_term else 0),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_dpf_gen",
        )
        return cw.reshape((cw_levels, 2) + rest)

    if not any(isinstance(v, jax.core.Tracer) for v in (alpha, k0_0, k1_0)):
        return _aes_out(_cb(alpha, k0_0, k1_0), alpha)
    sh_cw = jax.ShapeDtypeStruct((cw_levels, 2) + rest, jnp.uint64)
    return jax.pure_callback(
        _cb, sh_cw, alpha, k0_0, k1_0, vmap_method="sequential"
    )


def _metal_chacha_dpf_eval_lt_jax(
    x,
    s_init,
    cw_all,
    party_id: int,
    nbits: int,
    early_term: bool = False,
):
    orig_shape = x.shape
    cw_levels = (nbits - 6) if (early_term and nbits >= 8) else nbits
    rounds = _chacha_rounds()
    if (
        x.ndim == 2
        and s_init.ndim == 3
        and s_init.shape[1] == 1
        and s_init.shape[2] == x.shape[1]
        and cw_all.ndim == 4
        and cw_all.shape[2] == 1
        and cw_all.shape[3] == x.shape[1]
    ):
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
        target_cw = (cw_levels, 2) + orig_shape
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
            if cw_b.shape == (cw_levels, 2, n_elems)
            else cw_b.reshape(cw_levels, 2, n_elems)
        )

    def _cb(x_np, s_np, cw_np, pid_np):
        lib = _require_metal()
        pid_i = int(np.asarray(pid_np).item())
        xc = _c_u64(x_np)
        sc = _c_u64(s_np)
        cwc = _c_u64(cw_np)
        out = np.empty((m_queries, n_elems), dtype=np.uint64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        check_metal_rc(
            lib.prix_metal_chacha_dpf_eval_lt(
                xc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                out.ctypes.data_as(u64_p),
                ctypes.c_size_t(m_queries),
                ctypes.c_size_t(n_elems),
                ctypes.c_int(pid_i),
                ctypes.c_int(nbits),
                ctypes.c_int(1 if early_term else 0),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_dpf_eval_lt",
        )
        return out.reshape(orig_shape)

    if not any(
        isinstance(v, jax.core.Tracer) for v in (x, s_init, cw_all, party_id)
    ):
        return _aes_out(_cb(x_in, s_in, cw_in, party_id), x)
    sh_out = jax.ShapeDtypeStruct(orig_shape, jnp.uint64)
    return jax.pure_callback(
        _cb,
        sh_out,
        x_in,
        s_in,
        cw_in,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _metal_chacha_dcf_gen_arith_jax(alpha, k0_0, k1_0, nbits: int):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    cw_lvls = max(0, int(nbits) - 3)
    n_leaves = 8
    rounds = _chacha_rounds()

    def _cb(a_np, k0_np, k1_np):
        lib = _require_metal()
        a = _c_u64(a_np, (n,))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((cw_lvls, 2, n), dtype=np.uint64)
        vcw = np.empty((cw_lvls, n), dtype=np.int64)
        gcw = np.empty((n_leaves, n), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_metal_rc(
            lib.prix_metal_chacha_dcf_gen_arith(
                a.ctypes.data_as(u64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p) if cw_lvls > 0 else None,
                vcw.ctypes.data_as(i64_p) if cw_lvls > 0 else None,
                gcw.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_dcf_gen_arith",
        )
        return (
            cw.reshape((cw_lvls, 2) + rest),
            vcw.reshape((cw_lvls,) + rest),
            gcw.reshape((n_leaves,) + rest),
        )

    if not any(isinstance(v, jax.core.Tracer) for v in (alpha, k0_0, k1_0)):
        return _aes_out(_cb(alpha, k0_0, k1_0), alpha)
    sh_cw = jax.ShapeDtypeStruct((cw_lvls, 2) + rest, jnp.uint64)
    sh_vcw = jax.ShapeDtypeStruct((cw_lvls,) + rest, DATATYPE)
    sh_gcw = jax.ShapeDtypeStruct((n_leaves,) + rest, DATATYPE)
    return jax.pure_callback(
        _cb,
        (sh_cw, sh_vcw, sh_gcw),
        alpha,
        k0_0,
        k1_0,
        vmap_method="sequential",
    )


def _metal_chacha_dcf_eval_arith_common(
    x,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    party_id: int,
    nbits: int,
    *,
    r_hi=None,
    msb_r=None,
    trunc_mode: int = 0,
):
    rest = x.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    nbits_i = int(nbits)
    cw_lvls = max(0, nbits_i - 3)
    n_leaves = 8
    rounds = _chacha_rounds()
    if n == 0:
        return jnp.zeros(rest, dtype=DATATYPE)

    def _cb(*cb_args):
        if trunc_mode == 0:
            x_np, s_np, cw_np, vcw_np, gcw_np, pid_np = cb_args
        elif trunc_mode == 1:
            x_np, rhi_np, s_np, cw_np, vcw_np, gcw_np, pid_np = cb_args
        else:
            x_np, rhi_np, msb_np, s_np, cw_np, vcw_np, gcw_np, pid_np = cb_args
        lib = _require_metal()
        pid_i = int(np.asarray(pid_np).item())
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (cw_lvls, 2, n))
        vcwc = _c_i64(vcw_np, (cw_lvls, n))
        gcwc = _c_i64(gcw_np, (n_leaves, n))
        out = np.empty((n,), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        cw_p = cwc.ctypes.data_as(u64_p) if cw_lvls > 0 else None
        vcw_p = vcwc.ctypes.data_as(i64_p) if cw_lvls > 0 else None
        if trunc_mode == 0:
            xc = _c_u64(x_np, (n,))
            check_metal_rc(
                lib.prix_metal_chacha_dcf_eval_arith(
                    xc.ctypes.data_as(u64_p),
                    sc.ctypes.data_as(u64_p),
                    cw_p,
                    vcw_p,
                    gcwc.ctypes.data_as(i64_p),
                    out.ctypes.data_as(i64_p),
                    ctypes.c_size_t(n),
                    ctypes.c_int(pid_i),
                    ctypes.c_int(nbits_i),
                    ctypes.c_int(rounds),
                ),
                "prix_metal_chacha_dcf_eval_arith",
            )
        elif trunc_mode == 1:
            xhc = _c_i64(x_np, (n,))
            rhc = _c_i64(rhi_np, (n,))
            check_metal_rc(
                lib.prix_metal_chacha_sigma_tr_eval(
                    xhc.ctypes.data_as(i64_p),
                    rhc.ctypes.data_as(i64_p),
                    sc.ctypes.data_as(u64_p),
                    cw_p,
                    vcw_p,
                    gcwc.ctypes.data_as(i64_p),
                    out.ctypes.data_as(i64_p),
                    ctypes.c_size_t(n),
                    ctypes.c_int(pid_i),
                    ctypes.c_int(nbits_i),
                    ctypes.c_int(rounds),
                ),
                "prix_metal_chacha_sigma_tr_eval",
            )
        else:
            xhc = _c_i64(x_np, (n,))
            rhc = _c_i64(rhi_np, (n,))
            msbc = _c_i64(msb_np, (n,))
            check_metal_rc(
                lib.prix_metal_chacha_sigma_ars_eval(
                    xhc.ctypes.data_as(i64_p),
                    rhc.ctypes.data_as(i64_p),
                    msbc.ctypes.data_as(i64_p),
                    sc.ctypes.data_as(u64_p),
                    cw_p,
                    vcw_p,
                    gcwc.ctypes.data_as(i64_p),
                    out.ctypes.data_as(i64_p),
                    ctypes.c_size_t(n),
                    ctypes.c_int(pid_i),
                    ctypes.c_int(nbits_i),
                    ctypes.c_int(rounds),
                ),
                "prix_metal_chacha_sigma_ars_eval",
            )
        return out.reshape(rest)

    extra = ()
    if trunc_mode == 1:
        extra = (r_hi,)
    elif trunc_mode == 2:
        extra = (r_hi, msb_r)
    inputs = (x, *extra, s_init, cw_all, v_cw_all, g_cw, party_id)
    if not any(isinstance(v, jax.core.Tracer) for v in inputs):
        return _aes_out(
            _cb(x, *extra, s_init, cw_all, v_cw_all, g_cw, party_id), x
        )
    sh_out = jax.ShapeDtypeStruct(rest, DATATYPE)
    return jax.pure_callback(
        _cb,
        sh_out,
        x,
        *extra,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _metal_chacha_dcf_eval_arith_jax(
    x, s_init, cw_all, v_cw_all, g_cw, party_id: int, nbits: int
):
    return _metal_chacha_dcf_eval_arith_common(
        x, s_init, cw_all, v_cw_all, g_cw, party_id, nbits, trunc_mode=0
    )


def _metal_chacha_sigma_tr_eval_jax(
    x_hat, r_hi_sh, s_init, cw_all, v_cw_all, g_cw, party_id: int, j_depth: int
):
    return _metal_chacha_dcf_eval_arith_common(
        x_hat,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        party_id,
        j_depth,
        r_hi=r_hi_sh,
        trunc_mode=1,
    )


def _metal_chacha_sigma_ars_eval_jax(
    x_hat,
    r_hi_sh,
    msb_r_sh,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    party_id: int,
    f: int,
):
    return _metal_chacha_dcf_eval_arith_common(
        x_hat,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        party_id,
        f,
        r_hi=r_hi_sh,
        msb_r=msb_r_sh,
        trunc_mode=2,
    )


def _metal_chacha_vdcf_gen_jax(
    alpha, beta, k0_0, k1_0, nbits: int, leaf_bits: int | None = None
):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    p = int(beta.shape[-1])
    lb = (2 if int(nbits) >= 2 else 1) if leaf_bits is None else int(leaf_bits)
    cw_lvls = int(nbits) - lb
    n_leaves = 1 << lb
    rounds = _chacha_rounds()

    def _cb(a_np, b_np, k0_np, k1_np):
        lib = _require_metal()
        a = _c_u64(a_np, (n,))
        b = _c_i64(b_np, (n, p))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((cw_lvls, 2, n), dtype=np.uint64)
        vcw = np.empty((cw_lvls, n, p), dtype=np.int64)
        gcw = np.empty((n, n_leaves, p), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_metal_rc(
            lib.prix_metal_chacha_vdcf_gen(
                a.ctypes.data_as(u64_p),
                b.ctypes.data_as(i64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p) if cw_lvls > 0 else None,
                vcw.ctypes.data_as(i64_p) if cw_lvls > 0 else None,
                gcw.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits),
                ctypes.c_int(p),
                ctypes.c_int(lb),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_vdcf_gen",
        )
        return (
            cw.reshape((cw_lvls, 2) + rest),
            vcw.reshape((cw_lvls,) + rest + (p,)),
            gcw.reshape(rest + (n_leaves, p)),
        )

    if not any(
        isinstance(v, jax.core.Tracer) for v in (alpha, beta, k0_0, k1_0)
    ):
        return _aes_out(_cb(alpha, beta, k0_0, k1_0), alpha)
    sh_cw = jax.ShapeDtypeStruct((cw_lvls, 2) + rest, jnp.uint64)
    sh_vcw = jax.ShapeDtypeStruct((cw_lvls,) + rest + (p,), DATATYPE)
    sh_gcw = jax.ShapeDtypeStruct(rest + (n_leaves, p), DATATYPE)
    return jax.pure_callback(
        _cb,
        (sh_cw, sh_vcw, sh_gcw),
        alpha,
        beta,
        k0_0,
        k1_0,
        vmap_method="sequential",
    )


def _metal_chacha_vdcf_eval_jax(
    x, s_init, cw_all, v_cw_all, g_cw, party_id: int, nbits: int
):
    p = int(g_cw.shape[-1])
    n_leaves = int(g_cw.shape[1])
    leaf_bits = n_leaves.bit_length() - 1
    cw_lvls = int(nbits) - leaf_bits
    rounds = _chacha_rounds()
    if x.ndim == 2:
        m_queries, n_elems = int(x.shape[0]), int(x.shape[1])
        is_2d = True
    else:
        n_elems = int(g_cw.shape[0])
        m_queries = int(x.shape[0]) // n_elems if n_elems > 0 else 0
        is_2d = False

    if m_queries == 0 or n_elems == 0:
        return jnp.zeros(x.shape + (p,), dtype=DATATYPE)

    def _cb(x_np, s_np, cw_np, vcw_np, g_np, pid_np):
        lib = _require_metal()
        pid_i = int(np.asarray(pid_np).item())
        xc = _c_u64(x_np, (m_queries, n_elems))
        sc = _c_u64(s_np, (2, n_elems))
        cwc = _c_u64(cw_np, (cw_lvls, 2, n_elems))
        vcwc = _c_i64(vcw_np, (cw_lvls, n_elems, p))
        gc = _c_i64(g_np, (n_elems, n_leaves, p))
        out = np.empty((m_queries, n_elems, p), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_metal_rc(
            lib.prix_metal_chacha_vdcf_eval(
                xc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p) if cw_lvls > 0 else None,
                vcwc.ctypes.data_as(i64_p) if cw_lvls > 0 else None,
                gc.ctypes.data_as(i64_p),
                out.ctypes.data_as(i64_p),
                ctypes.c_size_t(m_queries),
                ctypes.c_size_t(n_elems),
                ctypes.c_int(p),
                ctypes.c_int(pid_i),
                ctypes.c_int(nbits),
                ctypes.c_int(leaf_bits),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_vdcf_eval",
        )
        return out if is_2d else out.reshape((m_queries * n_elems, p))

    if not any(
        isinstance(v, jax.core.Tracer)
        for v in (x, s_init, cw_all, v_cw_all, g_cw, party_id)
    ):
        return _aes_out(_cb(x, s_init, cw_all, v_cw_all, g_cw, party_id), x)
    sh_out = jax.ShapeDtypeStruct(x.shape + (p,), DATATYPE)
    return jax.pure_callback(
        _cb,
        sh_out,
        x,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _metal_chacha_spline_eval_jax(
    x_hat,
    rho_sh,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    starts,
    W,
    W_lo,
    W_hi,
    a_last,
    party_id: int,
    nbits: int,
    index_shift: int,
    poly_shift: int = 0,
    poly_nbits: int = 64,
):
    n_elems = int(x_hat.shape[0])
    m_starts = int(starts.shape[0])
    p = int(rho_sh.shape[-1])
    n_leaves = int(g_cw.shape[1])
    leaf_bits = n_leaves.bit_length() - 1
    cw_lvls = int(nbits) - leaf_bits
    rounds = _chacha_rounds()

    if n_elems == 0:
        return jnp.zeros_like(x_hat)

    def _cb(
        xh_np,
        rho_np,
        s_np,
        cw_np,
        vcw_np,
        g_np,
        st_np,
        w_np,
        wlo_np,
        whi_np,
        al_np,
        pid_np,
    ):
        lib = _require_metal()
        pid_i = int(np.asarray(pid_np).item())
        xh = _c_i64(xh_np, (n_elems,))
        rho = _c_i64(rho_np, (n_elems, p))
        s = _c_u64(s_np, (2, n_elems))
        cw = _c_u64(cw_np, (cw_lvls, 2, n_elems))
        vcw = _c_i64(vcw_np, (cw_lvls, n_elems, p))
        gc = _c_i64(g_np, (n_elems, n_leaves, p))
        st = _c_u64(st_np, (m_starts,))
        w = _c_i64(w_np, (m_starts, p, p))
        w_lo = _c_i64(wlo_np, (m_starts, p, p))
        w_hi = _c_i64(whi_np, (m_starts, p, p))
        al = _c_i64(al_np, (p, p))
        out_y = np.empty((n_elems,), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_metal_rc(
            lib.prix_metal_chacha_spline_eval(
                xh.ctypes.data_as(i64_p),
                rho.ctypes.data_as(i64_p),
                s.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p) if cw_lvls > 0 else None,
                vcw.ctypes.data_as(i64_p) if cw_lvls > 0 else None,
                gc.ctypes.data_as(i64_p),
                st.ctypes.data_as(u64_p),
                w.ctypes.data_as(i64_p),
                w_lo.ctypes.data_as(i64_p),
                w_hi.ctypes.data_as(i64_p),
                al.ctypes.data_as(i64_p),
                out_y.ctypes.data_as(i64_p),
                ctypes.c_size_t(m_starts),
                ctypes.c_size_t(n_elems),
                ctypes.c_int(p),
                ctypes.c_int(pid_i),
                ctypes.c_int(nbits),
                ctypes.c_int(leaf_bits),
                ctypes.c_int(index_shift),
                ctypes.c_int(poly_shift),
                ctypes.c_int(poly_nbits),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_spline_eval",
        )
        return out_y

    if not any(
        isinstance(v, jax.core.Tracer)
        for v in (
            x_hat,
            rho_sh,
            s_init,
            cw_all,
            v_cw_all,
            g_cw,
            starts,
            W,
            W_lo,
            W_hi,
            a_last,
            party_id,
        )
    ):
        return _aes_out(
            _cb(
                x_hat,
                rho_sh,
                s_init,
                cw_all,
                v_cw_all,
                g_cw,
                starts,
                W,
                W_lo,
                W_hi,
                a_last,
                party_id,
            ),
            x_hat,
        )
    sh_out = jax.ShapeDtypeStruct((n_elems,), DATATYPE)
    return jax.pure_callback(
        _cb,
        sh_out,
        x_hat,
        rho_sh,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        starts,
        W,
        W_lo,
        W_hi,
        a_last,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _metal_chacha_grotto_parities_jax(
    x_J, z_lo, s_init, cw_all, party_id: int, J: int, j_depth: int
):
    n = int(x_J.size)
    two_J = 1 << J
    use_bool = J > 5
    out_dtype = jnp.bool_ if use_bool else jnp.uint64
    rounds = _chacha_rounds()

    def _cb(xj_np, zlo_np, s_np, cw_np, pid_np):
        lib = _require_metal()
        pid_i = int(np.asarray(pid_np).item())
        xjc = _c_u64(xj_np, (n,))
        zloc = _c_u64(zlo_np, (n,))
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (J + j_depth, 2, n))
        out = np.empty((two_J, n), dtype=(np.bool_ if use_bool else np.uint64))
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        check_metal_rc(
            lib.prix_metal_chacha_grotto_parities(
                xjc.ctypes.data_as(u64_p),
                zloc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_size_t(n),
                ctypes.c_int(pid_i),
                ctypes.c_int(J),
                ctypes.c_int(j_depth),
                ctypes.c_int(1 if use_bool else 0),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_grotto_parities",
        )
        return out

    if not any(
        isinstance(v, jax.core.Tracer)
        for v in (x_J, z_lo, s_init, cw_all, party_id)
    ):
        return _aes_out(_cb(x_J, z_lo, s_init, cw_all, party_id), x_J)
    sh_out = jax.ShapeDtypeStruct((two_J, n), out_dtype)
    return jax.pure_callback(
        _cb,
        sh_out,
        x_J,
        z_lo,
        s_init,
        cw_all,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _metal_chacha_grotto_window_parities_jax(
    e_val, s_init, cw_all, party_id: int, nbits: int, J: int, j_depth: int
):
    n = int(e_val.size)
    two_J = 1 << J
    use_bool = J > 5
    out_dtype = jnp.bool_ if use_bool else jnp.uint64
    rounds = _chacha_rounds()

    def _cb(e_np, s_np, cw_np, pid_np):
        lib = _require_metal()
        pid_i = int(np.asarray(pid_np).item())
        ec = _c_u64(e_np, (n,))
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (nbits, 2, n))
        out = np.empty((two_J, n), dtype=(np.bool_ if use_bool else np.uint64))
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        check_metal_rc(
            lib.prix_metal_chacha_grotto_window_parities(
                ec.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_size_t(n),
                ctypes.c_int(pid_i),
                ctypes.c_int(nbits),
                ctypes.c_int(J),
                ctypes.c_int(j_depth),
                ctypes.c_int(1 if use_bool else 0),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_grotto_window_parities",
        )
        return out

    if not any(
        isinstance(v, jax.core.Tracer)
        for v in (e_val, s_init, cw_all, party_id)
    ):
        return _aes_out(_cb(e_val, s_init, cw_all, party_id), e_val)
    sh_out = jax.ShapeDtypeStruct((two_J, n), out_dtype)
    return jax.pure_callback(
        _cb,
        sh_out,
        e_val,
        s_init,
        cw_all,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _metal_chacha_dpf_one_hot_gen_jax(alpha, k0_0, k1_0, nbits: int):
    rest = alpha.shape
    n = int(np.prod(rest)) if len(rest) > 0 else 1
    rounds = _chacha_rounds()

    def _cb(a_np, k0_np, k1_np):
        lib = _require_metal()
        a = _c_u64(a_np, (n,))
        k0 = _c_u64(k0_np, (2, n))
        k1 = _c_u64(k1_np, (2, n))
        cw = np.empty((nbits, 2, n), dtype=np.uint64)
        gcw = np.empty((n,), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_metal_rc(
            lib.prix_metal_chacha_dpf_one_hot_gen(
                a.ctypes.data_as(u64_p),
                k0.ctypes.data_as(u64_p),
                k1.ctypes.data_as(u64_p),
                cw.ctypes.data_as(u64_p),
                gcw.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(nbits),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_dpf_one_hot_gen",
        )
        return cw.reshape((nbits, 2) + rest), gcw.reshape(rest)

    if not any(isinstance(v, jax.core.Tracer) for v in (alpha, k0_0, k1_0)):
        return _aes_out(_cb(alpha, k0_0, k1_0), alpha)
    sh_cw = jax.ShapeDtypeStruct((nbits, 2) + rest, jnp.uint64)
    sh_gcw = jax.ShapeDtypeStruct(rest, DATATYPE)
    return jax.pure_callback(
        _cb, (sh_cw, sh_gcw), alpha, k0_0, k1_0, vmap_method="sequential"
    )


def _metal_chacha_dpf_one_hot_eval_jax(
    x_J, s_init, cw_all, g_cw, party_id: int, J: int, vocab_size: int
):
    n = int(x_J.size)
    v = int(vocab_size)
    rounds = _chacha_rounds()

    def _cb(xj_np, s_np, cw_np, gcw_np, pid_np):
        lib = _require_metal()
        pid_i = int(np.asarray(pid_np).item())
        xjc = _c_u64(xj_np, (n,))
        sc = _c_u64(s_np, (2, n))
        cwc = _c_u64(cw_np, (J, 2, n))
        gcwc = _c_i64(gcw_np, (n,))
        out = np.empty((n, v), dtype=np.int64)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        check_metal_rc(
            lib.prix_metal_chacha_dpf_one_hot_eval(
                xjc.ctypes.data_as(u64_p),
                sc.ctypes.data_as(u64_p),
                cwc.ctypes.data_as(u64_p),
                gcwc.ctypes.data_as(i64_p),
                out.ctypes.data_as(i64_p),
                ctypes.c_size_t(n),
                ctypes.c_int(pid_i),
                ctypes.c_int(J),
                ctypes.c_size_t(v),
                ctypes.c_int(rounds),
            ),
            "prix_metal_chacha_dpf_one_hot_eval",
        )
        return out

    if not any(
        isinstance(v_in, jax.core.Tracer)
        for v_in in (x_J, s_init, cw_all, g_cw, party_id)
    ):
        return _aes_out(_cb(x_J, s_init, cw_all, g_cw, party_id), x_J)
    sh_out = jax.ShapeDtypeStruct((n, v), DATATYPE)
    return jax.pure_callback(
        _cb,
        sh_out,
        x_J,
        s_init,
        cw_all,
        g_cw,
        jnp.asarray(party_id, dtype=jnp.int32),
        vmap_method="sequential",
    )


def _prg2(seed, lanes: bool = True, barrier: bool = False):
    if _use_aes_fss():
        return _aes128_prg2_jax(seed)
    sL, tL, _, sR, tR, _ = _chacha_prg4(seed, barrier)
    return sL, tL, sR, tR


def _prg4(seed, lanes: bool = True, barrier: bool = False):
    if _use_aes_fss():
        return _aes128_prg4_jax(seed)
    return _chacha_prg4(seed, barrier)


def seed_from_raw(raw_lo, raw_hi=None):
    """Builds root seeds from raw int64/uint64 randomness."""
    lo = jax.lax.bitcast_convert_type(raw_lo, jnp.uint64) & _SEED_MASK
    if raw_hi is None:
        return lo
    return jnp.stack(
        [lo, jax.lax.bitcast_convert_type(raw_hi, jnp.uint64)], axis=0
    )


def _pad_dpf_cw(cw_all: jnp.ndarray, max_bits: int = 64) -> jnp.ndarray:
    """Pads DPF correction words along axis 0 to `max_bits` levels."""
    lvls = int(cw_all.shape[0])
    if lvls > max_bits:
        raise ValueError(f"DPF levels {lvls} exceed {max_bits}")
    if lvls < max_bits:
        pad = max_bits - lvls
        cw_all = jnp.pad(cw_all, ((0, pad),) + ((0, 0),) * (cw_all.ndim - 1))
    return cw_all


def _dpf_gen_tree_xla(
    alpha: jnp.ndarray,
    k0_0: jnp.ndarray,
    k1_0: jnp.ndarray,
    nbits_i32: jnp.ndarray,
    steps_i32: jnp.ndarray,
    max_bits: int,
):
    """Runs `steps_i32` levels of an `nbits_i32`-bit DPF key-gen tree walk."""
    s0 = _smask(k0_0, True)
    s1 = _smask(k1_0, True)
    t0 = jnp.zeros_like(alpha)
    t1 = jnp.ones_like(alpha)
    nb = jnp.asarray(nbits_i32, dtype=jnp.int32)
    steps = jnp.asarray(steps_i32, dtype=jnp.int32)
    cw_buf = jnp.zeros((max_bits, 2) + alpha.shape, dtype=jnp.uint64)

    def body(i, carry):
        s0, t0, s1, t1, cw_buf = carry
        shift = jnp.minimum(
            (nb - jnp.int32(1) - i).astype(jnp.uint64), jnp.uint64(63)
        )
        alpha_i = (alpha >> shift) & jnp.uint64(1)
        s01 = jnp.stack([s0, s1], axis=1)
        sL, tL, sR, tR = _prg2(s01, True, barrier=True)
        s0L, s1L = sL[:, 0], sL[:, 1]
        s0R, s1R = sR[:, 0], sR[:, 1]
        t0L, t1L = tL[0], tL[1]
        t0R, t1R = tR[0], tR[1]

        go_right = alpha_i == jnp.uint64(1)
        s_cw = jnp.where(go_right, s0L ^ s1L, s0R ^ s1R)
        t_cw_L = t0L ^ t1L ^ alpha_i ^ jnp.uint64(1)
        t_cw_R = t0R ^ t1R ^ alpha_i
        cw_packed = _cw_pack(s_cw, t_cw_L, t_cw_R, True)

        s0_keep = jnp.where(go_right, s0R, s0L)
        s1_keep = jnp.where(go_right, s1R, s1L)
        t0_keep = jnp.where(go_right, t0R, t0L)
        t1_keep = jnp.where(go_right, t1R, t1L)
        t_cw_keep = jnp.where(go_right, t_cw_R, t_cw_L)

        s0_next = s0_keep ^ jnp.where(t0 == jnp.uint64(1), s_cw, jnp.uint64(0))
        s1_next = s1_keep ^ jnp.where(t1 == jnp.uint64(1), s_cw, jnp.uint64(0))
        t0_next = t0_keep ^ (t0 & t_cw_keep)
        t1_next = t1_keep ^ (t1 & t_cw_keep)
        cw_buf = cw_buf.at[i].set(cw_packed)
        return s0_next, t0_next, s1_next, t1_next, cw_buf

    return jax.lax.fori_loop(
        jnp.int32(0), steps, body, (s0, t0, s1, t1, cw_buf)
    )


def _u64_mask(bits: int):
    """Returns a `uint64` mask with the low `bits` bits set."""
    b = int(bits)
    if b <= 0:
        return jnp.uint64(0)
    return jnp.uint64((1 << b) - 1) if b < 64 else ~jnp.uint64(0)


_EVAL_LANES = 1 << 19
_EVAL_LANES_TPU = 1 << 17
_STATIC_EXPAND_MAX = 64


def _fss_eval_lanes() -> int:
    """Tile lane budget; smaller on TPU so live ChaCha state fits in VMEM."""
    if jax.default_backend() == "tpu":
        return min(_EVAL_LANES, _EVAL_LANES_TPU)
    return _EVAL_LANES


def _expand_prefix_stage(arr, borrow, p_nb_t, p_b_t):
    """Expands `(W_prev, tile_n)` along axis 0 without a batched gather.

    For `W_next <= _STATIC_EXPAND_MAX`, uses static row slices + `jnp.where` +
    `jnp.stack`, emitting zero `stablehlo.gather` ops; for larger tables
    (`inv_sqrt`, `m=391`), uses 1D row indexing + `jnp.where` (no 3D batched
    `take_along_axis`).
    """
    if len(p_nb_t) <= _STATIC_EXPAND_MAX:
        rows = [
            arr[nb] if nb == b else jnp.where(borrow[q], arr[b], arr[nb])
            for q, (nb, b) in enumerate(zip(p_nb_t, p_b_t, strict=True))
        ]
        return jnp.stack(rows, axis=0)
    return jnp.where(
        borrow,
        arr[jnp.asarray(p_b_t, dtype=jnp.int32)],
        arr[jnp.asarray(p_nb_t, dtype=jnp.int32)],
    )


def _np_u64_mask(bits: int) -> np.uint64:
    b = int(bits)
    if b <= 0:
        return np.uint64(0)
    return np.uint64((1 << b) - 1) if b < 64 else ~np.uint64(0)


def _static_prefix_plan(
    starts,
    nbits: int,
    cw_lvls: int,
    max_stages: int = 3,
    gather_cost: float = 1.5,
    leaf_cost: float = 1.0,
):
    """Precomputes a static multi-stage prefix-sharing schedule for `starts`.

    For shifted queries `z_q = (xk - starts[q]) mod 2^nbits`, at any depth
    `L in [1, cw_lvls]` with `S = nbits - L`, the top `L` bits of every `z_q`
    equal `((xk >> S) - v) mod 2^L` for some offset `v` in the static set
    `V_L = {a_q >> S} U {(a_q >> S) + 1 : a_q mod 2^S > 0} (mod 2^L)`.
    Every element of `V_{L_s}` maps to one of two static parent indices in
    `V_{L_{s-1}}` determined solely by a single unsigned borrow comparison.

    Returns `(prefix_spec, prefix_vals)` where `prefix_spec` is a hashable
    static tuple `(prefix_levels, rest_idx_tuples, (q_noborrow, q_borrow))`
    (or `None` when prefix sharing does not reduce work) and `prefix_vals` is a
    pytree of NumPy uint64 arrays `(v0_lo, rest_v_lo, q_rem)` or `None`.
    """
    nb = int(nbits)
    cw_l = int(cw_lvls)
    starts_np = np.asarray(starts, dtype=np.uint64)
    if nb < 64:
        starts_np = starts_np & _np_u64_mask(nb)
    m = int(starts_np.shape[0])
    if cw_l < 3 or m < 3 or max_stages < 1:
        return None, None

    v_by_l = {}
    for lvl in range(1, cw_l + 1):
        shift = nb - lvl
        mask_l = _np_u64_mask(lvl)
        mask_s = _np_u64_mask(shift)
        u = (
            (starts_np >> np.uint64(shift)) & mask_l
            if shift > 0
            else (starts_np & mask_l)
        )
        rem = starts_np & mask_s
        has_rem = rem > np.uint64(0)
        if np.any(has_rem):
            v = np.unique(
                np.concatenate([u, (u[has_rem] + np.uint64(1)) & mask_l])
            )
        else:
            v = np.unique(u)
        if int(v.shape[0]) < m:
            v_by_l[lvl] = v
    if not v_by_l:
        return None, None

    cand_ls = sorted(v_by_l)
    best_cost = float(m * (cw_l + leaf_cost))
    best_ls = ()
    dp = {0: (0.0, ())}
    for _ in range(int(max_stages)):
        new_dp = {}
        for lvl in cand_ls:
            w = int(v_by_l[lvl].shape[0])
            best_here = None
            for l_prev, (c_prev, path) in dp.items():
                if l_prev >= lvl:
                    continue
                if l_prev > 0 and int(v_by_l[l_prev].shape[0]) >= w:
                    continue
                step = (lvl - l_prev) * w + (
                    gather_cost * w if l_prev > 0 else 0.0
                )
                cand_c = c_prev + step
                if best_here is None or cand_c < best_here[0]:
                    best_here = (cand_c, path + (lvl,))
            if best_here is not None:
                new_dp[lvl] = best_here
                total = (
                    best_here[0]
                    + (cw_l + leaf_cost - lvl) * m
                    + gather_cost * m
                )
                if total < best_cost:
                    best_cost = total
                    best_ls = best_here[1]
        dp = new_dp

    if not best_ls:
        return None, None

    v0_lo = v_by_l[best_ls[0]]
    rest_v_lo = []
    rest_idx = []
    for idx in range(1, len(best_ls)):
        l_prev = best_ls[idx - 1]
        lvl = best_ls[idx]
        d = lvl - l_prev
        mask_d = _np_u64_mask(d)
        mask_prev = _np_u64_mask(l_prev)
        v_prev = v_by_l[l_prev]
        v_cur = v_by_l[lvl]
        v_lo = v_cur & mask_d
        v_hi = (v_cur >> np.uint64(d)) & mask_prev
        p_noborrow = tuple(int(x) for x in np.searchsorted(v_prev, v_hi))
        v_hi_b = np.where(
            v_lo > np.uint64(0), (v_hi + np.uint64(1)) & mask_prev, v_hi
        )
        p_borrow = tuple(int(x) for x in np.searchsorted(v_prev, v_hi_b))
        rest_v_lo.append(v_lo)
        rest_idx.append((p_noborrow, p_borrow))

    l_last = best_ls[-1]
    s_last = nb - l_last
    mask_s = _np_u64_mask(s_last)
    mask_last = _np_u64_mask(l_last)
    v_last = v_by_l[l_last]
    q_rem = starts_np & mask_s
    q_hi = (
        (starts_np >> np.uint64(s_last)) & mask_last
        if s_last > 0
        else (starts_np & mask_last)
    )
    q_noborrow = tuple(int(x) for x in np.searchsorted(v_last, q_hi))
    q_hi_b = np.where(
        q_rem > np.uint64(0), (q_hi + np.uint64(1)) & mask_last, q_hi
    )
    q_borrow = tuple(int(x) for x in np.searchsorted(v_last, q_hi_b))
    prefix_spec = (best_ls, tuple(rest_idx), (q_noborrow, q_borrow))
    prefix_vals = (v0_lo, tuple(rest_v_lo), q_rem)
    return prefix_spec, prefix_vals


def _dpf_expand_full_tree_soa_xla(
    s_lo: jnp.ndarray,
    s_hi: jnp.ndarray,
    t32: jnp.ndarray,
    cw_lo_lvls: jnp.ndarray,
    cw_hi_lvls: jnp.ndarray,
    J: int,
):
    """Expands `J` DPF levels from `(W0, N)` roots into `(W0 * 2^J, N)` SoA.

    Args:
        s_lo: `(W0, N)` uint64 masked low seed lanes (`& _SEED_MASK`).
        s_hi: `(W0, N)` uint64 high seed lanes.
        t32: `(W0, N)` uint32 control bits in `{0, 1}`.
        cw_lo_lvls: `(>= J, N)` uint64 packed low CW lanes for the `J` levels.
        cw_hi_lvls: `(>= J, N)` uint64 high CW lanes for the `J` levels.
        J: Number of tree levels to expand.

    Returns:
        `(s_lo, s_hi, t32)` of shape `(W0 * 2^J, N)`.
    """
    one32 = jnp.uint32(1)
    zero = jnp.uint64(0)
    rounds = _chacha_rounds()
    w_cur = int(s_lo.shape[0])
    for lvl in range(int(J)):
        w = _chacha_block_split(
            s_lo,
            s_hi,
            0x50524734,
            rounds,
            barrier=True,
            word_slice=slice(0, 10),
        )
        sL_lo = _u64(w[0], w[1]) & _SEED_MASK
        sL_hi = _u64(w[2], w[3])
        sR_lo = _u64(w[4], w[5]) & _SEED_MASK
        sR_hi = _u64(w[6], w[7])
        tL32 = w[8] & one32
        tR32 = w[9] & one32

        cw_lo = cw_lo_lvls[lvl][None, :]
        cw_hi = cw_hi_lvls[lvl][None, :]
        cw_lo_m = cw_lo & _SEED_MASK
        cw_lo32 = cw_lo.astype(jnp.uint32)
        t_cw_L32 = cw_lo32 & one32
        t_cw_R32 = (cw_lo32 >> one32) & one32
        t_mask = zero - t32.astype(jnp.uint64)

        sL_lo = sL_lo ^ (cw_lo_m & t_mask)
        sL_hi = sL_hi ^ (cw_hi & t_mask)
        sR_lo = sR_lo ^ (cw_lo_m & t_mask)
        sR_hi = sR_hi ^ (cw_hi & t_mask)
        tL32 = tL32 ^ (t32 & t_cw_L32)
        tR32 = tR32 ^ (t32 & t_cw_R32)

        w_cur *= 2
        s_lo = jnp.stack([sL_lo, sR_lo], axis=1).reshape(w_cur, -1)
        s_hi = jnp.stack([sL_hi, sR_hi], axis=1).reshape(w_cur, -1)
        t32 = jnp.stack([tL32, tR32], axis=1).reshape(w_cur, -1)
    return s_lo, s_hi, t32

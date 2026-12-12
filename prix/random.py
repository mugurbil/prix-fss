#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Counter-based PRGs for PriX's correlated randomness.

Every generator (`PRNGGenerator`) holds a 128-bit key `(k0, k1)` and a 64-bit
counter; output word `i` of a stream is a pure function `PRG(key, i)`, so the
host (NumPy) and in-`jax.jit` (device) implementations of each PRG produce
bit-identical streams and parties may freely mix both paths
(`prix.encoder.use_fused_kernels`).

`cfg.mpc.prng` selects the stream PRG and is resolved to ONE concrete tag
(`prng_tag()`):

  - "aes128-ni":  AES-128 in counter mode (x86-64 AES-NI, `csrc/aes_prng.c`);
    in-jit draws call the same C kernel through `jax.pure_callback`, so host and
    device streams agree.
  - "chacha12":   ChaCha with 12 rounds, 128-bit key, 64-bit block counter
    (XLA / NumPy).
  - "siphash24":  SipHash-2-4 as a counter-mode PRF keyed with the full 128-bit
    key.
  - "auto" (default): "aes128-ni" when the session computes on CPU (the
    `prix.init(device=...)` platform, else JAX's default backend) and AES-NI
    is available, else "chacha12". `prix.init` cross-checks the resolved tag
    between the parties.

Requesting AES when it is unavailable raises; there is no silent fallback.
"""

import ctypes
import functools
import hashlib
import logging
import secrets
import sys
import threading

import jax
import jax.numpy as jnp
import numpy as np

from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.runtime.csrc_loader import _get_aes_lib
from prix.runtime.csrc_loader import _require_aes
from prix.runtime.csrc_loader import aes_available
from prix.runtime.csrc_loader import ensure_aes_ctr_ffi
from prix.runtime.csrc_loader import ensure_chacha12_ctr_ffi
from prix.runtime.csrc_loader import step_c_enabled
from prix.runtime.metal_loader import _require_metal
from prix.runtime.metal_loader import check_metal_rc
from prix.runtime.metal_loader import metal_active
from prix.runtime.metal_loader import metal_min_elems
from prix.runtime.metal_loader import metal_session_requested
from prix.runtime.metal_loader import set_metal_session
from prix.runtime.tls import ThreadLocalDict

_M64 = 0xFFFFFFFFFFFFFFFF
SEED_BITS = 128

# ----------------------------------------------------------------------------
# Security warnings (logged once per process and key)
# ----------------------------------------------------------------------------

_WARNED = set()
_WARN_LOCK = threading.Lock()


def warn_once(key, msg):
    """Logs a loud PriX security warning once per process for `key`."""
    with _WARN_LOCK:
        if key in _WARNED:
            return
        _WARNED.add(key)
    logging.warning("PriX SECURITY WARNING: " + msg)


# ----------------------------------------------------------------------------
# PRG selection: one concrete tag
# ----------------------------------------------------------------------------

_PRNG_ALIASES = {
    "auto": "auto",
    "aes": "aes128-ni",
    "aes128": "aes128-ni",
    "aes128-ni": "aes128-ni",
    "chacha": "chacha12",
    "chacha12": "chacha12",
    "siphash24": "siphash24",
}
PRNG_TAGS = ("aes128-ni", "chacha12", "siphash24")

# Resolution of "auto" agreed between the parties at prix.init (e.g. "chacha12"
# when one party has no AES-NI); keys "prng" and "fss_prg". Cleared by
# prix.uninit. Thread-local so `prix.simulate()` party threads stay isolated.
_AGREED = ThreadLocalDict()


# Concrete FSS tree-PRG tags (128-bit keys, cryptographic); `PRNG_TAGS` is
# the stream-PRG counterpart.
FSS_PRG_TAGS = ("aes128-ni", "chacha12", "chacha20")


def set_agreed_tag(kind, tag):
    """Records the agreed PRG `tag` for `kind` (`"prng"` or `"fss_prg"`).

    Raises for a tag outside the slot's cryptographic allowlist, so a peer
    cannot select a weaker PRG through the agreement.
    """
    allowed = {"prng": PRNG_TAGS, "fss_prg": FSS_PRG_TAGS}[kind]
    if tag not in allowed:
        raise ValueError(f"agreed {kind} tag {tag!r} is not one of {allowed}")
    _AGREED[kind] = tag


def clear_agreed_tags():
    """Clears all agreed PRG tags."""
    _AGREED.clear()


_BACKEND_IS_CPU = []

# Platform of the device the session computes on ("cpu", "gpu", ...), set by
# `prix.init(device=...)`; None means JAX's default backend.
_SESSION_TLS = threading.local()


def _session_platform():
    p = getattr(_SESSION_TLS, "platform", None)
    if p is None:
        p = _SESSION_TLS.platform = []
    return p


def _device_platform(device):
    """The platform of a device spec, or None if it names no device."""
    if isinstance(device, str) and device.strip().lower() in (
        "metal",
        "metal:0",
        "mps",
        "mps:0",
    ):
        return "metal"
    dev = resolve_device(device)
    if dev is None:
        return None
    if isinstance(dev, jax.sharding.Sharding):
        platforms = {d.platform for d in dev.device_set}
        return platforms.pop() if len(platforms) == 1 else None
    return dev.platform


def set_session_device(device):
    """Resolves "auto" PRGs for the session's `device`.

    None means JAX's default backend. A CPU session on a GPU host thus still
    uses AES-NI.
    """
    sp = _session_platform()
    sp.clear()
    if device is None:
        set_metal_session(None)
        return
    platform_name = _device_platform(device)
    set_metal_session(platform_name == "metal")
    if platform_name is not None:
        sp.append(platform_name)


def _backend_is_cpu():
    """Returns True if the session computes on CPU.

    That is the platform of `prix.init(device=...)`, else JAX's default
    backend (cached per process).
    """
    sp = _session_platform()
    if sp:
        return sp[0] == "cpu"
    if metal_session_requested():
        return False
    if not _BACKEND_IS_CPU:
        try:
            _BACKEND_IS_CPU.append(jax.default_backend() == "cpu")
        except Exception:
            return True
    return _BACKEND_IS_CPU[0]


def _host_aes_preferred():
    """Returns True when host hardware AES is preferred for 'auto' PRGs.

    True for CPU sessions and Apple Silicon Metal sessions (where JAX keeps
    64-bit shares in unified host memory right next to ARMv8 Crypto hardware
    AES while offloading ring matmuls/convs to the Metal GPU). Explicit
    `chacha12` or mixed sessions with CUDA/ROCm/TPU peers still negotiate
    `chacha12` and dispatch FSS/PRNG kernels on Metal.
    """
    return _backend_is_cpu() or metal_session_requested()


def normalize_prng_name(raw):
    """Normalizes a `cfg.mpc.prng` value to its canonical PRG tag."""
    name = str(raw if raw is not None else "auto").strip().lower()
    if name not in _PRNG_ALIASES:
        expected = sorted(set(_PRNG_ALIASES.values()))
        raise ValueError(
            f"unknown cfg.mpc.prng {raw!r}; expected one of {expected}"
        )
    return _PRNG_ALIASES[name]


def resolve_prng_tag(raw=None, agreed=True):
    """Resolves a `cfg.mpc.prng` value to a concrete PRG tag.

    Raises if AES is requested but the AES-NI library is unavailable.
    """
    if raw is None:
        raw = getattr(getattr(cfg, "mpc", None), "prng", "auto")
    name = normalize_prng_name(raw)
    if name == "auto":
        agreed_tag = _AGREED.get("prng")
        if agreed and agreed_tag:
            return agreed_tag
        return (
            "aes128-ni"
            if (_host_aes_preferred() and aes_available())
            else "chacha12"
        )
    if name == "aes128-ni" and not aes_available():
        from prix.runtime import csrc_loader

        raise RuntimeError(
            "cfg.mpc.prng requests AES-128 but the AES-NI library is "
            f"unavailable ({csrc_loader._AES_ERROR or 'unknown reason'}); "
            "use prng: 'chacha12' or 'auto'"
        )
    return name


def prng_tag():
    """The concrete stream-PRG tag in effect now (see the module docstring)."""
    return resolve_prng_tag()


def _tag_from_flag(tag):
    """Maps a PRG tag (None: the current one) to a concrete PRG tag."""
    if tag is None:
        return prng_tag()
    return resolve_prng_tag(tag)


# ----------------------------------------------------------------------------
# Seeds: 128-bit keys (k0, k1)
# ----------------------------------------------------------------------------

# Thread-local deterministic seed stream used ONLY inside `prix.simulate(...,
# seed=...)` for reproducible accuracy debugging. Never active in `prix.run`.
_DET_SEED_TLS = threading.local()


def set_deterministic_seed(seed, *, rank=0):
    """Enable/disable deterministic seed generation on this thread only.

    Used strictly by `prix.simulate(..., seed=...)`. Passing `seed=None`
    restores OS-entropy seeding (`secrets.token_bytes`).
    """
    if seed is None:
        _DET_SEED_TLS.state = None
    else:
        _DET_SEED_TLS.state = [int(seed), int(rank), 0]


def deterministic_seed_active():
    """Return True if deterministic debug seeding is active on this thread."""
    return getattr(_DET_SEED_TLS, "state", None) is not None


def fresh_seed():
    """128 bits of OS entropy (or deterministic debug seed in simulate)."""
    st = getattr(_DET_SEED_TLS, "state", None)
    if st is not None:
        seed, rank, ctr = st
        st[2] = ctr + 1
        return hashlib.sha256(
            f"prix-simulate-seed:{seed}:{rank}:{ctr}".encode()
        ).digest()[: SEED_BITS // 8]
    return secrets.token_bytes(SEED_BITS // 8)


def seed_to_key(seed):
    """Normalizes a seed to a uint64 array `[k0, k1]` (a 128-bit key).

    Accepts 16 bytes, an int (`< 2^128`; ints `< 2^64` leave `k1 = 0` and are
    meant for tests only), a pair `(k0, k1)`, an array of 2 64-bit words, or
    `None` (fresh OS entropy).
    """
    if seed is None:
        seed = fresh_seed()
    if isinstance(seed, (bytes, bytearray, memoryview)):
        b = bytes(seed)
        if len(b) != 16:
            raise ValueError(
                f"byte seeds must be 16 bytes (128 bits), got {len(b)}"
            )
        return np.frombuffer(b, dtype="<u8").astype(np.uint64)
    if isinstance(seed, (tuple, list)) and len(seed) == 2:
        return np.array(
            [int(seed[0]) & _M64, int(seed[1]) & _M64], dtype=np.uint64
        )
    if hasattr(seed, "shape") and hasattr(seed, "dtype"):
        arr = np.asarray(seed)
        if arr.size == 2:
            if arr.dtype == np.uint64:
                return arr.reshape(2).copy()
            if arr.dtype == np.int64:
                return arr.reshape(2).view(np.uint64).copy()
            return np.array(
                [int(v) & _M64 for v in arr.reshape(2)], dtype=np.uint64
            )
        if arr.size != 1:
            raise ValueError(
                f"seed arrays must hold 2 words, got shape {arr.shape}"
            )
        seed = int(arr.reshape(()).item())
    s = int(seed)
    return np.array([s & _M64, (s >> 64) & _M64], dtype=np.uint64)


def _key_ints(key):
    k = seed_to_key(key)
    return int(k[0]), int(k[1])


# ----------------------------------------------------------------------------
# Stream PRGs: host (NumPy) and device (jnp, inside jax.jit) twins
# ----------------------------------------------------------------------------


def _norm_shape(shape):
    if isinstance(shape, (tuple, list)):
        return tuple(int(s) for s in shape)
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return ()


def _numel(shape):
    return int(np.prod(shape)) if len(shape) > 0 else 1


def aes128_ctr_np(seed, offset_u64, shape):
    """AES-128-CTR stream (x86-64 AES-NI) keyed with 128-bit `seed`."""
    shape = _norm_shape(shape)
    n = _numel(shape)
    lib = _require_aes()
    k0, k1 = _key_ints(seed)
    out = np.empty(n, dtype=np.uint64)
    if n:
        lib.prix_aes128_ctr_u64(
            ctypes.c_uint64(k0),
            ctypes.c_uint64(k1),
            ctypes.c_uint64(int(offset_u64) & _M64),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_size_t(n),
        )
    return out.reshape(shape)


def aes128_ctr_soa_np(seed, base_offset_u64, n_rows, row0, width, rows):
    """Strided SoA AES-128-CTR stream `(width, rows)` at `base + w*n + row0`."""
    w = int(width)
    r = int(rows)
    out = np.empty((w, r), dtype=np.uint64)
    if w > 0 and r > 0:
        lib = _require_aes()
        k0, k1 = _key_ints(seed)
        lib.prix_aes128_ctr_soa_u64(
            ctypes.c_uint64(k0),
            ctypes.c_uint64(k1),
            ctypes.c_uint64(int(base_offset_u64) & _M64),
            ctypes.c_uint64(int(n_rows) & _M64),
            ctypes.c_uint64(int(row0) & _M64),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_size_t(w),
            ctypes.c_size_t(r),
        )
    return out


def _sip_rounds(v0, v1, v2, v3, n_rounds, u):
    s13, s51, s32 = u(13), u(51), u(32)
    s16, s48, s21, s43 = u(16), u(48), u(21), u(43)
    s17, s47 = u(17), u(47)
    for _ in range(n_rounds):
        v0 = v0 + v1
        v1 = ((v1 << s13) | (v1 >> s51)) ^ v0
        v0 = (v0 << s32) | (v0 >> s32)
        v2 = v2 + v3
        v3 = ((v3 << s16) | (v3 >> s48)) ^ v2
        v0 = v0 + v3
        v3 = ((v3 << s21) | (v3 >> s43)) ^ v0
        v2 = v2 + v1
        v1 = ((v1 << s17) | (v1 >> s47)) ^ v2
        v2 = (v2 << s32) | (v2 >> s32)
    return v0, v1, v2, v3


def _siphash24_core(k0, k1, m, xp):
    u = xp.uint64
    zero = xp.zeros(m.shape, dtype=u)
    v0 = (k0 ^ u(0x736F6D6570736575)) + zero
    v1 = (k1 ^ u(0x646F72616E646F6D)) + zero
    v2 = (k0 ^ u(0x6C7967656E657261)) + zero
    v3 = (k1 ^ u(0x7465646279746573)) ^ m
    v0, v1, v2, v3 = _sip_rounds(v0, v1, v2, v3, 2, u)
    v0 = v0 ^ m
    v2 = v2 ^ u(0xFF)
    v0, v1, v2, v3 = _sip_rounds(v0, v1, v2, v3, 4, u)
    return v0 ^ v1 ^ v2 ^ v3


def _siphash24_np(seed, offset_u64, shape):
    """Host SipHash-2-4 counter-mode PRF (128-bit key) for `_siphash24_raw`."""
    n = _numel(shape)
    k0, k1 = _key_ints(seed)
    with np.errstate(over="ignore"):
        m = np.uint64(int(offset_u64) & _M64) + np.arange(n, dtype=np.uint64)
        return _siphash24_core(np.uint64(k0), np.uint64(k1), m, np).reshape(
            shape
        )


_CHACHA_TAU = (
    0x61707865,
    0x3120646E,
    0x79622D36,
    0x6B206574,
)  # "expand 16-byte k"
_CHACHA_STREAM_NONCE = (
    0x53585250,
    0x4D525453,
)  # "PRXS" "STRM": separates streams from FSS uses
_CHACHA_STREAM_ROUNDS = 12


def _chacha_stream_words(kw, w12, w13, xp):
    """Computes the 16 output words of ChaCha12 blocks `(w12, w13)`.

    `(w12, w13)` hold the low and high `uint32` words of the 64-bit block
    counter under the 128-bit key words `kw` (4 x uint32).
    """
    u32 = xp.uint32
    shape = w12.shape
    if xp is jnp:
        init = (
            [
                jnp.broadcast_to(jnp.asarray(c, dtype=u32), shape)
                for c in _CHACHA_TAU
            ]
            + [jnp.broadcast_to(kw[i % 4], shape) for i in range(8)]
            + [w12, w13]
            + [
                jnp.broadcast_to(jnp.asarray(c, dtype=u32), shape)
                for c in _CHACHA_STREAM_NONCE
            ]
        )
    else:
        z = xp.zeros(shape, dtype=u32)
        init = (
            [z + u32(c) for c in _CHACHA_TAU]
            + [z + kw[i % 4] for i in range(8)]
            + [w12, w13]
            + [z + u32(c) for c in _CHACHA_STREAM_NONCE]
        )
    x = list(init)

    def rot(v, r):
        return (v << u32(r)) | (v >> u32(32 - r))

    def double_round(x):
        x = list(x)

        def qr(a, b, c, d):
            x[a] = x[a] + x[b]
            x[d] = rot(x[d] ^ x[a], 16)
            x[c] = x[c] + x[d]
            x[b] = rot(x[b] ^ x[c], 12)
            x[a] = x[a] + x[b]
            x[d] = rot(x[d] ^ x[a], 8)
            x[c] = x[c] + x[d]
            x[b] = rot(x[b] ^ x[c], 7)

        qr(0, 4, 8, 12)
        qr(1, 5, 9, 13)
        qr(2, 6, 10, 14)
        qr(3, 7, 11, 15)  # noqa: E702
        qr(0, 5, 10, 15)
        qr(1, 6, 11, 12)
        qr(2, 7, 8, 13)
        qr(3, 4, 9, 14)  # noqa: E702
        return x

    if xp is np or jax.default_backend() != "cpu":
        # Unroll the 6 double-rounds on GPU/TPU so XLA fuses ChaCha12 in
        # registers instead of spilling all 16 uint32 arrays to HBM per loop.
        for _ in range(_CHACHA_STREAM_ROUNDS // 2):
            x = double_round(x)
    else:  # a loop keeps the XLA:CPU graph (and its compile time) small
        x = list(
            jax.lax.fori_loop(
                0,
                _CHACHA_STREAM_ROUNDS // 2,
                lambda i, s: tuple(double_round(s)),
                tuple(x),
            )
        )
    return [xi + ii for xi, ii in zip(x, init, strict=True)]


def _chacha_words_to_u64(w, xp):
    if xp is jnp and sys.byteorder == "little":
        return jax.lax.bitcast_convert_type(
            jnp.stack(w, axis=1).reshape(-1, 2), jnp.uint64
        ).reshape(-1)
    lo = xp.stack(w[0::2], axis=1).astype(xp.uint64)
    hi = xp.stack(w[1::2], axis=1).astype(xp.uint64)
    return (lo | (hi << xp.uint64(32))).reshape(-1)


def _chacha12_metal_np(seed, offset_u64, shape):
    """Metal GPU ChaCha12 stream (bit-identical to `_chacha12_np`)."""
    shape = _norm_shape(shape)
    n = _numel(shape)
    if n == 0:
        return np.zeros(shape, dtype=np.uint64)
    lib = _require_metal()
    k0, k1 = _key_ints(seed)
    out = np.empty(n, dtype=np.uint64)
    rc = lib.prix_metal_chacha12_u64(
        ctypes.c_uint64(k0),
        ctypes.c_uint64(k1),
        ctypes.c_uint64(int(offset_u64) & _M64),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_size_t(n),
    )
    check_metal_rc(rc, "prix_metal_chacha12_u64")
    return out.reshape(shape)


def _chacha12_np_py(seed, offset_u64, shape):
    """Pure-NumPy ChaCha12 reference stream."""
    shape = _norm_shape(shape)
    n = _numel(shape)
    if n == 0:
        return np.zeros(shape, dtype=np.uint64)
    k0, k1 = _key_ints(seed)
    kw = [
        np.uint32(k0 & 0xFFFFFFFF),
        np.uint32(k0 >> 32),
        np.uint32(k1 & 0xFFFFFFFF),
        np.uint32(k1 >> 32),
    ]
    off = int(offset_u64) & _M64
    start = off & 7
    nb = (start + n + 7) // 8
    blk = np.uint64(off >> 3) + np.arange(nb, dtype=np.uint64)
    w12 = blk.astype(np.uint32)
    w13 = (blk >> np.uint64(32)).astype(np.uint32)
    with np.errstate(over="ignore"):
        words = _chacha_words_to_u64(_chacha_stream_words(kw, w12, w13, np), np)
    return words[start : start + n].reshape(shape)


def chacha12_ctr_np(seed, offset_u64, shape):
    """ChaCha12-CTR stream via C/SIMD/OpenMP (with NumPy fallback)."""
    shape = _norm_shape(shape)
    n = _numel(shape)
    if n == 0:
        return np.zeros(shape, dtype=np.uint64)
    if step_c_enabled() and (lib := _get_aes_lib()):
        k0, k1 = _key_ints(seed)
        out = np.empty(n, dtype=np.uint64)
        lib.prix_chacha12_ctr_u64(
            ctypes.c_uint64(k0),
            ctypes.c_uint64(k1),
            ctypes.c_uint64(int(offset_u64) & _M64),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_size_t(n),
        )
        return out.reshape(shape)
    return _chacha12_np_py(seed, offset_u64, shape)


def chacha12_ctr_soa_np(seed, base_offset_u64, n_rows, row0, width, rows):
    """Strided SoA ChaCha12 stream `(width, rows)` at `base + w*n + row0`."""
    w = int(width)
    r = int(rows)
    out = np.empty((w, r), dtype=np.uint64)
    if w > 0 and r > 0:
        if step_c_enabled() and (lib := _get_aes_lib()):
            k0, k1 = _key_ints(seed)
            lib.prix_chacha12_ctr_soa_u64(
                ctypes.c_uint64(k0),
                ctypes.c_uint64(k1),
                ctypes.c_uint64(int(base_offset_u64) & _M64),
                ctypes.c_uint64(int(n_rows) & _M64),
                ctypes.c_uint64(int(row0) & _M64),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_size_t(w),
                ctypes.c_size_t(r),
            )
        else:
            base = int(base_offset_u64)
            nr = int(n_rows)
            r0 = int(row0)
            for idx in range(w):
                out[idx] = _chacha12_np_py(seed, base + idx * nr + r0, (r,))
    return out


def _chacha12_np(seed, offset_u64, shape):
    """Host ChaCha12 stream: word i is 64-bit word (i mod 8) of block i // 8."""
    n = _numel(shape)
    if n == 0:
        return np.zeros(shape, dtype=np.uint64)
    if metal_active() and n >= metal_min_elems():
        return _chacha12_metal_np(seed, offset_u64, shape)
    return chacha12_ctr_np(seed, offset_u64, shape)


def stream_soa_np(tag, seed, base_offset_u64, n_rows, row0, width, rows):
    """Host strided SoA stream `(width, rows)` for PRG `tag`."""
    if tag == "aes128-ni":
        return aes128_ctr_soa_np(
            seed, base_offset_u64, n_rows, row0, width, rows
        )
    if tag == "chacha12":
        return chacha12_ctr_soa_np(
            seed, base_offset_u64, n_rows, row0, width, rows
        )
    w = int(width)
    r = int(rows)
    out = np.empty((w, r), dtype=np.uint64)
    if w > 0 and r > 0:
        base = int(base_offset_u64)
        nr = int(n_rows)
        r0 = int(row0)
        for idx in range(w):
            out[idx] = stream_np(tag, seed, base + idx * nr + r0, (r,))
    return out


_STREAM_NP = {
    "aes128-ni": aes128_ctr_np,
    "chacha12": _chacha12_np,
    "siphash24": _siphash24_np,
}


def stream_np(tag, seed, offset_u64, shape):
    """Host stream of PRG `tag`: uint64 array of `shape` from `offset_u64`."""
    return _STREAM_NP[tag](seed, offset_u64, _norm_shape(shape))


def _key_jax(seed):
    k = jnp.asarray(seed)
    if k.dtype == jnp.int64:
        k = jax.lax.bitcast_convert_type(k, jnp.uint64)
    elif k.dtype != jnp.uint64:
        k = k.astype(jnp.uint64)
    if k.ndim == 0:  # 64-bit key: high word 0
        return k, jnp.uint64(0)
    k = k.reshape(-1)
    return k[0], k[1]


def _offset_jax(offset_u64):
    o = jnp.asarray(offset_u64)
    if o.dtype == jnp.int64:
        return jax.lax.bitcast_convert_type(o, jnp.uint64)
    return o.astype(jnp.uint64)


def _siphash24_raw(seed, offset_u64, shape):
    """Device SipHash-2-4 counter-mode PRF (128-bit key) for `@jax.jit`."""
    n = _numel(shape)
    k0, k1 = _key_jax(seed)
    m = _offset_jax(offset_u64) + jnp.arange(n, dtype=jnp.uint64)
    out = _siphash24_core(k0, k1, m, jnp)
    return jax.lax.bitcast_convert_type(out.reshape(shape), DATATYPE)


def _chacha12_raw(seed, offset_u64, shape):
    """Device ChaCha12 stream (bit-identical to `_chacha12_np`)."""
    n = _numel(shape)
    if n == 0:
        return jnp.zeros(shape, dtype=DATATYPE)
    if metal_active() and n >= metal_min_elems():
        k0, k1 = _key_jax(seed)
        key = jnp.stack([k0, k1])
        off = _offset_jax(offset_u64)

        def _cb(k, o):
            return _chacha12_metal_np(
                np.asarray(k, dtype=np.uint64).reshape(2),
                int(np.asarray(o)),
                (n,),
            )

        out = jax.pure_callback(
            _cb,
            jax.ShapeDtypeStruct((n,), jnp.uint64),
            key,
            off,
            vmap_method="sequential",
        )
        return jax.lax.bitcast_convert_type(out.reshape(shape), DATATYPE)
    k0, k1 = _key_jax(seed)
    off = _offset_jax(offset_u64)
    if (
        jax.default_backend() == "cpu"
        and step_c_enabled()
        and ensure_chacha12_ctr_ffi()
    ):
        key = jnp.stack([k0, k1])
        out = jax.ffi.ffi_call(
            "prix_chacha12_ctr_u64",
            jax.ShapeDtypeStruct((n,), DATATYPE),
            vmap_method="sequential",
        )(key, off)
        return out.reshape(shape)
    kw = [
        k0.astype(jnp.uint32),
        (k0 >> jnp.uint64(32)).astype(jnp.uint32),
        k1.astype(jnp.uint32),
        (k1 >> jnp.uint64(32)).astype(jnp.uint32),
    ]
    start = (off & jnp.uint64(7)).astype(jnp.int32)
    nb = (n + 7) // 8 + 1  # static block count covering any start in [0, 8)
    blk0 = off >> jnp.uint64(3)
    if nb <= (1 << 32):
        blk0_lo = blk0.astype(jnp.uint32)
        blk0_hi = (blk0 >> jnp.uint64(32)).astype(jnp.uint32)
        w12 = blk0_lo + jnp.arange(nb, dtype=jnp.uint32)
        w13 = blk0_hi + (w12 < blk0_lo).astype(jnp.uint32)
    else:
        blk = blk0 + jnp.arange(nb, dtype=jnp.uint64)
        w12 = blk.astype(jnp.uint32)
        w13 = (blk >> jnp.uint64(32)).astype(jnp.uint32)
    words = _chacha_words_to_u64(_chacha_stream_words(kw, w12, w13, jnp), jnp)
    out = jax.lax.dynamic_slice(words, (start,), (n,))
    return jax.lax.bitcast_convert_type(out.reshape(shape), DATATYPE)


def _chacha12_ctr_soa_raw(
    seed, base_offset_u64, n_rows: int, row0, width: int, rows: int
):
    """Strided SoA ChaCha12 stream `(width, rows)` via zero-copy XLA FFI."""
    w = int(width)
    r = int(rows)
    if w == 0 or r == 0:
        return jnp.zeros((w, r), dtype=DATATYPE)
    k0, k1 = _key_jax(seed)
    key = jnp.stack([k0, k1])
    base = _offset_jax(base_offset_u64)
    r0 = _offset_jax(row0)
    nr = jnp.uint64(n_rows)
    return jax.ffi.ffi_call(
        "prix_chacha12_ctr_soa_u64",
        jax.ShapeDtypeStruct((w, r), DATATYPE),
        vmap_method="sequential",
    )(key, base, r0, nr)


def _aes128_ctr_raw(seed, offset_u64, shape):
    """Device AES-128-CTR stream (zero-copy XLA FFI when available)."""
    n = _numel(shape)
    if n == 0:
        return jnp.zeros(shape, dtype=DATATYPE)
    k0, k1 = _key_jax(seed)
    key = jnp.stack([k0, k1])
    off = _offset_jax(offset_u64)
    if _host_aes_preferred() and ensure_aes_ctr_ffi():
        out = jax.ffi.ffi_call(
            "prix_aes128_ctr_u64",
            jax.ShapeDtypeStruct((n,), DATATYPE),
            vmap_method="sequential",
        )(key, off)
        return out.reshape(shape)

    def _cb(k, o):
        return aes128_ctr_np(
            np.asarray(k, dtype=np.uint64).reshape(2), int(np.asarray(o)), (n,)
        )

    out = jax.pure_callback(
        _cb,
        jax.ShapeDtypeStruct((n,), jnp.uint64),
        key,
        off,
        vmap_method="sequential",
    )
    return jax.lax.bitcast_convert_type(out.reshape(shape), DATATYPE)


def _aes128_ctr_soa_raw(
    seed, base_offset_u64, n_rows: int, row0, width: int, rows: int
):
    """Strided SoA AES-128-CTR stream `(width, rows)` via zero-copy XLA FFI."""
    w = int(width)
    r = int(rows)
    if w == 0 or r == 0:
        return jnp.zeros((w, r), dtype=DATATYPE)
    k0, k1 = _key_jax(seed)
    key = jnp.stack([k0, k1])
    base = _offset_jax(base_offset_u64)
    r0 = _offset_jax(row0)
    nr = jnp.uint64(n_rows)
    return jax.ffi.ffi_call(
        "prix_aes128_ctr_soa_u64",
        jax.ShapeDtypeStruct((w, r), DATATYPE),
        vmap_method="sequential",
    )(key, base, r0, nr)


_STREAM_JAX = {
    "aes128-ni": _aes128_ctr_raw,
    "chacha12": _chacha12_raw,
    "siphash24": _siphash24_raw,
}


class PRNGGenerator:
    """Counter-based PRG with a 128-bit key and matching host/device streams."""

    def __init__(self, seed=None, device=None):
        self.device = resolve_device(device)
        self._key = seed_to_key(seed)
        self._counter = 0

    def manual_seed(self, seed):
        """Resets the generator key from `seed` and resets the counter."""
        self._key = seed_to_key(seed)
        self._counter = 0
        return self

    @property
    def key(self):
        """Returns a copy of the 128-bit key as a `uint64[2]` array."""
        return self._key.copy()

    def next_offset(self, count=1):
        """Reserves `count` words and returns `(key, start_counter)`."""
        n = int(count)
        if n < 0:
            raise ValueError(f"PRNG count must be non-negative, got {n}")
        c = self._counter
        if c + n > (1 << 64):
            raise OverflowError("PRNGGenerator 64-bit counter exhausted")
        self._counter = c + n
        return self._key.copy(), np.uint64(c)

    def next_uint64(self, shape):
        """Draws `shape` uint64 words from the host stream and advances."""
        shape = _norm_shape(shape)
        n = _numel(shape)
        c = self._counter
        if c + n > (1 << 64):
            raise OverflowError("PRNGGenerator 64-bit counter exhausted")
        self._counter = c + n
        return stream_np(prng_tag(), self._key, c, shape)


def _prg_raw(seed, offset_u64, shape, prg=None):
    """Device PRG stream for inside `jax.jit` kernels.

    Uses the PRG tagged `prg` (default: the current one) and returns
    an int64 array of `shape`, bit-identical to `PRNGGenerator.next_uint64`.
    """
    return _STREAM_JAX[_tag_from_flag(prg)](seed, offset_u64, tuple(shape))


_PRG_CHUNK_U64 = 1 << 22


# `metal` is unused in the body: it is a static cache key, because `_prg_raw`
# reads `metal_active()` at trace time and must not reuse a CPU trace.
@functools.partial(
    jax.jit, static_argnames=("shape", "bitlength", "prg", "metal")
)
def _generate_kbit_jit(
    offset_u64, seed, shape, bitlength, prg=None, metal=False
):
    n = _numel(shape)
    chunk = _PRG_CHUNK_U64
    if n <= chunk:
        val = _prg_raw(seed, offset_u64, shape, prg=prg)
        if bitlength is not None and bitlength < 64:
            mask = jnp.int64((1 << int(bitlength)) - 1)
            val = val & mask
        return val
    off0 = _offset_jax(offset_u64)
    n_full = n // chunk

    def _draw_chunk(off, count):
        v = _prg_raw(seed, off, (count,), prg=prg)
        if bitlength is not None and bitlength < 64:
            v = v & jnp.int64((1 << int(bitlength)) - 1)
        return v

    def body(i, buf):
        off = off0 + i.astype(jnp.uint64) * jnp.uint64(chunk)
        return jax.lax.dynamic_update_slice(
            buf, _draw_chunk(off, chunk), (i * chunk,)
        )

    buf = jax.lax.fori_loop(0, n_full, body, jnp.zeros((n,), dtype=DATATYPE))
    rem = n - n_full * chunk
    if rem:
        off = off0 + jnp.uint64(n_full * chunk)
        buf = jax.lax.dynamic_update_slice(
            buf, _draw_chunk(off, rem), (n_full * chunk,)
        )
    return buf.reshape(shape)


@functools.partial(
    jax.jit, static_argnames=("shape", "is_binary", "prg", "metal")
)
def _przs_jit(c0, c1, s0, s1, shape, is_binary, prg=None, metal=False):
    u0 = _prg_raw(s0, c0, shape, prg=prg)
    u1 = _prg_raw(s1, c1, shape, prg=prg)
    return (u0 ^ u1) if is_binary else (u0 - u1)


def _normalize_shape(size):
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        return tuple(size[0])
    if len(size) == 1 and isinstance(size[0], int):
        return (size[0],)
    return tuple(size)


def _get_default_generator(generator=None, device=None):
    if generator is not None:
        return generator
    import prix

    local_gen = prix.generators.get("local")
    if isinstance(local_gen, PRNGGenerator):
        return local_gen
    return PRNGGenerator(seed=None, device=device)  # fresh 128-bit OS entropy


def generate_random_ring_element_np(
    *size, ring_size=(2**64), generator=None, device=None
):
    """Generates a random ring element array in NumPy."""
    shape = _normalize_shape(size)
    gen = _get_default_generator(generator, device)
    bits = gen.next_uint64(shape)
    if ring_size == 2**64:
        return bits.view(np.int64)
    return (bits % np.uint64(ring_size)).astype(np.int64) - (ring_size // 2)


def generate_kbit_random_tensor_np(
    *size, bitlength=None, generator=None, device=None
):
    """Generates a random k-bit integer array in `[0, 2^bitlength)` in NumPy."""
    shape = _normalize_shape(size)
    if bitlength is None or bitlength >= 64:
        return generate_random_ring_element_np(
            shape, generator=generator, device=device
        )
    if bitlength <= 0:
        return np.zeros(shape, dtype=np.int64)
    gen = _get_default_generator(generator, device)
    bits = gen.next_uint64(shape)
    mask = np.uint64((1 << int(bitlength)) - 1)
    return (bits & mask).view(np.int64)


def generate_random_ring_element(
    *size, ring_size=(2**64), generator=None, device=None, **kwargs
):
    """Generate a random element from the signed 64-bit ring Z_{2^64}."""
    shape = _normalize_shape(size)
    if ring_size == 2**64 and use_fused_kernels():
        gen = _get_default_generator(generator, device)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        key, offset_u64 = gen.next_offset(n)
        return to_jax(
            _generate_kbit_jit(
                offset_u64,
                key,
                shape,
                None,
                prg=prng_tag(),
                metal=metal_active(),
            ),
            device=device,
            dtype=DATATYPE,
        )
    arr_np = generate_random_ring_element_np(
        *size, ring_size=ring_size, generator=generator, device=device
    )
    return to_jax(arr_np, device=device, dtype=DATATYPE)


def generate_kbit_random_tensor(
    *size, bitlength=None, generator=None, device=None, **kwargs
):
    """Generate a random k-bit integer tensor in [0, 2^bitlength)."""
    shape = _normalize_shape(size)
    if (bitlength is None or bitlength > 0) and use_fused_kernels():
        gen = _get_default_generator(generator, device)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        key, offset_u64 = gen.next_offset(n)
        bl = None if (bitlength is None or bitlength >= 64) else int(bitlength)
        return to_jax(
            _generate_kbit_jit(
                offset_u64,
                key,
                shape,
                bl,
                prg=prng_tag(),
                metal=metal_active(),
            ),
            device=device,
            dtype=DATATYPE,
        )
    arr_np = generate_kbit_random_tensor_np(
        *size, bitlength=bitlength, generator=generator, device=device
    )
    return to_jax(arr_np, device=device, dtype=DATATYPE)

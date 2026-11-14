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
import fcntl
import functools
import hashlib
import inspect
import logging
import os
import platform
import secrets
import stat
import subprocess
import sys
import tempfile
import threading

import jax
import jax.numpy as jnp
import numpy as np

from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels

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
    "aes_ni": "aes128-ni",
    "aes-ni": "aes128-ni",
    "aes128-ni": "aes128-ni",
    "aes128_ni": "aes128-ni",
    "chacha": "chacha12",
    "chacha12": "chacha12",
    "siphash": "siphash24",
    "siphash24": "siphash24",
    "crypto": "siphash24",
}
PRNG_TAGS = ("aes128-ni", "chacha12", "siphash24")

# Resolution of "auto" agreed between the parties at prix.init (e.g. "chacha12"
# when one party has no AES-NI); keys "prng" and "fss_prg". Cleared by
# prix.uninit.
_AGREED = {}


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
_SESSION_PLATFORM = []


def _device_platform(device):
    """The platform of a device spec, or None if it names no device."""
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
    _SESSION_PLATFORM.clear()
    platform_name = _device_platform(device)
    if platform_name is not None:
        _SESSION_PLATFORM.append(platform_name)


def _backend_is_cpu():
    """Returns True if the session computes on CPU.

    That is the platform of `prix.init(device=...)`, else JAX's default
    backend (cached per process).
    """
    if _SESSION_PLATFORM:
        return _SESSION_PLATFORM[0] == "cpu"
    if not _BACKEND_IS_CPU:
        try:
            _BACKEND_IS_CPU.append(jax.default_backend() == "cpu")
        except Exception:
            return True
    return _BACKEND_IS_CPU[0]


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
        if agreed and _AGREED.get("prng"):
            return _AGREED["prng"]
        return (
            "aes128-ni"
            if (_backend_is_cpu() and aes_available())
            else "chacha12"
        )
    if name == "aes128-ni" and not aes_available():
        raise RuntimeError(
            "cfg.mpc.prng requests AES-128 but the AES-NI library is "
            f"unavailable ({_AES_ERROR or 'unknown reason'}); "
            "use prng: 'chacha12' or 'auto'"
        )
    return name


def prng_tag():
    """The concrete stream-PRG tag in effect now (see the module docstring)."""
    return resolve_prng_tag()


def _use_aes_ni():
    return prng_tag() == "aes128-ni"


def _tag_from_flag(tag):
    """Maps a PRG tag (None: the current one) to a concrete PRG tag."""
    if tag is None:
        return prng_tag()
    return resolve_prng_tag(tag)


# ----------------------------------------------------------------------------
# Seeds: 128-bit keys (k0, k1)
# ----------------------------------------------------------------------------


def fresh_seed():
    """128 bits of OS entropy (bytes)."""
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
# AES-NI library (csrc/aes_prng.c)
# ----------------------------------------------------------------------------

_AES_LIB = None
_AES_ERROR = None
_AES_INFO = {}
_AES_LOCK = threading.Lock()


def _aes_build_dirs(csrc_dir):
    dirs = []
    if os.environ.get("PRIX_CACHE_DIR"):
        dirs.append(os.environ["PRIX_CACHE_DIR"])
    dirs.append(csrc_dir)
    dirs.append(os.path.join(os.path.expanduser("~"), ".cache", "prix"))
    return dirs


def _aes_arch_flags():
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        return ["-march=armv8-a+crypto"]
    return ["-maes", "-msse2"]


def _compile_aes(c_path, so_path):
    """Compiles into a temp file and renames atomically; returns (ok, log)."""
    logs = []
    d = os.path.dirname(so_path)
    arch_flags = _aes_arch_flags()
    for flags in (["-fopenmp"], []):
        fd, tmp = tempfile.mkstemp(prefix=".libprix_aes-", suffix=".so", dir=d)
        os.close(fd)
        cmd = [
            "gcc",
            "-O3",
            *arch_flags,
            "-fPIC",
            "-shared",
            *flags,
            c_path,
            "-o",
            tmp,
        ]
        try:
            res = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300
            )
            ok = res.returncode == 0
            err = res.stderr.strip()
        except Exception as e:  # gcc missing, timeout, ...
            ok, err = False, str(e)
        if ok:
            os.replace(tmp, so_path)
            return True, "\n".join(logs)
        logs.append(f"`{' '.join(cmd)}` failed: {err}")
        if os.path.exists(tmp):
            os.unlink(tmp)
    return False, "\n".join(logs)


def _bind_aes(lib):
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    sz, ci = ctypes.c_size_t, ctypes.c_int
    sigs = {
        "prix_aes_supported": ([], ci),
        "prix_aes_vaes": ([], ci),
        "prix_aes_openmp": ([], ci),
        "prix_aes_set_threads": ([ci], None),
        "prix_aes128_ctr_u64": (
            [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, u64_p, sz],
            None,
        ),
        "prix_aes128_prg2": ([u64_p, u64_p, u64_p, u64_p, u64_p, sz], None),
        "prix_aes128_prg4": (
            [u64_p, u64_p, u64_p, i64_p, u64_p, u64_p, i64_p, sz],
            None,
        ),
        "prix_aes128_dpf_gen": ([u64_p, u64_p, u64_p, u64_p, sz, ci], ci),
        "prix_aes128_dpf_gen_et": ([u64_p, u64_p, u64_p, u64_p, sz, ci], ci),
        "prix_aes128_dpf_eval_lt": (
            [u64_p, u64_p, u64_p, u64_p, sz, sz, ci, ci],
            ci,
        ),
        "prix_aes128_dpf_eval_lt_et": (
            [u64_p, u64_p, u64_p, u64_p, sz, sz, ci, ci],
            ci,
        ),
        "prix_aes128_dcf_gen_arith": (
            [u64_p, u64_p, u64_p, u64_p, i64_p, i64_p, sz, ci],
            ci,
        ),
        "prix_aes128_dcf_eval_arith": (
            [u64_p, u64_p, u64_p, i64_p, i64_p, i64_p, sz, ci, ci],
            ci,
        ),
        "prix_aes128_grotto_parities": (
            [u64_p, u64_p, u64_p, u64_p, ctypes.c_void_p, sz, ci, ci, ci, ci],
            ci,
        ),
        "prix_aes128_vdcf_gen": (
            [u64_p, i64_p, u64_p, u64_p, u64_p, i64_p, i64_p, sz, ci, ci],
            ci,
        ),
        "prix_aes128_vdcf_eval": (
            [u64_p, u64_p, u64_p, i64_p, i64_p, i64_p, sz, sz, ci, ci, ci],
            ci,
        ),
        "prix_aes128_spline_eval": (
            [
                i64_p,
                i64_p,
                u64_p,
                u64_p,
                i64_p,
                i64_p,
                u64_p,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                sz,
                sz,
                ci,
                ci,
                ci,
                ci,
                ci,
                ci,
            ],
            ci,
        ),
        "prix_aes128_dpf_one_hot_gen": (
            [u64_p, u64_p, u64_p, u64_p, i64_p, sz, ci],
            ci,
        ),
        "prix_aes128_dpf_one_hot_eval": (
            [u64_p, u64_p, u64_p, i64_p, i64_p, sz, ci, ci, sz],
            ci,
        ),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(
            lib, name
        )  # AttributeError on non-x86 builds (empty library)
        fn.argtypes = argtypes
        fn.restype = restype


def _aes_threads():
    if _FORK_STATE["unsafe_child"]:
        return 1
    v = os.environ.get("PRIX_AES_THREADS")
    if v:
        return max(1, int(v))
    return max(1, min(8, os.cpu_count() or 1))


# OpenMP (libgomp) is not fork-safe: a child forked from a process whose
# OpenMP thread pool exists deadlocks in its first parallel region. The pool
# exists once the AES kernels (or torch, which shares the runtime) ran a
# parallel region, so a parent that loaded the AES library or imported torch is
# treated as unsafe; its forked children run the AES kernels single-threaded
# (serial code path, no pool). `prix.run`'s default start method avoids fork in
# that case (launcher).
_FORK_STATE = {"parent_unsafe": False, "unsafe_child": False}


def openmp_fork_unsafe():
    """Returns True if a forked child must not enter OpenMP parallel regions."""
    return (
        bool(_AES_LIB) or "torch" in sys.modules or _FORK_STATE["unsafe_child"]
    )


def _before_fork():
    _FORK_STATE["parent_unsafe"] = openmp_fork_unsafe()


def _after_fork_in_child():
    if _FORK_STATE["parent_unsafe"]:
        _FORK_STATE["unsafe_child"] = True
        _AES_INFO["threads_note"] = (
            "single-threaded: forked from a process with an OpenMP pool "
            "(not fork-safe)"
        )
        if _AES_LIB:
            _AES_INFO["threads"] = 1
            _AES_LIB.prix_aes_set_threads(1)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork, after_in_child=_after_fork_in_child
    )


def _get_aes_lib():
    """Loads (building on first use) the x86-64 AES-NI shared library.

    Its file name carries a hash of the C source, so a stale build is never
    loaded. It is built into the package's `csrc/` directory, or
    `$PRIX_CACHE_DIR` (tried first if set) / `~/.cache/prix` when that is
    read-only. Build failures and a CPU without AES-NI (CPUID) are logged and
    make this return `False`; callers that need AES then raise (nothing falls
    back silently).
    """
    global _AES_LIB, _AES_ERROR
    if _AES_LIB is not None:
        return _AES_LIB
    with _AES_LOCK:
        if _AES_LIB is not None:
            return _AES_LIB
        lib, errors = None, []
        csrc_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "csrc"
        )
        c_path = os.path.join(csrc_dir, "aes_prng.c")
        if os.path.exists(c_path):
            with open(c_path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()[:16]
                so_name = f"libprix_aes-{digest}.so"
            for d in _aes_build_dirs(csrc_dir):
                so_path = os.path.join(d, so_name)
                try:
                    if not os.path.exists(so_path):
                        os.makedirs(d, exist_ok=True)
                        if not os.access(d, os.W_OK):
                            errors.append(f"{d} is not writable")
                            continue
                        ok, log = _compile_aes(c_path, so_path)
                        if not ok:
                            errors.append(log)
                            continue
                    cand = ctypes.CDLL(so_path)
                    _bind_aes(cand)
                    lib = cand
                    _AES_INFO["path"] = so_path
                    break
                except Exception as err:
                    errors.append(f"{so_path}: {err}")
        else:
            errors.append(f"{c_path} not found")
        if lib is not None and not lib.prix_aes_supported():
            lib = None
            errors.append("this CPU does not support AES-NI (CPUID)")
        if lib is None:
            _AES_ERROR = "; ".join(errors) or "unknown error"
            logging.warning(
                f"PriX: the AES-NI PRG is unavailable: {_AES_ERROR}"
            )
            _AES_LIB = False
            return _AES_LIB
        _AES_INFO["arch"] = platform.machine()
        _AES_INFO["vaes"] = bool(lib.prix_aes_vaes())
        _AES_INFO["openmp"] = bool(lib.prix_aes_openmp())
        _AES_INFO["threads"] = _aes_threads() if _AES_INFO["openmp"] else 1
        lib.prix_aes_set_threads(int(_AES_INFO["threads"]))
        _AES_LIB = lib
        return _AES_LIB


def aes_available():
    """Returns whether the hardware AES library is available."""
    return bool(_get_aes_lib())


def aes_info():
    """Returns path, arch, VAES/OpenMP support, and thread count of AES lib."""
    return dict(_AES_INFO) if aes_available() else {}


def _require_aes():
    lib = _get_aes_lib()
    if not lib:
        raise RuntimeError(f"the AES-NI PRG is unavailable: {_AES_ERROR}")
    return lib


def check_aes_rc(rc, name):
    """Raises `RuntimeError` if C kernel return code `rc` is non-zero."""
    if rc is not None and int(rc) != 0:
        raise RuntimeError(
            f"{name} failed with code {int(rc)} "
            "(invalid arguments or out of memory)"
        )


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
    m = np.uint64(int(offset_u64) & _M64) + np.arange(n, dtype=np.uint64)
    return _siphash24_core(np.uint64(k0), np.uint64(k1), m, np).reshape(shape)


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


def _chacha_stream_words(kw, blk, xp):
    """Computes the 16 output words of ChaCha12 blocks `blk`.

    `blk` holds uint64 block counters in words 12-13 under the 128-bit key
    words `kw` (4 x uint32).
    """
    u32 = xp.uint32
    z = xp.zeros(blk.shape, dtype=u32)
    init = (
        [z + u32(c) for c in _CHACHA_TAU]
        + [z + kw[i % 4] for i in range(8)]
        + [blk.astype(u32), (blk >> xp.uint64(32)).astype(u32)]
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

    if xp is np:
        for _ in range(_CHACHA_STREAM_ROUNDS // 2):
            x = double_round(x)
    else:  # a loop keeps the XLA graph (and its compile time) small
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
    lo = xp.stack(w[0::2], axis=1).astype(xp.uint64)
    hi = xp.stack(w[1::2], axis=1).astype(xp.uint64)
    return (lo | (hi << xp.uint64(32))).reshape(-1)


def _chacha12_np(seed, offset_u64, shape):
    """Host ChaCha12 stream: word i is 64-bit word (i mod 8) of block i // 8."""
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
    with np.errstate(over="ignore"):
        words = _chacha_words_to_u64(_chacha_stream_words(kw, blk, np), np)
    return words[start : start + n].reshape(shape)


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
    k0, k1 = _key_jax(seed)
    kw = [
        k0.astype(jnp.uint32),
        (k0 >> jnp.uint64(32)).astype(jnp.uint32),
        k1.astype(jnp.uint32),
        (k1 >> jnp.uint64(32)).astype(jnp.uint32),
    ]
    off = _offset_jax(offset_u64)
    start = (off & jnp.uint64(7)).astype(jnp.int32)
    nb = (n + 7) // 8 + 1  # static block count covering any start in [0, 8)
    blk = (off >> jnp.uint64(3)) + jnp.arange(nb, dtype=jnp.uint64)
    words = _chacha_words_to_u64(_chacha_stream_words(kw, blk, jnp), jnp)
    out = jax.lax.dynamic_slice(words, (start,), (n,))
    return jax.lax.bitcast_convert_type(out.reshape(shape), DATATYPE)


def _aes128_ctr_raw(seed, offset_u64, shape):
    """Device AES-128-CTR via `jax.pure_callback` (matches host streams)."""
    n = _numel(shape)
    k0, k1 = _key_jax(seed)
    key = jnp.stack([k0, k1])
    off = _offset_jax(offset_u64)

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
        c = self._counter
        self._counter += int(count)
        return self._key.copy(), np.uint64(c)

    def next_uint64(self, shape):
        """Draws `shape` uint64 words from the host stream and advances."""
        shape = _norm_shape(shape)
        n = _numel(shape)
        c = self._counter
        self._counter += n
        return stream_np(prng_tag(), self._key, c, shape)

    def next_permutation(self, n):
        """Draws a uniform random permutation of `0 .. n - 1`."""
        n = int(n)
        keys = self.next_uint64((n,))
        return np.argsort(keys, kind="stable").astype(np.int64)


# Kernels that draw randomness inside `jax.jit` resolve the PRG tag when they
# are traced. The kernels in this module take the tag as a static argument;
# `prng_jit` gives other kernels a compiled variant per (stream tag, FSS tag)
# so changing cfg.mpc.prng / fss_prg always re-traces.
_TRACED_PRNG = [None]


def _fss_tag_or_none():
    try:
        from prix.fss import fss_prg_tag

        return fss_prg_tag()
    except Exception:
        return None


def sync_prng_mode():
    """Clears JAX compilation caches if the resolved PRG tags changed.

    `prix.init` and `prix.dealer` call this so that no compiled kernel keeps
    a PRG that is no longer selected.
    """
    cur = (prng_tag(), _fss_tag_or_none())
    if _TRACED_PRNG[0] is not None and _TRACED_PRNG[0] != cur:
        jax.clear_caches()
    _TRACED_PRNG[0] = cur


_DEV_SCALAR_CACHE = {}
_DEV_SCALAR_LOCK = threading.Lock()
_COMPILE_LOCK_THREAD = threading.RLock()
_COMPILE_LOCK_TLS = threading.local()
_COMPILE_LOCK_FD = None


def _contains_tracer(x):
    if isinstance(x, jax.core.Tracer):
        return True
    if isinstance(x, (tuple, list)):
        return any(_contains_tracer(v) for v in x)
    if isinstance(x, dict):
        return any(_contains_tracer(v) for v in x.values())
    return False


def _has_tracer(args, kwargs):
    """Returns True if any leaf in `(args, kwargs)` is a JAX Tracer."""
    for a in args:
        if _contains_tracer(a):
            return True
    if kwargs:
        for v in kwargs.values():
            if _contains_tracer(v):
                return True
    return False


def _find_jax_array(x):
    if isinstance(x, jax.Array):
        return x
    if isinstance(x, (tuple, list)):
        for v in x:
            r = _find_jax_array(v)
            if r is not None:
                return r
    elif isinstance(x, dict):
        for v in x.values():
            r = _find_jax_array(v)
            if r is not None:
                return r
    return None


def _ref_scalar_sharding(args, kwargs):
    """Returns a scalar-compatible JAX sharding matching `args`/`kwargs`."""
    ref = _find_jax_array(args)
    if ref is None and kwargs:
        ref = _find_jax_array(kwargs)
    if ref is None:
        return None
    sh = getattr(ref, "sharding", None)
    if sh is None:
        return None
    mesh = getattr(sh, "mesh", None)
    if mesh is not None:
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    devs = getattr(sh, "device_set", None)
    if devs and len(devs) == 1:
        return jax.sharding.SingleDeviceSharding(next(iter(devs)))
    return None


_INT32_SCALAR_PARAMS = frozenset(
    {"party_id", "j_depth", "j_depth_i32", "nbits_i32", "f_i32", "J_i32"}
)


def _promote_scalar_val(val, sh, allow_py_int=False):
    """Places small bool or allowed int32 scalars onto JAX devices once."""
    if isinstance(val, (jax.Array, np.ndarray, jax.core.Tracer)):
        return val
    if isinstance(val, (bool, np.bool_)):
        np_dtype = np.bool_
        v = bool(val)
    elif isinstance(val, np.int32) and -64 <= int(val) <= 64:
        np_dtype = np.int32
        v = int(val)
    elif (
        allow_py_int
        and isinstance(val, int)
        and not isinstance(val, bool)
        and -64 <= val <= 64
    ):
        np_dtype = np.int32
        v = int(val)
    else:
        return val
    sh_key = sh
    if sh_key is not None:
        try:
            hash(sh_key)
        except TypeError:
            sh = None
            sh_key = None
    key = (sh_key, np_dtype.__name__, v)
    with _DEV_SCALAR_LOCK:
        cached = _DEV_SCALAR_CACHE.get(key)
        if cached is not None and not cached.is_deleted():
            return cached
        arr_np = np.asarray(v, dtype=np_dtype)
        dev_val = (
            jax.device_put(arr_np, sh)
            if sh is not None
            else jax.device_put(arr_np)
        )
        if len(_DEV_SCALAR_CACHE) >= 2048:
            _DEV_SCALAR_CACHE.clear()
        _DEV_SCALAR_CACHE[key] = dev_val
        return dev_val


def _static_spec(fn, static_argnames):
    """Maps static and small int32 parameter names to indices and sets."""
    names = frozenset(static_argnames)
    sig = inspect.signature(fn)
    idxs = frozenset(
        i for i, name in enumerate(sig.parameters) if name in names
    )
    i32_names = _INT32_SCALAR_PARAMS - names
    i32_idxs = frozenset(
        i for i, name in enumerate(sig.parameters) if name in i32_names
    )
    return idxs, names, i32_idxs, i32_names


def _promote_nonstatic_scalars(args, kwargs, static_spec):
    """Promotes small bool and allowed int32 dynamic scalars to devices."""
    static_idxs, static_names, i32_idxs, i32_names = static_spec
    has_scalar = False
    for i, a in enumerate(args):
        if i not in static_idxs and isinstance(
            a, (bool, np.bool_, int, np.int32)
        ):
            has_scalar = True
            break
    if not has_scalar and kwargs:
        for k, v in kwargs.items():
            if k not in static_names and isinstance(
                v, (bool, np.bool_, int, np.int32)
            ):
                has_scalar = True
                break
    if not has_scalar:
        return args, kwargs
    sh = _ref_scalar_sharding(args, kwargs)
    new_args = tuple(
        a
        if i in static_idxs
        else _promote_scalar_val(a, sh, allow_py_int=(i in i32_idxs))
        for i, a in enumerate(args)
    )
    if not kwargs:
        return new_args, kwargs
    new_kwargs = {
        k: (
            v
            if k in static_names
            else _promote_scalar_val(v, sh, allow_py_int=(k in i32_names))
        )
        for k, v in kwargs.items()
    }
    return new_args, new_kwargs


def _compile_lock_enabled():
    """Returns True when cold-miss cross-process compile locking is enabled."""
    if os.environ.get("PRIX_COMPILE_LOCK", "1") == "0":
        return False
    if os.environ.get("PRIX_COMPILATION_CACHE", "1") == "0":
        return False
    return bool(
        os.environ.get("JAX_COMPILATION_CACHE_DIR")
        or getattr(jax.config, "jax_compilation_cache_dir", None)
    )


def _get_compile_lock_fd():
    """Opens a per-user lockfile fd for cold-miss compilation dedup."""
    global _COMPILE_LOCK_FD
    if _COMPILE_LOCK_FD is not None:
        return _COMPILE_LOCK_FD if _COMPILE_LOCK_FD >= 0 else None
    uid = os.getuid() if hasattr(os, "getuid") else 0
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    lock_dir = (
        os.path.join(runtime_dir, "prix")
        if runtime_dir
        else os.path.join(tempfile.gettempdir(), f"prix_lock_{uid}")
    )
    lock_path = os.path.join(lock_dir, "compile.lock")
    try:
        os.makedirs(lock_dir, mode=0o700, exist_ok=True)
        st = os.lstat(lock_dir)
        if (
            not stat.S_ISDIR(st.st_mode)
            or stat.S_ISLNK(st.st_mode)
            or st.st_uid != uid
        ):
            _COMPILE_LOCK_FD = -1
            return None
        os.chmod(lock_dir, 0o700)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(lock_path, flags | nofollow, 0o600)
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_uid != uid:
            os.close(fd)
            _COMPILE_LOCK_FD = -1
            return None
        _COMPILE_LOCK_FD = fd
        return fd
    except OSError:
        return None


def _val_sig(x):
    if isinstance(x, jax.Array):
        sh = x.sharding
        try:
            hash(sh)
        except TypeError:
            sh = id(sh)
        return ("jax", x.shape, str(x.dtype), sh)
    if isinstance(x, np.ndarray):
        return ("np", x.shape, str(x.dtype))
    if isinstance(x, (bool, np.bool_)):
        return ("bool",)
    if isinstance(x, (int, np.integer)):
        return ("int", type(x).__name__)
    if isinstance(x, (float, np.floating)):
        return ("float", type(x).__name__)
    if isinstance(x, tuple):
        return ("tuple", tuple(_val_sig(v) for v in x))
    if isinstance(x, list):
        return ("list", tuple(_val_sig(v) for v in x))
    if isinstance(x, dict):
        return ("dict", tuple((k, _val_sig(v)) for k, v in sorted(x.items())))
    if x is None:
        return ("none",)
    return ("other", type(x).__name__)


def _static_val_sig(x):
    try:
        hash(x)
        return ("static", type(x).__name__, x)
    except TypeError:
        return ("static_repr", type(x).__name__, repr(x))


def _call_sig(args, kwargs, static_spec):
    static_idxs, static_names = static_spec[:2]
    pos_sig = tuple(
        _static_val_sig(a) if i in static_idxs else _val_sig(a)
        for i, a in enumerate(args)
    )
    if not kwargs:
        return (pos_sig, ())
    kw_sig = tuple(
        (k, _static_val_sig(v) if k in static_names else _val_sig(v))
        for k, v in sorted(kwargs.items())
    )
    return (pos_sig, kw_sig)


def _run_with_compile_lock(fn, *args, **kwargs):
    with _COMPILE_LOCK_THREAD:
        depth = getattr(_COMPILE_LOCK_TLS, "depth", 0)
        _COMPILE_LOCK_TLS.depth = depth + 1
        fd = _get_compile_lock_fd() if depth == 0 else None
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            return fn(*args, **kwargs)
        finally:
            _COMPILE_LOCK_TLS.depth = depth
            if fd is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)


def _locked_jit_call(jf, state, static_spec, args, kwargs):
    if _has_tracer(args, kwargs):
        return jf(*args, **kwargs)
    args, kwargs = _promote_nonstatic_scalars(args, kwargs, static_spec)
    if not _compile_lock_enabled():
        return jf(*args, **kwargs)
    sig = _call_sig(args, kwargs, static_spec)
    state_lock = state["lock"]
    seen = state["seen"]
    with state_lock:
        csz = jf._cache_size()
        if csz < state["last_csz"]:
            seen.clear()
        state["last_csz"] = csz
        hit = sig in seen
    if hit:
        return jf(*args, **kwargs)
    with _COMPILE_LOCK_THREAD:
        with state_lock:
            csz = jf._cache_size()
            if csz < state["last_csz"]:
                seen.clear()
            hit = sig in seen
        if hit:
            return jf(*args, **kwargs)
        res = _run_with_compile_lock(jf, *args, **kwargs)
        with state_lock:
            seen.add(sig)
            state["last_csz"] = jf._cache_size()
        return res


def prng_jit(fn=None, *, static_argnames=()):
    """`jax.jit` with one compiled variant per `(stream_prg, fss_prg)` pair."""

    def deco(f):
        cache = {}
        seen = {}
        cache_lock = threading.Lock()
        static_spec = _static_spec(f, static_argnames)

        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            key = (prng_tag(), _fss_tag_or_none())
            with cache_lock:
                jf = cache.get(key)
                if jf is None:
                    jf = jax.jit(f, static_argnames=static_argnames)
                    cache[key] = jf
                    seen[key] = {
                        "seen": set(),
                        "last_csz": 0,
                        "lock": threading.Lock(),
                    }
                state = seen[key]
            return _locked_jit_call(jf, state, static_spec, args, kwargs)

        wrapper._prng_jit_cache = cache
        return wrapper

    return deco(fn) if fn is not None else deco


def locked_jit(fn=None, *, static_argnames=()):
    """`jax.jit` with scalar device promotion and cold-miss compile lock."""

    def deco(f):
        jf = jax.jit(f, static_argnames=static_argnames)
        static_spec = _static_spec(f, static_argnames)
        state = {"seen": set(), "last_csz": 0, "lock": threading.Lock()}

        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            return _locked_jit_call(jf, state, static_spec, args, kwargs)

        wrapper._jit = jf
        wrapper._cache_size = jf._cache_size
        wrapper.clear_cache = jf.clear_cache
        return wrapper

    return deco(fn) if fn is not None else deco


def _prg_raw(seed, offset_u64, shape, prg=None):
    """Device PRG stream for inside `jax.jit` kernels.

    Uses the PRG tagged `prg` (default: the current one) and returns
    an int64 array of `shape`, bit-identical to `PRNGGenerator.next_uint64`.
    """
    return _STREAM_JAX[_tag_from_flag(prg)](seed, offset_u64, tuple(shape))


_PRG_CHUNK_U64 = 1 << 22


@functools.partial(jax.jit, static_argnames=("shape", "bitlength", "prg"))
def _generate_kbit_jit(offset_u64, seed, shape, bitlength, prg=None):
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


@functools.partial(jax.jit, static_argnames=("shape", "is_binary", "prg"))
def _przs_jit(c0, c1, s0, s1, shape, is_binary, prg=None):
    u0 = _prg_raw(s0, c0, shape, prg=prg)
    u1 = _prg_raw(s1, c1, shape, prg=prg)
    return (u0 ^ u1) if is_binary else (u0 - u1)


def _normalize_shape(size):
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        return tuple(size[0])
    if len(size) == 1 and isinstance(size[0], int):
        return (size[0],)
    return tuple(size)


def random(seed, shape, device=None):
    """Deterministic random ring element generator from integer/array seed."""
    if isinstance(seed, PRNGGenerator):
        gen = seed
    else:
        gen = PRNGGenerator(seed=seed, device=device)
    bits = gen.next_uint64(tuple(shape))
    return to_jax(bits.view(np.int64), device=device, dtype=DATATYPE)


def _get_default_generator(generator=None, device=None):
    if generator is not None:
        return generator
    import prix

    local_gen = prix.generators.get("local")
    if isinstance(local_gen, PRNGGenerator):
        return local_gen
    dev_key = (
        "cuda"
        if (device is not None and "cuda" in str(device).lower())
        else "cpu"
    )
    if isinstance(local_gen, dict) and dev_key in local_gen:
        return local_gen[dev_key]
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
            _generate_kbit_jit(offset_u64, key, shape, None, prg=prng_tag()),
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
            _generate_kbit_jit(offset_u64, key, shape, bl, prg=prng_tag()),
            device=device,
            dtype=DATATYPE,
        )
    arr_np = generate_kbit_random_tensor_np(
        *size, bitlength=bitlength, generator=generator, device=device
    )
    return to_jax(arr_np, device=device, dtype=DATATYPE)


def generate_permutation(size, generator=None, device=None, **kwargs):
    """Generate a random permutation and its inverse."""
    if isinstance(size, (tuple, list)):
        size = size[0]
    gen = _get_default_generator(generator, device)
    perm_np = gen.next_permutation(int(size))
    inv_perm_np = _invert_permutation(perm_np)
    return to_jax(perm_np, device=device, dtype=DATATYPE), to_jax(
        inv_perm_np, device=device, dtype=DATATYPE
    )


def _invert_permutation(perm_np):
    """O(n) inverse of a permutation (cheaper than argsort's O(n log n))."""
    inv = np.empty_like(perm_np)
    inv[perm_np] = np.arange(perm_np.shape[0], dtype=perm_np.dtype)
    return inv


@functools.lru_cache(maxsize=10)
def chebyshev_series(func, width, terms):
    """Computes Chebyshev coefficients for `func` on `[-width, width]`."""
    n_range = jnp.arange(start=0, stop=terms, dtype=jnp.float32)
    x = width * jnp.cos((n_range + 0.5) * np.pi / terms)
    y = func(x)
    cos_term = jnp.cos(jnp.outer(n_range, n_range + 0.5) * np.pi / terms)
    coeffs = (2.0 / terms) * jnp.sum(y * cos_term, axis=1)
    return coeffs


@functools.lru_cache(maxsize=16)
def fourier_series(func, width, terms, step=1e-4):
    """Computes Fourier coefficients `(alpha, beta_cos, beta_sin)`."""
    n_range = np.arange(1, int(terms) + 1, dtype=np.float64)
    x = np.arange(-float(width), float(width), float(step), dtype=np.float64)
    npx = np.pi * np.outer(n_range, x) / float(width)
    y = np.asarray(func(x), dtype=np.float64)
    cos_npx = np.cos(npx)
    sin_npx = np.sin(npx)
    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    alpha = float(trapz(y, x) / (2.0 * float(width)))
    beta_cos = jnp.asarray(
        trapz(y[None, :] * cos_npx, x, axis=-1) / float(width),
        dtype=jnp.float32,
    )
    beta_sin = jnp.asarray(
        trapz(y[None, :] * sin_npx, x, axis=-1) / float(width),
        dtype=jnp.float32,
    )
    return alpha, beta_cos, beta_sin

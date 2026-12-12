#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""JAX JIT decorators with PRG caching, scalar promotion, and compile lock."""

import fcntl
import functools
import inspect
import os
import stat
import tempfile
import threading
import types

import jax
import numpy as np

# Kernels that draw randomness inside `jax.jit` resolve the PRG tag when they
# are traced. `prng_jit` gives kernels a compiled variant per (stream tag, FSS
# tag) so changing cfg.mpc.prng / fss_prg always re-traces.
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
    from prix.random import prng_tag
    from prix.runtime.metal_loader import metal_active

    cur = (prng_tag(), _fss_tag_or_none(), metal_active())
    if _TRACED_PRNG[0] is not None and _TRACED_PRNG[0] != cur:
        jax.clear_caches()
    _TRACED_PRNG[0] = cur


_DEV_SCALAR_CACHE = {}
_DEV_SCALAR_LOCK = threading.Lock()
_COMPILE_LOCK_THREAD = threading.RLock()
_COMPILE_LOCK_TLS = threading.local()
_COMPILE_LOCK_FD = None


def _reset_compile_lock_after_fork():
    """Close inherited compile-lock fd in forked child so flock is per-proc."""
    global _COMPILE_LOCK_FD
    fd = _COMPILE_LOCK_FD
    _COMPILE_LOCK_FD = None
    if fd is not None and fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_compile_lock_after_fork)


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


def _single_device_sharding(dev):
    maker = getattr(jax.sharding, "make_single_device_sharding", None)
    if maker is not None:
        return maker(dev)
    return jax.sharding.SingleDeviceSharding(dev)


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
        return _single_device_sharding(next(iter(devs)))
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
    """`jax.jit` keyed by `(stream_prg, fss_prg, metal)`."""
    from prix.random import prng_tag
    from prix.runtime.metal_loader import metal_active

    def deco(f):
        cache = {}
        seen = {}
        cache_lock = threading.Lock()
        static_spec = _static_spec(f, static_argnames)

        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            key = (prng_tag(), _fss_tag_or_none(), metal_active())
            with cache_lock:
                jf = cache.get(key)
                if jf is None:
                    m_sfx = "_mtl" if key[2] else ""
                    name = f"{f.__name__}_{key[0]}_{key[1]}{m_sfx}".replace(
                        "-", "_"
                    )
                    f_copy = types.FunctionType(
                        f.__code__,
                        f.__globals__,
                        name,
                        f.__defaults__,
                        f.__closure__,
                    )
                    f_copy.__kwdefaults__ = f.__kwdefaults__
                    jf = jax.jit(f_copy, static_argnames=static_argnames)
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

        wrapper._cache_size = jf._cache_size
        wrapper.clear_cache = jf.clear_cache
        return wrapper

    return deco(fn) if fn is not None else deco

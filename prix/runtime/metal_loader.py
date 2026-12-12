#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Build, verify, and load the Apple Silicon Metal/MPS + Accelerate library."""

import ctypes
import fcntl
import hashlib
import logging
import os
import platform
import stat
import subprocess
import sys
import tempfile
import threading

from prix.runtime.csrc_loader import _aes_build_dirs
from prix.runtime.csrc_loader import _check_safe_path
from prix.runtime.csrc_loader import _xla_ffi_include_dir

_METAL_LIB = None
_METAL_ERROR = None
_METAL_INFO = {}
_METAL_GPU_OK = False
_METAL_MATMUL_FFI_REGISTERED = False
_ACCEL_MATMUL_FFI_REGISTERED = False
_METAL_LOCK = threading.Lock()

# Active session accelerator: True (Metal), False (non-Metal), None (use env).
_SESSION_METAL = [None]


def _after_fork_in_child():
    """Discard inherited parent Metal/ObjC handles after os.fork()."""
    global _METAL_LIB, _METAL_ERROR, _METAL_GPU_OK, _METAL_LOCK
    global _METAL_MATMUL_FFI_REGISTERED, _ACCEL_MATMUL_FFI_REGISTERED
    was_gpu_ok = _METAL_GPU_OK
    _METAL_LOCK = threading.Lock()
    _METAL_GPU_OK = False
    _METAL_MATMUL_FFI_REGISTERED = False
    _ACCEL_MATMUL_FFI_REGISTERED = False
    _METAL_INFO.clear()
    if was_gpu_ok:
        _METAL_ERROR = (
            "Metal GPU cannot be used in a forked child after parent "
            "initialization; use start_method='spawn'"
        )
        _METAL_INFO["gpu"] = False
    else:
        _METAL_LIB = None
        _METAL_ERROR = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def is_apple_silicon() -> bool:
    """Returns True when running on macOS ARM64 (Apple Silicon)."""
    return sys.platform == "darwin" and platform.machine().lower() in (
        "arm64",
        "aarch64",
    )


def _metal_env_requested() -> bool:
    return os.environ.get("PRIX_DEVICE", "").strip().lower() in (
        "metal",
        "metal:0",
        "mps",
        "mps:0",
    )


def set_metal_session(active: bool | None) -> None:
    """Sets whether the active PriX session offloads compute to Metal."""
    _SESSION_METAL[0] = None if active is None else bool(active)


def metal_session_requested() -> bool:
    """Returns True if Metal offload is requested via session device or env."""
    if _SESSION_METAL[0] is not None:
        return bool(_SESSION_METAL[0])
    return _metal_env_requested()


def metal_fork_unsafe() -> bool:
    """Returns True once Metal/Accelerate ObjC runtime is loaded in-process."""
    return bool(_METAL_LIB)


def metal_min_elems() -> int:
    """Minimum element count for Metal FSS/PRNG dispatch."""
    raw = os.environ.get("PRIX_METAL_MIN_ELEMS")
    if raw is not None:
        return max(0, int(raw))
    return 4096


def metal_matmul_min_ops() -> int:
    """Minimum M*K*N multiply-adds for Metal matmul dispatch."""
    raw = os.environ.get("PRIX_METAL_MIN_OPS")
    if raw is not None:
        return max(0, int(raw))
    return 1 << 18


def metal_matmul_impl_code() -> int:
    """Returns Metal matmul mode: 0=auto, 1=mps_f32, 2=msl_u64."""
    raw = os.environ.get("PRIX_METAL_MATMUL_IMPL", "auto").strip().lower()
    if raw == "mps_f32":
        return 1
    if raw == "msl_u64":
        return 2
    if raw == "auto":
        return 0
    raise ValueError(
        f"unknown PRIX_METAL_MATMUL_IMPL {raw!r}; expected 'auto', "
        "'mps_f32', or 'msl_u64'"
    )


def _compile_metal(mm_path, dylib_path, ffi_inc=None):
    """Compiles metal_backend.mm into a dylib atomically; returns (ok, log)."""
    d = os.path.dirname(dylib_path)
    fd, tmp = tempfile.mkstemp(prefix=".libprix_metal-", suffix=".dylib", dir=d)
    os.close(fd)
    cmd = [
        "clang++",
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-fobjc-arc",
        "-ObjC++",
    ]
    if ffi_inc:
        cmd.extend(["-I", ffi_inc, "-DPRIX_HAS_XLA_FFI=1"])
    cmd.extend(
        [
            mm_path,
            "-framework",
            "Metal",
            "-framework",
            "MetalPerformanceShaders",
            "-framework",
            "Foundation",
            "-framework",
            "Accelerate",
            "-o",
            tmp,
        ]
    )
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        ok = res.returncode == 0
        err = res.stderr.strip()
    except Exception as e:  # noqa: BLE001
        ok, err = False, str(e)
    if ok:
        os.chmod(tmp, 0o700)
        os.replace(tmp, dylib_path)
        return True, ""
    if os.path.exists(tmp):
        os.unlink(tmp)
    return False, f"`{' '.join(cmd)}` failed: {err}"


def _bind_metal(lib):
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    sz, ci, u64 = ctypes.c_size_t, ctypes.c_int, ctypes.c_uint64
    sigs = {
        "prix_metal_init": ([ctypes.c_char_p], ci),
        "prix_metal_available": ([], ci),
        "prix_metal_last_error": ([], ctypes.c_char_p),
        "prix_metal_device_name": ([], ctypes.c_char_p),
        "prix_metal_working_set_bytes": ([], u64),
        "prix_metal_unified_memory": ([], ci),
        "prix_metal_has_ffi": ([], ci),
        "prix_accelerate_int64_matmul": (
            [i64_p, i64_p, i64_p, sz, sz, sz, sz, sz],
            ci,
        ),
        "prix_metal_int64_matmul": (
            [i64_p, i64_p, i64_p, sz, sz, sz, sz, sz, ci],
            ci,
        ),
        "prix_metal_int64_conv2d": (
            [
                i64_p,
                i64_p,
                i64_p,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                sz,
                ci,
            ],
            ci,
        ),
        "prix_metal_chacha12_u64": ([u64, u64, u64, u64_p, sz], ci),
        "prix_metal_chacha_dpf_gen": (
            [u64_p, u64_p, u64_p, u64_p, sz, ci, ci, ci],
            ci,
        ),
        "prix_metal_chacha_dpf_eval_lt": (
            [u64_p, u64_p, u64_p, u64_p, sz, sz, ci, ci, ci, ci],
            ci,
        ),
        "prix_metal_chacha_dcf_gen_arith": (
            [u64_p, u64_p, u64_p, u64_p, i64_p, i64_p, sz, ci, ci],
            ci,
        ),
        "prix_metal_chacha_dcf_eval_arith": (
            [u64_p, u64_p, u64_p, i64_p, i64_p, i64_p, sz, ci, ci, ci],
            ci,
        ),
        "prix_metal_chacha_sigma_tr_eval": (
            [i64_p, i64_p, u64_p, u64_p, i64_p, i64_p, i64_p, sz, ci, ci, ci],
            ci,
        ),
        "prix_metal_chacha_sigma_ars_eval": (
            [
                i64_p,
                i64_p,
                i64_p,
                u64_p,
                u64_p,
                i64_p,
                i64_p,
                i64_p,
                sz,
                ci,
                ci,
                ci,
            ],
            ci,
        ),
        "prix_metal_chacha_vdcf_gen": (
            [
                u64_p,
                i64_p,
                u64_p,
                u64_p,
                u64_p,
                i64_p,
                i64_p,
                sz,
                ci,
                ci,
                ci,
                ci,
            ],
            ci,
        ),
        "prix_metal_chacha_vdcf_eval": (
            [
                u64_p,
                u64_p,
                u64_p,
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
            ],
            ci,
        ),
        "prix_metal_chacha_spline_eval": (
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
                ci,
                ci,
            ],
            ci,
        ),
        "prix_metal_chacha_grotto_parities": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_void_p,
                sz,
                ci,
                ci,
                ci,
                ci,
                ci,
            ],
            ci,
        ),
        "prix_metal_chacha_grotto_window_parities": (
            [
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_void_p,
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
        "prix_metal_chacha_dpf_one_hot_gen": (
            [u64_p, u64_p, u64_p, u64_p, i64_p, sz, ci, ci],
            ci,
        ),
        "prix_metal_chacha_dpf_one_hot_eval": (
            [u64_p, u64_p, u64_p, i64_p, i64_p, sz, ci, ci, sz, ci],
            ci,
        ),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype


def _get_metal_lib(init_gpu: bool = True):
    """Loads (compiling on first use) the Apple Silicon Metal/Accelerate lib.

    When `init_gpu=False`, skips `prix_metal_init()` so callers needing only
    Accelerate/AMX (`cblas_dgemm`) still succeed in headless/sandboxed macOS
    environments where no Metal GPU device is exposed.
    """
    global _METAL_LIB, _METAL_ERROR, _METAL_GPU_OK
    if _METAL_LIB is not None and (
        not init_gpu or _METAL_GPU_OK or _METAL_ERROR
    ):
        return _METAL_LIB
    with _METAL_LOCK:
        if _METAL_LIB is None:
            if not is_apple_silicon():
                _METAL_ERROR = (
                    "Metal backend requires Apple Silicon (macOS arm64)"
                )
                _METAL_LIB = False
                return _METAL_LIB
            lib, errors = None, []
            prix_root = os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )
            mm_path = os.path.join(prix_root, "csrc", "metal_backend.mm")
            msl_path = os.path.join(prix_root, "csrc", "metal_kernels.metal")
            if os.path.exists(mm_path) and os.path.exists(msl_path):
                ffi_inc = _xla_ffi_include_dir()
                h = hashlib.sha256()
                with open(mm_path, "rb") as f:
                    h.update(f.read())
                if ffi_inc:
                    h.update(b"XLA_FFI=1")
                    c_api_h = os.path.join(
                        ffi_inc, "xla", "ffi", "api", "c_api.h"
                    )
                    if os.path.exists(c_api_h):
                        with open(c_api_h, "rb") as f:
                            h.update(f.read())
                digest = h.hexdigest()[:16]
                arch = platform.machine().lower()
                so_name = f"libprix_metal-{sys.platform}-{arch}-{digest}.dylib"
                for d in _aes_build_dirs():
                    so_path = os.path.join(d, so_name)
                    try:
                        os.makedirs(d, mode=0o700, exist_ok=True)
                        _check_safe_path(d, expect_dir=True)
                        lock_path = os.path.join(d, ".libprix_metal.lock")
                        lock_flags = (
                            os.O_CREAT
                            | os.O_RDWR
                            | getattr(os, "O_NOFOLLOW", 0)
                            | getattr(os, "O_CLOEXEC", 0)
                        )
                        lock_fd = os.open(lock_path, lock_flags, 0o600)
                        try:
                            fst = os.fstat(lock_fd)
                            uid = os.getuid() if hasattr(os, "getuid") else 0
                            if (
                                not stat.S_ISREG(fst.st_mode)
                                or fst.st_uid != uid
                            ):
                                raise PermissionError(
                                    f"unsafe lockfile {lock_path!r}"
                                )
                            fcntl.flock(lock_fd, fcntl.LOCK_EX)
                            if not os.path.exists(so_path):
                                if not os.access(d, os.W_OK):
                                    errors.append(f"{d} is not writable")
                                    continue
                                ok, log = _compile_metal(
                                    mm_path, so_path, ffi_inc=ffi_inc
                                )
                                if not ok:
                                    errors.append(log)
                                    continue
                            _check_safe_path(so_path, expect_dir=False)
                            cand = ctypes.CDLL(so_path)
                        finally:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
                            os.close(lock_fd)
                        _bind_metal(cand)
                        lib = cand
                        _METAL_INFO["path"] = so_path
                        _METAL_INFO["arch"] = platform.machine()
                        _METAL_INFO["accelerate"] = True
                        _METAL_INFO["ffi"] = bool(cand.prix_metal_has_ffi())
                        break
                    except Exception as err:  # noqa: BLE001
                        errors.append(f"{so_path}: {err}")
            else:
                errors.append(f"missing {mm_path} or {msl_path}")
            if lib is None:
                _METAL_ERROR = "; ".join(errors) or "unknown error"
                logging.info(
                    "PriX: Metal/Accelerate library unavailable: "
                    f"{_METAL_ERROR}"
                )
                _METAL_LIB = False
                return _METAL_LIB
            _METAL_LIB = lib

        if _METAL_LIB and init_gpu and not _METAL_GPU_OK and not _METAL_ERROR:
            prix_root = os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )
            msl_path = os.path.join(prix_root, "csrc", "metal_kernels.metal")
            with open(msl_path, "rb") as f:
                msl_bytes = f.read()
            rc = _METAL_LIB.prix_metal_init(msl_bytes)
            if rc == 0 and _METAL_LIB.prix_metal_available():
                name = _METAL_LIB.prix_metal_device_name()
                _METAL_INFO["device"] = (
                    name.decode("utf-8", errors="replace") if name else "Metal"
                )
                _METAL_INFO["unified_memory"] = bool(
                    _METAL_LIB.prix_metal_unified_memory()
                )
                _METAL_INFO["working_set_bytes"] = int(
                    _METAL_LIB.prix_metal_working_set_bytes()
                )
                _METAL_INFO["gpu"] = True
                _METAL_GPU_OK = True
            else:
                err_b = _METAL_LIB.prix_metal_last_error()
                _METAL_ERROR = (
                    err_b.decode("utf-8", errors="replace")
                    if err_b
                    else f"prix_metal_init failed ({rc})"
                )
                _METAL_INFO["gpu"] = False
        return _METAL_LIB


def accelerate_available() -> bool:
    """Returns True if the Apple Accelerate (AMX) ring matmul lib is usable."""
    if not is_apple_silicon():
        return False
    return bool(_get_metal_lib(init_gpu=False))


def _require_accelerate():
    lib = _get_metal_lib(init_gpu=False)
    if not lib:
        raise RuntimeError(
            f"Apple Accelerate library is unavailable: {_METAL_ERROR}"
        )
    return lib


def metal_available() -> bool:
    """Returns True if an Apple Silicon Metal GPU device is available."""
    if not is_apple_silicon():
        return False
    lib = _get_metal_lib(init_gpu=True)
    return bool(lib and _METAL_GPU_OK)


def metal_active() -> bool:
    """Returns True when Metal GPU offload is requested and available."""
    return metal_session_requested() and metal_available()


def _require_metal():
    lib = _get_metal_lib(init_gpu=True)
    if not (lib and _METAL_GPU_OK):
        raise RuntimeError(f"Apple Metal GPU is unavailable: {_METAL_ERROR}")
    return lib


def metal_info() -> dict:
    """Returns Metal GPU / Accelerate build and device metadata, or {}."""
    if not is_apple_silicon():
        return {}
    if not _METAL_LIB:
        return {}
    info = dict(_METAL_INFO)
    info["active"] = bool(metal_session_requested() and _METAL_GPU_OK)
    return info


def check_metal_rc(rc, name: str) -> None:
    """Raises `RuntimeError` if Metal/Accelerate kernel return code != 0."""
    if rc is not None and int(rc) != 0:
        raise RuntimeError(
            f"{name} failed with code {int(rc)} "
            "(Metal/Accelerate execution error or invalid arguments)"
        )


def ensure_metal_matmul_ffi() -> bool:
    """Register zero-copy XLA CPU FFI targets for Metal matmul."""
    global _METAL_MATMUL_FFI_REGISTERED
    if _METAL_MATMUL_FFI_REGISTERED:
        return True
    lib = _get_metal_lib(init_gpu=True)
    if not (lib and _METAL_GPU_OK and _METAL_INFO.get("ffi")):
        return False
    with _METAL_LOCK:
        if _METAL_MATMUL_FFI_REGISTERED:
            return True
        try:
            import jax

            for suffix in ("auto", "mps", "u64"):
                sym = getattr(lib, f"prix_metal_int64_matmul_ffi_{suffix}")
                addr = ctypes.cast(sym, ctypes.c_void_p).value
                jax.ffi.register_ffi_target(
                    f"prix_metal_int64_matmul_{suffix}",
                    jax.ffi.pycapsule(addr),
                    platform="cpu",
                )
            _METAL_MATMUL_FFI_REGISTERED = True
            return True
        except Exception:  # noqa: BLE001
            return False


def ensure_accelerate_matmul_ffi() -> bool:
    """Register zero-copy XLA CPU FFI target for Accelerate matmul."""
    global _ACCEL_MATMUL_FFI_REGISTERED
    if _ACCEL_MATMUL_FFI_REGISTERED:
        return True
    lib = _get_metal_lib(init_gpu=False)
    if not (lib and _METAL_INFO.get("ffi")):
        return False
    with _METAL_LOCK:
        if _ACCEL_MATMUL_FFI_REGISTERED:
            return True
        try:
            import jax

            sym = lib.prix_accelerate_int64_matmul_ffi
            addr = ctypes.cast(sym, ctypes.c_void_p).value
            jax.ffi.register_ffi_target(
                "prix_accelerate_int64_matmul",
                jax.ffi.pycapsule(addr),
                platform="cpu",
            )
            _ACCEL_MATMUL_FFI_REGISTERED = True
            return True
        except Exception:  # noqa: BLE001
            return False

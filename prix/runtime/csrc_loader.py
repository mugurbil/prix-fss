#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Build, verify, and load the hardware AES library (`csrc/aes_prng.c`)."""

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

_AES_LIB = None
_AES_ERROR = None
_AES_INFO = {}
_AES_LOCK = threading.Lock()
_FFI_REGISTERED = False
_AES_CTR_FFI_REGISTERED = False
_CHACHA_CTR_FFI_REGISTERED = False
_AES_FSS_FFI_REGISTERED = False
_STEP_SUM_FFI_REGISTERED = False
_STEP_SUM_PRG_FFI_REGISTERED = False
_HOST_COPY_FFI_REGISTERED = False
_CPU_MALLOC_CONFIGURED = False


def step_c_enabled() -> bool:
    """Return whether C/OpenMP Pi^sum and one-hot kernels are enabled."""
    return os.environ.get("PRIX_DISABLE_STEP_C") != "1"


def configure_cpu_malloc():
    """Raise glibc mmap/trim thresholds on Linux CPU vs 32 MiB fault churn.

    Keeps large intermediate/output buffers on the heap up to 512 MiB (override
    with `PRIX_MALLOC_THRESHOLD_MB`, clamped to 1024 MiB, or `0` to disable)
    while respecting user-provided `MALLOC_MMAP_THRESHOLD_` /
    `MALLOC_TRIM_THRESHOLD_`.
    """
    global _CPU_MALLOC_CONFIGURED
    if _CPU_MALLOC_CONFIGURED or sys.platform != "linux":
        _CPU_MALLOC_CONFIGURED = True
        return
    if (
        "MALLOC_MMAP_THRESHOLD_" in os.environ
        or "MALLOC_TRIM_THRESHOLD_" in os.environ
    ):
        _CPU_MALLOC_CONFIGURED = True
        return
    raw_mb = os.environ.get("PRIX_MALLOC_THRESHOLD_MB", "512").strip()
    try:
        mb = int(raw_mb)
    except ValueError:
        mb = 512
    if mb <= 0:
        _CPU_MALLOC_CONFIGURED = True
        return
    thresh = max(32, min(1024, mb)) << 20
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.mallopt.restype = ctypes.c_int
        libc.mallopt(-3, thresh)  # M_MMAP_THRESHOLD
        libc.mallopt(-1, thresh)  # M_TRIM_THRESHOLD
    except (OSError, AttributeError):
        pass
    _CPU_MALLOC_CONFIGURED = True


def _xla_ffi_include_dir():
    """Return jaxlib's XLA FFI include dir without initializing JAX backends."""
    try:
        import jaxlib

        inc = os.path.join(os.path.dirname(jaxlib.__file__), "include")
        if os.path.isfile(os.path.join(inc, "xla", "ffi", "api", "c_api.h")):
            return inc
    except Exception:  # noqa: BLE001
        pass
    return None


def _aes_build_dirs():
    dirs = []
    if os.environ.get("PRIX_CACHE_DIR"):
        dirs.append(os.environ["PRIX_CACHE_DIR"])
    dirs.append(os.path.join(os.path.expanduser("~"), ".cache", "prix"))
    return dirs


def _check_safe_path(path, expect_dir=False):
    """Verify `path` is not a symlink, owned by current UID, not writable."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"refusing symlinked path {path!r}")
    if expect_dir and not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"expected directory at {path!r}")
    if not expect_dir and not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"expected regular file at {path!r}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError(
            f"refusing path {path!r} not owned by current user"
        )
    if st.st_mode & 0o022:
        raise PermissionError(f"refusing group/world-writable path {path!r}")


def _aes_arch_flags():
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        return ["-march=armv8-a+crypto"]
    return ["-maes", "-msse2"]


def _compile_aes(c_path, so_path, ffi_inc=None):
    """Compiles into a temp file and renames atomically; returns (ok, log)."""
    logs = []
    d = os.path.dirname(so_path)
    arch_flags = _aes_arch_flags()
    ffi_flags = [f"-I{ffi_inc}", "-DPRIX_HAS_XLA_FFI=1"] if ffi_inc else []
    fallback_flags = ["-pthread"] if sys.platform == "darwin" else []
    flag_sets = [
        [*ffi_flags, "-fopenmp"],
        [*ffi_flags, *fallback_flags],
    ]
    if ffi_flags:
        flag_sets.extend([["-fopenmp"], fallback_flags])
    for flags in flag_sets:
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
            os.chmod(tmp, 0o700)
            os.replace(tmp, so_path)
            return True, "\n".join(logs)
        logs.append(f"`{' '.join(cmd)}` failed: {err}")
        if os.path.exists(tmp):
            os.unlink(tmp)
    return False, "\n".join(logs)


def _bind_aes(lib):
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    sz, ci = ctypes.c_size_t, ctypes.c_int
    sigs = {
        "prix_aes_supported": ([], ci),
        "prix_aes_vaes": ([], ci),
        "prix_chacha12_isa": ([], ci),
        "prix_aes_openmp": ([], ci),
        "prix_aes_pthreads": ([], ci),
        "prix_aes_init": ([], None),
        "prix_aes_set_threads": ([ci], None),
        "prix_aes_set_vaes": ([ci], None),
        "prix_aes128_ctr_u64": (
            [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, u64_p, sz],
            None,
        ),
        "prix_aes128_ctr_soa_u64": (
            [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                u64_p,
                sz,
                sz,
            ],
            None,
        ),
        "prix_chacha12_ctr_u64": (
            [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, u64_p, sz],
            None,
        ),
        "prix_chacha12_ctr_soa_u64": (
            [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                u64_p,
                sz,
                sz,
            ],
            None,
        ),
        "prix_aes_has_ffi": ([], ci),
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
        "prix_aes128_dpf_eval_lt_shared": (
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
        "prix_aes128_sigma_tr_eval": (
            [i64_p, i64_p, u64_p, u64_p, i64_p, i64_p, i64_p, sz, ci, ci],
            ci,
        ),
        "prix_aes128_sigma_ars_eval": (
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
            ],
            ci,
        ),
        "prix_aes128_grotto_parities": (
            [u64_p, u64_p, u64_p, u64_p, ctypes.c_void_p, sz, ci, ci, ci, ci],
            ci,
        ),
        "prix_aes128_grotto_window_parities": (
            [u64_p, u64_p, u64_p, ctypes.c_void_p, sz, ci, ci, ci, ci, ci],
            ci,
        ),
        "prix_aes128_vdcf_gen": (
            [u64_p, i64_p, u64_p, u64_p, u64_p, i64_p, i64_p, sz, ci, ci, ci],
            ci,
        ),
        "prix_aes128_vdcf_eval": (
            [u64_p, u64_p, u64_p, i64_p, i64_p, i64_p, sz, sz, ci, ci, ci, ci],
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
        "prix_lut_dot_i64": (
            [i64_p, i64_p, i64_p, i64_p, sz, sz, sz, sz],
            ci,
        ),
        "prix_f2_embed_xor_dot_u32": (
            [u64_p, u32_p, u32_p, sz, sz, sz, sz],
            ci,
        ),
        "prix_f2_embed_xor_dot_u64": (
            [u64_p, u64_p, u64_p, sz, sz, sz, sz],
            ci,
        ),
        "prix_cpu_matmul_isa": ([], ci),
        "prix_cpu_matmul_has_ffi": ([], ci),
        "prix_cpu_matmul_set_threads": ([ci], None),
        "prix_cpu_int64_matmul": (
            [i64_p, i64_p, i64_p, sz, sz, sz, sz, sz, ci, ci],
            ci,
        ),
        "prix_step_sum_sub_blocks_mod2l": (
            [u64_p, u64_p, u64_p, sz, i64_p, sz],
            ci,
        ),
        "prix_step_sum_add_blocks_mod2l": (
            [u64_p, u64_p, u64_p, sz, i64_p, sz],
            ci,
        ),
        "prix_step_sum_dealer_prg": (
            [u64_p, u64_p, u64_p, u64_p, sz, sz, sz, ci, i64_p, sz, i64_p, ci],
            ci,
        ),
        "prix_step_tele_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_uint64,
                sz,
                sz,
                i64_p,
                sz,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_one_hot_dealer_prg": (
            [u64_p, u64_p, u64_p, sz, sz, sz, i64_p, ci],
            ci,
        ),
        "prix_step_radix4_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                sz,
                i64_p,
                sz,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_one_hot_shifted_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                sz,
                ctypes.c_uint32,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_one_hot_shifted_sim_prg": (
            [
                u64_p,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                ci,
                sz,
                sz,
                ctypes.c_uint32,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_bior2r_borrow_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                ctypes.c_uint32,
                i64_p,
                sz,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_bior2r_borrow_sim_prg": (
            [
                u64_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ci,
                sz,
                ctypes.c_uint32,
                i64_p,
                sz,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_sum_split_sim_prg": (
            [
                u64_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ci,
                sz,
                sz,
                ci,
                i64_p,
                sz,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_y0_gate_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                sz,
                ctypes.c_uint32,
                sz,
                ctypes.c_uint32,
                ci,
                i64_p,
                sz,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_y0_gate_sim_prg": (
            [
                u64_p,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                ci,
                sz,
                sz,
                ctypes.c_uint32,
                sz,
                ctypes.c_uint32,
                ci,
                i64_p,
                sz,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_radix4_sim_prg": (
            [
                u64_p,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                ctypes.c_uint64,
                ci,
                sz,
                sz,
                i64_p,
                sz,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_gather_copy_u8": (
            [u64_p, u64_p, sz, ctypes.c_void_p, sz],
            ci,
        ),
        "prix_step_y0_multi_gate_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                sz,
                sz,
                u32_p,
                u32_p,
                u32_p,
                sz,
                ci,
                ctypes.c_uint32,
                i64_p,
                sz,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_spline_f2_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                sz,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                sz,
                i64_p,
                sz,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_spline_2r_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                ctypes.c_uint32,
                sz,
                ctypes.c_uint32,
                i64_p,
                sz,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_step_radix8_dealer_prg": (
            [
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                ctypes.c_uint64,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                sz,
                i64_p,
                sz,
                i64_p,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_prob_trunc_dealer_prg": (
            [
                u64_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                ci,
                ci,
                i64_p,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_bit_mul_dealer_prg": (
            [
                u64_p,
                ctypes.c_uint64,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
        "prix_beaver_elemwise_dealer_prg": (
            [
                ci,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                sz,
                sz,
                i64_p,
                i64_p,
                ci,
            ],
            ci,
        ),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype


def _aes_threads():
    if _FORK_STATE["unsafe_child"]:
        return 1
    v = os.environ.get("PRIX_AES_THREADS")
    if v:
        return max(1, int(v))
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    cap = 16 if avail >= 32 else 8
    return max(1, min(cap, avail))


_FORK_STATE = {"parent_unsafe": False, "unsafe_child": False}


def openmp_fork_unsafe():
    """Returns True if a forked child must not enter OpenMP/Metal regions."""
    from prix.runtime.metal_loader import metal_fork_unsafe

    return (
        bool(_AES_LIB and _AES_INFO.get("openmp"))
        or metal_fork_unsafe()
        or "torch" in sys.modules
        or _FORK_STATE["unsafe_child"]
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
            _AES_LIB.prix_cpu_matmul_set_threads(1)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork, after_in_child=_after_fork_in_child
    )


def _get_aes_lib():
    """Loads (building on first use) the hardware AES shared library.

    Its filename carries the platform, arch, and a SHA-256 hash of `aes_prng.c`.
    Compiled artifacts are stored strictly under `$PRIX_CACHE_DIR` or
    `~/.cache/prix` with owner-only (`0700`) permissions and verified before
    `ctypes.CDLL`.
    """
    global _AES_LIB, _AES_ERROR
    if _AES_LIB is not None:
        return _AES_LIB
    with _AES_LOCK:
        if _AES_LIB is not None:
            return _AES_LIB
        lib, errors = None, []
        prix_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        c_path = os.path.join(prix_root, "csrc", "aes_prng.c")
        ffi_inc = _xla_ffi_include_dir()
        if os.path.exists(c_path):
            with open(c_path, "rb") as f:
                h = hashlib.sha256(f.read())
                if ffi_inc:
                    with open(
                        os.path.join(ffi_inc, "xla", "ffi", "api", "c_api.h"),
                        "rb",
                    ) as hf:
                        h.update(hf.read())
                digest = h.hexdigest()[:16]
                arch = platform.machine().lower()
                so_name = f"libprix_aes-{sys.platform}-{arch}-{digest}.so"
            for d in _aes_build_dirs():
                so_path = os.path.join(d, so_name)
                try:
                    os.makedirs(d, mode=0o700, exist_ok=True)
                    _check_safe_path(d, expect_dir=True)
                    lock_path = os.path.join(d, ".libprix_aes.lock")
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
                        if not stat.S_ISREG(fst.st_mode) or fst.st_uid != uid:
                            raise PermissionError(
                                f"unsafe lockfile {lock_path!r}"
                            )
                        fcntl.flock(lock_fd, fcntl.LOCK_EX)
                        if not os.path.exists(so_path):
                            if not os.access(d, os.W_OK):
                                errors.append(f"{d} is not writable")
                                continue
                            ok, log = _compile_aes(
                                c_path, so_path, ffi_inc=ffi_inc
                            )
                            if not ok:
                                errors.append(log)
                                continue
                        _check_safe_path(so_path, expect_dir=False)
                        cand = ctypes.CDLL(so_path)
                    finally:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                        os.close(lock_fd)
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
        lib.prix_aes_init()
        _AES_INFO["arch"] = platform.machine()
        _AES_INFO["vaes"] = bool(lib.prix_aes_vaes())
        _AES_INFO["chacha12_isa"] = int(lib.prix_chacha12_isa())
        _AES_INFO["matmul_isa"] = int(lib.prix_cpu_matmul_isa())
        _AES_INFO["openmp"] = bool(lib.prix_aes_openmp())
        _AES_INFO["pthreads"] = bool(lib.prix_aes_pthreads())
        _AES_INFO["threads"] = (
            _aes_threads()
            if (_AES_INFO["openmp"] or _AES_INFO["pthreads"])
            else 1
        )
        lib.prix_aes_set_threads(int(_AES_INFO["threads"]))
        lib.prix_cpu_matmul_set_threads(
            cpu_matmul_threads()
            if (_AES_INFO["openmp"] or _AES_INFO["pthreads"])
            else 1
        )
        _AES_INFO["matmul_ffi"] = bool(lib.prix_cpu_matmul_has_ffi())
        _AES_INFO["aes_ffi"] = bool(lib.prix_aes_has_ffi())
        _jax_mod = sys.modules.get("jax")
        if _jax_mod is None or _jax_mod.default_backend() == "cpu":
            configure_cpu_malloc()
        _AES_LIB = lib
        return _AES_LIB


def aes_available():
    """Returns whether the hardware AES library is available."""
    return bool(_get_aes_lib())


def aes_info():
    """Returns path, arch, VAES/OpenMP support, and thread count of AES lib."""
    return dict(_AES_INFO) if aes_available() else {}


def cpu_matmul_isa():
    """Returns x86-64 SIMD matmul ISA: 2 (AVX-512DQ), 1 (AVX2), or 0."""
    lib = _get_aes_lib()
    if not lib:
        return 0
    return int(_AES_INFO.get("matmul_isa", 0))


def cpu_matmul_threads():
    """Returns OpenMP thread count for CPU SIMD ring matmul."""
    if _FORK_STATE["unsafe_child"]:
        return 1
    for key in (
        "PRIX_MATMUL_THREADS",
        "PRIX_AES_THREADS",
        "PRIX_INTRA_OP_THREADS",
    ):
        v = os.environ.get(key)
        if v:
            return max(1, int(v))
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    return max(1, min(32, avail))


def ensure_cpu_matmul_ffi() -> bool:
    """Register zero-copy XLA CPU FFI targets for `prix_cpu_int64_matmul`."""
    global _FFI_REGISTERED
    if _FFI_REGISTERED:
        return True
    lib = _get_aes_lib()
    if not lib or not _AES_INFO.get("matmul_ffi"):
        return False
    with _AES_LOCK:
        if _FFI_REGISTERED:
            return True
        try:
            import jax

            for suffix in ("auto", "avx2", "avx512"):
                sym = getattr(lib, f"prix_cpu_int64_matmul_ffi_{suffix}")
                addr = ctypes.cast(sym, ctypes.c_void_p).value
                jax.ffi.register_ffi_target(
                    f"prix_cpu_int64_matmul_{suffix}",
                    jax.ffi.pycapsule(addr),
                    platform="cpu",
                )
            _FFI_REGISTERED = True
            return True
        except Exception:  # noqa: BLE001
            return False


def _register_aes_ffi_targets(lib, names) -> bool:
    """Register zero-copy XLA CPU FFI targets for `<name>_ffi` symbols."""
    if not lib or not _AES_INFO.get("aes_ffi"):
        return False
    try:
        import jax

        for name in names:
            sym = getattr(lib, f"{name}_ffi")
            addr = ctypes.cast(sym, ctypes.c_void_p).value
            jax.ffi.register_ffi_target(
                name,
                jax.ffi.pycapsule(addr),
                platform="cpu",
            )
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_aes_ctr_ffi() -> bool:
    """Register zero-copy XLA CPU FFI targets for `prix_aes128_ctr_*`."""
    global _AES_CTR_FFI_REGISTERED
    if _AES_CTR_FFI_REGISTERED:
        return True
    lib = _get_aes_lib()
    if not lib or not _AES_INFO.get("aes_ffi"):
        return False
    with _AES_LOCK:
        if _AES_CTR_FFI_REGISTERED:
            return True
        ok = _register_aes_ffi_targets(
            lib, ("prix_aes128_ctr_u64", "prix_aes128_ctr_soa_u64")
        )
        if ok:
            _AES_CTR_FFI_REGISTERED = True
        return ok


def ensure_chacha12_ctr_ffi() -> bool:
    """Register zero-copy XLA CPU FFI targets for `prix_chacha12_ctr_*`."""
    global _CHACHA_CTR_FFI_REGISTERED
    if _CHACHA_CTR_FFI_REGISTERED:
        return True
    lib = _get_aes_lib()
    if not lib or not _AES_INFO.get("matmul_ffi"):
        return False
    with _AES_LOCK:
        if _CHACHA_CTR_FFI_REGISTERED:
            return True
        try:
            import jax

            for name in ("prix_chacha12_ctr_u64", "prix_chacha12_ctr_soa_u64"):
                sym = getattr(lib, f"{name}_ffi")
                addr = ctypes.cast(sym, ctypes.c_void_p).value
                jax.ffi.register_ffi_target(
                    name,
                    jax.ffi.pycapsule(addr),
                    platform="cpu",
                )
            _CHACHA_CTR_FFI_REGISTERED = True
            return True
        except Exception:  # noqa: BLE001
            return False


def ensure_aes_fss_ffi() -> bool:
    """Register zero-copy XLA CPU FFI targets for AES DCF/ARS kernels."""
    global _AES_FSS_FFI_REGISTERED
    if _AES_FSS_FFI_REGISTERED:
        return True
    lib = _get_aes_lib()
    if not lib or not _AES_INFO.get("aes_ffi"):
        return False
    with _AES_LOCK:
        if _AES_FSS_FFI_REGISTERED:
            return True
        ok = _register_aes_ffi_targets(
            lib,
            (
                "prix_aes128_dcf_gen_arith",
                "prix_aes128_dcf_eval_arith",
                "prix_aes128_sigma_tr_eval",
                "prix_aes128_sigma_ars_eval",
            ),
        )
        if ok:
            _AES_FSS_FFI_REGISTERED = True
        return ok


def ensure_step_sum_ffi() -> bool:
    """Register zero-copy XLA CPU FFI targets for portable Pi^sum kernels."""
    global _STEP_SUM_FFI_REGISTERED
    if _STEP_SUM_FFI_REGISTERED:
        return True
    lib = _get_aes_lib()
    if not lib or not _AES_INFO.get("matmul_ffi"):
        return False
    with _AES_LOCK:
        if _STEP_SUM_FFI_REGISTERED:
            return True
        try:
            import jax

            for name in (
                "prix_step_sum_r1_raw",
                "prix_step_sum_r1_wire",
                "prix_unpack_summed_mod_u32",
                "prix_unpack_summed_mod_i64",
                "prix_step_sum_r2_cmp",
                "prix_step_sum_r2_ars",
                "prix_step_tele_eval",
                "prix_step_sum_r2_relu",
                "prix_step_sum_r2_multi",
                "prix_step_sum_r2_gate2",
                "prix_step_sum_r2_gate3",
                "prix_step_bior2r_finish",
                "prix_step_y0_finish",
                "prix_step_f2_xor_bits_packed",
                "prix_step_spline_f2_r2_wire",
                "prix_step_spline_f2_assemble",
                "prix_step_spline_2r_assemble",
                "prix_lut_dot_i64",
                "prix_f2_embed_xor_dot_u32",
                "prix_f2_embed_xor_dot_u64",
            ):
                sym = getattr(lib, f"{name}_ffi")
                addr = ctypes.cast(sym, ctypes.c_void_p).value
                jax.ffi.register_ffi_target(
                    name,
                    jax.ffi.pycapsule(addr),
                    platform="cpu",
                )
            _STEP_SUM_FFI_REGISTERED = True
            return True
        except Exception:  # noqa: BLE001
            return False


def ensure_step_sum_prg_ffi() -> bool:
    """Register zero-copy XLA CPU FFI targets for PRG sim dealer kernels."""
    global _STEP_SUM_PRG_FFI_REGISTERED
    if _STEP_SUM_PRG_FFI_REGISTERED:
        return True
    lib = _get_aes_lib()
    if not lib or not _AES_INFO.get("aes_ffi"):
        return False
    with _AES_LOCK:
        if _STEP_SUM_PRG_FFI_REGISTERED:
            return True
        ok = _register_aes_ffi_targets(
            lib,
            (
                "prix_step_sum_sim_prg",
                "prix_step_tele_sim_prg",
                "prix_one_hot_sim_prg",
                "prix_step_radix4_sim_prg",
                "prix_step_y0_gate_sim_prg",
                "prix_step_y0_gate_sim_prg_sin",
                "prix_one_hot_shifted_sim_prg",
                "prix_step_bior2r_borrow_sim_prg",
                "prix_step_sum_split_sim_prg",
                "prix_step_spline_f2_sim_prg",
                "prix_step_spline_2r_sim_prg",
                "prix_step_spline_2r_sim_prg_sin",
            ),
        )
        if ok:
            _STEP_SUM_PRG_FFI_REGISTERED = True
        return ok


def ensure_host_copy_ffi() -> bool:
    """Register zero-copy XLA CPU FFI target for parallel host buffer ingest."""
    global _HOST_COPY_FFI_REGISTERED
    if _HOST_COPY_FFI_REGISTERED:
        return True
    lib = _get_aes_lib()
    if not lib or not _AES_INFO.get("matmul_ffi"):
        return False
    with _AES_LOCK:
        if _HOST_COPY_FFI_REGISTERED:
            return True
        try:
            import jax

            sym = lib.prix_copy_from_ptr_ffi
            addr = ctypes.cast(sym, ctypes.c_void_p).value
            jax.ffi.register_ffi_target(
                "prix_copy_from_ptr",
                jax.ffi.pycapsule(addr),
                platform="cpu",
            )
            _HOST_COPY_FFI_REGISTERED = True
            return True
        except Exception:  # noqa: BLE001
            return False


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
            "(invalid kernel arguments or C allocation failure)"
        )

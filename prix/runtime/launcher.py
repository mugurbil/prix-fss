#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-process and multi-thread launchers for PriX MPC sessions."""

import copy
import ctypes
import functools
import glob
import itertools
import logging
import multiprocessing
import multiprocessing.connection
import os
import pickle
import platform
import secrets
import signal
import socket
import sys
import threading
import time
import traceback

import numpy as np

import prix
from prix.communicator.desync import RankDesyncError
from prix.communicator.process_communicator import InProcessCommunicator
from prix.communicator.thread_communicator import _InProcCluster
from prix.config import cfg
from prix.dealer import OfflineDealerServer
from prix.dealer import OnlineDealerClient
from prix.dealer import OnlineDealerServer


def _to_host_return_value(val):
    """Convert JAX / PriX arrays inside a return value to host NumPy arrays."""
    if val is None:
        return None
    if hasattr(val, "__jax_array__") or type(val).__module__.startswith("jax"):
        return np.asarray(val)
    if isinstance(val, (tuple, list)):
        converted = [_to_host_return_value(x) for x in val]
        return tuple(converted) if isinstance(val, tuple) else converted
    if isinstance(val, dict):
        return {k: _to_host_return_value(v) for k, v in val.items()}
    return val


_START_METHODS = ("auto", "fork", "spawn", "forkserver")
_SPAWN_NOTICE_SHOWN = False


def _jax_backend_initialized():
    """Return True if this process has already initialized a JAX/XLA backend."""
    try:
        from jax._src import xla_bridge

        return bool(xla_bridge.backends_are_initialized())
    except Exception:
        return True


def _openmp_fork_unsafe():
    from prix.runtime.csrc_loader import openmp_fork_unsafe

    return openmp_fork_unsafe()


def _resolve_start_method(start_method):
    """Picks the multiprocessing start method for MPC parties.

    'auto' (default) uses 'fork' (fast; works with functions defined in
    notebooks and interactive sessions) unless this process has already
    initialized JAX or runs other OS threads that do not survive fork (an
    OpenMP pool: the AES library is loaded or torch is imported, see
    `prix.runtime.openmp_fork_unsafe`). Forking a process whose XLA / OpenMP
    runtime threads are live can deadlock the children, so in that case 'auto'
    falls back to 'spawn'. Override with the `start_method` argument or the
    PRIX_START_METHOD environment variable.
    """
    method = start_method or os.environ.get("PRIX_START_METHOD", "auto")
    if method not in _START_METHODS:
        raise ValueError(
            f"start_method must be one of {_START_METHODS}, got {method!r}"
        )
    if method == "auto":
        if (
            "fork" in multiprocessing.get_all_start_methods()
            and not _jax_backend_initialized()
            and not _openmp_fork_unsafe()
        ):
            return "fork"
        global _SPAWN_NOTICE_SHOWN
        if not _SPAWN_NOTICE_SHOWN:
            _SPAWN_NOTICE_SHOWN = True
            logging.info(
                "PriX: JAX is already initialized in this process; starting "
                "MPC parties with 'spawn' to avoid fork-after-XLA deadlocks "
                "(adds ~2s of startup per run)."
            )
        return "spawn"
    return method


def _free_ports(n):
    """Reserve `n` distinct free loopback TCP ports."""
    socks = []
    try:
        for _ in range(n):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            socks.append(s)
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def _config_snapshot():
    """Return a plain-dict copy of the active PriX config for children."""

    def to_plain(node):
        if isinstance(node, dict):
            return {k: to_plain(v) for k, v in node.items()}
        return copy.deepcopy(node)

    return to_plain(cfg.config)


def _dumps(obj):
    """Serialize functions/args for non-fork children via cloudpickle/pickle."""
    try:
        import cloudpickle

        return cloudpickle.dumps(obj)
    except ImportError:
        return pickle.dumps(obj)


# ==============================================================================
# Device placement for local MPC parties.
#
# libtpu lets only one process own a TPU chip, so on a TPU VM every party
# process is pinned to its own chip through the libtpu environment (the TPU
# analogue of CUDA_VISIBLE_DEVICES). Processes without a chip (extra parties
# and the dealer) run on CPU. Ring arithmetic is exact mod 2^64 on
# every backend, so parties on different backends interoperate.
# ==============================================================================


def _num_local_tpu_chips():
    """Return the number of local TPU chips without initializing JAX."""
    override = os.environ.get("PRIX_TPU_CHIPS")
    if override is not None:
        return int(override)
    accel = glob.glob("/dev/accel[0-9]*")  # TPU v2-v5e
    if accel:
        return len(accel)
    return prix._vfio_tpu_chip_count()  # v5p, v6e


def _tpu_bounds_for_count(n_chips: int) -> str:
    """Return `TPU_CHIPS_PER_PROCESS_BOUNDS` for `n_chips` local chips."""
    bounds = {1: "1,1,1", 2: "2,1,1", 4: "2,2,1", 8: "2,4,1"}
    if n_chips in bounds:
        return bounds[n_chips]
    return f"{n_chips},1,1"


def _tpu_chip_env(chip, port):
    """Return libtpu env vars giving exclusive use of one or more chips."""
    chip_str = (
        ",".join(str(c) for c in chip)
        if isinstance(chip, (list, tuple))
        else str(chip)
    )
    n_chips = len([c for c in chip_str.split(",") if c.strip()])
    env = {
        # TPU is the default; the CPU backend stays available.
        "JAX_PLATFORMS": "tpu,cpu",
        "TPU_VISIBLE_CHIPS": chip_str,
        "TPU_CHIPS_PER_PROCESS_BOUNDS": _tpu_bounds_for_count(n_chips),
        "TPU_PROCESS_BOUNDS": "1,1,1",
        "TPU_PROCESS_PORT": str(port),
        "TPU_PROCESS_ADDRESSES": f"localhost:{port}",
        "CLOUD_TPU_TASK_ID": "0",
        "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
    }
    if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") in (
        None,
        "",
        "cuda_async",
    ):
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "default"
    return env


def _visible_cuda_devices():
    """Return local CUDA GPU IDs as strings without initializing JAX."""
    override = os.environ.get("PRIX_CUDA_DEVICES")
    if override is not None:
        return [g.strip() for g in override.split(",") if g.strip()]
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and not (
        vis == "" and getattr(prix, "_AUTO_HIDDEN_CUDA", False)
    ):
        items = [g.strip() for g in vis.split(",") if g.strip()]
        return [
            g for g in items if g not in ("-1", "NoDevFiles", "none", "None")
        ]
    suffixes = []
    for p in glob.glob("/dev/nvidia[0-9]*"):
        sfx = os.path.basename(p).removeprefix("nvidia")
        if sfx.isdigit():
            suffixes.append(sfx)
    return sorted(suffixes, key=int)


def _cuda_gpu_env(gpu_id):
    """Return CUDA environment variables giving exclusive use of one GPU."""
    return {
        "JAX_PLATFORMS": "cuda,cpu",
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
    }


def _visible_rocm_devices():
    """Return local AMD ROCm GPU IDs as strings without initializing JAX."""
    override = os.environ.get("PRIX_ROCM_DEVICES")
    if override is not None:
        return [g.strip() for g in override.split(",") if g.strip()]
    for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        vis = os.environ.get(var)
        if vis is not None:
            if (
                var == "ROCR_VISIBLE_DEVICES"
                and vis == ""
                and getattr(prix, "_AUTO_HIDDEN_ROCM", False)
            ):
                continue
            items = [g.strip() for g in vis.split(",") if g.strip()]
            return [
                g
                for g in items
                if g not in ("-1", "NoDevFiles", "none", "None")
            ]
    kfd_nodes = sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/[0-9]*"))
    if kfd_nodes:
        count = 0
        for node in kfd_nodes:
            try:
                with open(os.path.join(node, "gpu_id")) as f:
                    if int(f.read().strip()) > 0:
                        count += 1
            except (OSError, ValueError):
                continue
        return [str(i) for i in range(count)]
    if os.path.exists("/dev/kfd"):
        renders = sorted(glob.glob("/dev/dri/renderD[0-9]*"))
        return [str(i) for i in range(len(renders))]
    return []


def _rocm_gpu_env(gpu_id):
    """Return ROCm environment variables giving exclusive use of one GPU."""
    env = {
        "JAX_PLATFORMS": "rocm,cpu",
        "ROCR_VISIBLE_DEVICES": str(gpu_id),
        # Clear HIP_VISIBLE_DEVICES so HIP does not re-index the already
        # ROCR-filtered single GPU.
        "HIP_VISIBLE_DEVICES": None,
    }
    if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") in (
        None,
        "",
        "cuda_async",
    ):
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "default"
    return env


_CPU_ENV = {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""}
_METAL_ENV = {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": "metal"}


def _metal_host_supported():
    """Return True if this host can run Metal parties without initing Metal."""
    override = os.environ.get("PRIX_METAL_AVAILABLE")
    if override is not None:
        return override.strip().lower() in ("1", "true", "yes", "on")
    return sys.platform == "darwin" and platform.machine().lower() in (
        "arm64",
        "aarch64",
    )


def _default_helper_env():
    """Return the environment passed to the Dealer helper process."""
    platforms = os.environ.get("PRIX_HELPER_PLATFORMS")
    if platforms:
        return {"JAX_PLATFORMS": platforms}
    if os.environ.get("PRIX_HELPER_METAL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return dict(_METAL_ENV)
    return dict(_CPU_ENV)


_PLACEMENT_WARNED = (
    set()
)  # (chips, parties) combinations already reported in this process


def _plan_devices(device, world_size):
    """Resolve `device` into per-party `(device, env)` pairs and helper env.

    Returns None to make no environment changes (every child uses the
    default JAX backend).

    `device` may be:
      - None: "tpu" on a TPU host (detected from /dev, or PRIX_TPU_CHIPS),
        else None.
      - "tpu": party r gets chip r; parties beyond the chip count fall back to
        CPU.
      - "cuda": when at least `world_size` GPUs are visible, pin party r to
        GPU r via CUDA_VISIBLE_DEVICES; otherwise returns None so single-GPU
        hosts keep sharing one GPU.
      - "rocm": when at least `world_size` AMD GPUs are visible, pin party r to
        GPU r via ROCR_VISIBLE_DEVICES; otherwise returns None so single-GPU
        hosts keep sharing one GPU.
      - "cpu": every process runs on CPU (JAX_PLATFORMS=cpu).
      - "metal" (or "mps"): Apple Silicon Metal GPU offload on top of 64-bit
        CPU JAX (sets JAX_PLATFORMS=cpu and PRIX_DEVICE=metal).
      - a list/tuple with one entry per party, each "tpu:<chip>", "tpu" (next
        free chip), "cuda:<id>", "cuda" (next free GPU), "rocm:<id>", "rocm"
        (next free AMD GPU), "metal" or "cpu".
      - any other string (e.g. "cuda:0", "rocm:0"): passed through unchanged
        (returns None).
    """
    if isinstance(device, (list, tuple)):
        if len(device) != world_size:
            raise ValueError(
                f"device list has {len(device)} entries for "
                f"world_size={world_size}"
            )
        specs = [str(d).lower() for d in device]
    elif device is None or str(device).lower() == "tpu":
        n_chips = _num_local_tpu_chips()
        if n_chips == 0:
            if device is not None:
                raise RuntimeError(
                    "device='tpu' but no local TPU chips were found (set "
                    "PRIX_TPU_CHIPS to override)"
                )
            return None
        if (
            device is None
            and os.environ.get("JAX_PLATFORMS", "").lower() == "cpu"
        ):
            return None
        specs = [
            f"tpu:{r}" if r < n_chips else "cpu" for r in range(world_size)
        ]
        if (
            n_chips < world_size
            and (n_chips, world_size) not in _PLACEMENT_WARNED
        ):
            _PLACEMENT_WARNED.add((n_chips, world_size))
            logging.warning(
                f"PriX: {n_chips} TPU chip(s) for {world_size} parties; "
                f"parties {list(range(n_chips, world_size))} run on CPU."
            )
    elif str(device).lower() == "cuda":
        gpus = _visible_cuda_devices()
        if len(gpus) < world_size:
            return None
        specs = [f"cuda:{gpus[r]}" for r in range(world_size)]
    elif str(device).lower() == "rocm":
        gpus = _visible_rocm_devices()
        if len(gpus) < world_size:
            return None
        specs = [f"rocm:{gpus[r]}" for r in range(world_size)]
    elif str(device).lower() in ("metal", "metal:0", "mps", "mps:0"):
        if not _metal_host_supported():
            raise RuntimeError(
                f"device={device!r} requires Apple Silicon (macOS arm64) "
                "with Metal support"
            )
        specs = ["metal"] * world_size
    elif str(device).lower() == "cpu":
        return [("cpu", dict(_CPU_ENV))] * world_size, dict(_CPU_ENV)
    else:
        return None

    used_tpu = set()
    for s in specs:
        if s.startswith("tpu:"):
            parts = [
                p.strip() for p in s.split(":", 1)[1].split(",") if p.strip()
            ]
            if not parts:
                raise ValueError(f"empty TPU chip id in {s!r}")
            for p in parts:
                used_tpu.add(int(p))
    used_cuda = set()
    for s in specs:
        if s.startswith("cuda:"):
            for p in s.split(":", 1)[1].split(","):
                if p.strip():
                    used_cuda.add(p.strip())
    used_rocm = set()
    for s in specs:
        if s.startswith("rocm:"):
            for p in s.split(":", 1)[1].split(","):
                if p.strip():
                    used_rocm.add(p.strip())
    free_cuda = None
    free_rocm = None
    has_tpu = any(s == "tpu" or s.startswith("tpu:") for s in specs)
    ports = iter(_free_ports(world_size)) if has_tpu else None
    plan = []
    for s in specs:
        if s == "tpu":
            chip = next(c for c in itertools.count() if c not in used_tpu)
            used_tpu.add(chip)
            s = f"tpu:{chip}"
        elif s == "cuda":
            if free_cuda is None:
                free_cuda = iter(
                    g for g in _visible_cuda_devices() if g not in used_cuda
                )
            try:
                gpu_id = next(free_cuda)
            except StopIteration:
                raise ValueError(
                    "not enough visible CUDA GPUs for all parties in "
                    f"device={specs}"
                ) from None
            used_cuda.add(gpu_id)
            s = f"cuda:{gpu_id}"
        elif s == "rocm":
            if free_rocm is None:
                free_rocm = iter(
                    g for g in _visible_rocm_devices() if g not in used_rocm
                )
            try:
                gpu_id = next(free_rocm)
            except StopIteration:
                raise ValueError(
                    "not enough visible ROCm GPUs for all parties in "
                    f"device={specs}"
                ) from None
            used_rocm.add(gpu_id)
            s = f"rocm:{gpu_id}"
        if s.startswith("tpu:"):
            chip_parts = [
                int(p.strip())
                for p in s.split(":", 1)[1].split(",")
                if p.strip()
            ]
            chip_spec = (
                chip_parts[0]
                if len(chip_parts) == 1
                else ",".join(str(c) for c in chip_parts)
            )
            plan.append(("tpu:0", _tpu_chip_env(chip_spec, next(ports))))
        elif s.startswith("cuda:"):
            gpu_id = s.split(":", 1)[1]
            if not gpu_id:
                raise ValueError(f"empty CUDA device id in {s!r}")
            plan.append(("cuda:0", _cuda_gpu_env(gpu_id)))
        elif s.startswith("rocm:"):
            gpu_id = s.split(":", 1)[1]
            if not gpu_id:
                raise ValueError(f"empty ROCm device id in {s!r}")
            plan.append(("rocm:0", _rocm_gpu_env(gpu_id)))
        elif s in ("metal", "metal:0", "mps", "mps:0"):
            if not _metal_host_supported():
                raise RuntimeError(
                    f"device={s!r} requires Apple Silicon (macOS arm64) "
                    "with Metal support"
                )
            plan.append(("metal", dict(_METAL_ENV)))
        elif s == "cpu":
            plan.append(("cpu", dict(_CPU_ENV)))
        else:
            raise ValueError(
                "per-party device must be 'tpu', 'tpu:<chip>', 'cuda', "
                f"'cuda:<id>', 'rocm', 'rocm:<id>', 'metal', or 'cpu', got "
                f"{s!r}"
            )
    chips = [
        c.strip()
        for _, e in plan
        if "TPU_VISIBLE_CHIPS" in e
        for c in e["TPU_VISIBLE_CHIPS"].split(",")
        if c.strip()
    ]
    if len(chips) != len(set(chips)):
        raise ValueError(
            f"two parties were assigned the same TPU chip: {specs}"
        )
    gpus = [
        g.strip()
        for _, e in plan
        if "CUDA_VISIBLE_DEVICES" in e
        for g in e["CUDA_VISIBLE_DEVICES"].split(",")
        if g.strip()
    ]
    if len(gpus) != len(set(gpus)):
        raise ValueError(
            f"two parties were assigned the same CUDA GPU: {specs}"
        )
    rocm_gpus = [
        g.strip()
        for _, e in plan
        if "ROCR_VISIBLE_DEVICES" in e
        for g in e["ROCR_VISIBLE_DEVICES"].split(",")
        if g.strip()
    ]
    if len(rocm_gpus) != len(set(rocm_gpus)):
        raise ValueError(
            f"two parties were assigned the same ROCm GPU: {specs}"
        )
    if chips and _jax_backend_initialized():
        import jax

        if any(d.platform == "tpu" for d in jax.devices()):
            raise RuntimeError(
                "This process already holds the TPU (JAX ran on it before "
                "launching the parties), so party processes cannot claim "
                "chips. Restart the runtime and launch PriX before running "
                "any JAX code, or pass device='cpu'."
            )
    return plan, _default_helper_env()


def _apply_process_env(env):
    """Apply a child's device environment before JAX backend initialization."""
    if not env:
        return
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    if env.get("JAX_PLATFORMS") is not None:
        # JAX reads JAX_PLATFORMS at import time, which forked children inherit.
        import jax

        jax.config.update("jax_platforms", env["JAX_PLATFORMS"])


# ==============================================================================
# Optional core pinning: every local process (parties and dealer) gets a
# disjoint set of CPUs, so parties sharing one host do not compete for the
# same cores and per-party CPU time is comparable to a deployment on separate
# machines.
# ==============================================================================

_TRUE = ("1", "true", "yes", "on")


def _pin_requested(pin_cores):
    if pin_cores is None:
        pin_cores = os.environ.get("PRIX_PIN_CORES", "")
    if isinstance(pin_cores, str):
        return pin_cores.strip().lower() in _TRUE
    if isinstance(pin_cores, (list, tuple)):
        return True
    return bool(pin_cores)


def plan_cpu_sets(
    n_procs, pin_cores=None, cores_per_process=None, available=None
):
    """Return disjoint CPU sets for `n_procs` local processes, or None.

    `pin_cores` is True / False, None (read PRIX_PIN_CORES), or an explicit
    list with one CPU list per process. By default the CPUs this process may
    use are split evenly (rank order: parties, then dealer);
    `cores_per_process` (or PRIX_PIN_CORES_PER_PROCESS) caps each set. Raises
    ValueError when there are fewer CPUs than processes.
    """
    if not _pin_requested(pin_cores):
        return None
    if isinstance(pin_cores, (list, tuple)):
        sets = [sorted(int(c) for c in cs) for cs in pin_cores]
        if len(sets) < n_procs:
            raise ValueError(
                f"pin_cores lists {len(sets)} CPU sets for {n_procs} processes"
            )
        flat = [c for cs in sets[:n_procs] for c in cs]
        if len(flat) != len(set(flat)) or any(not cs for cs in sets[:n_procs]):
            raise ValueError(
                "pin_cores CPU sets must be non-empty and disjoint"
            )
        return sets[:n_procs]
    if available is None:
        if not hasattr(os, "sched_getaffinity"):
            raise RuntimeError(
                "core pinning needs os.sched_setaffinity (Linux)"
            )
        available = os.sched_getaffinity(0)
    cpus = sorted(available)
    if len(cpus) < n_procs:
        raise ValueError(
            f"core pinning: {len(cpus)} CPUs available for {n_procs} processes"
        )
    per = len(cpus) // n_procs
    cap = cores_per_process or int(
        os.environ.get("PRIX_PIN_CORES_PER_PROCESS", "0") or 0
    )
    if cap:
        per = min(per, int(cap))
    return [cpus[i * per : (i + 1) * per] for i in range(n_procs)]


def _pinning_env(cpus):
    """Environment that sizes intra-op thread pools to a pinned CPU set."""
    n = str(len(cpus))
    flags = os.environ.get("XLA_FLAGS", "")
    flags = " ".join(
        f
        for f in flags.split()
        if not f.startswith(
            ("intra_op_parallelism_threads", "--xla_cpu_multi_thread_eigen")
        )
    )
    return {
        "PRIX_PINNED_CPUS": ",".join(str(c) for c in cpus),
        "PRIX_INTRA_OP_THREADS": n,
        # XLA's CPU client sizes its thread pool from the affinity mask;
        # Eigen / OpenMP / BLAS pools are capped explicitly.
        "XLA_FLAGS": (
            flags + " --xla_cpu_multi_thread_eigen=true "
            f"intra_op_parallelism_threads={n}"
        ).strip(),
        "OMP_NUM_THREADS": n,
        "PRIX_AES_THREADS": n,
        "MKL_NUM_THREADS": n,
        "OPENBLAS_NUM_THREADS": n,
        "TF_NUM_INTRAOP_THREADS": n,
        "TF_NUM_INTEROP_THREADS": "1",
    }


def _apply_pinning(cpus):
    """Pin the calling process before JAX init and cap its thread pools."""
    if not cpus:
        return
    os.sched_setaffinity(0, set(cpus))
    os.environ.update(_pinning_env(cpus))


def runtime_env():
    """Return effective process placement metadata for benchmarks.

    Includes pinned CPU set (from PRIX_PIN_CORES / `pin_cores=`), intra-op
    thread settings, and the affinity mask actually in force.
    """
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    pinned = os.environ.get("PRIX_PINNED_CPUS")
    from prix.runtime.metal_loader import metal_active

    return {
        "pinned": bool(pinned),
        "pinned_cpus": [int(c) for c in pinned.split(",")] if pinned else None,
        "affinity": affinity,
        "n_cpus": len(affinity) if affinity is not None else os.cpu_count(),
        "intra_op_threads": int(os.environ["PRIX_INTRA_OP_THREADS"])
        if os.environ.get("PRIX_INTRA_OP_THREADS")
        else None,
        "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "transport": os.environ.get("PRIX_TRANSPORT", "tcp"),
        "net_latency_ms": os.environ.get("PRIX_NET_LATENCY_MS") or None,
        "net_bandwidth_mbps": os.environ.get("PRIX_NET_BANDWIDTH_MBPS") or None,
        "accelerator": "metal" if metal_active() else None,
    }


def _forget_inherited_session():
    """Drop a PriX session copied into this process by fork."""
    from prix import communicator as _comm
    from prix import dealer as _dealer
    from prix.runtime.tls import PartyLocal

    for cls in _comm._TRANSPORTS.values():
        if hasattr(cls, "_instance"):
            cls._instance = None
        if hasattr(cls, "tls"):
            cls.tls = PartyLocal()
        if hasattr(cls, "_tls"):
            cls._tls = PartyLocal()
    _comm._TRANSPORT_TLS.transport = None
    _comm._TRANSPORT_TLS.override = None
    OnlineDealerClient._reset()
    _dealer._DEALER_INSTANCES.clear()
    _dealer.reset_dealer_session()
    _dealer.reset_weight_registry()


# Exception types `join()` re-raises as themselves; others become RuntimeError.
_REPORTED_EXCEPTIONS = {
    e.__name__: e
    for e in (
        ArithmeticError,
        AssertionError,
        AttributeError,
        FileExistsError,
        FileNotFoundError,
        ImportError,
        IndexError,
        KeyError,
        LookupError,
        MemoryError,
        ModuleNotFoundError,
        NotImplementedError,
        OverflowError,
        PermissionError,
        RankDesyncError,
        RuntimeError,
        TimeoutError,
        TypeError,
        ValueError,
        ZeroDivisionError,
    )
}
# A process losing a peer fails with one of these (an effect, not the cause).
_TRANSPORT_FAILURES = (ConnectionError, EOFError, OSError)


class _RemoteTracebackError(Exception):
    """The `__cause__` of an exception re-raised by `join()`."""

    def __str__(self):
        return "\n" + self.args[0]


def _format_exit_code(name, code):
    """Describe a child process that exited without reporting a Python error."""
    if code is not None and code < 0:
        sig = -code
        try:
            sig_name = signal.Signals(sig).name
        except ValueError:
            sig_name = f"signal {sig}"
        hint = " (likely killed by OOM)" if sig == signal.SIGKILL else ""
        return (
            f"{name} exited with non-zero exit code {code} ({sig_name}{hint})"
        )
    return f"{name} exited with non-zero exit code {code}"


class MultiProcessLauncher:
    """Launch MPC parties and an optional dealer server."""

    def __init__(
        self,
        world_size,
        run_process_fn=None,
        fn_args=None,
        cfg_file=None,
        mode=None,
        device=None,
        start_method=None,
        transport=None,
        tls=None,
        dealer=None,
        pin_cores=None,
        timeout=None,
        network_emulated=False,
    ):
        if mode is not None and cfg_file is None:
            cfg_file = mode

        # Loading a preset for this run must not mutate the caller's config.
        import prix
        from prix import dealer as _dealer

        caller_config = None
        try:
            if cfg_file is not None:
                caller_config = copy.deepcopy(cfg.config)
                prix._load_config_keeping_opt_ins(cfg_file)

            # Refuse in caller's process so the error names the cause.
            prix._check_fss_world_size(world_size)

            os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
            os.environ.setdefault(
                "XLA_PYTHON_CLIENT_ALLOCATOR",
                prix._default_xla_allocator(device),
            )
            # Per-party (device, env) and helper env; helpers default to CPU so
            # the Dealer process never preallocates GPU VRAM.
            device_plan = _plan_devices(device, world_size)
            if device_plan is not None:
                party_plan, helper_env = device_plan
                self.devices = [d for d, _ in party_plan]
            else:
                fallback_env = None
                if isinstance(device, str):
                    dl = device.lower()
                    if dl == "cuda" or dl.startswith("cuda:"):
                        fallback_env = {"JAX_PLATFORMS": "cuda,cpu"}
                        if (
                            getattr(prix, "_AUTO_HIDDEN_CUDA", False)
                            and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
                        ):
                            fallback_env["CUDA_VISIBLE_DEVICES"] = None
                    elif dl == "rocm" or dl.startswith("rocm:"):
                        fallback_env = {"JAX_PLATFORMS": "rocm,cpu"}
                        if (
                            getattr(prix, "_AUTO_HIDDEN_ROCM", False)
                            and os.environ.get("ROCR_VISIBLE_DEVICES") == ""
                        ):
                            fallback_env["ROCR_VISIBLE_DEVICES"] = None
                        if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") in (
                            None,
                            "",
                            "cuda_async",
                        ):
                            fallback_env["XLA_PYTHON_CLIENT_ALLOCATOR"] = (
                                "default"
                            )
                        if os.environ.get("ROCR_VISIBLE_DEVICES") not in (
                            None,
                            "",
                        ):
                            fallback_env["HIP_VISIBLE_DEVICES"] = None
                party_plan, helper_env = (
                    [(device, fallback_env)] * world_size,
                    _default_helper_env(),
                )
                self.devices = None
            self.helper_env = helper_env
            from prix.runtime.metal_loader import _metal_env_requested

            uses_metal = (
                any(
                    (e or {}).get("PRIX_DEVICE") == "metal"
                    for _, e in party_plan
                )
                or (helper_env or {}).get("PRIX_DEVICE") == "metal"
                or (device is None and _metal_env_requested())
                or os.environ.get("PRIX_MATMUL_IMPL", "").strip().lower()
                in ("metal", "accelerate")
            )
            if uses_metal and (
                start_method in (None, "auto")
                and os.environ.get("PRIX_START_METHOD", "auto") == "auto"
            ):
                # Apple Metal / Accelerate / Objective-C frameworks are not
                # fork-safe on macOS.
                self.start_method = "spawn"
            else:
                self.start_method = _resolve_start_method(start_method)
            ctx = multiprocessing.get_context(self.start_method)
            if dealer is not None:  # offline dealer (prix.dealer.Job)
                if caller_config is None:
                    caller_config = copy.deepcopy(cfg.config)
                cfg.mpc.dealer = "offline"
            elif (
                _dealer.canonical_dealer_mode(world_size=world_size)
                == "offline"
            ):
                raise ValueError(
                    "cfg.mpc.dealer = 'offline' requires passing "
                    "dealer=prix.dealer.Job(...) to prix.run()"
                )
            cfg_snapshot = _config_snapshot()
            # A dealer process is started for 2+ parties in "online" or
            # "offline" mode (not for "files" or "simulated").
            init_dealer = int(world_size) > 1 and _dealer.uses_dealer_process(
                world_size=world_size
            )
        finally:
            if caller_config is not None:
                # Children receive cfg_snapshot explicitly; restore caller cfg.
                cfg.set_config(caller_config)
        # Non-fork children can't inherit objects, so serialize fn and args
        # (cloudpickle supports functions defined in notebooks / __main__).
        pack = (
            (lambda obj: obj)
            if self.start_method == "fork"
            else (lambda obj: ("__prix_pickled__", _dumps(obj)))
        )
        run_process_fn = pack(run_process_fn)

        dealer_count = 1 if init_dealer else 0
        total_ranks = world_size + dealer_count
        # Disjoint CPU sets per process (rank order), or None when off.
        self.cpu_sets = plan_cpu_sets(total_ranks, pin_cores)
        cpu_of = (
            (lambda r: self.cpu_sets[r]) if self.cpu_sets else (lambda r: None)
        )

        mailbox = [ctx.Queue() for _ in range(total_ranks)]
        barrier = ctx.Barrier(world_size)
        # Rank 0 sends its return value over a one-way pipe. The parent reads
        # it while still waiting on processes (see join), avoiding deadlocks
        # when a multiprocessing.Queue fills up before joining.
        self._result_recv, self._result_send = ctx.Pipe(duplex=False)
        self._result_received = False
        self.return_value = None
        transport = transport or os.environ.get("PRIX_TRANSPORT", "tcp")
        if transport not in ("shm", "tcp"):
            raise ValueError(
                f"transport must be 'shm' or 'tcp', got {transport!r}"
            )
        self.transport = transport
        comm_kwargs = {}
        if transport == "tcp":
            # Every process (parties and dealer) gets its own loopback
            # port; parties talk over direct TCP as in multi-host runs.
            comm_kwargs = {
                "transport": "tcp",
                "peers": [f"127.0.0.1:{p}" for p in _free_ports(total_ranks)],
                "session": secrets.token_hex(16),
                "tls": tls,
            }
            if timeout is not None and float(timeout) > 600.0:
                comm_kwargs["timeout"] = float(timeout)
        if world_size == 2 and transport == "shm":
            shm_elems = InProcessCommunicator.SHM_SLOT_ELEMS
            shm_buffers = [
                ctx.RawArray(ctypes.c_int64, 4 * shm_elems) for _ in range(2)
            ]
            peer_pipes = list(ctx.Pipe(duplex=True))
        else:
            shm_buffers = peer_pipes = None
        net_emulated = bool(
            network_emulated
            or os.environ.get("PRIX_NET_LATENCY_MS")
            or os.environ.get("PRIX_NET_BANDWIDTH_MBPS")
        )
        tls_enabled = tls is not None and tls is not False
        use_dealer_shm = (
            init_dealer
            and os.environ.get("PRIX_DEALER_SHM", "1") != "0"
            and (
                transport == "shm"
                or (transport == "tcp" and not tls_enabled and not net_emulated)
            )
        )
        if use_dealer_shm:
            d_bytes = (
                InProcessCommunicator.DEALER_SHM_SLOTS
                * InProcessCommunicator.DEALER_SHM_SLOT_BYTES
            )
            dealer_shm = ctx.RawArray(ctypes.c_uint8, d_bytes)
            dealer_pipes = list(ctx.Pipe(duplex=True))
        else:
            dealer_shm = dealer_pipes = None
        # Passed explicitly to every child (inherited state only under fork).
        from prix.approximations.registry import registered_plugin_modules
        from prix.dealer.registry import registered_correlation_modules
        from prix.protocol_registry import registered_protocol_modules

        plugin_mods = tuple(
            sorted(
                set(registered_plugin_modules())
                | set(registered_correlation_modules())
                | set(registered_protocol_modules())
            )
        )
        shared = (
            shm_buffers,
            peer_pipes,
            dealer_shm,
            dealer_pipes,
            cfg_snapshot,
            comm_kwargs,
            plugin_mods,
        )
        # Keep IPC primitives alive in parent: Process.start() drops its ref
        # to `args`, and GC'ing a Queue/Barrier unlinks named semaphores
        # before 'spawn'/'forkserver' children attach to them.
        self._ipc_refs = (mailbox, barrier, shared, self._result_send)

        self.processes = []
        self.dealer_process = None
        # One pipe per process for its failure report (see `_failure`).
        self._error_pipes = {}

        def error_pipe(name):
            self._error_pipes[name] = ctx.Pipe(duplex=False)
            return self._error_pipes[name][1]

        for rank in range(world_size):
            new_args = copy.deepcopy(fn_args) if fn_args is not None else None
            planned_device, proc_env = party_plan[rank]
            if new_args is not None and getattr(new_args, "multi_gpu", False):
                if planned_device is not None:
                    new_args.device = planned_device
                else:
                    gpu_prefix = (
                        "rocm"
                        if isinstance(device, str)
                        and device.lower().startswith("rocm")
                        else "cuda"
                    )
                    new_args.device = f"{gpu_prefix}:{rank}"
            proc_device = (
                planned_device
                if planned_device is not None
                else (
                    getattr(new_args, "device", None)
                    if new_args is not None
                    else None
                )
            )
            new_args = pack(new_args) if new_args is not None else None
            process_name = f"process {rank}"
            process = ctx.Process(
                target=self.__class__._run_process,
                name=process_name,
                args=(
                    rank,
                    world_size,
                    mailbox,
                    barrier,
                    run_process_fn,
                    new_args,
                    proc_device,
                    cfg_file,
                    self._result_send if rank == 0 else None,
                    shared,
                ),
                kwargs={
                    "proc_env": proc_env,
                    "cpus": cpu_of(rank),
                    "error_pipe": error_pipe(process_name),
                },
            )
            self.processes.append(process)

        if init_dealer:
            dealer_rank = world_size
            self.dealer_process = ctx.Process(
                target=self.__class__._run_process,
                name="Dealer",
                args=(
                    dealer_rank,
                    world_size,
                    mailbox,
                    barrier,
                    OnlineDealerServer
                    if dealer is None
                    else OfflineDealerServer,
                    None if dealer is None else pack(dealer),
                    None,
                    cfg_file,
                    None,
                    shared,
                ),
                kwargs={
                    "proc_env": helper_env,
                    "cpus": cpu_of(dealer_rank),
                    "error_pipe": error_pipe("Dealer"),
                },
            )

    @classmethod
    def _run_process(cls, *args, error_pipe=None, **kwargs):
        """Run one process and report any exception over `error_pipe`."""
        try:
            cls._run_process_body(*args, **kwargs)
        except Exception as e:
            if error_pipe is not None:
                try:
                    error_pipe.send(
                        (
                            time.monotonic(),
                            type(e).__name__,
                            str(e),
                            isinstance(e, _TRANSPORT_FAILURES),
                            traceback.format_exc(),
                        )
                    )
                except Exception:  # noqa: BLE001
                    pass
            raise

    @classmethod
    def _run_process_body(
        cls,
        rank,
        world_size,
        mailbox,
        barrier,
        run_process_fn,
        fn_args,
        device=None,
        cfg_file=None,
        result_queue=None,
        shared=None,
        proc_env=None,
        cpus=None,
    ):
        _apply_pinning(cpus)
        _apply_process_env(proc_env)
        if (
            isinstance(run_process_fn, tuple)
            and len(run_process_fn) == 2
            and run_process_fn[0] == "__prix_pickled__"
        ):
            run_process_fn = pickle.loads(run_process_fn[1])
        elif isinstance(run_process_fn, bytes):
            run_process_fn = pickle.loads(run_process_fn)
        if (
            isinstance(fn_args, tuple)
            and len(fn_args) == 2
            and fn_args[0] == "__prix_pickled__"
        ):
            fn_args = pickle.loads(fn_args[1])
        # A forked child inherits the parent's PriX session (e.g. after a plain
        # `prix.init()`), and unpickling the user function may import a module
        # that calls `prix.init()`; drop that session so this process joins
        # the new `world_size` session instead of reusing it.
        _forget_inherited_session()
        comm_kwargs = {}
        if shared is not None:
            (
                shm_buffers,
                peer_pipes,
                dealer_shm,
                dealer_pipes,
                cfg_snapshot,
                comm_kwargs,
                plugin_mods,
            ) = shared
            if plugin_mods:
                import importlib

                for mod_name in plugin_mods:
                    importlib.import_module(mod_name)
            from prix.communicator.tcp_communicator import TCPCommunicator

            InProcessCommunicator.shm_buffers = shm_buffers
            InProcessCommunicator.peer_pipes = peer_pipes
            InProcessCommunicator.dealer_shm = dealer_shm
            InProcessCommunicator.dealer_pipes = dealer_pipes
            TCPCommunicator.dealer_shm = dealer_shm
            TCPCommunicator.dealer_pipes = dealer_pipes
            if cfg_snapshot is not None:
                # The parent already resolved cfg_file/mode; reuse its settings
                # (including programmatic overrides) without re-reading.
                cfg.set_config(cfg_snapshot)
                if cfg_file is not None:
                    object.__setattr__(
                        cfg._active_config(), "_mode", str(cfg_file).strip()
                    )
                cfg_file = None
        orig_logging_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.INFO)
        prix.init(
            rank,
            world_size,
            mailbox=mailbox,
            barrier=barrier,
            device=device,
            cfg_file=cfg_file,
            **comm_kwargs,
        )
        logging.getLogger().setLevel(orig_logging_level)
        try:
            if fn_args is None:
                ret = run_process_fn()
            elif (
                isinstance(fn_args, tuple)
                and len(fn_args) == 2
                and fn_args[0] == "__prix_call_args__"
            ):
                call_args, call_kwargs = fn_args[1]
                ret = run_process_fn(*call_args, **call_kwargs)
            else:
                ret = run_process_fn(fn_args)
            if result_queue is not None:
                try:
                    result_queue.send(_to_host_return_value(ret))
                except Exception as e:  # noqa: BLE001
                    logging.warning(
                        f"PriX: could not send rank 0's return value to "
                        f"the caller: {e}"
                    )
                    result_queue.send(None)
                finally:
                    result_queue.close()
        finally:
            if prix.comm.is_initialized():
                prix.uninit()

    def start(self):
        """Start all launched dealer and party processes."""
        if self.dealer_process is not None:
            self.dealer_process.start()
        for process in self.processes:
            process.start()
        # Drop parent's copy of send ends so a crashed child shows up as EOF.
        self._result_send.close()
        for _, w_end in self._error_pipes.values():
            try:
                w_end.close()
            except OSError:
                pass

    def _receive_result(self):
        try:
            self.return_value = self._result_recv.recv()
        except (EOFError, OSError):
            pass
        self._result_received = True

    def _all_children(self):
        return [
            p
            for p in (
                self.dealer_process,
                *self.processes,
            )
            if p is not None
        ]

    def _reap_exited(self):
        """Non-blockingly reap any already-exited child processes."""
        exited = {}
        for p in self._all_children():
            if p.exitcode is None:
                p.join(0)
            if p.exitcode not in (0, None):
                exited[p.name] = p.exitcode
        return exited

    def _drain_error_pipes(self, reports):
        for name, (recv, _) in self._error_pipes.items():
            try:
                while recv.poll(0):
                    reports.append((name, *recv.recv()))
            except (EOFError, OSError):
                pass

    def _failure(self, fallback, exited=()):
        """Return the exception describing a failed run.

        Picks the earliest reported error that isn't a lost connection, since
        those follow from another process failing. If every report is a
        transport failure and another child exited without reporting (e.g.
        killed by `SIGKILL` on OOM), report that silent exit and attach the
        peer's transport traceback as `__cause__`.
        """
        exited_map = dict(exited)
        exited_map.update(self._reap_exited())
        reports = []
        self._drain_error_pipes(reports)

        def _classify():
            non_tx = [r for r in reports if not r[4]]
            reported = {r[0] for r in reports}
            silent = sorted(
                (
                    (name, code)
                    for name, code in exited_map.items()
                    if name not in reported and code not in (0, None)
                ),
                key=lambda item: (0 if item[1] < 0 else 1, item[0]),
            )
            return non_tx, silent

        non_transport, silent = _classify()
        if not non_transport and reports and not silent:
            # A peer killed silently (e.g. SIGKILL) can close its sockets a few
            # milliseconds before the kernel finishes reaping it; wait briefly
            # before running `terminate()`. Reading `exitcode` reaps a child,
            # so reclassify after every pass, including the last.
            deadline = time.monotonic() + 0.5
            while not non_transport and not silent:
                live = [
                    p.sentinel
                    for p in self._all_children()
                    if p.exitcode is None
                ]
                rem = deadline - time.monotonic()
                timed_out = (
                    bool(live)
                    and rem > 0
                    and not (multiprocessing.connection.wait(live, timeout=rem))
                )
                exited_map.update(self._reap_exited())
                self._drain_error_pipes(reports)
                non_transport, silent = _classify()
                if not live or rem <= 0 or timed_out:
                    break

        if non_transport:
            chosen = min(non_transport, key=lambda r: r[1])
        elif silent:
            s_name, s_code = silent[0]
            error = RuntimeError(_format_exit_code(s_name, s_code))
            if reports:
                p_name, _, _, _, _, p_trace = min(reports, key=lambda r: r[1])
                error.__cause__ = _RemoteTracebackError(
                    f"{p_name} failed:\n{p_trace}"
                )
            return error
        elif reports:
            chosen = min(reports, key=lambda r: r[1])
        else:
            return RuntimeError(fallback)

        name, _, type_name, message, _, trace = chosen
        exc_type = _REPORTED_EXCEPTIONS.get(type_name)
        if exc_type is None:
            error = RuntimeError(f"{name} failed with {type_name}: {message}")
        else:
            error = exc_type(message)
        error.__cause__ = _RemoteTracebackError(f"{name} failed:\n{trace}")
        return error

    def join(self, timeout=None):
        """Wait for all MPC parties and return rank 0's result.

        If any process fails, every remaining process is terminated immediately
        (so a crashed peer can never leave the others blocked forever) and the
        original exception is raised here, with its traceback as the cause.
        Exception types outside `_REPORTED_EXCEPTIONS`, and processes that die
        without reporting, raise RuntimeError.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        pending = list(self.processes)
        helpers = (
            [self.dealer_process] if self.dealer_process is not None else []
        )
        while pending:
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            waitables = [p.sentinel for p in pending] + [
                h.sentinel for h in helpers if h.is_alive()
            ]
            if not self._result_received:
                waitables.append(self._result_recv)
            ready = multiprocessing.connection.wait(
                waitables, timeout=remaining
            )
            if not ready:
                self.terminate()
                raise TimeoutError(
                    f"MPC parties did not finish within {timeout}s"
                )
            if self._result_recv in ready:
                self._receive_result()
            for helper in [h for h in helpers if h.sentinel in ready]:
                helper.join()
                if helper.exitcode not in (0, None):
                    err = self._failure(
                        _format_exit_code(helper.name, helper.exitcode),
                        exited=[(helper.name, helper.exitcode)],
                    )
                    self.terminate()
                    raise err
            for process in [p for p in pending if p.sentinel in ready]:
                process.join()
                pending.remove(process)
                if process.exitcode != 0:
                    err = self._failure(
                        _format_exit_code(process.name, process.exitcode),
                        exited=[(process.name, process.exitcode)],
                    )
                    self.terminate()
                    raise err
        if self.dealer_process is not None:
            self.dealer_process.join(timeout=2.0)
        if not self._result_received and self._result_recv.poll(0):
            self._receive_result()
        self.terminate()
        return self.return_value

    def terminate(self):
        """Terminate any still-running child processes and release IPC FDs."""
        if getattr(self, "_terminated", False):
            return
        self._terminated = True
        children = self._all_children()
        for process in children:
            if process.is_alive():
                process.terminate()
        for process in children:
            if process.pid is not None:
                process.join(timeout=2.0)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=1.0)
                try:
                    process.close()
                except ValueError:
                    pass
        for r_end, w_end in self._error_pipes.values():
            for end in (r_end, w_end):
                try:
                    end.close()
                except OSError:
                    pass
        try:
            self._result_recv.close()
        except OSError:
            pass
        if getattr(self, "_ipc_refs", None) is not None:
            mailbox, _, shared, result_send = self._ipc_refs
            try:
                result_send.close()
            except OSError:
                pass
            peer_pipes = shared[1] if shared is not None else None
            dealer_pipes = shared[3] if shared is not None else None
            for pipe_pair in (peer_pipes, dealer_pipes):
                if pipe_pair is not None:
                    for p in pipe_pair:
                        try:
                            p.close()
                        except OSError:
                            pass
            for q in mailbox:
                try:
                    q.close()
                    q.join_thread()
                except Exception:  # noqa: BLE001
                    pass
            self._ipc_refs = None


def run(
    fn,
    *args,
    world_size=2,
    mode=None,
    device=None,
    cfg_file=None,
    timeout=None,
    start_method=None,
    transport=None,
    tls=None,
    network=None,
    dealer=None,
    pin_cores=None,
    **kwargs,
):
    """Run `fn(*args, **kwargs)` across `world_size` MPC parties.

    Returns rank 0's result.

    `network` emulates a network between the local processes (TCP transport):
    "lan" (0.1 ms one-way, 10 Gbit/s), "wan" (20 ms one-way, 100 Mbit/s), or
    (latency_ms, bandwidth_mbps). Every message waits for its propagation delay
    and serialization time; no root or `tc` needed. `pin_cores=True` (or
    PRIX_PIN_CORES=1) gives every local process a disjoint CPU set and sizes
    its intra-op thread pools accordingly (see `plan_cpu_sets`, `runtime_env`).
    `dealer=prix.dealer.Job(trace, n)` adds an offline dealer process that
    generates and sends each party its preprocessing bundles
    (`prix.dealer.receive_setup()` / `receive()`).

    `start_method` ('auto' by default, or 'fork' / 'spawn' / 'forkserver')
    controls how parties are started; see `_resolve_start_method`.

    `transport` selects how the local processes talk: "tcp" (default; direct
    TCP connections over loopback, the same code path as a multi-host
    deployment; `tls` optionally enables mutual TLS) or "shm" (shared memory,
    a single-host simulation shortcut). The default can also be set with the
    PRIX_TRANSPORT environment variable.

    `device` places the parties: on a TPU VM (default when TPU chips are
    detected, or `device="tpu"`) party r gets its own chip r and parties
    without a chip run on CPU; `device="cpu"` forces CPU; `device="metal"`
    (or `"mps"`) enables Apple Silicon Metal GPU offload; a per-party list
    such as `["tpu:0", "cpu"]` or `["metal", "cpu"]` is explicit. See
    `_plan_devices`. TPU runs must start before any JAX code touches the
    TPU in this process.
    """
    from prix.communicator.tcp_communicator import network_env

    env = network_env(network)
    if env and (transport or os.environ.get("PRIX_TRANSPORT", "tcp")) != "tcp":
        raise ValueError(
            "network emulation needs the TCP transport (transport='tcp')"
        )
    fn_args = (
        ("__prix_call_args__", (args, kwargs)) if (args or kwargs) else None
    )
    launcher = MultiProcessLauncher(
        world_size=world_size,
        run_process_fn=fn,
        fn_args=fn_args,
        cfg_file=cfg_file,
        mode=mode,
        device=device,
        start_method=start_method,
        transport=transport,
        tls=tls,
        dealer=dealer,
        pin_cores=pin_cores,
        timeout=timeout,
        network_emulated=bool(env),
    )
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)  # inherited by the party processes at start
    try:
        launcher.start()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return launcher.join(timeout=timeout)


def run_multiprocess(
    world_size=2,
    mode=None,
    device=None,
    cfg_file=None,
    start_method=None,
    transport=None,
    tls=None,
):
    """CrypTen-compatible decorator to run a function across MPC parties.

    Example:
        @prix.mpc.run_multiprocess(world_size=2, mode="shaft")
        def demo():
            x = prix.array([1.0, 2.0, 3.0])
            return (x * 2).reconstruct()
    """
    # Support bare `@prix.mpc.run_multiprocess` without parentheses
    if callable(world_size):
        fn = world_size

        @functools.wraps(fn)
        def _bare_wrapper(*args, **kwargs):
            return run(fn, *args, world_size=2, **kwargs)

        return _bare_wrapper

    def _decorator(fn):
        @functools.wraps(fn)
        def _wrapper(*args, **kwargs):
            return run(
                fn,
                *args,
                world_size=world_size,
                mode=mode,
                device=device,
                cfg_file=cfg_file,
                start_method=start_method,
                transport=transport,
                tls=tls,
                **kwargs,
            )

        return _wrapper

    return _decorator


class InProcLauncher:
    """Single-process multi-thread launcher backing `prix.simulate()`.

    Runs every computing party (and the dealer helper when `mpc.dealer` is
    `"online"` or `"offline"`) in isolated threads within the current process.
    Because all parties share one process memory space, this provides NO
    privacy and is flagged `secure=False` in `prix.security_profile()`. Use it
    for fast accuracy debugging, prototyping, and notebooks; use `prix.run()`
    for real multi-process execution.
    """

    def __init__(
        self,
        world_size,
        run_process_fn,
        fn_args=None,
        *,
        cfg_file=None,
        mode=None,
        device=None,
        overrides=None,
        seed=None,
        trace_comm=False,
        dealer=None,
        timeout=60.0,
        return_all=False,
    ):
        from prix import dealer as _dealer

        self.world_size = int(world_size)
        self.run_process_fn = run_process_fn
        self.fn_args = fn_args
        self.device = device
        self.seed = seed
        self.dealer_job = None if isinstance(dealer, str) else dealer
        self.timeout = float(timeout) if timeout is not None else 60.0
        self.return_all = bool(return_all)

        if mode is not None and cfg_file is None:
            cfg_file = mode

        caller_config = copy.deepcopy(cfg.config)
        try:
            if cfg_file is not None:
                prix._load_config_keeping_opt_ins(cfg_file, overrides)
            if overrides:
                prix._apply_overrides(overrides)
            if trace_comm:
                cfg.debug.trace_comm = True
            if isinstance(dealer, str):
                cfg.mpc.dealer = _dealer.canonical_dealer_mode(dealer)
            elif dealer is not None:
                cfg.mpc.dealer = "offline"
            elif (
                _dealer.canonical_dealer_mode(world_size=self.world_size)
                == "offline"
            ):
                raise ValueError(
                    "cfg.mpc.dealer = 'offline' requires passing "
                    "dealer=prix.dealer.Job(...) to prix.simulate()"
                )
            prix._check_insecure_settings()
            prix._check_fss_world_size(self.world_size)
            self.cfg_snapshot = _config_snapshot()
            self._mode = cfg.current_mode
            self.init_dealer = (
                self.world_size > 1
                and _dealer.uses_dealer_process(world_size=self.world_size)
            )
        finally:
            cfg.set_config(caller_config)

        total_ranks = self.world_size + (1 if self.init_dealer else 0)
        self.cluster = _InProcCluster(
            world_size=self.world_size,
            total_ranks=total_ranks,
            timeout=self.timeout,
        )
        self._results = {}
        self._errors = {}
        self._threads = []

    def _run_thread(self, rank, fn, fn_args):
        from prix import random as _rnd

        cfg.enter_thread_config(self.cfg_snapshot, mode=self._mode)
        if self.seed is not None:
            _rnd.set_deterministic_seed(self.seed, rank=rank)
        try:
            prix.init(
                rank=rank,
                world_size=self.world_size,
                device=self.device,
                transport="inproc",
                cluster=self.cluster,
            )
            try:
                if fn_args is None:
                    ret = fn()
                elif (
                    isinstance(fn_args, tuple)
                    and len(fn_args) == 2
                    and fn_args[0] == "__prix_call_args__"
                ):
                    call_args, call_kwargs = fn_args[1]
                    ret = fn(*call_args, **call_kwargs)
                else:
                    ret = fn(fn_args)
                if rank == 0 or self.return_all:
                    self._results[rank] = ret
            finally:
                if prix.comm.is_initialized():
                    prix.uninit()
            self.cluster.mark_exited(rank)
        except Exception as exc:  # noqa: BLE001
            self._errors[rank] = exc
            self.cluster.abort(rank, exc)
        finally:
            _rnd.set_deterministic_seed(None)
            cfg.exit_thread_config()

    def run(self):
        """Launch all party/dealer threads, join, and return rank 0 output."""
        if self.init_dealer:
            dealer_fn = (
                OnlineDealerServer
                if self.dealer_job is None
                else OfflineDealerServer
            )
            t_dealer = threading.Thread(
                target=self._run_thread,
                name="prix-sim-dealer",
                args=(self.world_size, dealer_fn, self.dealer_job),
                daemon=True,
            )
            self._threads.append(t_dealer)
        for rank in range(self.world_size):
            t = threading.Thread(
                target=self._run_thread,
                name=f"prix-sim-rank-{rank}",
                args=(rank, self.run_process_fn, self.fn_args),
                daemon=True,
            )
            self._threads.append(t)
        for t in self._threads:
            t.start()
        deadline = time.monotonic() + self.timeout
        for t in self._threads:
            rem = max(0.0, deadline - time.monotonic())
            t.join(timeout=rem)
        if self.cluster.abort_error is not None:
            raise self.cluster.abort_error
        if self._errors:
            first_rank = min(self._errors)
            raise self._errors[first_rank]
        still_alive = [t.name for t in self._threads if t.is_alive()]
        if still_alive:
            err = TimeoutError(
                f"prix.simulate: threads {still_alive} did not finish within "
                f"{self.timeout}s"
            )
            self.cluster.abort(-1, err)
            raise err
        if self.return_all:
            return [self._results.get(r) for r in range(self.world_size)]
        return self._results.get(0)


def simulate(
    fn,
    *args,
    world_size=2,
    mode=None,
    device=None,
    cfg_file=None,
    overrides=None,
    seed=None,
    trace_comm=False,
    dealer=None,
    timeout=60.0,
    return_all=False,
    **kwargs,
):
    """Run `fn(*args, **kwargs)` in-process across `world_size` party threads.

    Fast single-process simulator for accuracy prototyping, debugging, and
    notebooks: starts in milliseconds, supports closures and lambdas (no
    `if __name__ == "__main__":`), detects deadlocks/rank desyncs immediately,
    and supports deterministic seeding via `seed=int`.

    Note: `prix.simulate()` runs all parties in the same process (distinct from
    `mpc.dealer="simulated"`, which shares dealer seeds; `simulate()` still
    uses the configured dealer—`"online"` by default—in a helper thread).
    Because parties share process memory, `prix.security_profile()["secure"]`
    is always `False`. Use `prix.run()` for multi-process execution.
    """
    fn_args = (
        ("__prix_call_args__", (args, kwargs)) if (args or kwargs) else None
    )
    launcher = InProcLauncher(
        world_size=world_size,
        run_process_fn=fn,
        fn_args=fn_args,
        cfg_file=cfg_file,
        mode=mode,
        device=device,
        overrides=overrides,
        seed=seed,
        trace_comm=trace_comm,
        dealer=dealer,
        timeout=timeout,
        return_all=return_all,
    )
    return launcher.run()

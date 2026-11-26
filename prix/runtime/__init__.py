#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Process launching, XLA JIT cache locking, C library loading, and I/O."""

from prix.runtime.csrc_loader import aes_available
from prix.runtime.csrc_loader import aes_info
from prix.runtime.csrc_loader import check_aes_rc
from prix.runtime.csrc_loader import openmp_fork_unsafe
from prix.runtime.jit import locked_jit
from prix.runtime.jit import prng_jit
from prix.runtime.jit import sync_prng_mode
from prix.runtime.metal_loader import accelerate_available
from prix.runtime.metal_loader import check_metal_rc
from prix.runtime.metal_loader import metal_active
from prix.runtime.metal_loader import metal_available
from prix.runtime.metal_loader import metal_fork_unsafe
from prix.runtime.metal_loader import metal_info

_LAZY_SUBMODS = {"io", "launcher"}
_LAZY_EXPORTS = {
    "InProcLauncher": ("prix.runtime.launcher", "InProcLauncher"),
    "MultiProcessLauncher": ("prix.runtime.launcher", "MultiProcessLauncher"),
    "load": ("prix.runtime.io", "load"),
    "load_shares": ("prix.runtime.io", "load_shares"),
    "run": ("prix.runtime.launcher", "run"),
    "run_multiprocess": ("prix.runtime.launcher", "run_multiprocess"),
    "runtime_env": ("prix.runtime.launcher", "runtime_env"),
    "save": ("prix.runtime.io", "save"),
    "save_shares": ("prix.runtime.io", "save_shares"),
    "simulate": ("prix.runtime.launcher", "simulate"),
}


def __getattr__(name):
    import importlib

    if name in _LAZY_SUBMODS:
        return importlib.import_module(f"prix.runtime.{name}")
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module 'prix.runtime' has no attribute {name!r}")


__all__ = [
    "InProcLauncher",
    "MultiProcessLauncher",
    "accelerate_available",
    "aes_available",
    "aes_info",
    "check_aes_rc",
    "check_metal_rc",
    "io",
    "launcher",
    "load",
    "load_shares",
    "locked_jit",
    "metal_active",
    "metal_available",
    "metal_fork_unsafe",
    "metal_info",
    "openmp_fork_unsafe",
    "prng_jit",
    "run",
    "run_multiprocess",
    "runtime_env",
    "save",
    "save_shares",
    "simulate",
    "sync_prng_mode",
]

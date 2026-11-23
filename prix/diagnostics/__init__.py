#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Profiling, ring/range instrumentation, and transcript/Beaver auditing."""


def __getattr__(name):
    import importlib

    if name in ("profiling", "ringprobe", "security"):
        return importlib.import_module(f"prix.diagnostics.{name}")
    raise AttributeError(f"module 'prix.diagnostics' has no attribute {name!r}")


__all__ = ["profiling", "ringprobe", "security"]

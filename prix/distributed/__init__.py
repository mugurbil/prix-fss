#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Intra-party multi-device sharding and micro-batch pipelining for PriX."""


def __getattr__(name):
    import importlib

    if name in ("pipeline", "sharding"):
        return importlib.import_module(f"prix.distributed.{name}")
    raise AttributeError(f"module 'prix.distributed' has no attribute {name!r}")


__all__ = ["pipeline", "sharding"]

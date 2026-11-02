# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration package for PriX."""

from .config import PrixConfig

cfg = PrixConfig()

__all__ = ["PrixConfig", "cfg"]

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pytest session environment setup."""

import os

if os.environ.get("JAX_PLATFORMS") == "cpu":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")

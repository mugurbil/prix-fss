#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Reverse-mode automatic differentiation for secret-shared `prix.Array`s."""

from prix.autograd.engine import enable_grad
from prix.autograd.engine import grad
from prix.autograd.engine import install
from prix.autograd.engine import is_grad_enabled
from prix.autograd.engine import no_grad
from prix.autograd.engine import register_rule
from prix.autograd.engine import reset_grad_state
from prix.autograd.engine import set_grad_enabled
from prix.autograd.engine import unregister_rule
from prix.autograd.engine import value_and_grad

__all__ = [
    "enable_grad",
    "grad",
    "install",
    "is_grad_enabled",
    "no_grad",
    "register_rule",
    "reset_grad_state",
    "set_grad_enabled",
    "unregister_rule",
    "value_and_grad",
]

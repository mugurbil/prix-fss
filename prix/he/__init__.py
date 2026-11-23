#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Homomorphic Encryption (HE) backend modules for PriX.

`prix.he.bfv` is the supported, 128-bit secure RNS-BFV backend of the hybrid
HE-MPC linear layer.
"""

from prix.he.bfv import BFVCiphertext
from prix.he.bfv import BFVContext
from prix.he.bfv import BFVParams
from prix.he.linear import BFVLinearClient
from prix.he.linear import BFVLinearServer
from prix.he.linear import MatmulPlan
from prix.he.linear import clear_he_cache
from prix.he.linear import evaluate_he_linear_layer
from prix.he.linear import flood_log_bound
from prix.he.linear import honest_noise_bound
from prix.he.linear import plan_matmul
from prix.he.linear import resolve_params
from prix.he.ntt import RNSNTT
from prix.he.ntt import NegacyclicNTT
from prix.he.ntt import RandomSource
from prix.he.ntt import find_ntt_primes
from prix.he.ntt import poly_mul_mod_ring

__all__ = [
    "BFVCiphertext",
    "BFVContext",
    "BFVLinearClient",
    "BFVLinearServer",
    "BFVParams",
    "MatmulPlan",
    "NegacyclicNTT",
    "RNSNTT",
    "RandomSource",
    "clear_he_cache",
    "evaluate_he_linear_layer",
    "find_ntt_primes",
    "flood_log_bound",
    "honest_noise_bound",
    "plan_matmul",
    "poly_mul_mod_ring",
    "resolve_params",
]

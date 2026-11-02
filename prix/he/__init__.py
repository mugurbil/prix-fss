#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Homomorphic Encryption (HE) backend modules for PriX.

`prix.he.bfv` is the supported, 128-bit secure RNS-BFV backend of the hybrid HE-MPC linear layer.
`prix.he.seal` is an insecure TenSEAL toy kept for micro-benchmarks only.
"""

from prix.he.bfv import RNSNTT
from prix.he.bfv import BFVCiphertext
from prix.he.bfv import BFVContext
from prix.he.bfv import BFVLinearClient
from prix.he.bfv import BFVLinearServer
from prix.he.bfv import BFVParams
from prix.he.bfv import MatmulPlan
from prix.he.bfv import NegacyclicNTT
from prix.he.bfv import RandomSource
from prix.he.bfv import clear_he_cache
from prix.he.bfv import evaluate_he_linear_layer
from prix.he.bfv import find_ntt_primes
from prix.he.bfv import flood_log_bound
from prix.he.bfv import honest_noise_bound
from prix.he.bfv import plan_matmul
from prix.he.bfv import poly_mul_mod_ring
from prix.he.bfv import resolve_params
from prix.he.seal import SEALLinearClient
from prix.he.seal import SEALLinearServer
from prix.he.seal import SEALParams
from prix.he.seal import clear_seal_cache
from prix.he.seal import get_or_create_client
from prix.he.seal import is_seal_available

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
    "SEALLinearClient",
    "SEALLinearServer",
    "SEALParams",
    "clear_he_cache",
    "clear_seal_cache",
    "evaluate_he_linear_layer",
    "find_ntt_primes",
    "flood_log_bound",
    "get_or_create_client",
    "honest_noise_bound",
    "is_seal_available",
    "plan_matmul",
    "poly_mul_mod_ring",
    "resolve_params",
]

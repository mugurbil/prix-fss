#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Homomorphic Encryption (HE) backend modules for PriX.

`prix.he.bfv` is the supported, 128-bit secure RNS-BFV backend of the hybrid HE-MPC linear layer.
`prix.he.seal` is an insecure TenSEAL toy kept for micro-benchmarks only.
"""

from prix.he.bfv import (
    BFVCiphertext,
    BFVContext,
    BFVLinearClient,
    BFVLinearServer,
    BFVParams,
    MatmulPlan,
    NegacyclicNTT,
    RandomSource,
    RNSNTT,
    clear_he_cache,
    evaluate_he_linear_layer,
    find_ntt_primes,
    flood_log_bound,
    honest_noise_bound,
    plan_matmul,
    poly_mul_mod_ring,
    resolve_params,
)
from prix.he.seal import (
    SEALLinearClient,
    SEALLinearServer,
    SEALParams,
    clear_seal_cache,
    get_or_create_client,
    is_seal_available,
)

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

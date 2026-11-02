#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Correlated randomness providers (TFP and TTP)."""
# ruff: noqa: F401

import prix.communicator as comm
from prix.config import cfg
from prix.provider.base import _ICPT
from prix.provider.base import _PREPROC_STATS
from prix.provider.base import _SESSION
from prix.provider.base import _SIM_ALLOW
from prix.provider.base import _SIM_STATE
from prix.provider.base import _WREG
from prix.provider.base import FUSED_RANDOMNESS_METHODS
from prix.provider.base import RANDOMNESS_METHODS
from prix.provider.base import SIMULATED_PROVIDER_ALIAS
from prix.provider.base import TupleProvider
from prix.provider.base import _acct_fss_key
from prix.provider.base import _acct_preproc
from prix.provider.base import _cache_key
from prix.provider.base import _decode_index
from prix.provider.base import _deserialize_cache_obj
from prix.provider.base import _dispatch
from prix.provider.base import _encode_index
from prix.provider.base import _get_prng_offsets
from prix.provider.base import _interceptors
from prix.provider.base import _place_tuple
from prix.provider.base import _przs_np
from prix.provider.base import _raise_simulated_dealer_blocked
from prix.provider.base import _seed
from prix.provider.base import _seed_shape
from prix.provider.base import _serialize_cache_obj
from prix.provider.base import _share_batch
from prix.provider.base import _share_batch_np
from prix.provider.base import _simulated_dealer_blocked
from prix.provider.base import _weight_entry
from prix.provider.base import _weight_registry
from prix.provider.base import _wrap_shares
from prix.provider.base import allow_simulated_dealer
from prix.provider.base import apply_wview
from prix.provider.base import canonical_provider_name
from prix.provider.base import cat_wview
from prix.provider.base import check_prg_security
from prix.provider.base import check_provider_security
from prix.provider.base import dealer_mode
from prix.provider.base import disarm_simulated_dealer_guard
from prix.provider.base import extend_wview
from prix.provider.base import get_preproc_stats
from prix.provider.base import network_dealer
from prix.provider.base import normalize_provider_config
from prix.provider.base import pop_interceptor
from prix.provider.base import prg_handshake_profile
from prix.provider.base import push_interceptor
from prix.provider.base import register_weight
from prix.provider.base import reset_preproc_stats
from prix.provider.base import reset_weight_registry
from prix.provider.base import resolve_wview
from prix.provider.base import resolved_prg_tags
from prix.provider.base import set_single_party_session
from prix.provider.base import simulated_dealer_active
from prix.provider.base import simulated_dealer_opt_in
from prix.provider.ring import _MATMUL_IMPL
from prix.provider.ring import _MATMUL_MAX_K_16
from prix.provider.ring import _MATMUL_MAX_K_22
from prix.provider.ring import _MATMUL_MAX_K_INT8
from prix.provider.ring import _eval_ring_op
from prix.provider.ring import _gpu_has_fast_fp64
from prix.provider.ring import _int8_digits
from prix.provider.ring import _int64_conv_int8
from prix.provider.ring import _int64_matmul
from prix.provider.ring import _int64_matmul_exact
from prix.provider.ring import _int64_matmul_int8
from prix.provider.ring import _ring_conv
from prix.provider.ring import _use_int8_matmul
from prix.provider.tfp import TrustedFirstParty
from prix.provider.tfp import _tfp_b2a_rng_jit
from prix.provider.tfp import _tfp_binary_triple_jit
from prix.provider.tfp import _tfp_egk_rng_and_pre_jit
from prix.provider.tfp import _tfp_egk_rng_jit
from prix.provider.tfp import _tfp_linear_matmul_jit
from prix.provider.tfp import _tfp_linear_mul_jit
from prix.provider.tfp import _tfp_ltz_rng_and_pre_jit
from prix.provider.tfp import _tfp_matmul_triple_jit
from prix.provider.tfp import _tfp_mul_triple_and_pre_jit
from prix.provider.tfp import _tfp_mul_triple_jit
from prix.provider.tfp import _tfp_one_hot_jit
from prix.provider.tfp import _tfp_spk_triples_jit
from prix.provider.tfp import _tfp_square_and_pre_jit
from prix.provider.tfp import _tfp_square_jit
from prix.provider.tfp import _tfp_trig_triple_jit
from prix.provider.tfp import _tfp_wrap_rng_jit
from prix.provider.ttp import TrustedThirdParty
from prix.provider.ttp import TTPClient
from prix.provider.ttp import TTPServer

_PROVIDER_INSTANCES = {}


def get_default_provider(device=None):
    """Return the singleton default `TupleProvider` for the active mode."""
    provider_name = canonical_provider_name()
    if provider_name not in _PROVIDER_INSTANCES:
        if provider_name == "TFP":
            _PROVIDER_INSTANCES[provider_name] = TrustedFirstParty(
                device=device
            )
        elif provider_name == "TTP":
            _PROVIDER_INSTANCES[provider_name] = TrustedThirdParty(
                device=device
            )
        else:
            raise ValueError(f"Unknown MPC provider: {provider_name}")
    return _PROVIDER_INSTANCES[provider_name]


def set_default_provider(provider):
    """Set the default MPC provider by name, instance, or class."""
    if isinstance(provider, str):
        cfg.mpc.provider = provider.upper()
    elif isinstance(provider, TupleProvider):
        name = provider.NAME
        cfg.mpc.provider = name
        _PROVIDER_INSTANCES[name] = provider
    elif isinstance(provider, type) and issubclass(provider, TupleProvider):
        cfg.mpc.provider = provider.NAME
    else:
        raise ValueError(f"Invalid provider: {provider}")


def ttp_required():
    """Return True if the canonical provider is 'TTP'."""
    return canonical_provider_name() == "TTP"

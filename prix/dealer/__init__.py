#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unified correlated-randomness dealer package for PriX.

Supports four explicit modes via `cfg.mpc.dealer`:
  - `"online"` (default): stateful-free per-op `OnlineDealerServer` process.
  - `"offline"`: `OfflineDealerServer` pre-generates `Trace` bundles upfront.
  - `"files"`: parties load `.prixpre` bundles from disk via `iter_bundles`.
  - `"simulated"`: insecure `SimulatedDealer` (requires `simulated_dealer`).
"""
# ruff: noqa: F401

import threading

from prix.config import cfg
from prix.dealer.base import _ICPT
from prix.dealer.base import _PREPROC_STATS
from prix.dealer.base import _SESSION
from prix.dealer.base import _WREG
from prix.dealer.base import DEALER_MODES
from prix.dealer.base import FUSED_RANDOMNESS_METHODS
from prix.dealer.base import RANDOMNESS_METHODS
from prix.dealer.base import Dealer
from prix.dealer.base import ReplayDealer
from prix.dealer.base import _acct_fss_key
from prix.dealer.base import _acct_preproc
from prix.dealer.base import _decode_index
from prix.dealer.base import _dispatch
from prix.dealer.base import _encode_index
from prix.dealer.base import _get_prng_offsets
from prix.dealer.base import _interceptors
from prix.dealer.base import _place_tuple
from prix.dealer.base import _przs_np
from prix.dealer.base import _seed
from prix.dealer.base import _seed_shape
from prix.dealer.base import _share_batch
from prix.dealer.base import _share_batch_np
from prix.dealer.base import _weight_entry
from prix.dealer.base import _weight_registry
from prix.dealer.base import _wrap_shares
from prix.dealer.base import apply_wview
from prix.dealer.base import canonical_dealer_mode
from prix.dealer.base import cat_wview
from prix.dealer.base import check_dealer_security
from prix.dealer.base import check_prg_security
from prix.dealer.base import extend_wview
from prix.dealer.base import get_preproc_stats
from prix.dealer.base import pop_interceptor
from prix.dealer.base import prg_handshake_profile
from prix.dealer.base import push_interceptor
from prix.dealer.base import register_weight
from prix.dealer.base import reset_dealer_session
from prix.dealer.base import reset_preproc_stats
from prix.dealer.base import reset_weight_registry
from prix.dealer.base import resolve_wview
from prix.dealer.base import resolved_prg_tags
from prix.dealer.base import set_single_party_session
from prix.dealer.base import simulated_dealer_active
from prix.dealer.base import simulated_dealer_opt_in
from prix.dealer.base import uses_dealer_process
from prix.dealer.bundle_gen import generate
from prix.dealer.bundle_gen import generate_to_dir
from prix.dealer.bundle_gen import iter_bundles
from prix.dealer.bundle_gen import trace
from prix.dealer.bundle_gen import write_bundles
from prix.dealer.bundle_replay import FORMAT_VERSION
from prix.dealer.bundle_replay import Bundle
from prix.dealer.bundle_replay import BundleMismatch
from prix.dealer.bundle_replay import Trace
from prix.dealer.bundle_replay import _check_bundle_id
from prix.dealer.bundle_replay import _check_meta
from prix.dealer.bundle_replay import _fused_replay
from prix.dealer.bundle_replay import _fused_store
from prix.dealer.bundle_replay import _ledger_consume
from prix.dealer.bundle_replay import _Recorder
from prix.dealer.bundle_replay import _Replayer
from prix.dealer.bundle_replay import active
from prix.dealer.bundle_replay import bind_setup
from prix.dealer.bundle_replay import config_hash
from prix.dealer.bundle_replay import ledger_dir
from prix.dealer.bundle_replay import masked_to_linear
from prix.dealer.bundle_replay import prepare
from prix.dealer.bundle_replay import record
from prix.dealer.bundle_replay import replay
from prix.dealer.bundle_replay import trace_of
from prix.dealer.codec import dumps
from prix.dealer.codec import load
from prix.dealer.codec import loads
from prix.dealer.codec import save
from prix.dealer.kernels import _sim_b2a_rng_jit
from prix.dealer.kernels import _sim_binary_triple_jit
from prix.dealer.kernels import _sim_linear_matmul_jit
from prix.dealer.kernels import _sim_linear_mul_jit
from prix.dealer.kernels import _sim_ltz_rng_and_pre_jit
from prix.dealer.kernels import _sim_matmul_triple_jit
from prix.dealer.kernels import _sim_mul_triple_and_pre_jit
from prix.dealer.kernels import _sim_mul_triple_jit
from prix.dealer.kernels import _sim_one_hot_jit
from prix.dealer.kernels import _sim_prob_trunc_rng_and_pre_jit
from prix.dealer.kernels import _sim_prob_trunc_rng_jit
from prix.dealer.kernels import _sim_spk_triples_jit
from prix.dealer.kernels import _sim_square_and_pre_jit
from prix.dealer.kernels import _sim_square_jit
from prix.dealer.kernels import _sim_trig_triple_jit
from prix.dealer.offline import Job
from prix.dealer.offline import OfflineDealerServer
from prix.dealer.offline import receive
from prix.dealer.offline import receive_setup
from prix.dealer.online_client import OnlineDealer
from prix.dealer.online_client import OnlineDealerClient
from prix.dealer.online_server import OnlineDealerServer
from prix.dealer.registry import DealerRNG
from prix.dealer.registry import get_correlation
from prix.dealer.registry import list_correlations
from prix.dealer.registry import register_correlation
from prix.dealer.registry import unregister_correlation
from prix.dealer.simulated import SimulatedDealer
from prix.dealer.staging import _StagedArray
from prix.dealer.staging import _unstage_device
from prix.runtime.tls import ThreadLocalDict

_DEALER_INSTANCES = ThreadLocalDict()
_SYMBOLIC_DEALER_TLS = threading.local()


def get_dealer(device=None):
    """Return the active singleton `Dealer` for the current `cfg.mpc.dealer`."""
    sym = getattr(_SYMBOLIC_DEALER_TLS, "instance", None)
    if sym is not None:
        return sym
    import prix.communicator as comm

    mode = canonical_dealer_mode()
    key = "replay" if mode in ("offline", "files") else mode
    if key == "simulated" and comm.is_initialized():
        check_dealer_security(comm.get().get_world_size())
    if key not in _DEALER_INSTANCES:
        if key == "simulated":
            _DEALER_INSTANCES[key] = SimulatedDealer(device=device)
        elif key == "online":
            _DEALER_INSTANCES[key] = OnlineDealer(device=device)
        elif key == "replay":
            _DEALER_INSTANCES[key] = ReplayDealer(device=device)
        else:
            raise ValueError(f"Unknown dealer mode: {mode}")
    return _DEALER_INSTANCES[key]


def set_dealer(dealer):
    """Set `cfg.mpc.dealer` and cached instance by mode, instance, or class."""
    import prix.communicator as comm

    if isinstance(dealer, str):
        target = canonical_dealer_mode(dealer)
        if target == "simulated" and comm.is_initialized():
            check_dealer_security(comm.get().get_world_size(), mode=target)
        cfg.mpc.dealer = target
    elif isinstance(dealer, Dealer):
        name = dealer.NAME
        if name == "replay":
            cur = str(getattr(cfg.mpc, "dealer", "files")).strip().lower()
            if cur not in ("offline", "files"):
                cfg.mpc.dealer = "files"
        else:
            target = canonical_dealer_mode(name)
            if target == "simulated" and comm.is_initialized():
                check_dealer_security(comm.get().get_world_size(), mode=target)
            cfg.mpc.dealer = target
        _DEALER_INSTANCES[name] = dealer
    elif isinstance(dealer, type) and issubclass(dealer, Dealer):
        name = dealer.NAME
        if name == "replay":
            cur = str(getattr(cfg.mpc, "dealer", "files")).strip().lower()
            if cur not in ("offline", "files"):
                cfg.mpc.dealer = "files"
        else:
            target = canonical_dealer_mode(name)
            if target == "simulated" and comm.is_initialized():
                check_dealer_security(comm.get().get_world_size(), mode=target)
            cfg.mpc.dealer = target
        _DEALER_INSTANCES.pop(name, None)
    else:
        raise ValueError(f"Invalid dealer: {dealer}")

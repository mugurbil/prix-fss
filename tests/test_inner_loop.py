#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for fast researcher inner loop: prix.simulate() and trace_comm."""

import copy

import jax.numpy as jnp
import numpy as np
import pytest

import prix
import prix.communicator as comm
from prix.config import cfg


def _tcp_shape_mismatch_worker():
    rank = comm.get().get_rank()
    arr = (
        jnp.ones((2, 3), dtype=jnp.int64)
        if rank == 0
        else jnp.ones((2, 4), dtype=jnp.int64)
    )
    comm.get().all_reduce(arr, op="sum")


def test_simulate_closures_lambdas_2pc_and_3pc():
    scale = 2.5
    vals = np.array([-1.5, 0.0, 1.5], dtype=np.float32)

    # Inline closure capturing local variables (no module-level function needed)
    out = prix.simulate(
        lambda: (prix.array(vals, src=0) * scale).gelu().reconstruct(),
        world_size=2,
        mode="spline",
        seed=7,
    )
    assert out.shape == vals.shape
    assert np.all(np.isfinite(out))

    # 3-party simulation with concurrent cfg.temp_override inside sigmoid()
    out3 = prix.simulate(
        lambda: prix.array(vals, src=0).sigmoid().reconstruct(),
        world_size=3,
        mode="crypten",
        seed=7,
    )
    expected_sig = 1.0 / (1.0 + np.exp(-vals))
    np.testing.assert_allclose(out3, expected_sig, atol=2e-2)

    # return_all=True returns per-rank list
    all_ranks = prix.simulate(
        lambda: comm.get().get_rank(),
        world_size=3,
        mode="curl",
        return_all=True,
    )
    assert all_ranks == [0, 1, 2]


def test_simulate_deterministic_seed_and_security_profile():
    def _raw_share_and_profile():
        x = prix.array([1.0, -2.0, 3.0], src=0)
        y = x.gelu()
        return np.asarray(y.share), prix.security_profile()

    sh1, prof1 = prix.simulate(
        _raw_share_and_profile, world_size=2, mode="spline", seed=42
    )
    sh2, prof2 = prix.simulate(
        _raw_share_and_profile, world_size=2, mode="spline", seed=42
    )
    np.testing.assert_array_equal(sh1, sh2)
    assert prof1["inproc_transport"] is True
    assert prof1["deterministic_seed"] is True
    assert prof1["secure"] is False

    # Without explicit seed: deterministic_seed=False, still insecure (inproc)
    _, prof_noseed = prix.simulate(
        _raw_share_and_profile, world_size=2, mode="spline"
    )
    assert prof_noseed["inproc_transport"] is True
    assert prof_noseed["deterministic_seed"] is False
    assert prof_noseed["secure"] is False


def test_simulate_preserves_simulated_dealer_opt_in_and_parent_cfg():
    orig_mode_method = cfg.functions.gelu.method

    # Simulated dealer without explicit opt-in must still raise
    with pytest.raises(RuntimeError):
        prix.simulate(
            lambda: prix.array([1.0], src=0).gelu().reconstruct(),
            world_size=2,
            mode="spline",
            dealer="simulated",
        )

    # With explicit opt-in it succeeds
    out = prix.simulate(
        lambda: prix.array([1.0], src=0).gelu().reconstruct(),
        world_size=2,
        mode="spline",
        dealer="simulated",
        overrides={"mpc.simulated_dealer": True},
        seed=0,
    )
    assert out.shape == (1,)
    # Parent config must be completely isolated from simulation overrides
    assert cfg.functions.gelu.method == orig_mode_method


def test_trace_comm_detects_shape_mismatch_op_mismatch_and_deadlock():
    # 1. Shape mismatch in prix.simulate(..., trace_comm=True)
    def _shape_mismatch():
        rank = comm.get().get_rank()
        arr = (
            jnp.ones((2, 3), dtype=jnp.int64)
            if rank == 0
            else jnp.ones((2, 4), dtype=jnp.int64)
        )
        comm.get().all_reduce(arr, op="sum")

    with pytest.raises(prix.RankDesyncError) as exc_info:
        prix.simulate(
            _shape_mismatch, world_size=2, mode="curl", trace_comm=True
        )
    msg = str(exc_info.value)
    assert "(2, 3)" in msg and "(2, 4)" in msg

    # 2. Collective op mismatch (all_reduce vs broadcast)
    def _op_mismatch():
        rank = comm.get().get_rank()
        arr = jnp.ones((2,), dtype=jnp.int64)
        if rank == 0:
            comm.get().all_reduce(arr, op="sum")
        else:
            comm.get().broadcast(arr, src=0)

    with pytest.raises(prix.RankDesyncError) as exc_info:
        prix.simulate(_op_mismatch, world_size=2, mode="curl", trace_comm=True)
    assert "all_reduce" in str(exc_info.value) or "broadcast" in str(
        exc_info.value
    )

    # 3. Asymmetric early return triggers immediate RankDesyncError (no hang)
    def _asymmetric_return():
        if comm.get().get_rank() == 0:
            comm.get().all_reduce(jnp.ones((2,), dtype=jnp.int64), op="sum")
        return 1

    with pytest.raises(prix.RankDesyncError):
        prix.simulate(
            _asymmetric_return, world_size=2, mode="curl", trace_comm=True
        )

    # 4. security_profile reports trace_comm=True when enabled
    prof = prix.simulate(
        lambda: prix.security_profile(),
        world_size=2,
        mode="curl",
        trace_comm=True,
    )
    assert prof["trace_comm"] is True


def test_trace_comm_tcp_multiprocess_shape_mismatch():
    saved = copy.deepcopy(cfg.config)
    try:
        cfg.set_mode("curl")
        with cfg.temp_override({"debug.trace_comm": True}):
            with pytest.raises(prix.RankDesyncError) as exc_info:
                prix.run(
                    _tcp_shape_mismatch_worker,
                    world_size=2,
                    transport="tcp",
                    timeout=30,
                )
    finally:
        cfg.set_config(saved)
    msg = str(exc_info.value)
    assert "(2, 3)" in msg and "(2, 4)" in msg

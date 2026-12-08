#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for 1-file plugin registries: approximations, presets, correlations."""

import copy

import jax.numpy as jnp
import numpy as np
import pytest

import prix
from prix import fss
from prix import protocols
import prix.communicator as comm
from prix.config import cfg
from prix.config.config import PrixConfig
import prix.dealer as dealer_mod
from prix.dealer import DealerRNG
from prix.dealer import get_dealer
from prix.dealer import register_correlation
from prix.dealer import unregister_correlation
from prix.diagnostics import breakdown
from prix.diagnostics import estimate_cost

# ---------------------------------------------------------------------------
# Module-level plugin definitions (also importable by spawned prix.run workers)
# ---------------------------------------------------------------------------


def _cube_key_bits(world_size, shape):
    n = int(np.prod(shape)) if len(shape) else 1
    return 64 * 3 * n


@register_correlation("generate_test_cube_triple", key_bits=_cube_key_bits)
def _gen_test_cube_triple(world_size: int, rng: DealerRNG, shape):
    r = rng.ring(shape)
    r2 = r * r
    r3 = r2 * r
    r_sh = rng.share_additive(r)
    r2_sh = rng.share_additive(r2)
    r3_sh = rng.share_additive(r3)
    return [(r_sh[p], r2_sh[p], r3_sh[p]) for p in range(world_size)]


@prix.register_approximation(
    "gelu",
    "test_cube_poly",
    params={"cube_coeff": 0.25},
    two_party_only=False,
)
def _test_cube_poly_gelu(x):
    """Toy 1-round cubic polynomial using `generate_test_cube_triple`."""
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    coeff = float(cfg.functions.gelu.cube_coeff)
    r_sh, r2_sh, r3_sh = get_dealer().generate_test_cube_triple(x.size())
    delta = comm.get().all_reduce(x.share - r_sh, op="sum")
    if is_symbolic_mode():
        x3 = prix.Array.from_shares(
            _MetaShare(x.size(), np.int64),
            precision=3 * x.precision,
            device=x.device,
        )
    else:
        is_r0 = comm.get().get_rank() == 0
        d2 = delta * delta
        d3 = d2 * delta
        x3_sh = r3_sh + 3 * delta * r2_sh + 3 * d2 * r_sh + (d3 if is_r0 else 0)
        x3 = prix.Array.from_shares(
            x3_sh, precision=3 * x.precision, device=x.device
        )
    x3 = x3.trunc_pr(62, 2 * x.precision)
    x3.precision = x.precision
    return x * 0.5 + x3 * coeff


prix.register_preset(
    "test_cube_preset",
    {
        "functions.gelu.method": "test_cube_poly",
        "functions.gelu.cube_coeff": 0.25,
    },
    base="curl",
)


def _worker_cube_gelu(vals):
    x = prix.array(vals, src=0)
    comm.get().reset_communication_stats()
    dealer_mod.reset_preproc_stats()
    with breakdown() as bd:
        y = x.gelu()
    rec = np.asarray(y.reconstruct(), dtype=np.float64)
    return (
        rec,
        bd.result.total.rounds,
        bd.result.total.online_bytes,
        bd.result.total.preproc_bytes_l128,
    )


_CUBE_VALS = np.array([-1.5, -0.5, 0.25, 1.25], dtype=np.float32)


def _worker_cube_trace_fn():
    x = prix.array(_CUBE_VALS, src=0)
    return x.gelu()


def _worker_cube_files_replay(vals, bundle_bytes_by_rank):
    rank = comm.get().get_rank()
    bundle = dealer_mod.loads(bundle_bytes_by_rank[rank])
    with dealer_mod.replay(bundle):
        x = prix.array(vals, src=0)
        comm.get().reset_communication_stats()
        dealer_mod.reset_preproc_stats()
        with breakdown() as bd:
            y = x.gelu()
    rec = np.asarray(y.reconstruct(), dtype=np.float64)
    return (
        rec,
        bd.result.total.rounds,
        bd.result.total.online_bytes,
    )


def _worker_cube_offline_job(vals):
    dealer_mod.receive_setup()
    bundle = dealer_mod.receive()
    with dealer_mod.replay(bundle):
        x = prix.array(vals, src=0)
        comm.get().reset_communication_stats()
        with breakdown() as bd:
            y = x.gelu()
    rec = np.asarray(y.reconstruct(), dtype=np.float64)
    return rec, bd.result.total.rounds, bd.result.total.online_bytes


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_approximation_registry_and_strict_overrides():
    @prix.register_approximation(
        "silu",
        "temp_scaled_sq",
        params={"temp_scale": 0.125},
        two_party_only=True,
    )
    def _temp_silu(x):
        s = float(cfg.functions.silu.temp_scale)
        return x.square() * s

    try:
        assert "temp_scaled_sq" in prix.list_approximations("silu")
        assert "silu" in prix.list_approximations()

        # Strict override validation accepts plugin params and rejects typos
        with cfg.temp_override(
            {
                "functions.silu.method": "temp_scaled_sq",
                "functions.silu.temp_scale": 0.5,
            },
            strict=True,
        ):
            assert cfg.functions.silu.temp_scale == 0.5

        with pytest.raises(ValueError):
            with cfg.temp_override(
                {
                    "functions.silu.method": "temp_scaled_sq",
                    "functions.silu.nonexistent_param": 1.0,
                },
                strict=True,
            ):
                pass

        # Works at world_size=2
        vals = np.array([-2.0, 0.5, 1.5], dtype=np.float32)
        out = prix.simulate(
            lambda: prix.array(vals, src=0).silu().reconstruct(),
            world_size=2,
            mode="curl",
            overrides={
                "functions.silu.method": "temp_scaled_sq",
                "functions.silu.temp_scale": 0.5,
            },
            seed=0,
        )
        np.testing.assert_allclose(out, 0.5 * vals * vals, atol=1e-2)

        # two_party_only=True rejects world_size=3
        with pytest.raises(ValueError, match="2-party"):
            prix.simulate(
                lambda: prix.array(vals, src=0).silu().reconstruct(),
                world_size=3,
                mode="curl",
                overrides={"functions.silu.method": "temp_scaled_sq"},
                seed=0,
            )
    finally:
        prix.unregister_approximation("silu", "temp_scaled_sq")
    assert "temp_scaled_sq" not in prix.list_approximations("silu")


def test_preset_registry_lifecycle_and_builtin_protection():
    assert "test_cube_preset" in prix.list_presets()
    # Built-in _PRESET_FILES must remain strictly untouched
    assert "test_cube_preset" not in PrixConfig._PRESET_FILES

    # Cannot overwrite built-in presets
    with pytest.raises(ValueError):
        prix.register_preset("spline", {}, base="curl")

    prix.register_preset(
        "temp_my_preset",
        {"functions.gelu.method": "test_cube_poly"},
        base="curl",
    )
    try:
        assert "temp_my_preset" in prix.list_presets()
        out = prix.simulate(
            lambda: prix.array([1.0, -1.0], src=0).gelu().reconstruct(),
            world_size=2,
            mode="temp_my_preset",
            seed=0,
        )
        expected = 0.5 * np.array([1.0, -1.0]) + 0.25 * (
            np.array([1.0, -1.0]) ** 3
        )
        np.testing.assert_allclose(out, expected, atol=1e-2)
    finally:
        prix.unregister_preset("temp_my_preset")
    assert "temp_my_preset" not in prix.list_presets()


def test_custom_correlation_parity_all_dealers_and_symbolic():
    vals = np.array([-1.5, -0.5, 0.25, 1.25], dtype=np.float32)
    expected = 0.5 * vals + 0.25 * (vals**3)

    # 1. Online dealer via prix.simulate()
    rec_on, r_on, b_on, p_on = prix.simulate(
        _worker_cube_gelu, vals, world_size=2, mode="test_cube_preset", seed=1
    )
    np.testing.assert_allclose(rec_on, expected, atol=1e-2)

    # 2. Simulated dealer (explicitly opted-in)
    rec_sim, r_sim, b_sim, p_sim = prix.simulate(
        _worker_cube_gelu,
        vals,
        world_size=2,
        mode="test_cube_preset",
        dealer="simulated",
        overrides={"mpc.simulated_dealer": True},
        seed=1,
    )
    np.testing.assert_allclose(rec_sim, expected, atol=1e-2)
    assert (r_sim, b_sim, p_sim) == (r_on, b_on, p_on)

    # 3. 3-party online dealer
    rec_3p, r_3p, b_3p, p_3p = prix.simulate(
        _worker_cube_gelu, vals, world_size=3, mode="test_cube_preset", seed=1
    )
    np.testing.assert_allclose(rec_3p, expected, atol=1e-2)
    assert r_3p == r_on
    assert b_3p == 2 * b_on

    # 4. Offline files bundle trace -> generate -> codec -> replay
    saved_cfg = copy.deepcopy(cfg.config)
    try:
        cfg.load_config("test_cube_preset")
        tr = dealer_mod.trace(
            _worker_cube_trace_fn, world_size=2, mode="test_cube_preset"
        )
        _setup, batches = dealer_mod.generate(tr, n=1)
        bundle_bytes = [dealer_mod.dumps(b) for b in batches[0]]
    finally:
        cfg.set_config(saved_cfg)

    rec_files, r_files, b_files = prix.simulate(
        _worker_cube_files_replay,
        vals,
        bundle_bytes,
        world_size=2,
        mode="test_cube_preset",
        dealer="files",
        seed=1,
    )
    np.testing.assert_allclose(rec_files, expected, atol=1e-2)
    assert (r_files, b_files) == (r_on, b_on)

    # 5. Multi-process prix.run() (OnlineDealerServer & OfflineDealerServer)
    rec_mp, r_mp, b_mp, p_mp = prix.run(
        _worker_cube_gelu, vals, world_size=2, mode="test_cube_preset"
    )
    np.testing.assert_allclose(rec_mp, expected, atol=1e-2)
    assert (r_mp, b_mp, p_mp) == (r_on, b_on, p_on)

    rec_off, r_off, b_off = prix.run(
        _worker_cube_offline_job,
        vals,
        world_size=2,
        mode="test_cube_preset",
        dealer=dealer_mod.Job(tr, n=1),
    )
    np.testing.assert_allclose(rec_off, expected, atol=1e-2)
    assert (r_off, b_off) == (r_on, b_on)

    # 6. Symbolic estimate_cost exact parity
    def _sym_fn(shape):
        x = prix.diagnostics.meta_array(shape)
        return x.gelu()

    est2 = estimate_cost(
        _sym_fn, vals.shape, world_size=2, mode="test_cube_preset"
    )
    assert (est2.rounds, est2.online_bytes, est2.preproc_bytes_l128) == (
        r_on,
        b_on,
        p_on,
    )
    est3 = estimate_cost(
        _sym_fn, vals.shape, world_size=3, mode="test_cube_preset"
    )
    assert (est3.rounds, est3.online_bytes, est3.preproc_bytes_l128) == (
        r_3p,
        b_3p,
        p_3p,
    )


def test_unregistered_correlation_rpc_rejected():
    from prix.dealer.registry import execute_server_custom

    with pytest.raises(ValueError, match="Unknown custom dealer correlation"):
        execute_server_custom(None, "definitely_not_registered", (), {})


def test_correlation_register_unregister():
    @register_correlation("temp_dummy_corr")
    def _dummy(world_size, rng, shape):
        r = rng.ring(shape)
        return rng.share_additive(r)

    try:
        assert "temp_dummy_corr" in dealer_mod.list_correlations()
    finally:
        unregister_correlation("temp_dummy_corr")
    assert "temp_dummy_corr" not in dealer_mod.list_correlations()


@register_correlation("generate_test_vdcf_step", two_party_only=True)
def _gen_test_vdcf_step(world_size: int, rng: DealerRNG, shape, nbits: int):
    n = int(np.prod(shape)) if len(shape) else 1
    mask = (1 << int(nbits)) - 1
    r = rng.ring((n,)).astype(jnp.uint64) & jnp.uint64(mask)
    beta = jnp.ones((n, 2), dtype=jnp.int64)
    beta = beta.at[:, 1].set(jnp.int64(3))
    k0, k1 = rng.seed(n), rng.seed(n)
    cw, vcw, gcw = fss.vdcf_gen_jit(r, beta, k0, k1, int(nbits))
    r_sh = rng.share_additive(r.astype(jnp.int64))
    return [
        (r_sh[0], k0, cw, vcw, gcw),
        (r_sh[1], k1, cw, vcw, gcw),
    ]


def _worker_vdcf_plugin(raw_vals, nbits):
    n = len(raw_vals)
    mask = (1 << int(nbits)) - 1
    r_sh, s_init, cw, vcw, gcw = get_dealer().generate_test_vdcf_step(
        (n,), int(nbits)
    )
    x_sh = prix.array(raw_vals, src=0, precision=0).share
    x_hat = comm.get().all_reduce(x_sh + r_sh, op="sum").astype(
        jnp.uint64
    ) & jnp.uint64(mask)
    pid = comm.get().get_rank()
    out_1d = fss.vdcf_eval_jit(x_hat, s_init, cw, vcw, gcw, pid, int(nbits))
    out_2d = fss.vdcf_eval_jit(
        x_hat[None, :], s_init, cw, vcw, gcw, pid, int(nbits)
    )
    y_1d = comm.get().all_reduce(out_1d, op="sum")
    y_2d = comm.get().all_reduce(out_2d, op="sum")
    r_open = comm.get().all_reduce(r_sh, op="sum").astype(
        jnp.uint64
    ) & jnp.uint64(mask)
    expected_lt = (x_hat < r_open).astype(jnp.int64)
    return np.asarray(y_1d), np.asarray(y_2d), np.asarray(expected_lt)


def test_accelerated_plugin_primitives_exports_and_vdcf_plugin():
    for name in (
        "VDCF_MAX_PAYLOAD",
        "vdcf_cw_levels",
        "vdcf_eval_jit",
        "vdcf_gen_jit",
        "vdcf_leaf_bits",
        "vdcf_n_leaves",
        "dpf_gen_jit",
        "dpf_eval_lt_jit",
        "dcf_gen_arith_jit",
        "dcf_eval_arith_jit",
        "dpf_one_hot_gen_jit",
        "dpf_one_hot_eval_jit",
    ):
        assert hasattr(fss, name), f"prix.fss missing {name}"
    assert hasattr(protocols, "lut_dot")
    assert hasattr(protocols, "bior_lut_dot")

    # Verify a 1-file 2-party FSS plugin built on `prix.fss.vdcf_*` works under
    # both `prix.simulate` and multi-process `prix.run` with the online dealer.
    nbits = 12
    raw = np.array([0, 7, 1024, (1 << nbits) - 1], dtype=np.int64)
    y1_sim, y2_sim, exp_sim = prix.simulate(
        _worker_vdcf_plugin,
        raw,
        nbits,
        world_size=2,
        mode="spline",
        seed=123,
    )
    assert y1_sim.shape == (4, 2)
    assert y2_sim.shape == (1, 4, 2)
    np.testing.assert_array_equal(y2_sim[0], y1_sim)
    np.testing.assert_array_equal(y1_sim[:, 0], exp_sim)
    np.testing.assert_array_equal(y1_sim[:, 1], 3 * exp_sim)

    y1_cc, y2_cc, exp_cc = prix.simulate(
        _worker_vdcf_plugin,
        raw,
        nbits,
        world_size=2,
        mode="spline",
        overrides={"mpc.fss_prg": "chacha12"},
        seed=123,
    )
    np.testing.assert_array_equal(y2_cc[0], y1_cc)
    np.testing.assert_array_equal(y1_cc[:, 0], exp_cc)
    np.testing.assert_array_equal(y1_cc[:, 1], 3 * exp_cc)

    y1_mp, y2_mp, exp_mp = prix.run(
        _worker_vdcf_plugin, raw, nbits, world_size=2, mode="spline"
    )
    np.testing.assert_array_equal(y2_mp[0], y1_mp)
    np.testing.assert_array_equal(y1_mp[:, 0], exp_mp)
    np.testing.assert_array_equal(y1_mp[:, 1], 3 * exp_mp)


def teardown_module():
    """Remove module-level test plugins so multi-file pytest stays clean."""
    prix.unregister_preset("test_cube_preset")
    prix.unregister_approximation("gelu", "test_cube_poly")
    unregister_correlation("generate_test_cube_triple")
    unregister_correlation("generate_test_vdcf_step")

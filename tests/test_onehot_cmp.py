#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for 3-round (Pi_OneHot-3R) and 2-round (Pi_OneHot-Cmp) comparisons."""

import tempfile
import unittest

import numpy as np

import prix
from prix import onehot_cmp
import prix.communicator as comm
from prix.config import cfg
from prix.dealer import bundle_gen
from prix.dealer import bundle_replay
from prix.dealer import get_preproc_stats
from prix.dealer import reset_preproc_stats


def _edge_values():
    """Signed fixed-point test vector hitting 0, +/-1, and chunk boundaries."""
    vals = [
        0.0,
        1.0,
        -1.0,
        2.0**-16,
        -(2.0**-16),
        0.5,
        -0.5,
        3.999,
        4.0,
        4.001,
        -3.999,
        -4.0,
        -4.001,
        127.5,
        -127.5,
        1024.0,
        -1024.0,
        65536.0,
        -65536.0,
        1e7,
        -1e7,
    ]
    return np.asarray(vals, dtype=np.float64)


def _run_crypten(fn, *args, world_size=2, overrides=None):
    """Run `fn` under mode='crypten' with parent-side config overrides."""
    cfg.set_mode("crypten")
    eff = {"communicator.verbose": True}
    eff.update(overrides or {})
    with cfg.temp_override(eff):
        return prix.run(fn, *args, world_size=world_size)


def _party_cmp_and_ops():
    x_np = _edge_values()
    y_np = np.asarray(
        [0.0, 1.0, 0.0, 2.0**-16, 0.0] + [1.0] * (len(x_np) - 5),
        dtype=np.float64,
    )
    x = prix.array(x_np, src=0)
    y = prix.array(y_np, src=0)

    comm.get().reset_communication_stats()
    reset_preproc_stats()
    ltz = x < 0
    ltz_stats = (
        comm.get().comm_rounds,
        comm.get().comm_bytes,
        get_preproc_stats(),
    )

    comm.get().reset_communication_stats()
    reset_preproc_stats()
    eqz = x == y
    eqz_stats = (
        comm.get().comm_rounds,
        comm.get().comm_bytes,
        get_preproc_stats(),
    )

    comm.get().reset_communication_stats()
    reset_preproc_stats()
    relu = x.relu()
    relu_stats = (
        comm.get().comm_rounds,
        comm.get().comm_bytes,
        get_preproc_stats(),
    )

    from prix import protocols

    comm.get().reset_communication_stats()
    reset_preproc_stats()
    if protocols._onehot_active():
        g_ltz, g_abs, g_neg = protocols._onehot_ltz_and_abs_lt(
            x, 4.0, return_neg_part=True
        )
        gate_stats = (
            comm.get().comm_rounds,
            comm.get().comm_bytes,
            get_preproc_stats(),
        )
        comm.get().reset_communication_stats()
        multi = protocols._onehot_lt_multi(x, [-4.0, -1.95, 0.0, 3.0, 100.0])
        multi_rounds = comm.get().comm_rounds
    else:
        g_ltz = x < 0
        g_abs = (x < 4.0) * (x > -4.0)
        g_neg = x * g_ltz
        gate_stats = (0, 0, {"bytes": 0.0})
        multi = prix.stack([x < t for t in [-4.0, -1.95, 0.0, 3.0, 100.0]])
        multi_rounds = 0

    abs_x = x.abs()
    pair_max = prix.stack([x, y]).max(dim=0, return_argmax=False)

    return {
        "ltz": np.asarray(ltz.reconstruct()),
        "eqz": np.asarray(eqz.reconstruct()),
        "relu": np.asarray(relu.reconstruct()),
        "abs": np.asarray(abs_x.reconstruct()),
        "pair_max": np.asarray(pair_max.reconstruct()),
        "g_ltz": np.asarray(g_ltz.reconstruct()),
        "g_abs": np.asarray(g_abs.reconstruct()),
        "g_neg": np.asarray(g_neg.reconstruct()),
        "multi": np.asarray(multi.reconstruct()),
        "ltz_stats": ltz_stats,
        "eqz_stats": eqz_stats,
        "relu_stats": relu_stats,
        "gate_stats": gate_stats,
        "multi_rounds": multi_rounds,
    }


def _party_exact_truncmod():
    from prix.approximations.dispatch import _exact_truncmod

    vals = np.asarray(
        [0, 1, 13, 8191, 8192, 8193, 65535, 123456], dtype=np.int64
    )
    u = prix.Array.from_shares(
        vals if comm.get().get_rank() == 0 else np.zeros_like(vals),
        precision=0,
    )
    q, rem = _exact_truncmod(u, 13)
    return (
        np.asarray(comm.get().all_reduce(q.share), dtype=np.int64),
        np.asarray(comm.get().all_reduce(rem.share), dtype=np.int64),
    )


def _party_record_replay_parity():
    x_np = np.asarray([-5.5, -0.25, 0.0, 0.25, 4.0, 12.75], dtype=np.float64)
    x = prix.array(x_np, src=0)

    def step(inp):
        return inp.relu(), inp < 0

    comm.get().reset_communication_stats()
    live_relu, live_ltz = step(x)
    live_rounds = comm.get().comm_rounds
    live_bytes = comm.get().comm_bytes

    pre = bundle_replay.record(step, x)
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        rep_relu, rep_ltz = step(x)
    rep_rounds = comm.get().comm_rounds
    rep_bytes = comm.get().comm_bytes

    return {
        "live_relu": np.asarray(live_relu.reconstruct()),
        "live_ltz": np.asarray(live_ltz.reconstruct()),
        "rep_relu": np.asarray(rep_relu.reconstruct()),
        "rep_ltz": np.asarray(rep_ltz.reconstruct()),
        "live_rounds": live_rounds,
        "live_bytes": live_bytes,
        "rep_rounds": rep_rounds,
        "rep_bytes": rep_bytes,
    }


def _party_file_bundle_replay(bundle_dir):
    x_np = np.asarray([-3.5, 0.0, 2.25, 9.5], dtype=np.float64)
    x = prix.array(x_np, src=0)
    r = comm.get().get_rank()
    pre = bundle_gen.prepare(
        bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
    )
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        out = x.relu()
    rounds = comm.get().comm_rounds
    nbytes = comm.get().comm_bytes
    return np.asarray(out.reconstruct()), rounds, nbytes


def _trace_relu_step():
    x = prix.array(np.zeros(4, dtype=np.float64), src=0)
    return x.relu()


class TestOneHotLayoutAndConfig(unittest.TestCase):
    def test_balanced_layout_sizes(self):
        # 3-round F2+daBit at n=48: C=8, (5,6^7), 136.125 B ltz / 144.125 B relu
        lay3 = onehot_cmp.resolve_layout("ltz", 48, 0, f2_monos=True)
        self.assertEqual(lay3.chunk_widths, (5, 6, 6, 6, 6, 6, 6, 6))
        self.assertEqual(onehot_cmp.preproc_bits(lay3, 1, "cmp"), 1089)
        self.assertEqual(onehot_cmp.preproc_bits(lay3, 1, "relu"), 1153)
        self.assertEqual(
            onehot_cmp.preproc_bits(lay3, 1, "ltz_abs_lt_neg"), 2179
        )

        # 3-round F2+daBit at n=64: C=9, (7,)*9, 264.125 B ltz / 272.125 B relu
        lay3_64 = onehot_cmp.resolve_layout("ltz", 64, 0, f2_monos=True)
        self.assertEqual(lay3_64.chunk_widths, (7,) * 9)
        self.assertEqual(onehot_cmp.preproc_bits(lay3_64, 1, "cmp"), 2113)
        self.assertEqual(onehot_cmp.preproc_bits(lay3_64, 1, "relu"), 2177)

        # 2-round Z_{2^64} at n=48: C=5, (9,9,9,10,10), 840 B ltz / 1216 B relu
        lay2 = onehot_cmp.resolve_layout("ltz", 48, 0, f2_monos=False)
        self.assertEqual(lay2.chunk_widths, (9, 9, 9, 10, 10))
        self.assertEqual(onehot_cmp.preproc_bits(lay2, 1, "cmp"), 840 * 8)
        self.assertEqual(onehot_cmp.preproc_bits(lay2, 1, "relu"), 1216 * 8)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp": "bogus"})
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp_rounds": 4})
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp_bits": 1})
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp_chunk_bits": 17})


class TestOneHotComparison(unittest.TestCase):
    def _assert_ops(self, res, expected_rounds):
        x = _edge_values()
        y = np.asarray(
            [0.0, 1.0, 0.0, 2.0**-16, 0.0] + [1.0] * (len(x) - 5),
            dtype=np.float64,
        )
        np.testing.assert_allclose(res["ltz"], (x < 0).astype(float), atol=1e-4)
        np.testing.assert_allclose(
            res["eqz"], (x == y).astype(float), atol=1e-4
        )
        np.testing.assert_allclose(res["relu"], np.maximum(x, 0.0), atol=1e-3)
        np.testing.assert_allclose(res["abs"], np.abs(x), atol=1e-3)
        np.testing.assert_allclose(res["pair_max"], np.maximum(x, y), atol=1e-3)
        np.testing.assert_allclose(
            res["g_ltz"], (x < 0).astype(float), atol=1e-4
        )
        np.testing.assert_allclose(
            res["g_abs"], (np.abs(x) < 4.0).astype(float), atol=1e-4
        )
        np.testing.assert_allclose(
            res["g_neg"], np.where(x < 0, x, 0.0), atol=1e-3
        )
        exp_multi = np.stack(
            [(x < t).astype(float) for t in [-4.0, -1.95, 0.0, 3.0, 100.0]],
            axis=0,
        )
        np.testing.assert_allclose(res["multi"], exp_multi, atol=1e-4)
        if expected_rounds is not None:
            self.assertEqual(res["ltz_stats"][0], expected_rounds)
            self.assertEqual(res["eqz_stats"][0], expected_rounds)
            self.assertEqual(res["relu_stats"][0], expected_rounds)
            self.assertEqual(res["gate_stats"][0], expected_rounds)
            self.assertEqual(res["multi_rounds"], expected_rounds)

    def test_3round_default_online_2pc(self):
        res = _run_crypten(_party_cmp_and_ops, world_size=2)
        self._assert_ops(res, expected_rounds=3)

    def test_2round_online_2pc(self):
        res = _run_crypten(
            _party_cmp_and_ops,
            world_size=2,
            overrides={"mpc.cmp_rounds": 2},
        )
        self._assert_ops(res, expected_rounds=2)

    def test_3round_3pc_online_and_simulated(self):
        res_on = _run_crypten(_party_cmp_and_ops, world_size=3)
        self._assert_ops(res_on, expected_rounds=3)
        res_sim = _run_crypten(
            _party_cmp_and_ops,
            world_size=3,
            overrides={"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        )
        self._assert_ops(res_sim, expected_rounds=3)

    def test_2round_3pc_online(self):
        res = _run_crypten(
            _party_cmp_and_ops,
            world_size=3,
            overrides={"mpc.cmp_rounds": 2},
        )
        self._assert_ops(res, expected_rounds=2)

    def test_gmw_optional_fallback(self):
        res = _run_crypten(
            _party_cmp_and_ops,
            world_size=2,
            overrides={"mpc.cmp": "gmw"},
        )
        self._assert_ops(res, expected_rounds=None)
        self.assertGreaterEqual(res["ltz_stats"][0], 8)

    def test_exact_truncmod_3round_and_2round(self):
        vals = np.asarray(
            [0, 1, 13, 8191, 8192, 8193, 65535, 123456], dtype=np.int64
        )
        for rounds in (3, 2):
            q, rem = _run_crypten(
                _party_exact_truncmod,
                world_size=2,
                overrides={"mpc.cmp_rounds": rounds},
            )
            np.testing.assert_array_equal(q, vals >> 13)
            np.testing.assert_array_equal(rem, vals & ((1 << 13) - 1))

    def test_dealer_mode_parity_3round_and_2round(self):
        for rounds in (3, 2):
            on = _run_crypten(
                _party_record_replay_parity,
                world_size=2,
                overrides={"mpc.cmp_rounds": rounds},
            )
            sim = _run_crypten(
                _party_record_replay_parity,
                world_size=2,
                overrides={
                    "mpc.cmp_rounds": rounds,
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            )
            self.assertEqual(on["live_rounds"], rounds * 2)
            self.assertEqual(on["live_rounds"], on["rep_rounds"])
            self.assertEqual(on["live_bytes"], on["rep_bytes"])
            self.assertEqual(on["live_rounds"], sim["live_rounds"])
            self.assertEqual(on["live_bytes"], sim["live_bytes"])
            np.testing.assert_allclose(on["live_relu"], on["rep_relu"])
            np.testing.assert_allclose(on["live_ltz"], on["rep_ltz"])

        # Also verify pre-generated file bundle replay ("files" dealer mode).
        with tempfile.TemporaryDirectory() as tmp:
            cfg.set_mode("crypten")
            with cfg.temp_override({"communicator.verbose": True}):
                tr = bundle_gen.trace(_trace_relu_step, world_size=2)
                setup, bundles = bundle_gen.generate(tr, n=1)
                bundle_gen.write_bundles(setup, bundles, tmp)
            got, rds, _ = _run_crypten(
                _party_file_bundle_replay,
                tmp,
                world_size=2,
                overrides={"mpc.dealer": "files"},
            )
            np.testing.assert_allclose(
                got, np.asarray([0.0, 0.0, 2.25, 9.5]), atol=1e-3
            )
            self.assertEqual(rds, 3)

    def test_layout_validation_guards(self):
        import prix.onehot_cmp as oh

        # Must reject tiny chunk sizes before allocating exponential monomials.
        with self.assertRaises(ValueError):
            oh.fixed_layout("ltz", 48, 1, f2_monos=True)
        with self.assertRaises(ValueError):
            oh.fixed_layout("eqz", 48, 1, f2_monos=False)
        with self.assertRaises(ValueError):
            oh.mode_k_and_neg("multi_0")
        with self.assertRaises(ValueError):
            oh.mode_k_and_neg("multi_-2")


if __name__ == "__main__":
    unittest.main()

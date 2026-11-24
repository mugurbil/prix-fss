#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for N-party Step protocols (comparisons, ReLU, gating, ARS)."""

import os
import tempfile
import unittest

import numpy as np

import prix
from prix import comparisons
import prix.communicator as comm
from prix.config import cfg
from prix.dealer import bundle_gen
from prix.dealer import bundle_replay
from prix.dealer import get_preproc_stats
from prix.dealer import reset_preproc_stats
from prix.step import kernels as step_kernels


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

    comm.get().reset_communication_stats()
    reset_preproc_stats()
    g_ltz, g_abs, g_neg = comparisons.ltz_and_abs_lt(
        x, 4.0, return_neg_part=True
    )
    gate_stats = (
        comm.get().comm_rounds,
        comm.get().comm_bytes,
        get_preproc_stats(),
    )
    comm.get().reset_communication_stats()
    multi = comparisons.lt_multi(x, [-4.0, -1.95, 0.0, 3.0, 100.0])
    multi_rounds = comm.get().comm_rounds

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
        [-123456, -8193, -8192, -1, 0, 1, 13, 8191, 8192, 8193, 65535, 123456],
        dtype=np.int64,
    )
    u = prix.Array.from_shares(
        vals if comm.get().get_rank() == 0 else np.zeros_like(vals),
        precision=0,
    )
    comm.get().reset_communication_stats()
    q, rem = _exact_truncmod(u, 13)
    rounds = comm.get().comm_rounds
    return (
        np.asarray(comm.get().all_reduce(q.share), dtype=np.int64),
        np.asarray(comm.get().all_reduce(rem.share), dtype=np.int64),
        rounds,
    )


def _ars_test_ints(m: int) -> np.ndarray:
    """Signed int64 inputs hitting 0, ties, chunk boundaries, and large mags."""
    half = 1 << (m - 1)
    full = 1 << m
    vals = [
        0,
        1,
        -1,
        half - 1,
        half,
        half + 1,
        -half - 1,
        -half,
        -half + 1,
        full - 1,
        full,
        full + 1,
        -full - 1,
        -full,
        -full + 1,
        (1 << 20) + 12345,
        -((1 << 20) + 12345),
        (1 << 40) - 7,
        -((1 << 40) - 7),
        (1 << 61) - full,
        -((1 << 61) - full),
    ]
    return np.asarray(vals, dtype=np.int64)


def _party_step_ars_sweep():
    out = {}
    for m in (1, 5, 13, 16, 20, 30):
        vals = _ars_test_ints(m)
        x = prix.Array.from_shares(
            vals if comm.get().get_rank() == 0 else np.zeros_like(vals),
            precision=0,
        )
        comm.get().reset_communication_stats()
        reset_preproc_stats()
        y = x.trunc_pr(62, m)
        stats = (
            comm.get().comm_rounds,
            comm.get().comm_bytes,
            get_preproc_stats(),
        )
        out[m] = (
            np.asarray(comm.get().all_reduce(y.share), dtype=np.int64),
            stats,
        )
    return out


def _party_step_ars_batch():
    from prix.protocols import _trunc_pr_batch

    shifts = (5, 13, 16, 20)
    arrays = []
    for m in shifts:
        vals = _ars_test_ints(m)
        arrays.append(
            prix.Array.from_shares(
                vals if comm.get().get_rank() == 0 else np.zeros_like(vals),
                precision=0,
            )
        )
    comm.get().reset_communication_stats()
    ys = _trunc_pr_batch(list(zip(arrays, shifts, strict=True)), ring_bits=62)
    rounds = comm.get().comm_rounds
    got = {
        m: np.asarray(comm.get().all_reduce(y.share), dtype=np.int64)
        for m, y in zip(shifts, ys, strict=True)
    }
    return got, rounds


def _party_step_ars_record_replay():
    vals = _ars_test_ints(16)
    x = prix.Array.from_shares(
        vals if comm.get().get_rank() == 0 else np.zeros_like(vals),
        precision=0,
    )

    def step(inp):
        return inp.trunc_pr(62, 16)

    comm.get().reset_communication_stats()
    live = step(x)
    live_rounds = comm.get().comm_rounds
    live_bytes = comm.get().comm_bytes

    pre = bundle_replay.record(step, x)
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        rep = step(x)
    rep_rounds = comm.get().comm_rounds
    rep_bytes = comm.get().comm_bytes
    return {
        "live": np.asarray(comm.get().all_reduce(live.share), dtype=np.int64),
        "rep": np.asarray(comm.get().all_reduce(rep.share), dtype=np.int64),
        "live_rounds": live_rounds,
        "live_bytes": live_bytes,
        "rep_rounds": rep_rounds,
        "rep_bytes": rep_bytes,
    }


def _party_step_ars_mul_matmul():
    a = np.asarray([[-2.75, 0.5, 3.125], [1.25, -4.5, 0.0]], dtype=np.float64)
    b = np.asarray([[1.5, -0.25], [2.0, 3.5], [-1.0, 0.75]], dtype=np.float64)
    pa = prix.array(a, src=0)
    pb = prix.array(b, src=1)
    prod = (pa * pa).reconstruct()
    mm = (pa @ pb).reconstruct()
    return np.asarray(prod), np.asarray(mm)


def _trace_ars_step():
    x = prix.array(np.zeros(4, dtype=np.float64), src=0)
    return x.trunc_pr(62, 16)


def _party_ars_file_bundle_replay(bundle_dir):
    x_np = np.asarray([-3.5, -0.25, 0.25, 9.5], dtype=np.float64)
    x = prix.array(x_np, src=0)
    r = comm.get().get_rank()
    pre = bundle_gen.prepare(
        bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
    )
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        out = x.trunc_pr(62, 16)
    rounds = comm.get().comm_rounds
    return np.asarray(out.reconstruct()), rounds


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


class TestStepLayoutAndConfig(unittest.TestCase):
    def test_balanced_layout_sizes(self):
        # 3-round F2+daBit at n=48: C=8, (5,6^7), 255 merged F2 values,
        # 120.125 B ltz / 128.125 B relu
        lay3 = step_kernels.resolve_layout("ltz", 48, 0, f2_monos=True)
        self.assertEqual(lay3.chunk_widths, (5, 6, 6, 6, 6, 6, 6, 6))
        self.assertEqual(step_kernels.preproc_bits(lay3, 1, "cmp"), 961)
        self.assertEqual(step_kernels.preproc_bits(lay3, 1, "relu"), 1025)
        self.assertEqual(
            step_kernels.preproc_bits(lay3, 1, "ltz_abs_lt_neg"), 1730
        )

        # 3-round F2+daBit at n=64: C=9, (7,)*9, 232.125 B ltz / 240.125 B relu
        lay3_64 = step_kernels.resolve_layout("ltz", 64, 0, f2_monos=True)
        self.assertEqual(lay3_64.chunk_widths, (7,) * 9)
        self.assertEqual(step_kernels.preproc_bits(lay3_64, 1, "cmp"), 1857)
        self.assertEqual(step_kernels.preproc_bits(lay3_64, 1, "relu"), 1921)

        # 2-round Z_{2^64} at n=48: C=5, (9,9,9,10,10), 840 B ltz / 1216 B relu
        lay2 = step_kernels.resolve_layout("ltz", 48, 0, f2_monos=False)
        self.assertEqual(lay2.chunk_widths, (9, 9, 9, 10, 10))
        self.assertEqual(step_kernels.preproc_bits(lay2, 1, "cmp"), 840 * 8)
        self.assertEqual(step_kernels.preproc_bits(lay2, 1, "relu"), 1216 * 8)

        # 2-round at n=64 without a chunk cap: C=6, (10^3, 11^3), 1928 B
        lay2_64 = step_kernels.resolve_layout("ltz", 64, 0, f2_monos=False)
        self.assertEqual(lay2_64.chunk_widths, (10, 10, 10, 11, 11, 11))
        self.assertEqual(step_kernels.preproc_bits(lay2_64, 1, "cmp"), 1928 * 8)

        # Merged F2 values are 2^C - 1 (optimal over F_2) for ltz and ars.
        for kind, nbits in (("ltz", 48), ("ltz", 64), ("ars", 16), ("ars", 30)):
            lay = step_kernels.resolve_layout(kind, nbits, 0, f2_monos=True)
            self.assertEqual(len(lay.f2_reps), 2 ** len(lay.chunk_widths) - 1)

        # Fused Step-ARS layouts (2R vs 3R):
        # m=13: 2R C=2 (6,7) 88 B; 3R C=2 (6,7) 72.125 B
        ars2_13 = step_kernels.resolve_layout("ars", 13, 0, f2_monos=False)
        self.assertEqual(ars2_13.chunk_widths, (6, 7))
        self.assertEqual(step_kernels.preproc_bits(ars2_13, 1, "ars"), 88 * 8)
        ars3_13 = step_kernels.resolve_layout("ars", 13, 0, f2_monos=True)
        self.assertEqual(ars3_13.chunk_widths, (6, 7))
        self.assertEqual(
            step_kernels.preproc_bits(ars3_13, 1, "ars"), 72 * 8 + 1
        )

        # m=16: 2R C=2 (8,8) 128 B; 3R C=3 (5,5,6) 72.125 B
        ars2_16 = step_kernels.resolve_layout("ars", 16, 0, f2_monos=False)
        self.assertEqual(ars2_16.chunk_widths, (8, 8))
        self.assertEqual(step_kernels.preproc_bits(ars2_16, 1, "ars"), 128 * 8)
        ars3_16 = step_kernels.resolve_layout("ars", 16, 0, f2_monos=True)
        self.assertEqual(ars3_16.chunk_widths, (5, 5, 6))
        self.assertEqual(
            step_kernels.preproc_bits(ars3_16, 1, "ars"), 72 * 8 + 1
        )

        # m=30: 2R C=4 (7,7,8,8) 304 B; 3R C=5 (6,)*5 88.125 B
        ars2_30 = step_kernels.resolve_layout("ars", 30, 0, f2_monos=False)
        self.assertEqual(ars2_30.chunk_widths, (7, 7, 8, 8))
        self.assertEqual(step_kernels.preproc_bits(ars2_30, 1, "ars"), 304 * 8)
        ars3_30 = step_kernels.resolve_layout("ars", 30, 0, f2_monos=True)
        self.assertEqual(ars3_30.chunk_widths, (6, 6, 6, 6, 6))
        self.assertEqual(
            step_kernels.preproc_bits(ars3_30, 1, "ars"), 88 * 8 + 1
        )

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp": "bogus"})
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp": "step"})
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp_rounds": 3})
        # The removed key is rejected on every path, not just overrides.
        with cfg.temp_override({}):
            with self.assertRaisesRegex(ValueError, "mpc.cmp_rounds"):
                cfg.mpc.cmp_rounds = 2
            with self.assertRaisesRegex(ValueError, "mpc.cmp_rounds"):
                cfg["mpc.cmp_rounds"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "custom.yaml")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("mpc:\n  cmp_rounds: 2\n")
            with cfg.temp_override({}):
                with self.assertRaisesRegex(ValueError, "mpc.cmp_rounds"):
                    cfg.load_config(path)
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp_bits": 1})
        with self.assertRaises(ValueError):
            cfg.check_known_keys({"mpc.cmp_chunk_bits": 17})


class TestStepComparison(unittest.TestCase):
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
            overrides={"mpc.cmp": "step_2r"},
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
            overrides={"mpc.cmp": "step_2r"},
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
            [
                -123456,
                -8193,
                -8192,
                -1,
                0,
                1,
                13,
                8191,
                8192,
                8193,
                65535,
                123456,
            ],
            dtype=np.int64,
        )
        for cmp_mode in ("step_3r", "step_2r"):
            q, rem, rounds = _run_crypten(
                _party_exact_truncmod,
                world_size=2,
                overrides={"mpc.cmp": cmp_mode},
            )
            np.testing.assert_array_equal(q, vals >> 13)
            np.testing.assert_array_equal(rem, vals - ((vals >> 13) << 13))
            # Fused Step-ARS exact floor completes in 2 rounds.
            self.assertEqual(rounds, 2)
        q3, rem3, r3 = _run_crypten(
            _party_exact_truncmod,
            world_size=3,
            overrides={"encoder.truncation": "step_ars_3r"},
        )
        np.testing.assert_array_equal(q3, vals >> 13)
        np.testing.assert_array_equal(rem3, vals - ((vals >> 13) << 13))
        self.assertEqual(r3, 3)
        # Step-ARS truncation picks the fused path whatever `mpc.cmp` is,
        # so GMW comparisons add no `[rem < 0]` correction rounds.
        for trunc, exp_rounds in (
            ("step_ars_floor", 2),
            ("step_ars_3r_floor", 3),
            ("step_ars", 2),
        ):
            qg, remg, rg = _run_crypten(
                _party_exact_truncmod,
                world_size=2,
                overrides={"mpc.cmp": "gmw", "encoder.truncation": trunc},
            )
            np.testing.assert_array_equal(qg, vals >> 13, err_msg=trunc)
            np.testing.assert_array_equal(
                remg, vals - ((vals >> 13) << 13), err_msg=trunc
            )
            self.assertEqual(rg, exp_rounds, trunc)

    def test_step_ars_2r_and_3r_exact_2pc_and_3pc(self):
        cases = (
            ("step_ars", True, 2, 2),
            ("step_ars_floor", False, 2, 2),
            ("step_ars_3r", True, 3, 2),
            ("step_ars_3r_floor", False, 3, 2),
            ("step_ars", True, 2, 3),
            ("step_ars_3r_floor", False, 3, 3),
        )
        for mode, round_nearest, exp_rounds, ws in cases:
            res = _run_crypten(
                _party_step_ars_sweep,
                world_size=ws,
                overrides={"encoder.truncation": mode},
            )
            for m, (got, stats) in res.items():
                vals = _ars_test_ints(m)
                off = (1 << (m - 1)) if round_nearest else 0
                expected = (vals + off) >> m
                np.testing.assert_array_equal(
                    got, expected, err_msg=f"mode={mode}, ws={ws}, m={m}"
                )
                self.assertEqual(stats[0], exp_rounds)

    def test_step_ars_batch_and_dealer_parity(self):
        for mode, round_nearest, exp_rounds in (
            ("step_ars", True, 2),
            ("step_ars_3r_floor", False, 3),
        ):
            got, rds = _run_crypten(
                _party_step_ars_batch,
                world_size=3,
                overrides={"encoder.truncation": mode},
            )
            self.assertEqual(rds, exp_rounds)
            for m, arr in got.items():
                vals = _ars_test_ints(m)
                off = (1 << (m - 1)) if round_nearest else 0
                np.testing.assert_array_equal(arr, (vals + off) >> m)

            on = _run_crypten(
                _party_step_ars_record_replay,
                world_size=2,
                overrides={"encoder.truncation": mode},
            )
            sim = _run_crypten(
                _party_step_ars_record_replay,
                world_size=2,
                overrides={
                    "encoder.truncation": mode,
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            )
            self.assertEqual(on["live_rounds"], exp_rounds)
            self.assertEqual(on["live_rounds"], on["rep_rounds"])
            self.assertEqual(on["live_bytes"], on["rep_bytes"])
            self.assertEqual(on["live_rounds"], sim["live_rounds"])
            self.assertEqual(on["live_bytes"], sim["live_bytes"])
            np.testing.assert_array_equal(on["live"], on["rep"])
            np.testing.assert_array_equal(on["live"], sim["live"])

        # End-to-end fixed-point mul/matmul at world_size=3.
        a = np.asarray(
            [[-2.75, 0.5, 3.125], [1.25, -4.5, 0.0]], dtype=np.float64
        )
        b = np.asarray(
            [[1.5, -0.25], [2.0, 3.5], [-1.0, 0.75]], dtype=np.float64
        )
        for mode in ("step_ars", "step_ars_3r"):
            prod, mm = _run_crypten(
                _party_step_ars_mul_matmul,
                world_size=3,
                overrides={"encoder.truncation": mode},
            )
            np.testing.assert_allclose(prod, a * a, atol=1e-4)
            np.testing.assert_allclose(mm, a @ b, atol=1e-4)

        # Pre-generated file bundle replay ("files" dealer mode).
        with tempfile.TemporaryDirectory() as tmp:
            cfg.set_mode("crypten")
            with cfg.temp_override(
                {
                    "communicator.verbose": True,
                    "encoder.truncation": "step_ars",
                }
            ):
                tr = bundle_gen.trace(_trace_ars_step, world_size=2)
                setup, bundles = bundle_gen.generate(tr, n=1)
                bundle_gen.write_bundles(setup, bundles, tmp)
            got, rds = _run_crypten(
                _party_ars_file_bundle_replay,
                tmp,
                world_size=2,
                overrides={
                    "mpc.dealer": "files",
                    "encoder.truncation": "step_ars",
                },
            )
            self.assertEqual(rds, 2)
            # trunc_pr(62, 16) on precision-16 values divides by 2^16.
            self.assertEqual(got.shape, (4,))

    def test_dealer_mode_parity_3round_and_2round(self):
        for cmp_mode, rounds in (("step_3r", 3), ("step_2r", 2)):
            on = _run_crypten(
                _party_record_replay_parity,
                world_size=2,
                overrides={"mpc.cmp": cmp_mode},
            )
            sim = _run_crypten(
                _party_record_replay_parity,
                world_size=2,
                overrides={
                    "mpc.cmp": cmp_mode,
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
        # Must reject tiny chunk sizes before allocating exponential monomials.
        with self.assertRaises(ValueError):
            step_kernels.fixed_layout("ltz", 48, 1, f2_monos=True)
        with self.assertRaises(ValueError):
            step_kernels.fixed_layout("eqz", 48, 1, f2_monos=False)
        with self.assertRaises(ValueError):
            step_kernels.mode_k_and_neg("multi_0")
        with self.assertRaises(ValueError):
            step_kernels.mode_k_and_neg("multi_-2")


if __name__ == "__main__":
    unittest.main()

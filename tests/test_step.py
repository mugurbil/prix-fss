#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for N-party Step protocols (comparisons, ReLU, gating, ARS)."""

import math
import os
import tempfile
import unittest
from unittest import mock

import jax.numpy as jnp
import numpy as np

import prix
from prix import comparisons
import prix.communicator as comm
from prix.config import cfg
from prix.dealer import bundle_gen
from prix.dealer import bundle_replay
from prix.dealer import get_preproc_stats
from prix.dealer import reset_preproc_stats
from prix.diagnostics import cost_model
from prix.distributed.pipeline import pipelined_linear
from prix.step import kernels as step_kernels
from prix.step import sum_kernels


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


def _gate_values():
    """Activation inputs across the narrowed gate domain |x| < 2^12."""
    return np.asarray(
        [0.0, 2.0**-16, -(2.0**-16), 0.5, -0.5, 1.9, -1.9, 3.999, -3.999]
        + [4.0, -4.0, 4.001, -4.001, 15.9, -15.9, 277.0, -277.0]
        + [2047.5, -2047.5, 4095.0, -4095.0],
        dtype=np.float64,
    )


def _party_step_gates():
    x = prix.array(_gate_values(), src=0)
    comm.get().reset_communication_stats()
    reset_preproc_stats()
    g_ltz, g_abs, g_neg = comparisons.ltz_and_abs_lt(
        x, 4.0, return_neg_part=True
    )
    gate_stats = (comm.get().comm_rounds, comm.get().comm_bytes)
    gate_pre = get_preproc_stats()
    return {
        "g_ltz": np.asarray(g_ltz.reconstruct()),
        "g_abs": np.asarray(g_abs.reconstruct()),
        "g_neg": np.asarray(g_neg.reconstruct()),
        "gelu": np.asarray(x.gelu().reconstruct()),
        "silu": np.asarray(x.silu().reconstruct()),
        "gate_stats": gate_stats,
        "gate_pre": gate_pre,
    }


_LOCKSTEP_X = np.asarray(
    [-4095.0, -277.0, -4.001, -3.999, -1.9, -0.5, 0.0, 0.5, 1.9, 3.999]
    + [4.0, 15.9, 277.0, 4095.0],
    dtype=np.float64,
)


def _lockstep_gate_inputs():
    from prix.approximations.luts import LookupTables

    g = cfg.functions.gelu
    width = float(2**g.lut_max_bits)
    trunc = int(g.lut_max_bits) + int(cfg.encoder.precision_bits)
    trunc -= int(g.bior_size_bits)
    table = LookupTables(None).get_lut("gelu_bior_lut_only", None)
    return width, trunc, table


def _party_lockstep_lut_and_cmp():
    from prix.approximations.dispatch import _eval_bior_lut
    from prix.approximations.dispatch import lut_and_lt_multi

    width, trunc, table = _lockstep_gate_inputs()
    thr = [-width, width]
    x = prix.array(_LOCKSTEP_X, src=0)
    c = comm.get()

    def stats():
        return int(c.comm_rounds), int(c.comm_bytes)

    c.reset_communication_stats()
    seq_lut = _eval_bior_lut(x + width, table, trunc)
    lut_stats = stats()
    c.reset_communication_stats()
    seq_lt = comparisons.lt_multi(x, thr)
    lt_stats = stats()

    def fused(inp):
        return lut_and_lt_multi(inp + width, table, trunc, inp, thr, None)

    c.reset_communication_stats()
    f_lut, f_lt = fused(x)
    fused_stats = stats()
    pre = bundle_replay.record(fused, x)
    c.reset_communication_stats()
    with bundle_replay.replay(pre):
        r_lut, r_lt = fused(x)
    rep_stats = stats()
    return {
        "seq_lut": np.asarray(seq_lut.reconstruct()),
        "seq_lt": np.asarray(seq_lt.reconstruct()),
        "f_lut": np.asarray(f_lut.reconstruct()),
        "f_lt": np.asarray(f_lt.reconstruct()),
        "r_lut": np.asarray(r_lut.reconstruct()),
        "r_lt": np.asarray(r_lt.reconstruct()),
        "lut_stats": lut_stats,
        "lt_stats": lt_stats,
        "fused_stats": fused_stats,
        "rep_stats": rep_stats,
    }


def _trace_lockstep_gelu():
    x = prix.array(np.zeros(len(_LOCKSTEP_X), dtype=np.float64), src=0)
    return x.gelu()


def _party_lockstep_gelu_files(bundle_dir):
    x = prix.array(_LOCKSTEP_X, src=0)
    r = comm.get().get_rank()
    pre = bundle_gen.prepare(
        bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
    )
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        out = x.gelu()
    stats = (int(comm.get().comm_rounds), int(comm.get().comm_bytes))
    return np.asarray(out.reconstruct()), stats


def _party_lockstep_gelu_live():
    x = prix.array(_LOCKSTEP_X, src=0)
    comm.get().reset_communication_stats()
    out = x.gelu()
    stats = (int(comm.get().comm_rounds), int(comm.get().comm_bytes))
    return np.asarray(out.reconstruct()), stats


def _run_step(fn, *args, world_size=2, overrides=None):
    """Run `fn` under mode='step' with parent-side config overrides."""
    cfg.set_mode("step")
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

    def test_2round_default_online_2pc(self):
        res = _run_crypten(_party_cmp_and_ops, world_size=2)
        self._assert_ops(res, expected_rounds=2)

    def test_3round_online_2pc(self):
        res = _run_crypten(
            _party_cmp_and_ops,
            world_size=2,
            overrides={"mpc.cmp": "step_3r"},
        )
        self._assert_ops(res, expected_rounds=3)

    def test_2round_3pc_online_and_simulated(self):
        res_on = _run_crypten(_party_cmp_and_ops, world_size=3)
        self._assert_ops(res_on, expected_rounds=2)
        res_sim = _run_crypten(
            _party_cmp_and_ops,
            world_size=3,
            overrides={"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        )
        self._assert_ops(res_sim, expected_rounds=2)

    def test_3round_3pc_online(self):
        res = _run_crypten(
            _party_cmp_and_ops,
            world_size=3,
            overrides={"mpc.cmp": "step_3r"},
        )
        self._assert_ops(res, expected_rounds=3)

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
            self.assertEqual(rds, 2)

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


class TestStepPresetGates(unittest.TestCase):
    """Preset `step`: tail gates narrowed by `mpc.gate_input_bits`."""

    def _assert_gates(self, res):
        from scipy.special import erf
        from scipy.special import expit

        x = _gate_values()
        np.testing.assert_allclose(
            res["g_ltz"], (x < 0).astype(float), atol=1e-4
        )
        np.testing.assert_allclose(
            res["g_abs"], (np.abs(x) < 4.0).astype(float), atol=1e-4
        )
        np.testing.assert_allclose(
            res["g_neg"], np.where(x < 0, x, 0.0), atol=1e-3
        )
        gelu = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
        silu = x * expit(x)
        np.testing.assert_allclose(res["gelu"], gelu, atol=2e-3)
        np.testing.assert_allclose(res["silu"], silu, atol=2e-3)

    def test_narrow_gates_exact_and_cheaper_2pc_3pc(self):
        for ws in (2, 3):
            narrow = _run_step(_party_step_gates, world_size=ws)
            wide = _run_step(
                _party_step_gates,
                world_size=ws,
                overrides={"mpc.gate_input_bits": None},
            )
            self._assert_gates(narrow)
            self._assert_gates(wide)
            self.assertEqual(narrow["gate_stats"][0], 2)
            self.assertEqual(wide["gate_stats"][0], 2)
            self.assertLess(narrow["gate_stats"][1], wide["gate_stats"][1])
            self.assertLess(
                narrow["gate_pre"]["bytes"], wide["gate_pre"]["bytes"]
            )

    def test_narrow_gates_dealer_parity(self):
        on = _run_step(_party_step_gates)
        sim = _run_step(
            _party_step_gates,
            overrides={"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        )
        self._assert_gates(sim)
        self.assertEqual(on["gate_stats"], sim["gate_stats"])

    def test_gate_input_bits_rejects_nonpositive(self):
        cfg.set_mode("step")
        with self.assertRaises(ValueError):
            with cfg.temp_override({"mpc.gate_input_bits": 0}):
                pass


class TestLockstep(unittest.TestCase):
    """`prix.communicator.lockstep`: overlapped rounds, same bytes/outputs."""

    def _check(self, res):
        np.testing.assert_allclose(res["f_lut"], res["seq_lut"], atol=1e-3)
        np.testing.assert_array_equal(res["f_lt"], res["seq_lt"])
        np.testing.assert_allclose(res["r_lut"], res["seq_lut"], atol=1e-3)
        np.testing.assert_array_equal(res["r_lt"], res["seq_lt"])
        lut_r, lut_b = res["lut_stats"]
        lt_r, lt_b = res["lt_stats"]
        # The table's index + opening (3 rounds) overlaps the comparison;
        # its slope product and truncation follow.
        self.assertLess(res["fused_stats"][0], lut_r + lt_r)
        self.assertEqual(res["fused_stats"][0], lut_r + lt_r - min(lt_r, 3))
        self.assertEqual(res["fused_stats"][1], lut_b + lt_b)
        self.assertEqual(res["rep_stats"], res["fused_stats"])

    def test_lut_and_cmp_online_simulated_record_replay(self):
        for ws in (2, 3):
            on = _run_step(_party_lockstep_lut_and_cmp, world_size=ws)
            self._check(on)
            sim = _run_step(
                _party_lockstep_lut_and_cmp,
                world_size=ws,
                overrides={
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            )
            self._check(sim)
            self.assertEqual(on["fused_stats"], sim["fused_stats"])
        other = _run_step(
            _party_lockstep_lut_and_cmp, overrides={"mpc.cmp": "step_3r"}
        )
        self._check(other)

    def test_gelu_file_bundles_match_live(self):
        live, live_stats = _run_step(_party_lockstep_gelu_live)
        with tempfile.TemporaryDirectory() as tmp:
            cfg.set_mode("step")
            with cfg.temp_override({"communicator.verbose": True}):
                tr = bundle_gen.trace(_trace_lockstep_gelu, world_size=2)
                setup, bundles = bundle_gen.generate(tr, n=1)
                bundle_gen.write_bundles(setup, bundles, tmp)
            got, stats = _run_step(
                _party_lockstep_gelu_files,
                tmp,
                overrides={"mpc.dealer": "files"},
            )
        np.testing.assert_allclose(got, live, atol=1e-6)
        self.assertEqual(stats, live_stats)


def _party_step_sum_neq_and_activations():
    x_np = np.asarray(
        [-3.5, -1.0, -0.25, 0.0, 0.25, 1.5, 5.0], dtype=np.float64
    )
    y_np = np.asarray(
        [-3.5, 1.0, -0.25, 2.0**-16, 0.25, 0.0, 5.0], dtype=np.float64
    )
    x = prix.array(x_np, src=0)
    y = prix.array(y_np, src=0)

    comm.get().reset_communication_stats()
    neq = x != y
    neq_rounds = comm.get().comm_rounds

    gelu = x.gelu()
    silu = x.silu()
    return {
        "x": x_np,
        "y": y_np,
        "neq": np.asarray(neq.reconstruct()),
        "neq_rounds": neq_rounds,
        "gelu": np.asarray(gelu.reconstruct()),
        "silu": np.asarray(silu.reconstruct()),
    }


def _party_step_sum_pipelined():
    rank = comm.get().get_rank()
    rng = np.random.default_rng(17 + rank)
    w_raw = rng.standard_normal((8, 6)).astype(np.float64) * 0.5
    b_raw = rng.standard_normal(8).astype(np.float64) * 0.25
    w = prix.array(w_raw, src=0)
    b = prix.array(b_raw, src=0)
    mbs = [
        prix.array(rng.standard_normal((2, 6)).astype(np.float64) * 0.5, src=1)
        for _ in range(3)
    ]
    outs = pipelined_linear(mbs, w, b)
    seq = [np.asarray(m.matmul(w.t()).add(b).reconstruct()) for m in mbs]
    pipe = [np.asarray(o.reconstruct()) for o in outs]
    return seq, pipe


def _step_sum_offline_workload(x):
    return x < 0, x.relu(), x.trunc_pr(62, 16)


def _trace_step_sum_offline():
    x = prix.array(np.zeros(6, dtype=np.float64), src=0)
    return _step_sum_offline_workload(x)


def _party_step_sum_offline(kind):
    import prix.dealer as dealer

    x_np = np.asarray([-5.5, -0.25, 0.0, 0.25, 4.0, 12.75], dtype=np.float64)
    x = prix.array(x_np, src=0)
    c = comm.get()
    if kind == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            c.reset_communication_stats()
            ltz, relu, tr = _step_sum_offline_workload(x)
            stats = (c.comm_rounds, c.comm_bytes)
    else:
        c.reset_communication_stats()
        ltz, relu, tr = _step_sum_offline_workload(x)
        stats = (c.comm_rounds, c.comm_bytes)
    return (
        np.asarray(ltz.reconstruct()),
        np.asarray(relu.reconstruct()),
        np.asarray(tr.reconstruct()),
        stats,
    )


def _step_default_workload(x):
    ltz = x < 0
    eqz = x == 0
    relu = x.relu()
    scalar_ltz = x[4:5] < 0
    scalar_relu = x[4:5].relu()
    g_ltz, g_abs, g_neg = comparisons.ltz_and_abs_lt(
        x, 4.0, return_neg_part=True
    )
    gelu = x.gelu()
    return ltz, eqz, relu, scalar_ltz, scalar_relu, g_ltz, g_abs, g_neg, gelu


def _party_step_default_ops():
    x = prix.array(_gate_values(), src=0)
    comm.get().reset_communication_stats()
    live = _step_default_workload(x)
    live_stats = (comm.get().comm_rounds, comm.get().comm_bytes)
    pre = bundle_replay.record(_step_default_workload, x)
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        rep = _step_default_workload(x)
    rep_stats = (comm.get().comm_rounds, comm.get().comm_bytes)
    return {
        "live": [np.asarray(t.reconstruct()) for t in live],
        "rep": [np.asarray(t.reconstruct()) for t in rep],
        "live_stats": live_stats,
        "rep_stats": rep_stats,
    }


class TestStepSum(unittest.TestCase):
    def test_sum_layouts_and_plane_math(self):
        expected = (
            ("ltz", 14, 0, (4, 4, 5), (2, 1), 2, 4, 80.5),
            ("ltz", 16, 0, (5, 5, 5), (2, 1), 2, 4, 96.5),
            ("ltz", 32, 0, (6, 6, 6, 6, 7), (2, 2, 1), 3, 8, 297.0),
            (
                "ltz",
                48,
                0,
                (6, 6, 7, 7, 7, 7, 7),
                (2, 2, 1, 1, 1),
                3,
                14,
                553.75,
            ),
            (
                "ltz",
                64,
                0,
                (6,) * 7 + (7,) * 3,
                (2, 2, 1, 1, 2, 1, 1),
                4,
                23,
                986.875,
            ),
            ("ars", 1, 0, (1,), (1,), 1, 1, 40.125),
            ("ars", 16, 0, (5, 5, 6), (2, 1), 2, 4, 104.5),
            ("ars", 30, 0, (6,) * 5, (2, 2, 1), 3, 8, 281.0),
            ("eqz", 48, 0, (4,) * 12, (12,), 4, 4, 224.5),
            ("eqz", 64, 0, (4,) * 11 + (5,) * 4, (15,), 4, 4, 288.5),
        )
        for nb_row in expected:
            kind, nb, cb, exp_w, exp_blk, exp_lmax, exp_r2, exp_bytes = nb_row
            lay = sum_kernels.resolve_sum_layout(nb, cb, kind=kind)
            self.assertEqual(lay.chunks, exp_w)
            self.assertEqual(lay.blocks, exp_blk)
            self.assertEqual(lay.l_max, exp_lmax)
            self.assertEqual(lay.r2_bits, exp_r2)
            mode = "ars" if kind == "ars" else "cmp"
            self.assertEqual(
                sum_kernels.preproc_bits(lay, 1, mode), int(exp_bytes * 8)
            )

        # Fixed chunk width resolves cleanly with optimal block grouping.
        lay_fx48 = sum_kernels.resolve_sum_layout(48, 8, kind="ltz")
        self.assertEqual(lay_fx48.chunks, (8, 8, 8, 8, 8, 7))
        lay_fx16 = sum_kernels.resolve_sum_layout(16, 4, kind="ars")
        self.assertEqual(lay_fx16.chunks, (4, 4, 4, 4))

        # Validation guards.
        with self.assertRaises(ValueError):
            sum_kernels.resolve_sum_layout(1, 0, kind="ltz")
        with self.assertRaises(ValueError):
            sum_kernels.resolve_sum_layout(48, 0, kind="bogus")
        with self.assertRaises(ValueError):
            sum_kernels.resolve_sum_layout(16, 25, kind="ars")
        with self.assertRaises(ValueError):
            sum_kernels.arith_words(lay_fx48, "ars")

        rng = np.random.default_rng(1234)
        shifts = np.arange(64, dtype=np.uint64)[:, None, None]
        for lmax in range(1, 8):
            mod = 1 << lmax
            a = rng.integers(0, mod, size=(64, 3), dtype=np.uint64)
            b = rng.integers(0, mod, size=(64, 3), dtype=np.uint64)
            # SoA `(lmax, n)` plane layout
            a_pl = np.stack([(a >> p) & 1 for p in range(lmax)], axis=1)
            pa = np.sum(a_pl << shifts, axis=0)
            b_pl = np.stack([(b >> p) & 1 for p in range(lmax)], axis=1)
            pb = np.sum(b_pl << shifts, axis=0)
            sub_np = sum_kernels.sub_planes_mod2l_np(pa, pb, lmax)
            add_np = sum_kernels.add_planes_mod2l_np(sub_np, pb, lmax)
            np.testing.assert_array_equal(add_np, pa)
            sub_j = sum_kernels.sub_planes_mod2l_jax(
                jnp.asarray(pa), jnp.asarray(pb), lmax
            )
            add_j = sum_kernels.add_planes_mod2l_jax(
                sub_j, jnp.asarray(pb), lmax
            )
            np.testing.assert_array_equal(np.asarray(sub_j), sub_np)
            np.testing.assert_array_equal(np.asarray(add_j), pa)

        lay64 = sum_kernels.resolve_sum_layout(64, 0, kind="ltz")
        raw_rho = rng.integers(
            0, 1 << 63, size=(3, lay64.rho_words, 5), dtype=np.int64
        )
        slots_np = sum_kernels.unpack_rho_np(raw_rho, lay64)
        slots_j = sum_kernels.unpack_rho_jax(jnp.asarray(raw_rho), lay64)
        np.testing.assert_array_equal(np.asarray(slots_j), slots_np)
        repacked = sum_kernels.pack_rho_jax(slots_j, lay64)
        np.testing.assert_array_equal(
            np.asarray(sum_kernels.unpack_rho_jax(repacked, lay64)), slots_np
        )

    def test_step_sum_cmp_ops_2pc_and_3pc(self):
        runs = [
            (2, {}),
            (2, {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}),
            (3, {}),
            (3, {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}),
            (2, {"mpc.cmp_chunk_bits": 8}),
        ]
        n_elem = len(_edge_values())
        for ws, extra in runs:
            ov = {"mpc.cmp": "step_sum", **extra}
            res = _run_crypten(_party_cmp_and_ops, world_size=ws, overrides=ov)
            TestStepComparison._assert_ops(self, res, expected_rounds=2)
            if "mpc.cmp_chunk_bits" not in extra:
                # 48-bit Step-sum cuts key size vs step_2r (553.75 vs 840 B).
                self.assertAlmostEqual(
                    res["ltz_stats"][2]["bytes"], n_elem * 553.75
                )
                self.assertAlmostEqual(
                    res["eqz_stats"][2]["bytes"], n_elem * 224.5
                )
                self.assertAlmostEqual(
                    res["relu_stats"][2]["bytes"], n_elem * 809.75
                )
                self.assertAlmostEqual(
                    res["gate_stats"][2]["bytes"], n_elem * 1309.25
                )

        act = _run_step(
            _party_step_sum_neq_and_activations,
            world_size=2,
            overrides={"mpc.cmp": "step_sum"},
        )
        np.testing.assert_allclose(
            act["neq"], (act["x"] != act["y"]).astype(float), atol=1e-4
        )
        self.assertEqual(act["neq_rounds"], 2)
        ref_gelu = (
            0.5
            * act["x"]
            * np.array([1.0 + math.erf(v / math.sqrt(2.0)) for v in act["x"]])
        )
        ref_silu = act["x"] / (1.0 + np.exp(-act["x"]))
        np.testing.assert_allclose(act["gelu"], ref_gelu, atol=2e-3)
        np.testing.assert_allclose(act["silu"], ref_silu, atol=2e-3)

    def test_step_ars_sum_exact_2pc_and_3pc(self):
        cases = (
            ("step_ars_sum", True, 2),
            ("step_ars_sum_floor", False, 2),
            ("step_ars_sum", True, 3),
            ("step_ars_sum_floor", False, 3),
        )
        for mode, round_nearest, ws in cases:
            res = _run_crypten(
                _party_step_ars_sweep,
                world_size=ws,
                overrides={"encoder.truncation": mode},
            )
            for m, (got, stats) in res.items():
                vals = _ars_test_ints(m)
                off = (1 << (m - 1)) if round_nearest else 0
                np.testing.assert_array_equal(
                    got, (vals + off) >> m, err_msg=f"{mode} ws={ws} m={m}"
                )
                self.assertEqual(stats[0], 2)

            prod, mm = _run_crypten(
                _party_step_ars_mul_matmul,
                world_size=ws,
                overrides={"encoder.truncation": mode},
            )
            a = np.asarray(
                [[-2.75, 0.5, 3.125], [1.25, -4.5, 0.0]], dtype=np.float64
            )
            b = np.asarray(
                [[1.5, -0.25], [2.0, 3.5], [-1.0, 0.75]], dtype=np.float64
            )
            np.testing.assert_allclose(prod, a * a, atol=1e-3)
            np.testing.assert_allclose(mm, a @ b, atol=1e-3)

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
        for ov in (
            {"encoder.truncation": "step_ars_sum"},
            {"encoder.truncation": "step_ars_sum_floor"},
            {"mpc.cmp": "gmw", "encoder.truncation": "step_ars_sum_floor"},
            {"mpc.cmp": "step_sum", "encoder.truncation": "prob"},
        ):
            q, rem, rounds = _run_crypten(
                _party_exact_truncmod, world_size=2, overrides=ov
            )
            np.testing.assert_array_equal(q, vals >> 13, err_msg=str(ov))
            np.testing.assert_array_equal(
                rem, vals - ((vals >> 13) << 13), err_msg=str(ov)
            )
            self.assertEqual(rounds, 2)

    def test_step_ars_sum_batch_pipeline_and_dealer_parity(self):
        for mode, round_nearest in (
            ("step_ars_sum", True),
            ("step_ars_sum_floor", False),
        ):
            got, rds = _run_crypten(
                _party_step_ars_batch,
                world_size=3,
                overrides={"encoder.truncation": mode},
            )
            self.assertEqual(rds, 2)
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
            self.assertEqual(on["live_rounds"], 2)
            self.assertEqual(on["live_rounds"], on["rep_rounds"])
            self.assertEqual(on["live_bytes"], on["rep_bytes"])
            self.assertEqual(on["live_rounds"], sim["live_rounds"])
            self.assertEqual(on["live_bytes"], sim["live_bytes"])
            np.testing.assert_array_equal(on["live"], on["rep"])
            np.testing.assert_array_equal(on["live"], sim["live"])

            seq, pipe = _run_step(
                _party_step_sum_pipelined,
                world_size=2,
                overrides={"encoder.truncation": mode},
            )
            for s_out, p_out in zip(seq, pipe, strict=True):
                np.testing.assert_allclose(p_out, s_out, atol=1e-3)

        # Record/replay parity for step_sum comparisons.
        rr = _run_crypten(
            _party_record_replay_parity,
            world_size=2,
            overrides={"mpc.cmp": "step_sum"},
        )
        self.assertEqual(rr["live_rounds"], 4)
        self.assertEqual(rr["rep_rounds"], 4)
        self.assertEqual(rr["live_bytes"], rr["rep_bytes"])
        np.testing.assert_allclose(rr["live_relu"], rr["rep_relu"], atol=1e-4)
        np.testing.assert_allclose(rr["live_ltz"], rr["rep_ltz"], atol=1e-4)

        # Offline dealer and file replay parity for step_sum + step_ars_sum.
        sum_ov = {
            "mpc.cmp": "step_sum",
            "encoder.truncation": "step_ars_sum",
        }
        on_ltz, on_relu, on_tr, on_stats = _run_step(
            _party_step_sum_offline, "online", overrides=sum_ov
        )
        with tempfile.TemporaryDirectory() as tmp:
            import prix.dealer as dealer

            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger")
            try:
                cfg.set_mode("step")
                with cfg.temp_override(sum_ov):
                    tr_off = dealer.trace(
                        _trace_step_sum_offline,
                        world_size=2,
                    )
                cfg.set_mode("step")
                with cfg.temp_override(
                    {
                        **sum_ov,
                        "communicator.verbose": True,
                        "mpc.dealer": "offline",
                    }
                ):
                    off_ltz, off_relu, off_tr, off_stats = prix.run(
                        _party_step_sum_offline,
                        "offline",
                        world_size=2,
                        dealer=dealer.Job(tr_off, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)

            cfg.set_mode("step")
            with cfg.temp_override({**sum_ov, "communicator.verbose": True}):
                tr_relu = bundle_gen.trace(_trace_relu_step, world_size=2)
                setup, bundles = bundle_gen.generate(tr_relu, n=1)
                bundle_gen.write_bundles(setup, bundles, tmp)
            f_relu, f_rounds, _ = _run_step(
                _party_file_bundle_replay,
                tmp,
                overrides={**sum_ov, "mpc.dealer": "files"},
            )
            self.assertEqual(f_rounds, 2)
            np.testing.assert_allclose(
                f_relu, np.maximum([-3.5, 0.0, 2.25, 9.5], 0.0), atol=1e-4
            )

        with tempfile.TemporaryDirectory() as tmp_ars:
            cfg.set_mode("step")
            with cfg.temp_override({**sum_ov, "communicator.verbose": True}):
                tr_ars = bundle_gen.trace(_trace_ars_step, world_size=2)
                setup_a, bundles_a = bundle_gen.generate(tr_ars, n=1)
                bundle_gen.write_bundles(setup_a, bundles_a, tmp_ars)
            f_ars, f_ars_rounds = _run_step(
                _party_ars_file_bundle_replay,
                tmp_ars,
                overrides={**sum_ov, "mpc.dealer": "files"},
            )
            self.assertEqual(f_ars_rounds, 2)
            np.testing.assert_allclose(
                f_ars,
                np.asarray([-3, 0, 0, 10], dtype=np.float64) / (1 << 16),
                atol=1e-7,
            )

        np.testing.assert_array_equal(off_ltz, on_ltz)
        np.testing.assert_allclose(off_relu, on_relu, atol=1e-4)
        np.testing.assert_allclose(off_tr, on_tr, atol=1e-4)
        self.assertEqual(off_stats, on_stats)

    def test_step_sum_lockstep_and_estimate_cost(self):
        for trunc in ("step_ars", "step_ars_sum"):
            ov = {"mpc.cmp": "step_sum", "encoder.truncation": trunc}
            lk = _run_step(_party_lockstep_lut_and_cmp, overrides=ov)
            np.testing.assert_allclose(lk["f_lut"], lk["seq_lut"], atol=1e-6)
            np.testing.assert_allclose(lk["r_lut"], lk["seq_lut"], atol=1e-6)
            np.testing.assert_array_equal(lk["f_lt"], lk["seq_lt"])
            np.testing.assert_array_equal(lk["r_lt"], lk["seq_lt"])
            self.assertEqual(lk["fused_stats"], lk["rep_stats"])
            self.assertEqual(lk["fused_stats"][0], lk["lut_stats"][0])
            self.assertEqual(
                lk["fused_stats"][1], lk["lut_stats"][1] + lk["lt_stats"][1]
            )
            live, live_stats = _run_step(
                _party_lockstep_gelu_live, overrides=ov
            )
            self.assertEqual(live_stats[0], 7)
            with tempfile.TemporaryDirectory() as tmp:
                cfg.set_mode("step")
                with cfg.temp_override({**ov, "communicator.verbose": True}):
                    tr = bundle_gen.trace(_trace_lockstep_gelu, world_size=2)
                    setup, bundles = bundle_gen.generate(tr, n=1)
                    bundle_gen.write_bundles(setup, bundles, tmp)
                got, f_stats = _run_step(
                    _party_lockstep_gelu_files,
                    tmp,
                    overrides={**ov, "mpc.dealer": "files"},
                )
            np.testing.assert_allclose(got, live, atol=1e-6)
            self.assertEqual(f_stats, live_stats)

        ov_sum = {"mpc.cmp": "step_sum", "encoder.truncation": "step_ars_sum"}
        rep_ltz = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)) < 0,
            mode="step",
            overrides=ov_sum,
        )
        rep_eqz = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)) == 0,
            mode="step",
            overrides=ov_sum,
        )
        rep_relu = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)).relu(),
            mode="step",
            overrides=ov_sum,
        )
        rep_ars = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)).trunc_pr(62, 16),
            mode="step",
            overrides=ov_sum,
        )
        self.assertEqual(rep_ltz.rounds, 2)
        self.assertAlmostEqual(rep_ltz.online_bytes / 64, 9.75)
        self.assertAlmostEqual(rep_ltz.preproc_bytes / 64, 553.75)
        self.assertEqual(rep_eqz.rounds, 2)
        self.assertAlmostEqual(rep_eqz.online_bytes / 64, 8.5)
        self.assertAlmostEqual(rep_eqz.preproc_bytes / 64, 224.5)
        self.assertEqual(rep_relu.rounds, 2)
        self.assertAlmostEqual(rep_relu.online_bytes / 64, 9.75)
        self.assertAlmostEqual(rep_relu.preproc_bytes / 64, 809.75)
        self.assertEqual(rep_ars.rounds, 2)
        self.assertAlmostEqual(rep_ars.online_bytes / 64, 8.5)
        self.assertAlmostEqual(rep_ars.preproc_bytes / 64, 104.5)

        # Under truncation="prob" with exact LUT indexing, default mpc.cmp=
        # "step_sum" (step_prob) routes exact LUT index Step-ARS to
        # Pi_Trunc^sum, while mpc.cmp="step_2r" keeps ring-monomial Pi_Trunc.
        from prix.approximations.dispatch import _exact_truncmod

        rep_lut_sum = cost_model.estimate_cost(
            lambda: _exact_truncmod(cost_model.meta_array((64,)), 16),
            mode="step",
            overrides={"encoder.truncation": "prob"},
        )
        rep_lut_2r = cost_model.estimate_cost(
            lambda: _exact_truncmod(cost_model.meta_array((64,)), 16),
            mode="step",
            overrides={"mpc.cmp": "step_2r", "encoder.truncation": "prob"},
        )
        self.assertEqual(rep_lut_sum.rounds, 2)
        self.assertAlmostEqual(rep_lut_sum.online_bytes / 64, 8.5)
        self.assertAlmostEqual(rep_lut_sum.preproc_bytes / 64, 104.5)
        self.assertEqual(rep_lut_2r.rounds, 2)
        self.assertAlmostEqual(rep_lut_2r.online_bytes / 64, 8.375)
        self.assertAlmostEqual(rep_lut_2r.preproc_bytes / 64, 128.0)

    def test_step_default_sum_routing(self):
        # Default mode="step" uses Pi^sum / Pi_Trunc^sum everywhere.
        def_ltz = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)) < 0, mode="step"
        )
        def_eqz = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)) == 0, mode="step"
        )
        def_relu = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)).relu(), mode="step"
        )
        def_gate_narrow = cost_model.estimate_cost(
            lambda: comparisons.ltz_and_abs_lt(
                cost_model.meta_array((64,)), 4.0, return_neg_part=True
            ),
            mode="step",
        )
        def_gate_wide = cost_model.estimate_cost(
            lambda: comparisons.ltz_and_abs_lt(
                cost_model.meta_array((64,)), 4.0, return_neg_part=True
            ),
            mode="step",
            overrides={"mpc.gate_input_bits": None},
        )
        def_ars = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)).trunc_pr(62, 16), mode="step"
        )
        self.assertAlmostEqual(def_ltz.preproc_bytes / 64, 553.75)
        self.assertAlmostEqual(def_eqz.preproc_bytes / 64, 224.5)
        self.assertAlmostEqual(def_relu.preproc_bytes / 64, 809.75)
        self.assertAlmostEqual(def_gate_narrow.preproc_bytes / 64, 691.0)
        self.assertAlmostEqual(def_gate_wide.preproc_bytes / 64, 1309.25)
        self.assertAlmostEqual(def_ars.preproc_bytes / 64, 104.5)

        # Explicit step_2r and step_ars still work; removed step_auto raises.
        explicit_2r = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)) < 0,
            mode="step",
            overrides={"mpc.cmp": "step_2r"},
        )
        explicit_ars = cost_model.estimate_cost(
            lambda: cost_model.meta_array((64,)).trunc_pr(62, 16),
            mode="step",
            overrides={"encoder.truncation": "step_ars"},
        )
        self.assertAlmostEqual(explicit_2r.preproc_bytes / 64, 840.0)
        self.assertAlmostEqual(explicit_ars.preproc_bytes / 64, 128.0)
        with self.assertRaises(ValueError):
            cost_model.estimate_cost(
                lambda: cost_model.meta_array((64,)) < 0,
                mode="step",
                overrides={"mpc.cmp": "step_auto"},
            )

        # 2PC and 3PC runtime + bundle_replay parity against step_2r + step_ars.
        for ws in (2, 3):
            res_def = _run_step(_party_step_default_ops, world_size=ws)
            res_2r = _run_step(
                _party_step_default_ops,
                world_size=ws,
                overrides={
                    "mpc.cmp": "step_2r",
                    "encoder.truncation": "step_ars",
                },
            )
            self.assertEqual(res_def["live_stats"], res_def["rep_stats"])
            self.assertEqual(res_2r["live_stats"], res_2r["rep_stats"])
            for a_live, a_rep, b_live in zip(
                res_def["live"],
                res_def["rep"],
                res_2r["live"],
                strict=True,
            ):
                np.testing.assert_allclose(a_live, a_rep, atol=1e-6)
                np.testing.assert_allclose(a_live, b_live, atol=1e-6)

    def test_step_explicit_f2_monos_and_sum_mode_precedence(self):
        from prix import step

        # Explicit f2_monos=True overrides step_sum / step_2r,
        # explicit sum_mode=True overrides step_3r, and both True raises.
        for cmp_mode in ("step_sum", "step_2r"):
            rep_3r = cost_model.estimate_cost(
                lambda: step.step_cmp(
                    cost_model.meta_array((64,)), "ltz", f2_monos=True
                ),
                mode="step",
                overrides={"mpc.cmp": cmp_mode},
            )
            self.assertEqual(rep_3r.rounds, 3)
            self.assertAlmostEqual(rep_3r.preproc_bytes / 64, 120.125)

        rep_sum = cost_model.estimate_cost(
            lambda: step.step_cmp(
                cost_model.meta_array((64,)), "ltz", sum_mode=True
            ),
            mode="step",
            overrides={"mpc.cmp": "step_3r"},
        )
        self.assertEqual(rep_sum.rounds, 2)
        self.assertAlmostEqual(rep_sum.preproc_bytes / 64, 553.75)

        with self.assertRaisesRegex(ValueError, "cannot both be True"):
            cost_model.estimate_cost(
                lambda: step.step_cmp(
                    cost_model.meta_array((4,)),
                    "ltz",
                    f2_monos=True,
                    sum_mode=True,
                ),
                mode="step",
            )

    @staticmethod
    def _check_mod_pack_unpack(rng, prefix, l_ks, ws):
        from prix.communicator import bits as comm_bits

        mods = np.asarray([1 << lk for lk in l_ks], dtype=np.uint64)
        shares = [
            np.stack(
                [
                    rng.integers(0, int(mod), size=prefix, dtype=np.uint64)
                    for mod in mods
                ],
                axis=-2,
            ).astype(np.int64)
            for _ in range(ws)
        ]
        packed = [
            comm_bits.pack_mod_shares(jnp.asarray(sh), l_ks) for sh in shares
        ]
        for sh, p in zip(shares, packed, strict=True):
            ref_p = comm_bits.pack_bits(
                comm_bits.mod_shares_to_bits(jnp.asarray(sh), l_ks)
            )
            np.testing.assert_array_equal(np.asarray(p), np.asarray(ref_p))

        got = comm_bits.unpack_summed_mod_from_packed(packed, 0, prefix, l_ks)
        mask_shape = (1,) * (len(prefix) - 1) + (len(l_ks), 1)
        ref = (
            sum(sh.astype(np.uint64) for sh in shares)
            & (mods.reshape(mask_shape) - np.uint64(1))
        ).astype(np.int64)
        np.testing.assert_array_equal(np.asarray(got, dtype=np.int64), ref)

    def test_pack_and_unpack_summed_mod_fused(self):
        from prix.communicator import bits as comm_bits

        rng = np.random.default_rng(2026)
        cases = (
            ((1,), (1,), 2),
            ((7,), (3, 3, 3, 3, 2), 3),
            ((3, 64), (3, 3, 3, 3, 2), 3),
            ((19,), (1, 17, 63), 3),
            # Byte-width (b=8) CPU fast path across 1D/2D shapes, tails, ws>8.
            ((1,), (2, 3, 3), 2),
            ((7,), (2, 3, 3), 3),
            ((65,), (8,), 10),
            ((2, 13), (2, 3, 3), 10),
            ((3, 64), (2, 3, 3), 2),
            # Minimal-period powers of two and general widths.
            ((65,), (2,), 2),
            ((65,), (2, 2), 3),
            ((33,), (8, 8), 2),
            ((17,), (16, 16), 2),
            ((65,), (2, 3, 3, 3, 3), 2),
        )
        for prefix, l_ks, ws in cases:
            self._check_mod_pack_unpack(rng, prefix, l_ks, ws)

        with mock.patch.object(comm_bits, "_MOD_CHUNK_ROWS", 256):
            self._check_mod_pack_unpack(rng, (256 + 37,), (3, 3, 3, 3, 2), 3)

        # Non-word-aligned bit_offset slice (mixed-batch Step-ARS pattern).
        l_ks_a = (2, 2)
        l_ks_b = (3, 3, 2)
        na, nb = 13, 29
        shares_a = [
            np.stack(
                [
                    rng.integers(0, 1 << lk, size=(na,), dtype=np.uint64)
                    for lk in l_ks_a
                ],
                axis=0,
            ).astype(np.int64)
            for _ in range(3)
        ]
        shares_b = [
            np.stack(
                [
                    rng.integers(0, 1 << lk, size=(nb,), dtype=np.uint64)
                    for lk in l_ks_b
                ],
                axis=0,
            ).astype(np.int64)
            for _ in range(3)
        ]
        cat_packed = [
            comm_bits.pack_bits(
                jnp.concatenate(
                    [
                        comm_bits.mod_shares_to_bits(
                            jnp.asarray(sa), l_ks_a
                        ).reshape(-1),
                        comm_bits.mod_shares_to_bits(
                            jnp.asarray(sb), l_ks_b
                        ).reshape(-1),
                    ],
                    axis=0,
                )
            )
            for sa, sb in zip(shares_a, shares_b, strict=True)
        ]
        off_b = na * sum(l_ks_a)  # 52 bits (non-word-aligned)
        got_a = comm_bits.unpack_summed_mod_from_packed(
            cat_packed, 0, (na,), l_ks_a
        )
        got_b = comm_bits.unpack_summed_mod_from_packed(
            cat_packed, off_b, (nb,), l_ks_b
        )
        ref_a = (
            sum(sa.astype(np.uint64) for sa in shares_a)
            & np.asarray([(1 << lk) - 1 for lk in l_ks_a], dtype=np.uint64)[
                :, None
            ]
        ).astype(np.int64)
        ref_b = (
            sum(sb.astype(np.uint64) for sb in shares_b)
            & np.asarray([(1 << lk) - 1 for lk in l_ks_b], dtype=np.uint64)[
                :, None
            ]
        ).astype(np.int64)
        np.testing.assert_array_equal(np.asarray(got_a, dtype=np.int64), ref_a)
        np.testing.assert_array_equal(np.asarray(got_b, dtype=np.int64), ref_b)

    def test_sum_kernels_scan_chunked_parity(self):
        rng = np.random.default_rng(77)
        lay = sum_kernels.resolve_sum_layout(48, 0, kind="ltz")
        for n in (16, 19):  # exact multiple and non-zero tail for chunk=8
            c = jnp.asarray(
                rng.integers(-(1 << 46), 1 << 46, size=(n,), dtype=np.int64)
            )
            r_sh = jnp.asarray(
                rng.integers(-(1 << 46), 1 << 46, size=(n,), dtype=np.int64)
            )
            x_sh = jnp.asarray(
                rng.integers(-(1 << 46), 1 << 46, size=(n,), dtype=np.int64)
            )
            cdf = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(lay.cdf_words, n),
                    dtype=np.int64,
                )
            )
            rho = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(lay.rho_words, n),
                    dtype=np.int64,
                )
            )
            # 1) masked sums
            ref_ms = sum_kernels._sum_masked_sums_block(c, cdf, rho, lay, True)
            got_ms = sum_kernels._sum_masked_sums_chunked(
                c, cdf, rho, lay, True, 8
            )
            np.testing.assert_array_equal(
                np.asarray(got_ms), np.asarray(ref_ms)
            )

            # 2) output share
            w_cmp = sum_kernels.block_width(lay, "cmp")
            blk_cmp = jnp.asarray(
                rng.integers(
                    -(1 << 62), 1 << 62, size=(w_cmp, n), dtype=np.int64
                )
            )
            s = jnp.asarray(
                np.stack(
                    [
                        rng.integers(0, 1 << lk, size=(n,), dtype=np.uint32)
                        for lk in lay.l_ks
                    ],
                    axis=0,
                )
            )
            q = blk_cmp[lay.cdf_words]
            off = lay.cdf_words + 1
            ref_o = sum_kernels._sum_output_share_block(
                c, s, blk_cmp, lay, True, lut_offset=off, q_share=q
            )
            got_o = sum_kernels._sum_output_share_chunked(
                c, s, blk_cmp, lay, True, off, q, 8
            )
            np.testing.assert_array_equal(np.asarray(got_o), np.asarray(ref_o))

            # 3) relu output shares
            w_relu = sum_kernels.block_width(lay, "relu")
            blk_relu = jnp.asarray(
                rng.integers(
                    -(1 << 62), 1 << 62, size=(w_relu, n), dtype=np.int64
                )
            )
            ref_r = sum_kernels._sum_relu_output_block(
                c, s, blk_relu, r_sh, lay, True, x_share=x_sh
            )
            got_r = sum_kernels._sum_relu_output_chunked(
                c, s, blk_relu, r_sh, x_sh, lay, True, 8, True
            )
            for g, r in zip(got_r, ref_r, strict=True):
                np.testing.assert_array_equal(np.asarray(g), np.asarray(r))

            # 4) ltz_abs_lt output shares (3-way + neg_part)
            w_gate = sum_kernels.block_width(lay, "ltz_abs_lt_neg")
            blk_gate = jnp.asarray(
                rng.integers(
                    -(1 << 62), 1 << 62, size=(w_gate, n), dtype=np.int64
                )
            )
            s_3 = jnp.stack([s, s, s], axis=0)
            ref_g = sum_kernels._sum_ltz_abs_lt_output_block(
                c, 1 << 18, s_3, blk_gate, r_sh, lay, True, True
            )
            got_g = sum_kernels._sum_ltz_abs_lt_output_chunked(
                c, 1 << 18, s_3, blk_gate, r_sh, lay, True, True, 8
            )
            for g, r in zip(got_g, ref_g, strict=True):
                np.testing.assert_array_equal(np.asarray(g), np.asarray(r))


def _party_nonfss_opt_check():
    c = comm.get()
    rng = np.random.default_rng(1234)
    x_sm = rng.uniform(-2.0, 2.0, size=(2, 8)).astype(np.float64)
    x_pos = rng.uniform(0.15, 1.9, size=(16,)).astype(np.float64)
    x_act = rng.uniform(-2.5, 2.5, size=(16,)).astype(np.float64)
    a_sm = prix.array(x_sm, src=0)
    a_pos = prix.array(x_pos, src=0)
    a_act = prix.array(x_act, src=0)

    c.reset_communication_stats()
    sm = a_sm.softmax(-1)
    isq = a_pos.inv_sqrt()
    act = a_act.gelu()
    ltz = a_act < 0
    stats = (c.comm_rounds, c.comm_bytes)
    return {
        "x_sm": x_sm,
        "x_pos": x_pos,
        "x_act": x_act,
        "sm": np.asarray(sm.reconstruct()),
        "isq": np.asarray(isq.reconstruct()),
        "act": np.asarray(act.reconstruct()),
        "ltz": np.asarray(ltz.reconstruct()),
        "stats": stats,
    }


class TestNonFssOptimizations(unittest.TestCase):
    """Regression tests for Step, bit-packing, LUT, and non-FSS opts."""

    def test_row_bit_packing_and_mod_packing_exact(self):
        from prix.communicator import bits

        rng = np.random.default_rng(7)
        for b in (1, 3, 5, 7, 13, 31, 63):
            for n in (0, 1, 63, 64, 65, 257):
                raw_bits = rng.integers(0, 2, size=(n, b), dtype=np.int64)
                shifts = np.arange(b, dtype=np.uint64)
                row_u64 = (
                    (raw_bits.astype(np.uint64) << shifts[None, :]).sum(axis=1)
                    if n > 0
                    else np.zeros((0,), dtype=np.uint64)
                )
                packed_row = bits.pack_row_bits_u64(jnp.asarray(row_u64), b)
                packed_ref = bits.pack_bits(jnp.asarray(raw_bits))
                np.testing.assert_array_equal(
                    np.asarray(packed_row), np.asarray(packed_ref)
                )
                unpacked = bits.unpack_row_bits_u64(packed_row, (n,), b)
                np.testing.assert_array_equal(np.asarray(unpacked), row_u64)

        for l_ks in ((2, 3, 3), (3, 4, 4, 4, 3), (9, 9, 9, 9, 9, 9, 9, 9)):
            for ws in (2, 3, 4):
                shares = [
                    np.stack(
                        [
                            rng.integers(
                                0, 1 << lk, size=(131,), dtype=np.int64
                            )
                            for lk in l_ks
                        ],
                        axis=0,
                    )
                    for _ in range(ws)
                ]
                packed = [
                    bits.pack_mod_shares(jnp.asarray(s), l_ks) for s in shares
                ]
                got = bits.unpack_summed_mod_from_packed(
                    packed, 0, (131,), l_ks
                )
                expected = np.stack(
                    [
                        sum(s[k] for s in shares) % (1 << lk)
                        for k, lk in enumerate(l_ks)
                    ],
                    axis=0,
                )
                np.testing.assert_array_equal(
                    np.asarray(got, dtype=np.int64), expected
                )

    def test_horner_adjoint_sum_parts_and_c_lut_parity(self):
        import jax

        from prix import protocols
        from prix.step import kernels

        def _ref_coeffs(e_bits, lay):
            a = (e_bits & jnp.int64(1)).astype(jnp.int32)
            b = jnp.int32(1) - jnp.int32(2) * a
            if lay.kind in ("ltz", "ars"):
                k0 = lay.lt_var[0]
                c = jnp.stack([a[:, k0], b[:, k0]], axis=1)
                for i in range(1, len(lay.chunks)):
                    ke, kl = lay.eq_var[i], lay.lt_var[i]
                    c = jnp.concatenate(
                        [
                            c * a[:, ke : ke + 1],
                            c * b[:, ke : ke + 1],
                            b[:, kl : kl + 1],
                        ],
                        axis=1,
                    )
                    c = c.at[:, 0].add(a[:, kl])
                return c.astype(jnp.int64)
            c = jnp.ones((e_bits.shape[0], 1), dtype=jnp.int32)
            for ke in lay.eq_var:
                c = jnp.concatenate(
                    [c * a[:, ke : ke + 1], c * b[:, ke : ke + 1]], axis=1
                )
            return c.astype(jnp.int64)

        rng = np.random.default_rng(11)
        n = 73
        for kind, nbits in (("ltz", 30), ("eqz", 30), ("ars", 12), ("ltz", 8)):
            lay = kernels.balanced_layout(kind, nbits, f2_monos=False)
            e_bits = jnp.asarray(
                rng.integers(0, 2, size=(n, lay.nvars), dtype=np.int64)
            )
            e_u64 = (
                e_bits.astype(jnp.uint64)
                << jnp.arange(lay.nvars, dtype=jnp.uint64)[None, :]
            ).sum(axis=1)
            g = jnp.asarray(
                rng.integers(
                    -(1 << 30),
                    1 << 30,
                    size=(len(lay.monos), n),
                    dtype=np.int64,
                )
            )
            alpha = _ref_coeffs(e_bits, lay)
            for zero_col0 in (False, True) if kind == "ltz" else (False,):
                if kind == "ars":
                    ref = jnp.sum(alpha[:, 1:] * g.T, axis=1)
                elif zero_col0:
                    ref = jnp.sum(alpha[:, 1:] * g[1:, :].T, axis=1)
                else:
                    ref = jnp.sum(alpha * g.T, axis=1)
                a0_bits, got_bits = kernels._horner_dot_adjoint(
                    e_bits, g, lay, zero_col0=zero_col0
                )
                a0_u64, got_u64 = kernels._horner_dot_adjoint(
                    e_u64, g, lay, zero_col0=zero_col0
                )
                np.testing.assert_array_equal(
                    np.asarray(got_bits), np.asarray(ref)
                )
                np.testing.assert_array_equal(
                    np.asarray(got_u64), np.asarray(ref)
                )
                if kind == "eqz":
                    self.assertIsNone(a0_bits)
                    self.assertIsNone(a0_u64)
                else:
                    np.testing.assert_array_equal(
                        np.asarray(a0_bits), np.asarray(alpha[:, 0])
                    )
                    np.testing.assert_array_equal(
                        np.asarray(a0_u64), np.asarray(alpha[:, 0])
                    )

            if nbits < 12:
                continue

            # Sum dealer_material_parts + half_add_plane0 parity (SoA)
            slay = sum_kernels.resolve_sum_layout(nbits, kind=kind)
            r = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(n,), dtype=np.int64)
            )
            rho = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(1, slay.rho_words, n),
                    dtype=np.int64,
                )
            )
            mode = "ars" if kind == "ars" else "cmp"
            full = sum_kernels.dealer_material(r, rho, slay, mode)
            p0, arith = sum_kernels.dealer_material_parts(r, rho, slay, mode)
            np.testing.assert_array_equal(
                np.asarray(arith), np.asarray(full[slay.cdf_words :, :])
            )
            noise = jax.lax.bitcast_convert_type(
                jnp.asarray(
                    rng.integers(
                        -(1 << 62),
                        1 << 62,
                        size=(slay.n_blocks, slay.l_max, n),
                        dtype=np.int64,
                    )
                ),
                jnp.uint64,
            )
            full_cdf = jax.lax.bitcast_convert_type(
                full[: slay.cdf_words, :], jnp.uint64
            ).reshape(slay.n_blocks, slay.l_max, n)
            got_add = sum_kernels.half_add_plane0_mod2l_jax(
                noise, p0, slay.l_max
            )
            ref_add = sum_kernels.add_planes_mod2l_jax(
                noise, full_cdf, slay.l_max
            )
            np.testing.assert_array_equal(
                np.asarray(got_add), np.asarray(ref_add)
            )

        # C/OpenMP LUT dot parity against JAX JIT
        for size in (64, 48):
            oh = jnp.asarray(
                rng.integers(
                    -(1 << 20), 1 << 20, size=(256, size), dtype=np.int64
                )
            )
            z = jnp.asarray(
                rng.integers(-500, 500, size=(256,), dtype=np.int64)
            )
            t1 = jnp.asarray(
                rng.integers(-(1 << 20), 1 << 20, size=(size,), dtype=np.int64)
            )
            t2 = jnp.asarray(
                rng.integers(
                    -(1 << 20), 1 << 20, size=(2, size), dtype=np.int64
                )
            )
            t2_multi = jnp.asarray(
                rng.integers(
                    -(1 << 20), 1 << 20, size=(4, 2, size), dtype=np.int64
                )
            )
            np.testing.assert_array_equal(
                np.asarray(protocols.lut_dot(oh, z, t1)),
                np.asarray(protocols._lut_gather_dot_jit(oh, z, t1)),
            )
            for a, b in zip(
                protocols.bior_lut_dot(oh, z, t2),
                protocols._bior_lut_gather_dot_jit(oh, z, t2),
                strict=True,
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            for a, b in zip(
                protocols.bior_lut_dot(oh, z, t2_multi),
                protocols._bior_lut_gather_dot_jit(oh, z, t2_multi),
                strict=True,
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_optimized_nonfss_protocols_online_and_simulated(self):
        from scipy.special import erf

        cases = [
            ("step", {}, 2e-2),
            ("curl", {}, 6e-2),
            ("shaft", {}, 6e-2),
            ("crypten", {}, 3e-2),
            ("step", {"mpc.cmp": "gmw"}, 2e-2),
        ]
        for mode, extra, tol in cases:
            with self.subTest(mode=mode, extra=extra):
                with cfg.temp_override({}):
                    cfg.set_mode(mode)
                    with cfg.temp_override(
                        {"communicator.verbose": True, **extra}
                    ):
                        on = prix.run(
                            _party_nonfss_opt_check,
                            world_size=2,
                            timeout=300,
                        )
                    with cfg.temp_override(
                        {
                            "communicator.verbose": True,
                            "mpc.dealer": "simulated",
                            "mpc.simulated_dealer": True,
                            **extra,
                        }
                    ):
                        sim = prix.run(
                            _party_nonfss_opt_check,
                            world_size=2,
                            timeout=300,
                        )
                self.assertEqual(on["stats"], sim["stats"])
                for res in (on, sim):
                    x_sm = res["x_sm"]
                    ex = np.exp(x_sm - x_sm.max(axis=-1, keepdims=True))
                    ref_sm = ex / ex.sum(axis=-1, keepdims=True)
                    ref_isq = 1.0 / np.sqrt(res["x_pos"])
                    x_act = res["x_act"]
                    ref_gelu = 0.5 * x_act * (1.0 + erf(x_act / np.sqrt(2.0)))
                    ref_ltz = (x_act < 0).astype(np.float64)
                    np.testing.assert_allclose(res["sm"], ref_sm, atol=tol)
                    np.testing.assert_allclose(res["isq"], ref_isq, atol=tol)
                    np.testing.assert_allclose(res["act"], ref_gelu, atol=tol)
                    np.testing.assert_allclose(res["ltz"], ref_ltz, atol=1e-3)

    def test_accel_lut_dot_bit_exact_and_hlo_gather_free(self):
        from unittest import mock

        from prix import protocols
        from prix.communicator import bits

        rng = np.random.default_rng(2027)
        for size in (32, 64, 48):
            oh_np = rng.integers(
                -(1 << 62), 1 << 62, size=(128, size), dtype=np.int64
            )
            sh_np = rng.integers(0, size, size=(128,), dtype=np.int64)
            # Test signed 32-bit, +/-2^31 boundary, and full 64-bit tables.
            t_full = rng.integers(
                -(1 << 62), 1 << 62, size=(2, size), dtype=np.int64
            )
            t_full[0, 0] = (1 << 31) - 1
            t_full[0, 1] = -(1 << 31)
            t_full[1, 0] = -1
            t_full[1, 1] = 0
            oh = jnp.asarray(oh_np)
            sh = jnp.asarray(sh_np)
            tbls = jnp.asarray(t_full)

            # Ground-truth exact mod-2^64 dot in NumPy uint64.
            idx_np = (np.arange(size)[None, :] + sh_np[:, None]) % size
            oh_u = oh_np.view(np.uint64)
            with np.errstate(over="ignore"):
                ref_np = tuple(
                    (oh_u * t_full[m, idx_np].view(np.uint64))
                    .sum(axis=-1)
                    .view(np.int64)
                    for m in range(2)
                )

            got_tpu = protocols._lut_dot_block_accel(oh, sh, tbls)
            for g, r in zip(got_tpu, ref_np, strict=True):
                np.testing.assert_array_equal(np.asarray(g), r)
            for be in ("cpu", "gpu", "tpu"):
                with mock.patch("jax.default_backend", return_value=be):
                    got_be = protocols._lut_dot_block(oh, sh, tbls)
                for g, r in zip(got_be, ref_np, strict=True):
                    np.testing.assert_array_equal(np.asarray(g), r)
            # Verify TPU uses `_lut_dot_block_accel` while GPU uses vmap slice.
            with (
                mock.patch("jax.default_backend", return_value="gpu"),
                mock.patch.object(
                    protocols,
                    "_lut_dot_block_accel",
                    side_effect=AssertionError("GPU should not call TPU path"),
                ),
            ):
                protocols._lut_dot_block(oh, sh, tbls)

        # Static-period bit unpackers emit zero dynamic gathers in XLA HLO.
        packed_row = jnp.zeros((128,), dtype=jnp.int64)
        hlo_row = bits._unpack_row_words_jit.lower(
            packed_row, 512, 7, 512, True
        ).as_text("hlo")
        self.assertNotIn("gather(", hlo_row)

        gathered_mod = (
            jnp.zeros((128,), dtype=jnp.int64),
            jnp.zeros((128,), dtype=jnp.int64),
        )
        hlo_mod = bits._unpack_summed_mod_jit.lower(
            gathered_mod, 0, (256,), (2, 3, 3, 3, 3), 256, True
        ).as_text("hlo")
        self.assertNotIn("gather(", hlo_mod)

        # Dynamic shift in ars_finish compiles once across distinct shifts.
        n = 64
        z64 = jnp.zeros((n,), dtype=jnp.int64)
        step_kernels.ars_finish._clear_cache()
        for sh in (6, 8, 12, 13, 16, 19, 20, 30):
            step_kernels.ars_finish(z64, z64, z64, z64, jnp.int64(sh), True)
        self.assertEqual(step_kernels.ars_finish._cache_size(), 1)

    def test_u32_cdf_carry_shift_and_wire_fusion_parity(self):
        from prix.communicator import bits

        rng = np.random.default_rng(4242)
        # Boundary chunk values around 0, 31, 32, 33, 63, 64, 127, 255.
        edge_vals = [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 255]
        c_list = list(edge_vals)
        for v in edge_vals:
            c_list.append((v << 6) | v)
            c_list.append((v << 8) | v)
            c_list.append((v << 16) | (v << 8) | v)
            c_list.append((v << 30) | (v << 15) | v)
        c_arr = jnp.asarray(np.asarray(c_list, dtype=np.uint64).view(np.int64))
        n = int(c_arr.shape[0])

        for kind, nbits in (
            ("ltz", 12),
            ("ltz", 30),
            ("ltz", 48),
            ("eqz", 48),
            ("ars", 16),
            ("ars", 13),
        ):
            lay = step_kernels.resolve_layout(kind, nbits, 0, f2_monos=False)
            cdf = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(lay.total_words, n),
                    dtype=np.int64,
                )
            )
            m_sh = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(n,), dtype=np.int64)
            )
            packed_u = step_kernels.cdf_masked_bits_packed(
                c_arr, cdf, m_sh, lay
            )
            wire_ref = bits.pack_row_bits_u64(packed_u, lay.nvars)
            wire_got = step_kernels.cdf_masked_bits_wire(c_arr, cdf, m_sh, lay)
            np.testing.assert_array_equal(
                np.asarray(wire_got), np.asarray(wire_ref)
            )

            slay = sum_kernels.resolve_sum_layout(nbits, 0, kind=kind)
            scdf = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(slay.cdf_words, n),
                    dtype=np.int64,
                )
            )
            srho = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(1, slay.rho_words, n),
                    dtype=np.int64,
                )
            )
            s_got = sum_kernels.sum_masked_sums(c_arr, scdf, srho, slay, True)
            swire_ref = bits.pack_mod_shares(s_got, slay.l_ks)
            swire_got = sum_kernels.sum_masked_sums_wire(
                c_arr, scdf, srho, slay, True
            )
            np.testing.assert_array_equal(
                np.asarray(swire_got), np.asarray(swire_ref)
            )

    def test_przs_step_hetero_tpu_cpu_chunking_parity(self):
        """PRZS SoA tiles cancel across mismatched TPU/CPU chunk sizes."""
        from unittest import mock

        from prix.dealer import kernels as dk

        s0 = jnp.asarray([0x1122334455667788, 0x99AABBCCDDEEFF00], jnp.uint64)
        s1 = jnp.asarray([0x0123456789ABCDEF, 0xFEDCBA9876543210], jnp.uint64)
        sloc = jnp.asarray([0xCAFEBABE12345678, 0xDEADBEEF87654321], jnp.uint64)
        n = 195  # non-power-of-2 with tail across small TPU chunk

        lay = step_kernels.resolve_layout("ltz", 48, 0, f2_monos=False)
        for mode in ("cmp", "ltz_abs_lt"):
            with (
                mock.patch("jax.default_backend", return_value="tpu"),
                mock.patch.object(dk, "_PRZS_CHUNK_U64_TPU", 256),
            ):
                r0, m0, b0 = dk._sim_step_jit.__wrapped__(
                    0, 0, 0, sloc, s0, s1, n, lay, mode, True
                )
            with mock.patch("jax.default_backend", return_value="cpu"):
                r1, m1, b1 = dk._sim_step_jit.__wrapped__(
                    0, 0, 0, sloc, s1, s0, n, lay, mode, False
                )
            r_rec = np.asarray(r0) + np.asarray(r1)
            m_rec = np.asarray(m0) ^ np.asarray(m1)
            exp = np.asarray(
                step_kernels.dealer_material(
                    jnp.asarray(r_rec), jnp.asarray(m_rec), lay, mode
                )
            )
            n_xor = step_kernels.block_xor_words(lay, mode)
            rec = np.empty_like(exp)
            rec[:n_xor] = np.asarray(b0)[:n_xor] ^ np.asarray(b1)[:n_xor]
            rec[n_xor:] = np.asarray(b0)[n_xor:] + np.asarray(b1)[n_xor:]
            np.testing.assert_array_equal(rec, exp)

        slay = sum_kernels.resolve_sum_layout(48, 0, kind="ltz")
        slot_masks = np.asarray(
            [(1 << lk) - 1 for lk in slay.l_ks], dtype=np.uint64
        )[None, :, None]
        for mode in ("cmp", "ltz_abs_lt"):
            with (
                mock.patch("jax.default_backend", return_value="tpu"),
                mock.patch.object(dk, "_PRZS_CHUNK_U64_TPU", 512),
            ):
                r0, rho0, b0 = dk._sim_step_sum_jit.__wrapped__(
                    0, 0, 0, sloc, s0, s1, n, slay, mode, True
                )
            with mock.patch("jax.default_backend", return_value="cpu"):
                r1, rho1, b1 = dk._sim_step_sum_jit.__wrapped__(
                    0, 0, 0, sloc, s1, s0, n, slay, mode, False
                )
            r_rec = np.asarray(r0) + np.asarray(r1)
            rho_rec = sum_kernels.pack_rho_jax(
                jnp.asarray(
                    (
                        sum_kernels.unpack_rho_np(np.asarray(rho0), slay)
                        + sum_kernels.unpack_rho_np(np.asarray(rho1), slay)
                    )
                    & slot_masks
                ),
                slay,
            )
            exp = np.asarray(
                sum_kernels.dealer_material(
                    jnp.asarray(r_rec), rho_rec, slay, mode
                )
            )
            cdf_w = slay.cdf_words
            b0_np, b1_np = np.asarray(b0), np.asarray(b1)
            np.testing.assert_array_equal(
                b0_np[cdf_w:] + b1_np[cdf_w:], exp[cdf_w:]
            )
            p_shape = (slay.n_blocks, slay.l_max, n)
            cdf_rec = (
                sum_kernels.add_planes_mod2l_np(
                    b0_np[:cdf_w].view(np.uint64).reshape(p_shape),
                    b1_np[:cdf_w].view(np.uint64).reshape(p_shape),
                    slay.l_max,
                )
                .reshape(cdf_w, n)
                .view(np.int64)
            )
            np.testing.assert_array_equal(cdf_rec, exp[:cdf_w])

    def test_sum_r1_u64_matches_u32(self):
        from prix.step import sum_kernels

        rng = np.random.default_rng(77)
        n = 67
        c = jnp.asarray(
            rng.integers(-(1 << 62), 1 << 62, size=(n,), dtype=np.int64)
        )
        for kind in ("ltz", "eqz", "ars"):
            widths = (8, 16, 20, 24, 28, 32, 48, 64)
            for nb in widths:
                if kind == "eqz" and nb in (48, 64):
                    continue
                for cb in (0, 1, 6, 10):
                    if cb > (nb - 1 if kind == "ltz" else nb):
                        continue
                    lay = sum_kernels.resolve_sum_layout(nb, cb, kind=kind)
                    planes_u64 = jnp.asarray(
                        rng.integers(
                            0,
                            1 << 63,
                            size=(lay.n_blocks, lay.l_max, n),
                            dtype=np.uint64,
                        )
                    )
                    planes_u32 = sum_kernels._cdf_planes_to_u32(planes_u64, lay)
                    rho_2d = jnp.asarray(
                        rng.integers(
                            -(1 << 62),
                            1 << 62,
                            size=(lay.rho_words, n),
                            dtype=np.int64,
                        )
                    )
                    for is_r0 in (True, False):
                        got_u64 = sum_kernels._sum_masked_sums_from_planes_u64(
                            c, planes_u64, rho_2d, lay, is_r0
                        )
                        ref_u32 = sum_kernels._sum_masked_sums_from_planes_u32(
                            c, planes_u32, rho_2d, lay, is_r0
                        )
                        np.testing.assert_array_equal(
                            np.asarray(got_u64),
                            np.asarray(ref_u32),
                            err_msg=f"kind={kind} nb={nb} cb={cb} r0={is_r0}",
                        )

    def test_sum_r2_mux_matches_gather(self):
        from prix.step import sum_kernels

        rng = np.random.default_rng(88)
        for lk in (1, 2, 3, 4):
            mk = 1 << lk
            width_k = mk - 1
            n = 32
            sk = jnp.asarray(np.arange(n, dtype=np.int32) % mk)
            tbl = jnp.asarray(
                rng.integers(
                    -(1 << 60), 1 << 60, size=(width_k, n), dtype=np.int64
                )
            )
            z_term = jnp.asarray(
                rng.integers(-(1 << 60), 1 << 60, size=(n,), dtype=np.int64)
            )
            lay = sum_kernels.resolve_sum_layout(16, 0, kind="ltz")
            # Build minimal SumLayout-like object matching l_ks=(lk,)
            single_lay = type("_SingleLay", (), {"l_ks": (lk,)})()
            got = sum_kernels._eval_lut_sum(
                sk[None, :], tbl, single_lay, 0, [z_term]
            )
            val_0 = z_term - jnp.sum(tbl, axis=0)
            idx = jnp.maximum(sk - jnp.int32(1), jnp.int32(0))[None, :]
            val_nz = jnp.take_along_axis(tbl, idx, axis=0)[0]
            ref = jnp.where(sk == jnp.int32(0), val_0, val_nz)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
            del lay

    def test_step_eval_chunked_matches_unchunked(self):
        from prix.step import kernels as step_kernels
        from prix.step import sum_kernels

        rng = np.random.default_rng(99)
        n = 300
        c = jnp.asarray(
            rng.integers(-(1 << 46), 1 << 46, size=(n,), dtype=np.int64)
        )
        r = jnp.asarray(
            rng.integers(-(1 << 46), 1 << 46, size=(n,), dtype=np.int64)
        )

        # 2-round Step (ltz, gate, ars)
        l2 = step_kernels.resolve_layout("ltz", 48, 0, f2_monos=False)
        blk2 = jnp.asarray(
            rng.integers(
                -(1 << 60),
                1 << 60,
                size=(l2.total_words + 4 * len(l2.monos) + 1, n),
                dtype=np.int64,
            )
        )
        m2 = jnp.asarray(
            rng.integers(-(1 << 60), 1 << 60, size=(3, n), dtype=np.int64)
        )
        w2_u = step_kernels.cdf_ltz_abs_lt_masked_bits_wire(c, 16, blk2, m2, l2)
        with mock.patch.object(step_kernels, "_STEP_EVAL_CHUNK", 128):
            w2_c = step_kernels.cdf_ltz_abs_lt_masked_bits_wire(
                c, 16, blk2, m2, l2
            )
        np.testing.assert_array_equal(np.asarray(w2_u), np.asarray(w2_c))

        # Sum-mode Step (ltz, ars)
        ls = sum_kernels.resolve_sum_layout(48, 0, kind="ltz")
        blks = jnp.asarray(
            rng.integers(
                -(1 << 60),
                1 << 60,
                size=(sum_kernels.block_width(ls, "cmp"), n),
                dtype=np.int64,
            )
        )
        rhos = jnp.asarray(
            rng.integers(
                -(1 << 60), 1 << 60, size=(1, ls.rho_words, n), dtype=np.int64
            )
        )
        ws_u = sum_kernels.sum_masked_sums_wire(c, blks, rhos, ls, True)
        with mock.patch(
            "prix.step.sum_kernels._step_eval_chunk", return_value=128
        ):
            ws_c = sum_kernels.sum_masked_sums_wire(c, blks, rhos, ls, True)
        np.testing.assert_array_equal(np.asarray(ws_u), np.asarray(ws_c))

        s_in = jnp.stack(
            [
                jnp.asarray(rng.integers(0, 1 << lk, size=(n,), dtype=np.int32))
                for lk in ls.l_ks
            ],
            axis=0,
        )
        out_u = sum_kernels.sum_output_share(c, s_in, blks, ls, True)
        with mock.patch(
            "prix.step.sum_kernels._step_eval_chunk", return_value=128
        ):
            out_c = sum_kernels.sum_output_share(c, s_in, blks, ls, True)
        np.testing.assert_array_equal(np.asarray(out_u), np.asarray(out_c))

        # Keep r live as unused check on signed output sanity
        assert r.shape == (n,)

        # Multi-threshold wire chunked vs unchunked (k=1 @ 48b, k=2 @ 28b, k=3).
        for nb_m, offs_m in (
            (48, jnp.asarray([0], dtype=jnp.int64)),
            (28, jnp.asarray([0, 16], dtype=jnp.int64)),
            (28, jnp.asarray([0, 16, -15], dtype=jnp.int64)),
        ):
            lm = sum_kernels.resolve_sum_layout(nb_m, 0, kind="ltz")
            w_m = sum_kernels.block_width(lm, f"multi_{len(offs_m)}")
            blkm = jnp.asarray(
                rng.integers(
                    -(1 << 60),
                    1 << 60,
                    size=(w_m, n),
                    dtype=np.int64,
                )
            )
            rhom = jnp.asarray(
                rng.integers(
                    -(1 << 60),
                    1 << 60,
                    size=(len(offs_m), lm.rho_words, n),
                    dtype=np.int64,
                )
            )
            wm_u = sum_kernels.sum_multi_masked_sums_wire(
                c, offs_m, blkm, rhom, lm, True
            )
            with mock.patch(
                "prix.step.sum_kernels._step_eval_chunk", return_value=128
            ):
                wm_c = sum_kernels.sum_multi_masked_sums_wire(
                    c, offs_m, blkm, rhom, lm, True
                )
            np.testing.assert_array_equal(np.asarray(wm_u), np.asarray(wm_c))
        # Special cases: eqz, w==1 (chunk_bits=1), n_span > 8 (chunk_bits=10).
        from prix.communicator import bits as comm_bits

        for kind_sp, nb_sp, cb_sp in (
            ("eqz", 48, 0),
            ("ltz", 16, 1),
            ("ltz", 32, 10),
            ("eqz", 32, 10),
        ):
            lsp = sum_kernels.resolve_sum_layout(nb_sp, cb_sp, kind=kind_sp)
            blk_sp = jnp.asarray(
                rng.integers(
                    -(1 << 60),
                    1 << 60,
                    size=(lsp.cdf_words, n),
                    dtype=np.int64,
                )
            )
            rho_sp = jnp.asarray(
                rng.integers(
                    -(1 << 60),
                    1 << 60,
                    size=(1, lsp.rho_words, n),
                    dtype=np.int64,
                )
            )
            w_got = sum_kernels.sum_masked_sums_wire(
                c, blk_sp, rho_sp, lsp, True
            )
            w_ref = comm_bits.pack_mod_shares(
                sum_kernels.sum_masked_sums(c, blk_sp, rho_sp, lsp, True),
                lsp.l_ks,
            )
            np.testing.assert_array_equal(np.asarray(w_got), np.asarray(w_ref))


if __name__ == "__main__":
    unittest.main()

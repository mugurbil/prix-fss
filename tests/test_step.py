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


def _party_step_ars_batch_cost(shifts):
    from prix.protocols import _trunc_pr_batch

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
    stats = (comm.get().comm_rounds, comm.get().comm_bytes)
    got = {
        idx: np.asarray(comm.get().all_reduce(y.share), dtype=np.int64)
        for idx, y in enumerate(ys)
    }
    return got, stats


def _party_rho_bundle_record(n_elem):
    x = prix.array(np.linspace(-4.0, 4.0, n_elem), src=0)

    def step(inp):
        return (
            inp < 0,
            inp.trunc_pr(62, 16),
            comparisons.ltz_and_abs_lt(inp, 2.0),
        )

    pre = bundle_replay.record(step, x)
    rho_nbytes = {}
    for sig, _, (_, payload) in pre.items:
        if sig[0] == "generate_step_sum":
            _, rho_arr, _ = payload
            mode_arg = dict(sig[2]).get("mode", "cmp")
            key = tuple(sig[1][1:4]) + (mode_arg,)
            rho_nbytes[key] = int(np.asarray(rho_arr.share).nbytes)
    with bundle_replay.replay(pre):
        ltz, tr, (g_ltz, g_abs) = step(x)
    return {
        "rho_nbytes": rho_nbytes,
        "ltz": np.asarray(ltz.reconstruct()),
        "tr": np.asarray(tr.reconstruct()),
        "g_ltz": np.asarray(g_ltz.reconstruct()),
        "g_abs": np.asarray(g_abs.reconstruct()),
    }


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
        "vals": vals,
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


def _party_stage3_all_modes():
    vals = np.asarray(
        [-100.5, -4.001, -4.0, -3.999, -0.5, 0.0, 0.5, 3.999, 4.0, 100.5],
        dtype=np.float64,
    )
    x = prix.array(vals, src=0)
    out = {
        "ltz64": np.asarray((x < 0).reconstruct()),
        "eqz48": np.asarray((x == 0).reconstruct()),
        "relu64": np.asarray(x.relu().reconstruct()),
        "ars16": np.asarray(x.trunc_pr(62, 16).reconstruct()),
    }
    gl, ga = comparisons.ltz_and_abs_lt(x, 4.0, return_neg_part=False)
    gln, gan, gneg = comparisons.ltz_and_abs_lt(x, 4.0, return_neg_part=True)
    multi = comparisons.lt_multi(x, [-4.0, -0.25, 0.25, 4.0])
    out.update(
        {
            "g_ltz": np.asarray(gl.reconstruct()),
            "g_abs": np.asarray(ga.reconstruct()),
            "gn_ltz": np.asarray(gln.reconstruct()),
            "gn_abs": np.asarray(gan.reconstruct()),
            "gn_neg": np.asarray(gneg.reconstruct()),
            "multi": np.asarray(multi.reconstruct()),
        }
    )
    return out


def _trace_stage3_ltz64():
    x = prix.array(np.zeros(8, dtype=np.float64), src=0)
    return x < 0


def _party_stage3_ltz64_live(kind="online"):
    import prix.dealer as dealer

    vals = np.asarray(
        [-100.5, -4.0, -0.5, 0.0, 0.5, 4.0, 100.5, -(2.0**-16)],
        dtype=np.float64,
    )
    x = prix.array(vals, src=0)
    if kind == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            out = x < 0
    else:
        out = x < 0
    return np.asarray(out.reconstruct())


def _party_stage3_ltz64_files(bundle_dir):
    vals = np.asarray(
        [-100.5, -4.0, -0.5, 0.0, 0.5, 4.0, 100.5, -(2.0**-16)],
        dtype=np.float64,
    )
    x = prix.array(vals, src=0)
    r = comm.get().get_rank()
    pre = bundle_gen.prepare(
        bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
    )
    with bundle_replay.replay(pre):
        out = x < 0
    return np.asarray(out.reconstruct())


def _party_stage4_round1_widths():
    n = 19
    # Raw integer shares with non-zero bits in [32, 62) to test full-ring paths.
    rng = np.random.default_rng(2026)
    raw_ints = np.asarray(
        [-100, -17, -4, -3, -1, 0, 1, 3, 4, 17, 100]
        + list(rng.integers(-100, 101, size=(n - 11,), dtype=np.int64)),
        dtype=np.int64,
    )
    large_ints = raw_ints.copy()
    large_ints[:6] = np.asarray(
        [-(1 << 40), -(1 << 33), 0, 1 << 33, 1 << 40, (1 << 42) - 7],
        dtype=np.int64,
    )
    x_small = prix.Array.from_shares(
        raw_ints if comm.get().get_rank() == 0 else np.zeros(n, dtype=np.int64),
        precision=0,
    )
    x_large = prix.Array.from_shares(
        large_ints
        if comm.get().get_rank() == 0
        else np.zeros(n, dtype=np.int64),
        precision=16,
    )
    results = {}
    c = comm.get()
    for nb in (8, 16, 30, 32, 48, 64):
        c.reset_communication_stats()
        ltz = prix.step.step_cmp(x_small, "ltz", nbits=nb, sum_mode=True)
        ltz_bytes = int(c.comm_bytes)
        c.reset_communication_stats()
        gl, ga = prix.step.step_ltz_and_abs_lt(
            x_small, 4.0, return_neg_part=False, nbits=nb, sum_mode=True
        )
        gate_bytes = int(c.comm_bytes)
        results[f"ltz_{nb}"] = (np.asarray(ltz.reveal()), ltz_bytes)
        results[f"gate_{nb}"] = (
            np.asarray(gl.reveal()),
            np.asarray(ga.reveal()),
            gate_bytes,
        )

    # Full-ring preservation for relu, ars, and return_neg_part=True with
    # upper bits above 2^32 set.
    c.reset_communication_stats()
    rel = x_large.relu()
    relu_bytes = int(c.comm_bytes)
    c.reset_communication_stats()
    ars = x_large.trunc_pr(62, 16)
    ars_bytes = int(c.comm_bytes)
    c.reset_communication_stats()
    gnl, gna, gnn = prix.step.step_ltz_and_abs_lt(
        x_large, 4.0, return_neg_part=True, nbits=48, sum_mode=True
    )
    gneg_bytes = int(c.comm_bytes)
    ltz48_large = prix.step.step_cmp(x_large, "ltz", nbits=48, sum_mode=True)
    # Also exercise Round-1 packing inside lockstep batching.
    ls_lt = comparisons.lt_multi(x_small, [-8.0, 8.0])
    results["large"] = {
        "ltz48": np.asarray(ltz48_large.reveal()),
        "relu": (np.asarray(rel.reveal()), relu_bytes),
        "ars": (np.asarray(ars.reveal()), ars_bytes),
        "gneg": (
            np.asarray(gnl.reveal()),
            np.asarray(gna.reveal()),
            np.asarray(gnn.reveal()),
            gneg_bytes,
        ),
        "ls_lt": np.asarray(ls_lt.reveal()),
        "raw": raw_ints,
        "raw_large": large_ints,
    }
    return results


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
            ("ltz", 32, 0, (6, 6, 6, 6, 7), (2, 3), 4, 6, 296.75),
            (
                "ltz",
                48,
                0,
                (5, 6, 6, 6, 6, 6, 6, 6),
                (2, 2, 1, 1, 2),
                4,
                15,
                537.875,
            ),
            (
                "ltz",
                64,
                0,
                (7,) * 9,
                (2, 2, 1, 1, 3),
                5,
                16,
                970.0,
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

        for kind_r, nb_r, n_elem in (
            ("ars", 16, 17),  # r2=4 -> 4-bit lanes (16/word)
            ("ltz", 32, 17),  # r2=8 -> 8-bit lanes (8/word)
            ("ltz", 48, 17),  # r2=14 -> 16-bit lanes (4/word)
            ("ltz", 64, 5),  # r2=23 -> 32-bit lanes (2/word)
            ("ltz", 64, 0),  # empty n=0
        ):
            lay_r = sum_kernels.resolve_sum_layout(nb_r, 0, kind=kind_r)
            pn = sum_kernels.rho_packed_len(lay_r, n_elem)
            raw_rho = rng.integers(
                0, 1 << 63, size=(3, lay_r.rho_words, pn), dtype=np.int64
            )
            slots_np = sum_kernels.unpack_rho_np(raw_rho, lay_r, n=n_elem)
            slots_j = sum_kernels.unpack_rho_jax(
                jnp.asarray(raw_rho), lay_r, n=n_elem
            )
            self.assertEqual(slots_np.shape, (3, len(lay_r.l_ks), n_elem))
            np.testing.assert_array_equal(np.asarray(slots_j), slots_np)
            repacked = sum_kernels.pack_rho_jax(slots_j, lay_r)
            self.assertEqual(repacked.shape, (3, lay_r.rho_words, pn))
            np.testing.assert_array_equal(
                np.asarray(
                    sum_kernels.unpack_rho_jax(repacked, lay_r, n=n_elem)
                ),
                slots_np,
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
                # 48-bit Step-sum cuts key size vs step_2r (537.875 vs 840 B).
                self.assertAlmostEqual(
                    res["ltz_stats"][2]["bytes"], n_elem * 537.875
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
            self.assertEqual(live_stats[0], 3)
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
        self.assertAlmostEqual(rep_ltz.online_bytes / 64, 7.875)
        self.assertAlmostEqual(rep_ltz.preproc_bytes / 64, 537.875)
        self.assertEqual(rep_eqz.rounds, 2)
        self.assertAlmostEqual(rep_eqz.online_bytes / 64, 6.5)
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
        self.assertAlmostEqual(def_ltz.preproc_bytes / 64, 537.875)
        self.assertAlmostEqual(def_eqz.preproc_bytes / 64, 224.5)
        self.assertAlmostEqual(def_relu.preproc_bytes / 64, 809.75)
        self.assertAlmostEqual(def_gate_narrow.preproc_bytes / 64, 537.875)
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
        self.assertAlmostEqual(rep_sum.preproc_bytes / 64, 537.875)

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
            # Byte-width (b=8) and u16 (b=16) CPU fast paths across shapes/ws.
            ((1,), (2, 3, 3), 2),
            ((7,), (2, 3, 3), 3),
            ((65,), (8,), 10),
            ((2, 13), (2, 3, 3), 10),
            ((3, 64), (2, 3, 3), 2),
            ((1,), (4, 4, 4, 4), 2),
            ((5,), (2, 3, 3, 3, 5), 3),
            ((65,), (16,), 10),
            ((2, 13), (4, 4, 4, 4), 10),
            # 64-bit static-period gcd(b, 64) widths (32 < b <= 64).
            ((13,), (12, 12, 12), 2),
            ((19,), (20, 20), 3),
            ((17,), (16, 16, 16), 2),
            ((15,), (28, 28), 3),
            ((11,), (30, 30), 2),
            ((9,), (32, 32), 2),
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
                    size=(lay.rho_words, sum_kernels.rho_packed_len(lay, n)),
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
                    size=(
                        1,
                        slay.rho_words,
                        sum_kernels.rho_packed_len(slay, n),
                    ),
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
                        size=(slay.cdf_words, n),
                        dtype=np.int64,
                    )
                ),
                jnp.uint64,
            )
            full_cdf = jax.lax.bitcast_convert_type(
                full[: slay.cdf_words, :], jnp.uint64
            )
            got_add = sum_kernels.half_add_plane0_blocks_mod2l_jax(
                noise, p0, slay
            )
            ref_add = sum_kernels.add_blocks_mod2l_jax(noise, full_cdf, slay)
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
                    size=(
                        1,
                        slay.rho_words,
                        sum_kernels.rho_packed_len(slay, n),
                    ),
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

        for kind_s, nb_s in (
            ("ltz", 32),
            ("ltz", 48),
            ("ltz", 64),
            ("ars", 16),
        ):
            slay = sum_kernels.resolve_sum_layout(nb_s, 0, kind=kind_s)
            slot_masks = np.asarray(
                [(1 << lk) - 1 for lk in slay.l_ks], dtype=np.uint64
            )[None, :, None]
            modes_s = ("ars",) if kind_s == "ars" else ("cmp", "ltz_abs_lt")
            for mode in modes_s:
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
                self.assertEqual(
                    rho0.shape[-1], sum_kernels.rho_packed_len(slay, n)
                )
                r_rec = np.asarray(r0) + np.asarray(r1)
                rho_rec = sum_kernels.pack_rho_jax(
                    jnp.asarray(
                        (
                            sum_kernels.unpack_rho_np(
                                np.asarray(rho0), slay, n=n
                            )
                            + sum_kernels.unpack_rho_np(
                                np.asarray(rho1), slay, n=n
                            )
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
                cdf_rec = sum_kernels.add_blocks_mod2l_np(
                    b0_np[:cdf_w].view(np.uint64),
                    b1_np[:cdf_w].view(np.uint64),
                    slay,
                ).view(np.int64)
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
                    cdf_share = jnp.asarray(
                        rng.integers(
                            -(1 << 62),
                            1 << 62,
                            size=(lay.cdf_words, n),
                            dtype=np.int64,
                        )
                    )
                    rho_2d = jnp.asarray(
                        rng.integers(
                            -(1 << 62),
                            1 << 62,
                            size=(
                                lay.rho_words,
                                sum_kernels.rho_packed_len(lay, n),
                            ),
                            dtype=np.int64,
                        )
                    )
                    for is_r0 in (True, False):
                        got_u64 = sum_kernels._sum_masked_sums_from_planes_u64(
                            c, cdf_share, rho_2d, lay, is_r0
                        )
                        ref_u32 = sum_kernels._sum_masked_sums_from_planes_u32(
                            c, cdf_share, rho_2d, lay, is_r0
                        )
                        np.testing.assert_array_equal(
                            np.asarray(got_u64),
                            np.asarray(ref_u32),
                            err_msg=f"kind={kind} nb={nb} cb={cb} r0={is_r0}",
                        )

    def test_sum_r2_mux_matches_gather(self):
        from prix.step import sum_kernels

        rng = np.random.default_rng(88)
        for lk in (1, 2, 3, 4, 5):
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
                -(1 << 60),
                1 << 60,
                size=(1, ls.rho_words, sum_kernels.rho_packed_len(ls, n)),
                dtype=np.int64,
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
                    size=(
                        len(offs_m),
                        lm.rho_words,
                        sum_kernels.rho_packed_len(lm, n),
                    ),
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
                    size=(1, lsp.rho_words, sum_kernels.rho_packed_len(lsp, n)),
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

    def test_rho_lane_packing_lengths_and_bundle_size(self):
        rng = np.random.default_rng(31415)
        cases = (
            ("ars", 16, 0, 8),  # r2=4 -> 8-bit lanes
            ("ltz", 32, 0, 8),  # r2=6 -> 8-bit lanes
            ("ltz", 48, 0, 4),  # r2=15 -> 16-bit lanes
            ("ltz", 64, 0, 4),  # r2=16 -> 16-bit lanes
            ("ltz", 64, 5, 1),  # r2=35, rho_words=1 -> 64-bit lanes
            ("ltz", 64, 3, 1),  # r2=69, rho_words=2 -> 64-bit lanes
        )
        for kind, nbits, cb, exp_lanes in cases:
            lay = sum_kernels.resolve_sum_layout(nbits, cb, kind=kind)
            self.assertEqual(lay.rho_lanes, exp_lanes)
            for n in (0, 1, 3, 4, 5, 15, 16, 17, 65):
                pn = sum_kernels.rho_packed_len(lay, n)
                exp_pn = (
                    (n + lay.rho_lanes - 1) // lay.rho_lanes if n > 0 else 0
                )
                self.assertEqual(pn, exp_pn)
                raw = rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(2, lay.rho_words, pn),
                    dtype=np.int64,
                )
                unp_np = sum_kernels.unpack_rho_np(raw, lay, n=n)
                unp_jx = sum_kernels.unpack_rho_jax(jnp.asarray(raw), lay, n=n)
                self.assertEqual(unp_np.shape, (2, len(lay.l_ks), n))
                np.testing.assert_array_equal(np.asarray(unp_jx), unp_np)
                repacked = sum_kernels.pack_rho_jax(unp_jx, lay)
                self.assertEqual(repacked.shape, (2, lay.rho_words, pn))
                np.testing.assert_array_equal(
                    np.asarray(sum_kernels.unpack_rho_jax(repacked, lay, n=n)),
                    unp_np,
                )
                with mock.patch("jax.default_backend", return_value="tpu"):
                    unp_tpu = sum_kernels.unpack_rho_jax(
                        jnp.asarray(raw), lay, n=n
                    )
                    repacked_tpu = sum_kernels.pack_rho_jax(unp_tpu, lay)
                np.testing.assert_array_equal(np.asarray(unp_tpu), unp_np)
                np.testing.assert_array_equal(
                    np.asarray(repacked_tpu), np.asarray(repacked)
                )

        # Verify dealer_material_parts_from_slots matches dealer_material_parts.
        lay48 = sum_kernels.resolve_sum_layout(48, 0, kind="ltz")
        r_d = jnp.asarray(
            rng.integers(-(1 << 62), 1 << 62, size=(19,), dtype=np.int64)
        )
        pn19 = sum_kernels.rho_packed_len(lay48, 19)
        rho_d = jnp.asarray(
            rng.integers(
                -(1 << 62),
                1 << 62,
                size=(1, lay48.rho_words, pn19),
                dtype=np.int64,
            )
        )
        p0_ref, ar_ref = sum_kernels.dealer_material_parts(
            r_d, rho_d, lay48, "cmp"
        )
        p0_sl, ar_sl = sum_kernels.dealer_material_parts_from_slots(
            r_d, sum_kernels.unpack_rho_jax(rho_d, lay48, n=19), lay48, "cmp"
        )
        np.testing.assert_array_equal(np.asarray(p0_sl), np.asarray(p0_ref))
        np.testing.assert_array_equal(np.asarray(ar_sl), np.asarray(ar_ref))

        # Verify bundle rho payload shrinks by 4x-16x and replays cleanly.
        for n_elem in (17, 64):
            res = _run_step(_party_rho_bundle_record, n_elem)
            lay_ltz = sum_kernels.resolve_sum_layout(48, 0, kind="ltz")
            lay_gate = sum_kernels.resolve_sum_layout(
                30, 0, kind="ltz", mode="ltz_abs_lt"
            )
            lay_ars = sum_kernels.resolve_sum_layout(16, 0, kind="ars")
            self.assertEqual(
                res["rho_nbytes"][("ltz", 48, 0, "cmp")],
                sum_kernels.rho_packed_len(lay_ltz, n_elem) * 8,
            )
            self.assertEqual(
                res["rho_nbytes"][("ars", 16, 0, "ars")],
                sum_kernels.rho_packed_len(lay_ars, n_elem) * 8,
            )
            self.assertEqual(
                res["rho_nbytes"][("ltz", 30, 0, "ltz_abs_lt")],
                3 * sum_kernels.rho_packed_len(lay_gate, n_elem) * 8,
            )
            x_ref = np.linspace(-4.0, 4.0, n_elem)
            np.testing.assert_array_equal(res["ltz"], (x_ref < 0).astype(float))
            np.testing.assert_array_equal(
                res["g_ltz"], (x_ref < 0).astype(float)
            )
            np.testing.assert_array_equal(
                res["g_abs"], (np.abs(x_ref) < 2.0).astype(float)
            )

    def test_step_ars_sum_batch_same_and_mixed_cost_parity(self):
        from prix.protocols import _trunc_pr_batch

        for shifts in ((16, 16), (12, 16, 20)):
            on_got, on_stats = _run_crypten(
                _party_step_ars_batch_cost,
                shifts,
                world_size=2,
                overrides={"encoder.truncation": "step_ars_sum"},
            )
            sim_got, sim_stats = _run_crypten(
                _party_step_ars_batch_cost,
                shifts,
                world_size=2,
                overrides={
                    "encoder.truncation": "step_ars_sum",
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            )
            self.assertEqual(on_stats, sim_stats)
            self.assertEqual(on_stats[0], 2)
            for idx, m in enumerate(shifts):
                vals = _ars_test_ints(m)
                off = 1 << (m - 1)
                np.testing.assert_array_equal(on_got[idx], (vals + off) >> m)
                np.testing.assert_array_equal(sim_got[idx], (vals + off) >> m)

            est = cost_model.estimate_cost(
                lambda sh=shifts: _trunc_pr_batch(
                    [
                        (
                            cost_model.meta_array(
                                _ars_test_ints(m).shape, precision=0
                            ),
                            m,
                        )
                        for m in sh
                    ],
                    ring_bits=62,
                ),
                mode="crypten",
                overrides={"encoder.truncation": "step_ars_sum"},
            )
            self.assertEqual(est.rounds, 2)
            self.assertEqual(est.online_bytes, on_stats[1])

    def test_stage3_mode_aware_block_bitwidths_and_parity(self):
        rng = np.random.default_rng(3030)
        kind_modes = (
            ("ltz", "cmp"),
            ("ltz", "relu"),
            ("ltz", "ltz_abs_lt"),
            ("ltz", "ltz_abs_lt_neg"),
            ("ltz", "multi_4"),
            ("ars", "ars"),
            ("eqz", "cmp"),
        )
        for nb in (14, 16, 30, 32, 48, 64):
            for kind, mode in kind_modes:
                lay = sum_kernels.resolve_sum_layout(
                    nb, 0, kind=kind, mode=mode
                )
                self.assertEqual(len(lay.chunk_ls), len(lay.chunks))
                self.assertEqual(len(lay.block_ls), lay.n_blocks)
                self.assertEqual(len(lay.block_plane_offsets), lay.n_blocks)
                self.assertEqual(lay.cdf_words, sum(lay.block_ls))
                self.assertEqual(
                    sum(bc for _, _, bc, _ in lay.width_groups),
                    lay.n_blocks,
                )
                n_pts = 17
                a_np = np.zeros((lay.cdf_words, n_pts), dtype=np.uint64)
                b_np = np.zeros((lay.cdf_words, n_pts), dtype=np.uint64)
                for lb, p0 in zip(
                    lay.block_ls, lay.block_plane_offsets, strict=True
                ):
                    a_np[p0 : p0 + lb] = rng.integers(
                        0, 1 << 63, size=(lb, n_pts), dtype=np.uint64
                    )
                    b_np[p0 : p0 + lb] = rng.integers(
                        0, 1 << 63, size=(lb, n_pts), dtype=np.uint64
                    )
                sub_np = sum_kernels.sub_blocks_mod2l_np(a_np, b_np, lay)
                add_np = sum_kernels.add_blocks_mod2l_np(sub_np, b_np, lay)
                np.testing.assert_array_equal(add_np, a_np)
                sub_jx = sum_kernels.sub_blocks_mod2l_jax(
                    jnp.asarray(a_np), jnp.asarray(b_np), lay
                )
                add_jx = sum_kernels.add_blocks_mod2l_jax(
                    sub_jx, jnp.asarray(b_np), lay
                )
                np.testing.assert_array_equal(np.asarray(sub_jx), sub_np)
                np.testing.assert_array_equal(np.asarray(add_jx), a_np)

        # Explicitly verify ltz 64 cmp uses the lk=5 mux tree and passes 2PC/3PC
        # online + simulated, plus offline and file replay.
        lay64 = sum_kernels.resolve_sum_layout(64, 0, kind="ltz", mode="cmp")
        self.assertEqual(lay64.l_max, 5)
        self.assertIn(5, lay64.l_ks)

        ov64 = {
            "mpc.cmp": "step_sum",
            "mpc.cmp_bits": 64,
            "encoder.truncation": "step_ars_sum",
        }
        vals = np.asarray(
            [
                -100.5,
                -4.001,
                -4.0,
                -3.999,
                -0.5,
                0.0,
                0.5,
                3.999,
                4.0,
                100.5,
            ],
            dtype=np.float64,
        )
        for ws in (2, 3):
            for extra in (
                {},
                {"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
            ):
                res = _run_step(
                    _party_stage3_all_modes,
                    world_size=ws,
                    overrides={**ov64, **extra},
                )
                np.testing.assert_allclose(
                    res["ltz64"], (vals < 0).astype(float), atol=1e-4
                )
                np.testing.assert_allclose(
                    res["eqz48"], (vals == 0).astype(float), atol=1e-4
                )
                np.testing.assert_allclose(
                    res["relu64"], np.maximum(vals, 0.0), atol=1e-3
                )
                ars_exp = (
                    (np.round(vals * 65536).astype(np.int64) + (1 << 15)) >> 16
                ) / 65536.0
                np.testing.assert_allclose(res["ars16"], ars_exp, atol=1e-7)
                np.testing.assert_allclose(
                    res["g_ltz"], (vals < 0).astype(float), atol=1e-4
                )
                np.testing.assert_allclose(
                    res["g_abs"], (np.abs(vals) < 4.0).astype(float), atol=1e-4
                )
                np.testing.assert_allclose(
                    res["gn_ltz"], res["g_ltz"], atol=1e-4
                )
                np.testing.assert_allclose(
                    res["gn_abs"], res["g_abs"], atol=1e-4
                )
                np.testing.assert_allclose(
                    res["gn_neg"], np.minimum(vals, 0.0), atol=1e-3
                )
                thrs = np.asarray([-4.0, -0.25, 0.25, 4.0], dtype=np.float64)
                exp_multi = np.stack(
                    [(vals < t).astype(float) for t in thrs], axis=0
                )
                np.testing.assert_allclose(res["multi"], exp_multi, atol=1e-4)

        on64 = _run_step(_party_stage3_ltz64_live, world_size=2, overrides=ov64)
        with tempfile.TemporaryDirectory() as tmp:
            import prix.dealer as dealer

            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger")
            try:
                cfg.set_mode("step")
                with cfg.temp_override(ov64):
                    tr = dealer.trace(_trace_stage3_ltz64, world_size=2)
                cfg.set_mode("step")
                with cfg.temp_override({**ov64, "mpc.dealer": "offline"}):
                    off64 = prix.run(
                        _party_stage3_ltz64_live,
                        "offline",
                        world_size=2,
                        dealer=dealer.Job(tr, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)

            cfg.set_mode("step")
            with cfg.temp_override(ov64):
                tr_f = bundle_gen.trace(_trace_stage3_ltz64, world_size=2)
                setup_f, bundles_f = bundle_gen.generate(tr_f, n=1)
                bundle_gen.write_bundles(setup_f, bundles_f, tmp)
            files64 = _run_step(
                _party_stage3_ltz64_files,
                tmp,
                overrides={**ov64, "mpc.dealer": "files"},
            )
        np.testing.assert_array_equal(off64, on64)
        np.testing.assert_array_equal(files64, on64)

    def test_stage4_round1_packed_c_parity_and_comm_bytes(self):
        runs = [
            (2, {"mpc.cmp": "step_sum"}, "shm"),
            (2, {"mpc.cmp": "step_sum"}, "tcp"),
            (3, {"mpc.cmp": "step_sum"}, None),
        ]
        for ws, ov, transport in runs:
            cfg.set_mode("step")
            eff = {"communicator.verbose": True, **ov}
            with cfg.temp_override(eff):
                res = prix.run(
                    _party_stage4_round1_widths,
                    world_size=ws,
                    transport=transport,
                )
            raw = res["large"]["raw"]
            raw_large = res["large"]["raw_large"]
            n = len(raw)
            for nb in (8, 16, 30, 32, 48, 64):
                ltz_got, ltz_bytes = res[f"ltz_{nb}"]
                gl_got, ga_got, gate_bytes = res[f"gate_{nb}"]
                np.testing.assert_array_equal(
                    ltz_got, (raw < 0).astype(np.int64)
                )
                np.testing.assert_array_equal(
                    gl_got, (raw < 0).astype(np.int64)
                )
                np.testing.assert_array_equal(
                    ga_got, (np.abs(raw) < 4).astype(np.int64)
                )
                if ws == 2:
                    est_ltz = cost_model.estimate_cost(
                        lambda nb=nb, n=n: prix.step.step_cmp(
                            cost_model.meta_array((n,), precision=0),
                            "ltz",
                            nbits=nb,
                            sum_mode=True,
                        ),
                        mode="step",
                        overrides=ov,
                    )
                    self.assertEqual(ltz_bytes, est_ltz.online_bytes)
                    est_gate = cost_model.estimate_cost(
                        lambda nb=nb, n=n: prix.step.step_ltz_and_abs_lt(
                            cost_model.meta_array((n,), precision=0),
                            4.0,
                            return_neg_part=False,
                            nbits=nb,
                            sum_mode=True,
                        ),
                        mode="step",
                        overrides=ov,
                    )
                    self.assertEqual(gate_bytes, est_gate.online_bytes)

            rel_got, rel_bytes = res["large"]["relu"]
            np.testing.assert_array_equal(
                res["large"]["ltz48"], (raw_large < 0).astype(np.int64)
            )
            ars_got, ars_bytes = res["large"]["ars"]
            gnl, gna, gnn, gneg_bytes = res["large"]["gneg"]
            np.testing.assert_array_equal(rel_got, np.maximum(raw_large, 0))
            np.testing.assert_array_equal(
                ars_got, (raw_large + (1 << 15)) >> 16
            )
            np.testing.assert_array_equal(gnl, (raw_large < 0).astype(np.int64))
            np.testing.assert_array_equal(
                gna, (np.abs(raw_large) < (4 << 16)).astype(np.int64)
            )
            np.testing.assert_array_equal(gnn, np.minimum(raw_large, 0))
            np.testing.assert_array_equal(
                res["large"]["ls_lt"],
                np.stack(
                    [(raw < -8).astype(np.int64), (raw < 8).astype(np.int64)],
                    axis=0,
                ),
            )
            if ws == 2:
                est_rel = cost_model.estimate_cost(
                    lambda n=n: cost_model.meta_array(
                        (n,), precision=16
                    ).relu(),
                    mode="step",
                    overrides=ov,
                )
                est_ars = cost_model.estimate_cost(
                    lambda n=n: cost_model.meta_array(
                        (n,), precision=16
                    ).trunc_pr(62, 16),
                    mode="step",
                    overrides=ov,
                )
                est_gneg = cost_model.estimate_cost(
                    lambda n=n: prix.step.step_ltz_and_abs_lt(
                        cost_model.meta_array((n,), precision=16),
                        4.0,
                        return_neg_part=True,
                        nbits=48,
                        sum_mode=True,
                    ),
                    mode="step",
                    overrides=ov,
                )
                self.assertEqual(rel_bytes, est_rel.online_bytes)
                self.assertEqual(ars_bytes, est_ars.online_bytes)
                self.assertEqual(gneg_bytes, est_gneg.online_bytes)

    def test_gpu_u64_bitcast_and_wire_chunk_alignment(self):
        import sys

        from prix.communicator import bits

        with mock.patch("jax.default_backend", return_value="cpu"):
            self.assertEqual(sum_kernels._sum_word_bits(), 64)
            self.assertEqual(
                sum_kernels._bitcast_lanes_supported(),
                sys.byteorder == "little",
            )
            self.assertEqual(
                bits._bitcast_bytes_supported(), sys.byteorder == "little"
            )
        with mock.patch("jax.default_backend", return_value="gpu"):
            self.assertEqual(sum_kernels._sum_word_bits(), 64)
            self.assertEqual(
                sum_kernels._bitcast_lanes_supported(),
                sys.byteorder == "little",
            )
            self.assertEqual(
                bits._bitcast_bytes_supported(), sys.byteorder == "little"
            )
        with mock.patch("jax.default_backend", return_value="tpu"):
            self.assertEqual(sum_kernels._sum_word_bits(), 32)
            self.assertFalse(sum_kernels._bitcast_lanes_supported())
            self.assertFalse(bits._bitcast_bytes_supported())

        # Verify non-64-aligned chunk_size still produces bit-identical wire
        # output in single and multi-threshold Pi^sum wire packers.
        rng = np.random.default_rng(707)
        n = 155
        c = jnp.asarray(
            rng.integers(-(1 << 46), 1 << 46, size=(n,), dtype=np.int64)
        )
        for kind, nb, mode in (
            ("ltz", 48, "cmp"),
            ("ars", 16, "ars"),
            ("ltz", 29, "multi_2"),
        ):
            lay = sum_kernels.resolve_sum_layout(nb, 0, kind=kind, mode=mode)
            k_m, _ = sum_kernels.mode_k_and_neg(mode)
            blk = jnp.asarray(
                rng.integers(
                    -(1 << 60),
                    1 << 60,
                    size=(sum_kernels.block_width(lay, mode), n),
                    dtype=np.int64,
                )
            )
            rho = jnp.asarray(
                rng.integers(
                    -(1 << 60),
                    1 << 60,
                    size=(
                        k_m,
                        lay.rho_words,
                        sum_kernels.rho_packed_len(lay, n),
                    ),
                    dtype=np.int64,
                )
            )
            if mode == "multi_2":
                offs = jnp.asarray([-4 << 16, 4 << 16], dtype=jnp.int64)
                ref = sum_kernels._sum_multi_masked_sums_wire_jit(
                    c, offs, blk, rho, lay, True, 0
                )
                got = sum_kernels._sum_multi_masked_sums_wire_jit(
                    c, offs, blk, rho, lay, True, 70
                )
            else:
                ref = sum_kernels._sum_masked_sums_wire_jit(
                    c, blk, rho, lay, True, 0
                )
                got = sum_kernels._sum_masked_sums_wire_jit(
                    c, blk, rho, lay, True, 70
                )
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def _party_reveal_mod_size():
    from prix import protocols

    c = comm.get()
    rng = np.random.default_rng(101)
    x_np = rng.integers(0, 1000, size=(32,), dtype=np.int64)
    a = prix.array(x_np, precision=0, src=0)
    results = {}
    for sz in (1, 16, 256, 512, 65536, 1 << 20):
        z = a.clone()
        z.precision = 0
        c.reset_communication_stats()
        rev = protocols._reveal_mod_size(z, sz)
        rds, nbytes = int(c.comm_rounds), int(c.comm_bytes)
        got = np.asarray(rev, dtype=np.int64) & (sz - 1)
        results[sz] = (got, x_np & (sz - 1), rds, nbytes)
    return results


def _party_shared_mask_square_mul(
    w_src: int = 0, replay_mode: str = "live", bundle_dir=None
):
    from prix import nn
    from prix import protocols
    import prix.dealer as dealer

    c = comm.get()
    rng = np.random.default_rng(202)
    x_np = rng.uniform(-3.0, 3.0, size=(4, 16)).astype(np.float32)
    w_np = rng.uniform(-2.0, 2.0, size=(16,)).astype(np.float32)

    def _run_ops(ln, x, w_priv):
        # Warm up one-time masked-weight delta opening before counting rounds.
        protocols._square_and_mul_untruncated(x, ln.weight)
        c.reset_communication_stats()
        sq_m, xw_m = protocols._square_and_mul_untruncated(x, ln.weight)
        m_stats = (int(c.comm_rounds), int(c.comm_bytes))

        c.reset_communication_stats()
        sq_u, xw_u = protocols._square_and_mul_untruncated(x, w_priv)
        u_stats = (int(c.comm_rounds), int(c.comm_bytes))
        return sq_m, xw_m, m_stats, sq_u, xw_u, u_stats

    x = prix.array(x_np, src=0)
    w_priv = prix.array(w_np, src=0)
    ln = nn.LayerNorm(16)
    ln.weight = w_np.astype(np.float32)
    ln.make_private(src=w_src)

    if replay_mode == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            sq_m, xw_m, m_stats, sq_u, xw_u, u_stats = _run_ops(ln, x, w_priv)
    elif replay_mode == "files":
        r = c.get_rank()
        setup = bundle_gen.load(f"{bundle_dir}/setup_party{r}.prixpre")
        dealer.bind_setup(setup)
        pre = bundle_gen.prepare(
            bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
        )
        with bundle_replay.replay(pre):
            sq_m, xw_m, m_stats, sq_u, xw_u, u_stats = _run_ops(ln, x, w_priv)
    else:
        sq_m, xw_m, m_stats, sq_u, xw_u, u_stats = _run_ops(ln, x, w_priv)

    # Compare decoded values (at precision 2f).
    sq_m.precision = 2 * x.precision
    xw_m.precision = 2 * x.precision
    sq_u.precision = 2 * x.precision
    xw_u.precision = 2 * x.precision
    return {
        "x": x_np,
        "w": w_np,
        "sq_m": np.asarray(sq_m.reconstruct()),
        "xw_m": np.asarray(xw_m.reconstruct()),
        "m_stats": m_stats,
        "sq_u": np.asarray(sq_u.reconstruct()),
        "xw_u": np.asarray(xw_u.reconstruct()),
        "u_stats": u_stats,
    }


def _trace_shared_mask_square_mul():
    from prix import nn
    from prix import protocols

    ln = nn.LayerNorm(16)
    ln.weight = np.ones((16,), dtype=np.float32)
    ln.make_private(src=0)
    x = prix.array(np.zeros((4, 16), dtype=np.float32), src=0)
    w_priv = prix.array(np.zeros((16,), dtype=np.float32), src=0)
    protocols._square_and_mul_untruncated(x, ln.weight)
    protocols._square_and_mul_untruncated(x, ln.weight)
    protocols._square_and_mul_untruncated(x, w_priv)


def _party_stage1_nonlinearities():
    c = comm.get()
    rng = np.random.default_rng(303)
    x_act_np = np.concatenate(
        [
            np.asarray([-20.0, -9.0, -4.0, -1.5, 0.0, 1.5, 4.0, 9.0, 20.0]),
            rng.uniform(-6.0, 6.0, size=(23,)),
        ]
    ).astype(np.float32)
    x_neg_np = np.concatenate(
        [
            np.asarray([-80.0, -12.0, -3.5, -0.5, 0.0]),
            rng.uniform(-10.0, 0.0, size=(27,)),
        ]
    ).astype(np.float32)
    x_rec_np = np.asarray(
        [0.01, 0.05, 0.25, 0.75, 1.0, 2.5, 12.0, 60.0], dtype=np.float32
    )
    x_isq_np = np.asarray(
        [0.005, 0.05, 0.25, 1.0, 8.0, 120.0, 2000.0, 16000.0], dtype=np.float32
    )

    x_act = prix.array(x_act_np, src=0)
    x_neg = prix.array(x_neg_np, src=0)
    x_rec = prix.array(x_rec_np, src=0)
    x_isq = prix.array(x_isq_np, src=0)

    out = {
        "x_act": x_act_np,
        "x_neg": x_neg_np,
        "x_rec": x_rec_np,
        "x_isq": x_isq_np,
        "rounds": {},
        "bytes": {},
    }
    for name, fn in (
        ("sigmoid", lambda: x_act.sigmoid()),
        ("tanh", lambda: x_act.tanh()),
        ("erf", lambda: x_act.erf()),
        ("gelu", lambda: x_act.gelu()),
        ("silu", lambda: x_act.silu()),
        ("exp", lambda: x_neg.exp()),
        ("reciprocal", lambda: x_rec.reciprocal()),
        ("inv_sqrt", lambda: x_isq.inv_sqrt()),
    ):
        c.reset_communication_stats()
        y = fn()
        out["rounds"][name] = int(c.comm_rounds)
        out["bytes"][name] = int(c.comm_bytes)
        out[name] = np.asarray(y.reconstruct())
    return out


def _party_stage1_softmax_matmul():
    c = comm.get()
    rng = np.random.default_rng(404)
    s_np = rng.uniform(-3.0, 3.0, size=(1, 2, 128, 128)).astype(np.float32)
    v_np = rng.uniform(-1.5, 1.5, size=(1, 2, 128, 16)).astype(np.float32)
    s = prix.array(s_np, src=0)
    v = prix.array(v_np, src=0)

    c.reset_communication_stats()
    fused = prix.approximations.softmax_matmul(s, v)
    fused_stats = (int(c.comm_rounds), int(c.comm_bytes))

    c.reset_communication_stats()
    s.softmax(dim=-1).matmul(v)
    plain_stats = (int(c.comm_rounds), int(c.comm_bytes))

    # Causal mask and zero-row mask edge case, plus small L=4 single-window.
    sm_np = rng.uniform(-2.0, 2.0, size=(1, 2, 16, 16)).astype(np.float32)
    vm_np = rng.uniform(-1.0, 1.0, size=(1, 2, 16, 8)).astype(np.float32)
    sm = prix.array(sm_np, src=0)
    vm = prix.array(vm_np, src=0)
    causal = jnp.tril(jnp.ones((16, 16), dtype=bool))
    c.reset_communication_stats()
    masked_out = prix.approximations.softmax_matmul(sm, vm, mask=causal)
    masked_stats = (int(c.comm_rounds), int(c.comm_bytes))

    # Padding mask with row 0 completely False -> 0 output, row_sum + 1 guard.
    pad_mask = np.ones((16, 16), dtype=bool)
    pad_mask[0, :] = False
    all_false_row_out = prix.approximations.softmax_matmul(
        sm, vm, mask=jnp.asarray(pad_mask)
    )

    s4_np = rng.uniform(-2.0, 2.0, size=(2, 4, 4)).astype(np.float32)
    v4_np = rng.uniform(-1.0, 1.0, size=(2, 4, 8)).astype(np.float32)
    out4 = prix.approximations.softmax_matmul(
        prix.array(s4_np, src=0), prix.array(v4_np, src=0)
    )

    return {
        "s": s_np,
        "v": v_np,
        "fused": np.asarray(fused.reconstruct()),
        "fused_stats": fused_stats,
        "plain_stats": plain_stats,
        "sm": sm_np,
        "vm": vm_np,
        "causal": np.asarray(causal),
        "masked_out": np.asarray(masked_out.reconstruct()),
        "masked_stats": masked_stats,
        "pad_mask": pad_mask,
        "pad_out": np.asarray(all_false_row_out.reconstruct()),
        "s4": s4_np,
        "v4": v4_np,
        "out4": np.asarray(out4.reconstruct()),
    }


def _party_stage1_linear_residual_layernorm(dims=(768, 64, 12)):
    from prix import nn

    c = comm.get()
    rng = np.random.default_rng(505)
    res = {}
    for d in dims:
        x_np = rng.uniform(-1.0, 1.0, size=(2, d)).astype(np.float32)
        r_np = rng.uniform(-1.0, 1.0, size=(2, d)).astype(np.float32)
        lin = nn.Linear(d, d)
        ln = nn.LayerNorm(d)
        lin.make_private(src=0)
        ln.make_private(src=0)

        x = prix.array(x_np, src=0)
        r = prix.array(r_np, src=0)
        # Warm up one-time masked-weight delta openings before counting rounds.
        _ = nn.linear_residual_layernorm(lin, x[:1], r[:1], ln)
        c.reset_communication_stats()
        out_fused = nn.linear_residual_layernorm(lin, x, r, ln)
        fused_stats = (int(c.comm_rounds), int(c.comm_bytes))

        c.reset_communication_stats()
        out_plain = ln(lin(x) + r)
        plain_stats = (int(c.comm_rounds), int(c.comm_bytes))

        w_np = np.asarray(lin.weight.reconstruct())
        b_np = np.asarray(lin.bias.reconstruct())
        ln_w = np.asarray(ln.weight.reconstruct())
        ln_b = np.asarray(ln.bias.reconstruct())
        y_ref = x_np @ w_np.T + b_np + r_np
        mu = y_ref.mean(axis=-1, keepdims=True)
        var = y_ref.var(axis=-1, keepdims=True)
        ref = (y_ref - mu) / np.sqrt(var + ln.eps) * ln_w + ln_b

        res[d] = {
            "fused": np.asarray(out_fused.reconstruct()),
            "plain": np.asarray(out_plain.reconstruct()),
            "ref": ref,
            "fused_stats": fused_stats,
            "plain_stats": plain_stats,
        }

    # Fallbacks: plaintext Linear weights + prescale_bits=2 + autograd.
    lin_pt = nn.Linear(16, 16)
    ln_ps = nn.LayerNorm(16, prescale_bits=2)
    ln_ps.make_private(src=0)
    xp = prix.array(
        rng.uniform(-1.0, 1.0, size=(2, 16)).astype(np.float32), src=0
    )
    rp = prix.array(
        rng.uniform(-1.0, 1.0, size=(2, 16)).astype(np.float32), src=0
    )
    pt_fused = nn.linear_residual_layernorm(lin_pt, xp, rp, ln_ps)
    pt_plain = ln_ps(lin_pt(xp) + rp)

    with prix.enable_grad():
        xg = prix.array(
            rng.uniform(-1.0, 1.0, size=(2, 16)).astype(np.float32),
            src=0,
            requires_grad=True,
        )
        rg = prix.array(
            rng.uniform(-1.0, 1.0, size=(2, 16)).astype(np.float32), src=0
        )
        lin_g = nn.Linear(16, 16)
        ln_g = nn.LayerNorm(16)
        lin_g.make_private(src=0)
        ln_g.make_private(src=0)
        yg = nn.linear_residual_layernorm(lin_g, xg, rg, ln_g)
        yg.sum().backward()
        grad_norm = float(np.linalg.norm(np.asarray(xg.grad.reconstruct())))

    res["pt_fused"] = np.asarray(pt_fused.reconstruct())
    res["pt_plain"] = np.asarray(pt_plain.reconstruct())
    res["grad_norm"] = grad_norm
    return res


class TestStage1StepOptimizations(unittest.TestCase):
    """Regression tests for Stage 1 Step & Step-Prob optimizations."""

    def test_reveal_mod_size_packing_and_symbolic_parity(self):
        for ws in (2, 3):
            res = _run_step(_party_reveal_mod_size, world_size=ws)
            expected_bpw = {1: 0, 16: 1, 256: 1, 512: 2, 65536: 2, 1 << 20: 4}
            for sz, (got, ref, rds, nbytes) in res.items():
                np.testing.assert_array_equal(
                    got, ref, err_msg=f"ws={ws} S={sz}"
                )
                self.assertEqual(rds, 0 if sz == 1 else 1)
                self.assertEqual(
                    nbytes,
                    (ws - 1) * 32 * expected_bpw[sz],
                    msg=f"ws={ws} S={sz}",
                )
        # Symbolic byte parity against live 2PC LUT opening.
        est_lut = cost_model.estimate_cost(
            lambda: prix.approximations.sigmoid(
                cost_model.meta_array((32,), precision=16)
            ),
            mode="step",
        )
        live = _run_step(_party_stage1_nonlinearities, world_size=2)
        self.assertEqual(est_lut.rounds, live["rounds"]["sigmoid"])
        self.assertEqual(est_lut.online_bytes, live["bytes"]["sigmoid"])

    def test_shared_mask_square_and_mul_across_dealers_and_parties(self):
        for ws in (2, 3):
            for w_src in (0, 1):
                r = _run_step(
                    _party_shared_mask_square_mul, w_src, world_size=ws
                )
                np.testing.assert_allclose(
                    r["sq_m"], r["x"] * r["x"], atol=1e-3
                )
                np.testing.assert_allclose(
                    r["xw_m"], r["x"] * r["w"], atol=1e-3
                )
                np.testing.assert_allclose(
                    r["sq_u"], r["x"] * r["x"], atol=1e-3
                )
                np.testing.assert_allclose(
                    r["xw_u"], r["x"] * r["w"], atol=1e-3
                )
                self.assertEqual(r["m_stats"][0], 1)
                self.assertEqual(r["u_stats"][0], 1)
                # 64 + 64 elements masked (shared mask -> 64*8 B),
                # 64 + 16 unmasked (shared mask -> 80*8 B) per peer.
                self.assertEqual(r["m_stats"][1], 64 * 8 * (ws - 1))
                self.assertEqual(r["u_stats"][1], 80 * 8 * (ws - 1))

        # Symbolic == live + simulated + offline + files parity.
        from prix import protocols

        est = cost_model.estimate_cost(
            lambda: protocols._square_and_mul_untruncated(
                cost_model.meta_array((4, 16), precision=16),
                cost_model.meta_array((16,), precision=16),
            ),
            mode="step",
        )
        r_on = _run_step(_party_shared_mask_square_mul, 0, world_size=2)
        r_sim = _run_step(
            _party_shared_mask_square_mul,
            0,
            world_size=2,
            overrides={"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        )
        self.assertEqual(r_sim["u_stats"], r_on["u_stats"])
        self.assertEqual(r_sim["m_stats"], r_on["m_stats"])
        self.assertEqual(est.rounds, r_on["u_stats"][0])
        self.assertEqual(est.online_bytes, r_on["u_stats"][1])

        import prix.dealer as dealer

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger")
            try:
                cfg.set_mode("step")
                tr = dealer.trace(_trace_shared_mask_square_mul, world_size=2)
                cfg.set_mode("step")
                with cfg.temp_override(
                    {"communicator.verbose": True, "mpc.dealer": "offline"}
                ):
                    r_off = prix.run(
                        _party_shared_mask_square_mul,
                        0,
                        "offline",
                        None,
                        world_size=2,
                        dealer=dealer.Job(tr, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)
        self.assertEqual(r_off["m_stats"], r_on["m_stats"])
        self.assertEqual(r_off["u_stats"], r_on["u_stats"])
        for k in ("sq_m", "xw_m", "sq_u", "xw_u"):
            np.testing.assert_allclose(r_off[k], r_on[k], atol=1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            cfg.set_mode("step")
            tr_b = bundle_gen.trace(_trace_shared_mask_square_mul, world_size=2)
            setup, bundles = bundle_gen.generate(tr_b, n=1)
            bundle_gen.write_bundles(setup, bundles, tmp)
            r_files = _run_step(
                _party_shared_mask_square_mul,
                0,
                "files",
                tmp,
                world_size=2,
                overrides={"mpc.dealer": "files"},
            )
        self.assertEqual(r_files["m_stats"], r_on["m_stats"])
        self.assertEqual(r_files["u_stats"], r_on["u_stats"])
        for k in ("sq_m", "xw_m", "sq_u", "xw_u"):
            np.testing.assert_allclose(r_files[k], r_on[k], atol=1e-6)

    def test_step_nonlinearities_narrow_and_two_sided_gate(self):
        for ov, expected_rds in (
            ({}, {"sigmoid": 3, "tanh": 3, "erf": 3, "gelu": 3, "silu": 3}),
            (
                {"encoder.truncation": "prob"},
                {"sigmoid": 2, "tanh": 2, "erf": 2, "gelu": 2, "silu": 2},
            ),
            (
                {"encoder.truncation": "prob", "encoder.lut_indexing": "prob"},
                {"sigmoid": 4, "tanh": 4, "erf": 4, "gelu": 4, "silu": 4},
            ),
        ):
            r = _run_step(
                _party_stage1_nonlinearities, world_size=2, overrides=ov
            )
            for name, rds in expected_rds.items():
                self.assertEqual(r["rounds"][name], rds, f"{ov}/{name}")
            x = r["x_act"]
            np.testing.assert_allclose(
                r["sigmoid"], 1.0 / (1.0 + np.exp(-x)), atol=1e-2
            )
            np.testing.assert_allclose(r["tanh"], np.tanh(x), atol=1e-2)
            np.testing.assert_allclose(
                r["erf"], np.vectorize(math.erf)(x), atol=1e-2
            )
            np.testing.assert_allclose(r["exp"], np.exp(r["x_neg"]), atol=1e-2)
            np.testing.assert_allclose(
                r["reciprocal"],
                1.0 / r["x_rec"],
                rtol=2e-2,
                atol=1e-3,
            )
            np.testing.assert_allclose(
                r["inv_sqrt"],
                1.0 / np.sqrt(r["x_isq"]),
                rtol=1e-2,
                atol=5e-3,
            )

            # Live == symbolic parity on every Stage 1 nonlinearity.
            sym_checks = (
                (
                    "sigmoid",
                    lambda: prix.approximations.sigmoid(
                        cost_model.meta_array((32,), precision=16)
                    ),
                ),
                (
                    "tanh",
                    lambda: prix.approximations.tanh(
                        cost_model.meta_array((32,), precision=16)
                    ),
                ),
                (
                    "erf",
                    lambda: prix.approximations.erf(
                        cost_model.meta_array((32,), precision=16)
                    ),
                ),
                (
                    "exp",
                    lambda: prix.approximations.exp(
                        cost_model.meta_array((32,), precision=16)
                    ),
                ),
                (
                    "reciprocal",
                    lambda: prix.approximations.reciprocal(
                        cost_model.meta_array((8,), precision=16)
                    ),
                ),
                (
                    "inv_sqrt",
                    lambda: prix.approximations.inv_sqrt(
                        cost_model.meta_array((8,), precision=16)
                    ),
                ),
            )
            for name, fn in sym_checks:
                est = cost_model.estimate_cost(fn, mode="step", overrides=ov)
                self.assertEqual(est.rounds, r["rounds"][name], f"sym r/{name}")
                self.assertEqual(
                    est.online_bytes, r["bytes"][name], f"sym b/{name}"
                )

        # 3PC two-sided sigmoid/tanh/erf & negative-j inv_sqrt sweep.
        r3 = _run_step(_party_stage1_nonlinearities, world_size=3)
        self.assertEqual(r3["rounds"]["sigmoid"], 3)
        np.testing.assert_allclose(
            r3["sigmoid"], 1.0 / (1.0 + np.exp(-r3["x_act"])), atol=1e-2
        )
        # step+2-style: bior_size_bits=10 -> truncation=22 < e=24 (j_k < 0).
        r_neg_j = _run_step(
            _party_stage1_nonlinearities,
            world_size=2,
            overrides={"functions.inv_sqrt.bior_size_bits": 10},
        )
        np.testing.assert_allclose(
            r_neg_j["inv_sqrt"],
            1.0 / np.sqrt(r_neg_j["x_isq"]),
            rtol=1e-2,
            atol=5e-3,
        )

    def test_softmax_matmul_and_linear_residual_layernorm(self):
        for ov, sm_save, ln_save in (
            ({}, 5, 2),
            ({"encoder.truncation": "prob"}, 3, 1),
            (
                {"encoder.truncation": "prob", "encoder.lut_indexing": "prob"},
                2,
                1,
            ),
        ):
            r_sm = _run_step(
                _party_stage1_softmax_matmul, world_size=2, overrides=ov
            )
            self.assertEqual(
                r_sm["fused_stats"][0],
                r_sm["plain_stats"][0] - sm_save,
                f"softmax_matmul rounds {ov}",
            )
            np.testing.assert_allclose(
                r_sm["fused"],
                np.matmul(_ref_softmax(r_sm["s"]), r_sm["v"]),
                atol=5e-3,
            )
            # Causal mask accuracy check.
            sm_masked = np.where(r_sm["causal"], r_sm["sm"], -1e9)
            np.testing.assert_allclose(
                r_sm["masked_out"],
                np.matmul(_ref_softmax(sm_masked), r_sm["vm"]),
                atol=5e-3,
            )
            # All-masked row 0 -> 0 output.
            np.testing.assert_allclose(
                r_sm["pad_out"][:, :, 0, :], 0.0, atol=1e-4
            )
            # Small L=4 single-window accuracy.
            np.testing.assert_allclose(
                r_sm["out4"],
                np.matmul(_ref_softmax(r_sm["s4"]), r_sm["v4"]),
                atol=5e-3,
            )

            est_sm = cost_model.estimate_cost(
                lambda: prix.approximations.softmax_matmul(
                    cost_model.meta_array((1, 2, 128, 128), precision=16),
                    cost_model.meta_array((1, 2, 128, 16), precision=16),
                ),
                mode="step",
                overrides=ov,
            )
            self.assertEqual(est_sm.rounds, r_sm["fused_stats"][0])
            self.assertEqual(est_sm.online_bytes, r_sm["fused_stats"][1])
            est_sm_mask = cost_model.estimate_cost(
                lambda: prix.approximations.softmax_matmul(
                    cost_model.meta_array((1, 2, 16, 16), precision=16),
                    cost_model.meta_array((1, 2, 16, 8), precision=16),
                    mask=jnp.tril(jnp.ones((16, 16), dtype=bool)),
                ),
                mode="step",
                overrides=ov,
            )
            self.assertEqual(est_sm_mask.rounds, r_sm["masked_stats"][0])
            self.assertEqual(est_sm_mask.online_bytes, r_sm["masked_stats"][1])

            # Linear + residual + LayerNorm fusion.
            r_ln = _run_step(
                _party_stage1_linear_residual_layernorm,
                world_size=2,
                overrides=ov,
            )
            for d in (768, 64, 12):
                self.assertEqual(
                    r_ln[d]["fused_stats"][0],
                    r_ln[d]["plain_stats"][0] - ln_save,
                    f"lrl d={d} {ov}",
                )
                np.testing.assert_allclose(
                    r_ln[d]["fused"],
                    r_ln[d]["ref"],
                    atol=5e-3,
                    err_msg=f"d={d}",
                )
            np.testing.assert_allclose(
                r_ln["pt_fused"], r_ln["pt_plain"], atol=5e-3
            )
            self.assertGreater(r_ln["grad_norm"], 0.0)


def _ref_softmax(x):
    ex = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _party_stage2_e2e(x_np):
    x = prix.array(x_np, src=0)
    lt0 = (x < 0.0).reconstruct()
    eq0 = (x == 0.0).reconstruct()
    relu = x.relu().reconstruct()
    gelu = x.gelu().reconstruct()
    ars = prix.step.step_ars(
        x * x, 16, round_nearest=True, sum_mode=True
    ).reconstruct()
    lm = prix.step.step_lt_multi(
        x, [-1.5, 0.0, 2.0], sum_mode=True
    ).reconstruct()
    gl, ga, gn = prix.step.step_ltz_and_abs_lt(
        x, 4.0, return_neg_part=True, sum_mode=True
    )
    return {
        "lt0": np.asarray(lt0),
        "eq0": np.asarray(eq0),
        "relu": np.asarray(relu),
        "gelu": np.asarray(gelu),
        "ars": np.asarray(ars),
        "lm": np.asarray(lm),
        "gl": np.asarray(gl.reconstruct()),
        "ga": np.asarray(ga.reconstruct()),
        "gn": np.asarray(gn.reconstruct()),
    }


def _party_stage2_live(kind="online"):
    import prix.dealer as dealer

    x_np = np.linspace(-5.0, 5.0, 16, dtype=np.float32)
    if kind == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            return _party_stage2_e2e(x_np)
    return _party_stage2_e2e(x_np)


def _party_stage2_files(bundle_dir):
    x_np = np.linspace(-5.0, 5.0, 16, dtype=np.float32)
    r = comm.get().get_rank()
    pre = bundle_gen.prepare(
        bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
    )
    with bundle_replay.replay(pre):
        return _party_stage2_e2e(x_np)


def _trace_stage2_e2e():
    x_np = np.linspace(-5.0, 5.0, 16, dtype=np.float32)
    return _party_stage2_e2e(x_np)


class TestStage2StepSumCKernels(unittest.TestCase):
    """Verify Stage 2 natural alignment and C/OpenMP + XLA FFI Pi^sum parity."""

    def test_natural_alignment_and_w6_fast_path(self):
        for nb in (14, 16, 19, 20, 24, 30, 32, 48, 64):
            for kind, mode in (
                ("ltz", "cmp"),
                ("ltz", "relu"),
                ("ltz", "ltz_abs_lt"),
                ("ltz", "ltz_abs_lt_neg"),
                ("ltz", "multi_7"),
                ("eqz", "cmp"),
                ("ars", "ars"),
            ):
                lay = sum_kernels.resolve_sum_layout(
                    nb, 0, kind=kind, mode=mode
                )
                for h, (w, off) in enumerate(
                    zip(lay.chunks, lay.chunk_offsets, strict=True)
                ):
                    if w <= 6:
                        self.assertEqual(
                            off >> 6,
                            (off + (1 << w) - 1) >> 6,
                            f"w<=6 straddles word: nb={nb} {kind}/{mode} h={h}",
                        )
                    if w >= 6:
                        self.assertEqual(
                            off & 63,
                            0,
                            f"w>=6 unaligned: nb={nb} {kind}/{mode} h={h}",
                        )

    def test_c_vs_jax_numpy_online_and_dealer_bit_exact(self):
        import jax

        from prix.communicator import bits as comm_bits
        from prix.dealer import OnlineDealerServer
        from prix.dealer import kernels as dkern
        from prix.random import PRNGGenerator
        from prix.random import prng_tag
        from prix.runtime import csrc_loader

        if (
            jax.default_backend() != "cpu"
            or not csrc_loader.ensure_step_sum_ffi()
        ):
            self.skipTest("CPU XLA FFI Step C library unavailable")

        rng = np.random.default_rng(2026)
        saved_env = os.environ.get("PRIX_DISABLE_STEP_C")
        try:
            # Sizes spanning 0, 1, 63/65 boundary, multi-tile, and >=2048 OMP.
            for n in (0, 1, 7, 63, 65, 129, 2100):
                cases = (
                    ("ltz", 30, "cmp"),
                    ("ltz", 48, "cmp"),
                    ("ltz", 48, "relu"),
                    ("ltz", 30, "ltz_abs_lt"),
                    ("ltz", 30, "ltz_abs_lt_neg"),
                    ("ltz", 48, "multi_7"),
                    ("eqz", 48, "cmp"),
                    ("ars", 16, "ars"),
                )
                for kind, nb, mode in cases:
                    lay = sum_kernels.resolve_sum_layout(
                        nb, 0, kind=kind, mode=mode
                    )
                    k_masks, with_neg = sum_kernels.mode_k_and_neg(mode)
                    w = sum_kernels.block_width(lay, mode)
                    pn = sum_kernels.rho_packed_len(lay, n)
                    c = jnp.asarray(
                        rng.integers(
                            -(1 << 62), 1 << 62, size=(n,), dtype=np.int64
                        )
                    )
                    blk = jnp.asarray(
                        rng.integers(
                            -(1 << 62), 1 << 62, size=(w, n), dtype=np.int64
                        )
                    )
                    rho = jnp.asarray(
                        rng.integers(
                            -(1 << 62),
                            1 << 62,
                            size=(k_masks, lay.rho_words, pn),
                            dtype=np.int64,
                        )
                    )
                    r_sh = jnp.asarray(
                        rng.integers(
                            -(1 << 62), 1 << 62, size=(n,), dtype=np.int64
                        )
                    )

                    a_np = rng.integers(
                        0, 1 << 63, size=(lay.cdf_words, n), dtype=np.uint64
                    )
                    b_np = rng.integers(
                        0, 1 << 63, size=(lay.cdf_words, n), dtype=np.uint64
                    )
                    os.environ["PRIX_DISABLE_STEP_C"] = "0"
                    sub_c = sum_kernels.sub_blocks_mod2l_np(a_np, b_np, lay)
                    add_c = sum_kernels.add_blocks_mod2l_np(a_np, b_np, lay)
                    os.environ["PRIX_DISABLE_STEP_C"] = "1"
                    sub_n = sum_kernels.sub_blocks_mod2l_np(a_np, b_np, lay)
                    add_n = sum_kernels.add_blocks_mod2l_np(a_np, b_np, lay)
                    np.testing.assert_array_equal(sub_c, sub_n)
                    np.testing.assert_array_equal(add_c, add_n)

                    for is_rank0 in (False, True):
                        if mode == "cmp":
                            os.environ["PRIX_DISABLE_STEP_C"] = "0"
                            raw_c = sum_kernels.sum_masked_sums(
                                c, blk, rho[0], lay, is_rank0
                            )
                            wire_c = sum_kernels.sum_masked_sums_wire(
                                c, blk, rho[0], lay, is_rank0
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            raw_j = sum_kernels.sum_masked_sums(
                                c, blk, rho[0], lay, is_rank0
                            )
                            wire_j = sum_kernels.sum_masked_sums_wire(
                                c, blk, rho[0], lay, is_rank0
                            )
                            np.testing.assert_array_equal(raw_c, raw_j)
                            np.testing.assert_array_equal(wire_c, wire_j)
                            peer_w = jnp.asarray(
                                rng.integers(
                                    -(1 << 62),
                                    1 << 62,
                                    size=wire_c.shape,
                                    dtype=np.int64,
                                )
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "0"
                            s_c = comm_bits.unpack_summed_mod_from_packed(
                                (wire_c, peer_w), 0, (n,), lay.l_ks
                            )
                            r2_c = sum_kernels.sum_output_share(
                                c, s_c, blk, lay, is_rank0
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            s_j = comm_bits.unpack_summed_mod_from_packed(
                                (wire_c, peer_w), 0, (n,), lay.l_ks
                            )
                            r2_j = sum_kernels.sum_output_share(
                                c, s_c, blk, lay, is_rank0
                            )
                            np.testing.assert_array_equal(s_c, s_j)
                            np.testing.assert_array_equal(r2_c, r2_j)
                        elif kind == "ars":
                            os.environ["PRIX_DISABLE_STEP_C"] = "0"
                            wire_c = sum_kernels.sum_masked_sums_wire(
                                c, blk, rho[0], lay, is_rank0
                            )
                            peer_w = jnp.asarray(
                                rng.integers(
                                    -(1 << 62),
                                    1 << 62,
                                    size=wire_c.shape,
                                    dtype=np.int64,
                                )
                            )
                            s_c = comm_bits.unpack_summed_mod_from_packed(
                                (wire_c, peer_w), 0, (n,), lay.l_ks
                            )
                            a_c = sum_kernels.sum_ars_output_share(
                                c, s_c, blk, lay, nb, is_rank0
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            a_j = sum_kernels.sum_ars_output_share(
                                c, s_c, blk, lay, nb, is_rank0
                            )
                            np.testing.assert_array_equal(a_c, a_j)
                        elif mode == "relu":
                            os.environ["PRIX_DISABLE_STEP_C"] = "0"
                            wire_c = sum_kernels.sum_masked_sums_wire(
                                c, blk, rho[0], lay, is_rank0
                            )
                            peer_w = jnp.asarray(
                                rng.integers(
                                    -(1 << 62),
                                    1 << 62,
                                    size=wire_c.shape,
                                    dtype=np.int64,
                                )
                            )
                            s_c = comm_bits.unpack_summed_mod_from_packed(
                                (wire_c, peer_w), 0, (n,), lay.l_ks
                            )
                            rc = sum_kernels.sum_relu_output_shares(
                                c, s_c, blk, r_sh, lay, is_rank0, x_share=r_sh
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            rj = sum_kernels.sum_relu_output_shares(
                                c, s_c, blk, r_sh, lay, is_rank0, x_share=r_sh
                            )
                            np.testing.assert_array_equal(rc[0], rj[0])
                            np.testing.assert_array_equal(rc[1], rj[1])
                        elif mode.startswith("multi_"):
                            offs = jnp.asarray(
                                [-50, -10, 0, 10, 50, 100, 200],
                                dtype=jnp.int64,
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "0"
                            wire_c = sum_kernels.sum_multi_masked_sums_wire(
                                c, offs, blk, rho, lay, is_rank0
                            )
                            peer_w = jnp.asarray(
                                rng.integers(
                                    -(1 << 62),
                                    1 << 62,
                                    size=wire_c.shape,
                                    dtype=np.int64,
                                )
                            )
                            s_c = comm_bits.unpack_summed_mod_from_packed(
                                (wire_c, peer_w), 0, (7, n), lay.l_ks
                            )
                            mo_fn = (
                                sum_kernels.sum_multi_output_shares_from_offsets
                            )
                            mc = mo_fn(c, offs, s_c, blk, lay, is_rank0)
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            wire_j = sum_kernels.sum_multi_masked_sums_wire(
                                c, offs, blk, rho, lay, is_rank0
                            )
                            s_j = comm_bits.unpack_summed_mod_from_packed(
                                (wire_c, peer_w), 0, (7, n), lay.l_ks
                            )
                            mj = mo_fn(c, offs, s_c, blk, lay, is_rank0)
                            np.testing.assert_array_equal(wire_c, wire_j)
                            np.testing.assert_array_equal(s_c, s_j)
                            np.testing.assert_array_equal(mc, mj)
                        elif mode.startswith("ltz_abs_lt"):
                            os.environ["PRIX_DISABLE_STEP_C"] = "0"
                            gw_fn = sum_kernels.sum_ltz_abs_lt_masked_sums_wire
                            wire_c = gw_fn(c, 4096, blk, rho, lay, is_rank0)
                            peer_w = jnp.asarray(
                                rng.integers(
                                    -(1 << 62),
                                    1 << 62,
                                    size=wire_c.shape,
                                    dtype=np.int64,
                                )
                            )
                            s_c = comm_bits.unpack_summed_mod_from_packed(
                                (wire_c, peer_w), 0, (3, n), lay.l_ks
                            )
                            gc = sum_kernels.sum_ltz_abs_lt_output_shares(
                                c,
                                4096,
                                s_c,
                                blk,
                                r_sh,
                                lay,
                                is_rank0,
                                with_neg=with_neg,
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            wire_j = gw_fn(c, 4096, blk, rho, lay, is_rank0)
                            gj = sum_kernels.sum_ltz_abs_lt_output_shares(
                                c,
                                4096,
                                s_c,
                                blk,
                                r_sh,
                                lay,
                                is_rank0,
                                with_neg=with_neg,
                            )
                            np.testing.assert_array_equal(wire_c, wire_j)
                            for a, b in zip(gc, gj, strict=True):
                                np.testing.assert_array_equal(a, b)

            # High total_bits > 32 unpack path (e.g. l_ks = (19, 20))
            for n_u in (0, 1, 63, 64, 65):
                l_ks_hi = (19, 20)
                n_w = (3 * n_u * sum(l_ks_hi) + 63) // 64
                pk0 = jnp.asarray(
                    rng.integers(
                        -(1 << 62), 1 << 62, size=(n_w,), dtype=np.int64
                    )
                )
                pk1 = jnp.asarray(
                    rng.integers(
                        -(1 << 62), 1 << 62, size=(n_w,), dtype=np.int64
                    )
                )
                pk2 = jnp.asarray(
                    rng.integers(
                        -(1 << 62), 1 << 62, size=(n_w,), dtype=np.int64
                    )
                )
                os.environ["PRIX_DISABLE_STEP_C"] = "0"
                u_c = comm_bits.unpack_summed_mod_from_packed(
                    (pk0, pk1, pk2), 0, (3, n_u), l_ks_hi
                )
                os.environ["PRIX_DISABLE_STEP_C"] = "1"
                u_j = comm_bits.unpack_summed_mod_from_packed(
                    (pk0, pk1, pk2), 0, (3, n_u), l_ks_hi
                )
                np.testing.assert_array_equal(u_c, u_j)

            # Dealer AES kernels vs JAX/NumPy fallback
            if (
                prng_tag() == "aes128-ni"
                and csrc_loader.ensure_step_sum_prg_ffi()
            ):
                for ws in (2, 3):
                    for n in (0, 1, 17, 127, 129, 300):
                        for kind, nb, mode in (
                            ("ltz", 30, "ltz_abs_lt_neg"),
                            ("ltz", 48, "cmp"),
                            ("ltz", 48, "relu"),
                            ("ltz", 48, "multi_7"),
                            ("eqz", 48, "cmp"),
                            ("ars", 16, "ars"),
                        ):
                            g_c = [
                                PRNGGenerator(
                                    seed=np.array(
                                        [10 + p, 20 + p], dtype=np.uint64
                                    )
                                )
                                for p in range(ws)
                            ]
                            g_j = [
                                PRNGGenerator(
                                    seed=np.array(
                                        [10 + p, 20 + p], dtype=np.uint64
                                    )
                                )
                                for p in range(ws)
                            ]
                            sc = object.__new__(OnlineDealerServer)
                            sc.generators = g_c
                            sj = object.__new__(OnlineDealerServer)
                            sj.generators = g_j
                            os.environ["PRIX_DISABLE_STEP_C"] = "0"
                            out_c = np.asarray(
                                sc.step_sum((n,), kind, nb, 0, mode)
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            out_j = np.asarray(
                                sj.step_sum((n,), kind, nb, 0, mode)
                            )
                            np.testing.assert_array_equal(out_c, out_j)
                        for lut_sz in (13, 128, 256):
                            g_c = [
                                PRNGGenerator(
                                    seed=np.array(
                                        [30 + p, 40 + p], dtype=np.uint64
                                    )
                                )
                                for p in range(ws)
                            ]
                            g_j = [
                                PRNGGenerator(
                                    seed=np.array(
                                        [30 + p, 40 + p], dtype=np.uint64
                                    )
                                )
                                for p in range(ws)
                            ]
                            sc = object.__new__(OnlineDealerServer)
                            sc.generators = g_c
                            sj = object.__new__(OnlineDealerServer)
                            sj.generators = g_j
                            os.environ["PRIX_DISABLE_STEP_C"] = "0"
                            oh_c = np.asarray(sc.one_hot((n,), lut_sz))
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            oh_j = np.asarray(sj.one_hot((n,), lut_sz))
                            np.testing.assert_array_equal(oh_c, oh_j)

                os.environ["PRIX_DISABLE_STEP_C"] = "0"
                s_loc = jnp.array([101, 202], dtype=jnp.uint64)
                s0 = jnp.array([303, 404], dtype=jnp.uint64)
                s1 = jnp.array([505, 606], dtype=jnp.uint64)
                c_loc, c0, c1 = jnp.uint64(11), jnp.uint64(22), jnp.uint64(33)
                for is_rank0 in (False, True):
                    for n in (1, 17, 129, 300):
                        for kind, nb, mode in (
                            ("ltz", 30, "ltz_abs_lt_neg"),
                            ("ltz", 48, "cmp"),
                            ("ltz", 48, "relu"),
                            ("ltz", 48, "multi_7"),
                            ("eqz", 48, "cmp"),
                            ("ars", 16, "ars"),
                        ):
                            lay = sum_kernels.resolve_sum_layout(
                                nb, 0, kind=kind, mode=mode
                            )
                            r_c, rho_c, b_c = dkern._sim_step_sum_ffi_jit(
                                c_loc,
                                c0,
                                c1,
                                s_loc,
                                s0,
                                s1,
                                n,
                                lay,
                                mode,
                                is_rank0,
                            )
                            r_j, rho_j, b_j = dkern._sim_step_sum_jit(
                                c_loc,
                                c0,
                                c1,
                                s_loc,
                                s0,
                                s1,
                                n,
                                lay,
                                mode,
                                is_rank0,
                            )
                            np.testing.assert_array_equal(r_c, r_j)
                            np.testing.assert_array_equal(rho_c, rho_j)
                            np.testing.assert_array_equal(b_c, b_j)
                        for lut_sz in (13, 128, 256):
                            r_c, oh_c = dkern._sim_one_hot_ffi_jit(
                                c_loc,
                                c0,
                                c1,
                                s_loc,
                                s0,
                                s1,
                                (n,),
                                lut_sz,
                                is_rank0,
                            )
                            r_j, oh_j = dkern._sim_one_hot_jit(
                                c_loc,
                                c0,
                                c1,
                                s_loc,
                                s0,
                                s1,
                                (n,),
                                lut_sz,
                                is_rank0,
                            )
                            np.testing.assert_array_equal(r_c, r_j)
                            np.testing.assert_array_equal(oh_c, oh_j)
        finally:
            if saved_env is None:
                os.environ.pop("PRIX_DISABLE_STEP_C", None)
            else:
                os.environ["PRIX_DISABLE_STEP_C"] = saved_env

    def test_end_to_end_2pc_3pc_dealers_and_chacha_fallback(self):
        x_np = np.linspace(-5.0, 5.0, 16, dtype=np.float32)
        exp_lt = (x_np < 0.0).astype(np.float64)
        exp_eq = (x_np == 0.0).astype(np.float64)
        exp_relu = np.maximum(x_np, 0.0)
        from scipy.special import erf

        exp_gelu = 0.5 * x_np * (1.0 + erf(x_np / np.sqrt(2.0)))
        exp_lm = np.stack(
            [(x_np < t).astype(np.float64) for t in (-1.5, 0.0, 2.0)], axis=0
        )
        exp_ga = (np.abs(x_np) < 4.0).astype(np.float64)
        exp_gn = np.where(x_np < 0.0, x_np, 0.0)

        for ws in (2, 3):
            for ov in (
                {},
                {"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
                {"mpc.prng": "chacha12"},
            ):
                res = _run_step(
                    _party_stage2_e2e, x_np, world_size=ws, overrides=ov
                )
                np.testing.assert_allclose(res["lt0"], exp_lt, atol=1e-4)
                np.testing.assert_allclose(res["eq0"], exp_eq, atol=1e-4)
                np.testing.assert_allclose(res["relu"], exp_relu, atol=1e-3)
                np.testing.assert_allclose(res["gelu"], exp_gelu, atol=5e-3)
                np.testing.assert_allclose(res["lm"], exp_lm, atol=1e-4)
                np.testing.assert_allclose(res["gl"], exp_lt, atol=1e-4)
                np.testing.assert_allclose(res["ga"], exp_ga, atol=1e-4)
                np.testing.assert_allclose(res["gn"], exp_gn, atol=1e-3)

        # Offline & files bundle parity under step C kernels.
        import prix.dealer as dealer

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger")
            try:
                cfg.set_mode("step")
                tr = dealer.trace(_trace_stage2_e2e, world_size=2)
                cfg.set_mode("step")
                with cfg.temp_override({"mpc.dealer": "offline"}):
                    off = prix.run(
                        _party_stage2_live,
                        "offline",
                        world_size=2,
                        dealer=dealer.Job(tr, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)

            cfg.set_mode("step")
            tr_f = bundle_gen.trace(_trace_stage2_e2e, world_size=2)
            setup_f, bundles_f = bundle_gen.generate(tr_f, n=1)
            bundle_gen.write_bundles(setup_f, bundles_f, tmp)
            files = _run_step(
                _party_stage2_files,
                tmp,
                overrides={"mpc.dealer": "files"},
            )
        on = _run_step(_party_stage2_live, world_size=2)
        for k in ("lt0", "eq0", "relu", "gelu", "ars", "lm", "gl", "ga", "gn"):
            np.testing.assert_array_equal(off[k], on[k])
            np.testing.assert_array_equal(files[k], on[k])


def _party_stage3_bit_mul():
    c = comm.get()
    x_np = np.linspace(-3.5, 4.5, 64, dtype=np.float32)
    b_np = np.tile(np.array([0.0, 1.0], dtype=np.float32), 32)
    x = prix.array(x_np, src=0)
    b = prix.array(b_np, src=1, precision=0)
    c.reset_communication_stats()
    y = prix.protocols.bit_mul(x, b)
    stats = (int(c.comm_rounds), int(c.comm_bytes))
    return {
        "x": x_np,
        "b": b_np,
        "y": np.asarray(y.reconstruct()),
        "stats": stats,
    }


def _party_stage3_radix4_max():
    from prix.step import comparisons as step_comparisons

    c = comm.get()
    rng = np.random.default_rng(311)
    out = {"refs": {}, "gots": {}, "rounds": {}, "bytes": {}}
    for n in (1, 2, 3, 5, 6, 7, 13, 128):
        if n == 6:
            arr_np = np.array(
                [-5.25, -5.25, -9.0, 0.0, 3.75, 3.75], dtype=np.float32
            )
        else:
            arr_np = rng.uniform(-12.0, 12.0, size=(3, n)).astype(np.float32)
        xa = prix.array(arr_np, src=0)
        c.reset_communication_stats()
        ym = xa.max(dim=-1, return_argmax=False)
        out["rounds"][n] = int(c.comm_rounds)
        out["bytes"][n] = int(c.comm_bytes)
        out["refs"][n] = np.max(arr_np, axis=-1).astype(np.float64)
        out["gots"][n] = np.asarray(ym.reconstruct(), dtype=np.float64)

    # Direct 4-way primitive test (3 rounds).
    x4_np = rng.uniform(-8.0, 8.0, size=(4, 10)).astype(np.float32)
    c.reset_communication_stats()
    ym4 = step_comparisons.step_max_radix4(
        prix.array(x4_np[0], src=0),
        prix.array(x4_np[1], src=0),
        prix.array(x4_np[2], src=0),
        prix.array(x4_np[3], src=0),
    )
    out["r4_3r"] = int(c.comm_rounds)
    out["r4_got"] = np.asarray(ym4.reconstruct(), dtype=np.float64)
    out["r4_ref"] = np.max(x4_np, axis=0).astype(np.float64)

    # Also test Array.max(..., return_argmax=True) fallback on step preset.
    x_am = rng.uniform(-5.0, 5.0, size=(2, 16)).astype(np.float32)
    vals, idx = prix.array(x_am, src=0).max(dim=-1, return_argmax=True)
    out["am_ref"] = np.max(x_am, axis=-1).astype(np.float64)
    out["am_val"] = np.asarray(vals.reconstruct(), dtype=np.float64)
    out["am_idx"] = np.asarray(idx.reconstruct(), dtype=np.int64)
    out["am_idx_ref"] = np.argmax(x_am, axis=-1)
    return out


def _party_stage3_bior2r():
    from prix.approximations.luts import LookupTables
    from prix.step import lut2r

    c = comm.get()
    luts = LookupTables()
    x_np = np.array(
        [-5.5, -4.0, -3.5, -1.25, 0.0, 1.25, 3.9, 4.0, 6.0], dtype=np.float32
    )
    x = prix.array(x_np, src=0)
    tbl = luts.get_lut("gelu_bior_lut_only", x.device)
    trunc = 2 + int(cfg.encoder.precision_bits) - 5

    c.reset_communication_stats()
    y_st = lut2r.step_bior2r(x, tbl, trunc, shift_raw=4 * (1 << 16))
    st_stats = (int(c.comm_rounds), int(c.comm_bytes))

    # Multi-window + cmp_thresholds via reciprocal scaled tables.
    rec_np = np.array([1.2, 2.5, 7.5, 25.0, 90.0], dtype=np.float32)
    r_arr = prix.array(rec_np, src=0)
    scales = (2, 0)
    tbls = luts.get_stacked_luts(
        [f"reciprocal_bior_ge1_s{e}" for e in scales], device=r_arr.device
    )
    c.reset_communication_stats()
    ys_mw, lt_mw = lut2r.step_bior2r(
        r_arr,
        tbls,
        truncation=max(0, 7 + int(cfg.encoder.precision_bits) - 6),
        scales=scales,
        cmp_thresholds=[32.0],
        cmp_nbits=None,
    )
    mw_stats = (int(c.comm_rounds), int(c.comm_bytes))

    # Negative-j inv_sqrt sweep through step.
    isq_np = np.array([0.05, 0.25, 2.0, 50.0, 1500.0], dtype=np.float32)
    isq = prix.array(isq_np, src=0)
    with cfg.temp_override({"functions.inv_sqrt.bior_size_bits": 10}):
        y_isq = isq.inv_sqrt()

    return {
        "x": x_np.astype(np.float64),
        "y_st": np.asarray(y_st.reconstruct(), dtype=np.float64),
        "st_prec": int(y_st.precision),
        "st_stats": st_stats,
        "rec": rec_np.astype(np.float64),
        "ys_mw": np.asarray(ys_mw.reconstruct(), dtype=np.float64),
        "lt_mw": np.asarray(lt_mw.reconstruct(), dtype=np.int64),
        "mw_stats": mw_stats,
        "isq": isq_np.astype(np.float64),
        "y_isq": np.asarray(y_isq.reconstruct(), dtype=np.float64),
    }


def _party_bior2r_noncontig_zero_win():
    from prix.approximations.luts import LookupTables
    from prix.step import lut2r

    luts = LookupTables()
    x_np = np.array([0.5, 1.25, 2.5, 16.0, 32.0], dtype=np.float32)
    x = prix.array(x_np, src=0)
    scales = (4, 16, 0)
    tbls = luts.get_stacked_luts(
        [f"reciprocal_bior_ge1_s{e}" for e in scales], device=x.device
    )
    # truncation=16 yields jd=(12, 0, 16) -> act_indices=(0, 2), zero_ks=[1].
    ys = lut2r.step_bior2r(x, tbls, truncation=16, scales=scales)
    return np.asarray(ys.reconstruct(), dtype=np.float64)


def _party_stage3_y0_gates(lin=None, lin_ref=None, x_in=None, warmup=True):
    from prix import nn

    c = comm.get()
    x_act = np.array(
        [
            -5.5,
            -4.0,
            -3.99,
            -1.25,
            0.0,
            1.25,
            3.80,
            3.874,
            3.875,
            3.95,
            4.0,
            6.0,
        ],
        dtype=np.float32,
    )
    xa = prix.array(x_act, src=0)
    res = {
        "x_act": x_act.astype(np.float64),
        "rounds": {},
        "bytes": {},
        "precs": {},
    }
    for name, fn, arr in (
        ("gelu", lambda v: v.gelu(), xa),
        (
            "silu",
            lambda v: v.silu(),
            prix.array(
                np.array(
                    [-20.0, -3.5, 0.0, 3.5, 15.8, 15.95, 20.0], dtype=np.float32
                ),
                src=0,
            ),
        ),
        (
            "sigmoid",
            lambda v: v.sigmoid(),
            prix.array(
                np.array(
                    [-20.0, -4.0, 0.0, 4.0, 15.7, 15.95, 20.0], dtype=np.float32
                ),
                src=0,
            ),
        ),
        (
            "tanh",
            lambda v: v.tanh(),
            prix.array(
                np.array(
                    [-10.0, -2.0, 0.0, 2.0, 7.85, 7.95, 10.0], dtype=np.float32
                ),
                src=0,
            ),
        ),
        (
            "erf",
            lambda v: v.erf(),
            prix.array(
                np.array(
                    [-6.0, -1.5, 0.0, 1.5, 3.92, 3.98, 6.0], dtype=np.float32
                ),
                src=0,
            ),
        ),
    ):
        c.reset_communication_stats()
        y = fn(arr)
        res["rounds"][name] = int(c.comm_rounds)
        res["bytes"][name] = int(c.comm_bytes)
        res["precs"][name] = int(y.precision)
        res[name] = np.asarray(y.reconstruct(), dtype=np.float64)

    x_ne = np.array([0.0, 0.125, 1.5, 7.80, 7.95, 8.0, 12.0], dtype=np.float32)
    xn = prix.array(x_ne, src=0)
    with cfg.temp_override({"functions.exp.all_neg": True}):
        c.reset_communication_stats()
        y_ne = (-xn).exp()
        res["rounds"]["nexp"] = int(c.comm_rounds)
        res["bytes"]["nexp"] = int(c.comm_bytes)
        res["precs"]["nexp"] = int(y_ne.precision)
        res["x_ne"] = x_ne.astype(np.float64)
        res["nexp"] = np.asarray(y_ne.reconstruct(), dtype=np.float64)

    # Linear + GeLU: tests s_in = 16 deferred matmul input under step_prob.
    if lin is None:
        np.random.seed(123)
        lin = nn.Linear(8, 12)
        x_in = np.random.randn(4, 8).astype(np.float32) * 0.4
        lin_ref = np.asarray(lin(x_in), dtype=np.float64)
        lin.make_private(src=0)
    xi = prix.array(x_in, src=0)
    if warmup:
        _ = lin(xi).gelu()
    c.reset_communication_stats()
    h = lin(xi)
    y_lg = h.gelu()
    res["lg_rounds"] = int(c.comm_rounds)
    res["lg_bytes"] = int(c.comm_bytes)
    res["h_prec"] = int(h.precision)
    res["lg_prec"] = int(y_lg.precision)
    res["lin_ref"] = lin_ref
    res["lg"] = np.asarray(y_lg.reconstruct(), dtype=np.float64)
    return res


def _party_stage3_all_replay(kind="online", bundle_dir=None):
    import prix.dealer as dealer

    def _run_ops():
        return {
            "bm": _party_stage3_bit_mul(),
            "r4": _party_stage3_radix4_max(),
            "b2": _party_stage3_bior2r(),
        }

    if kind == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            return _run_ops()
    if kind == "files":
        r = comm.get().get_rank()
        setup = bundle_gen.load(f"{bundle_dir}/setup_party{r}.prixpre")
        dealer.bind_setup(setup)
        pre = bundle_gen.prepare(
            bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
        )
        with bundle_replay.replay(pre):
            return _run_ops()
    return _run_ops()


def _trace_stage3_all():
    _party_stage3_bit_mul()
    _party_stage3_radix4_max()
    _party_stage3_bior2r()


def _party_stage3_y0_replay(kind="online", bundle_dir=None):
    from prix import nn
    import prix.dealer as dealer

    np.random.seed(123)
    lin = nn.Linear(8, 12)
    x_in = np.random.randn(4, 8).astype(np.float32) * 0.4
    lin_ref = np.asarray(lin(x_in), dtype=np.float64)
    lin.make_private(src=0)
    if kind == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            return _party_stage3_y0_gates(
                lin=lin, lin_ref=lin_ref, x_in=x_in, warmup=True
            )
    if kind == "files":
        r = comm.get().get_rank()
        setup = bundle_gen.load(f"{bundle_dir}/setup_party{r}.prixpre")
        dealer.bind_setup(setup)
        pre = bundle_gen.prepare(
            bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
        )
        with bundle_replay.replay(pre):
            return _party_stage3_y0_gates(
                lin=lin, lin_ref=lin_ref, x_in=x_in, warmup=True
            )
    return _party_stage3_y0_gates(
        lin=lin, lin_ref=lin_ref, x_in=x_in, warmup=True
    )


def _trace_stage3_y0():
    _party_stage3_y0_replay()


def _party_stage3_bert_layer():
    from prix.models.bert import BertLayer

    np.random.seed(0)
    lay = BertLayer(768, 12, eps=1e-12)
    x_np = np.ones((1, 128, 768), dtype=np.float32) * 0.2
    ref = np.asarray(lay(x_np), dtype=np.float64)
    lay.make_private(src=0)
    x = prix.array(x_np, src=0)
    c = comm.get()
    _ = lay(x)
    c.reset_communication_stats()
    y = lay(x)
    return (
        int(c.comm_rounds),
        int(c.comm_bytes),
        float(
            np.mean(np.abs(np.asarray(y.reconstruct(), dtype=np.float64) - ref))
        ),
    )


class TestStage3StepProtocols(unittest.TestCase):
    """Verify Stage 3 bit_mul, radix4_max, bior2r, and step_prob Y0 gates."""

    def test_bit_mul_and_radix4_max_and_bior2r(self):
        from benchmarks.variants_ablation import ABLATION_VARIANTS

        # 1. bit_mul across 2PC, 3PC, simulated, chacha12, symbolic.
        est_bm = cost_model.estimate_cost(
            lambda: prix.protocols.bit_mul(
                cost_model.meta_array((64,), precision=16),
                cost_model.meta_array((64,), precision=0),
            ),
            mode="step",
        )
        for ws in (2, 3):
            for ov in (
                {},
                {"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
                {"mpc.prng": "chacha12"},
            ):
                r_bm = _run_step(
                    _party_stage3_bit_mul, world_size=ws, overrides=ov
                )
                np.testing.assert_allclose(
                    r_bm["y"], r_bm["x"] * r_bm["b"], atol=1e-4
                )
                self.assertEqual(r_bm["stats"][0], 1)
                self.assertEqual(
                    r_bm["stats"][1], int((64 * 65 + 7) // 8) * (ws - 1)
                )
                if ws == 2 and ov == {}:
                    self.assertEqual(r_bm["stats"][0], est_bm.rounds)
                    self.assertEqual(r_bm["stats"][1], est_bm.online_bytes)

        # 2. step_max_radix4 across non-pow4 lengths, 2PC/3PC, C/fallback.
        est_r4 = cost_model.estimate_cost(
            lambda: cost_model.meta_array((3, 128), precision=16).max(
                dim=-1, return_argmax=False
            ),
            mode="step",
        )
        saved_env = os.environ.get("PRIX_DISABLE_STEP_C")
        try:
            for ws, ov, dis in (
                (2, {}, "0"),
                (2, {}, "1"),
                (3, {}, "0"),
                (2, {"mpc.prng": "chacha12"}, "0"),
            ):
                os.environ["PRIX_DISABLE_STEP_C"] = dis
                r4 = _run_step(
                    _party_stage3_radix4_max, world_size=ws, overrides=ov
                )
                for n in (1, 2, 3, 5, 6, 7, 13, 128):
                    np.testing.assert_allclose(
                        r4["gots"][n],
                        r4["refs"][n],
                        atol=1e-4,
                        err_msg=f"ws={ws} n={n}",
                    )
                self.assertEqual(r4["r4_3r"], 3)
                np.testing.assert_allclose(
                    r4["r4_got"], r4["r4_ref"], atol=1e-4
                )
                np.testing.assert_allclose(
                    r4["am_val"], r4["am_ref"], atol=1e-4
                )
                np.testing.assert_array_equal(
                    np.argmax(r4["am_idx"], axis=-1), r4["am_idx_ref"]
                )
                if ws == 2 and ov == {} and dis == "0":
                    self.assertEqual(r4["rounds"][128], est_r4.rounds)
                    self.assertEqual(r4["bytes"][128], est_r4.online_bytes)
                    self.assertEqual(r4["rounds"][128], 9)
        finally:
            if saved_env is None:
                os.environ.pop("PRIX_DISABLE_STEP_C", None)
            else:
                os.environ["PRIX_DISABLE_STEP_C"] = saved_env

        # 3. step_bior2r (defer=True/False), multi-window, neg-j, bundles.
        from scipy.special import erf

        for defer_val, exp_rds, exp_prec in ((True, 2, 28), (False, 4, 16)):
            r_b2 = _run_step(
                _party_stage3_bior2r,
                world_size=2,
                overrides={"encoder.lut_defer_shift": defer_val},
            )
            self.assertEqual(r_b2["st_stats"][0], exp_rds)
            self.assertEqual(r_b2["st_prec"], exp_prec)
            ref_st = np.where(
                np.abs(r_b2["x"]) < 4.0,
                0.5 * r_b2["x"] * (1.0 + erf(r_b2["x"] / np.sqrt(2.0))),
                np.maximum(0.0, r_b2["x"]),
            )
            # Only test inside the raw [-4, 4) LUT window for standalone bior2r.
            in_b = (r_b2["x"] >= -4.0) & (r_b2["x"] < 4.0)
            np.testing.assert_allclose(
                r_b2["y_st"][in_b], ref_st[in_b], atol=2e-3
            )
            self.assertEqual(r_b2["mw_stats"][0], exp_rds)
            np.testing.assert_allclose(
                r_b2["y_isq"], 1.0 / np.sqrt(r_b2["isq"]), rtol=1e-2, atol=5e-3
            )

        # Offline + files bundle parity across bit_mul, radix4_max, bior2r.
        import prix.dealer as dealer

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger")
            try:
                cfg.set_mode("step")
                tr = dealer.trace(_trace_stage3_all, world_size=2)
                cfg.set_mode("step")
                with cfg.temp_override({"mpc.dealer": "offline"}):
                    off = prix.run(
                        _party_stage3_all_replay,
                        "offline",
                        world_size=2,
                        dealer=dealer.Job(tr, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)

            cfg.set_mode("step")
            tr_f = bundle_gen.trace(_trace_stage3_all, world_size=2)
            setup_f, bundles_f = bundle_gen.generate(tr_f, n=1)
            bundle_gen.write_bundles(setup_f, bundles_f, tmp)
            files = _run_step(
                _party_stage3_all_replay,
                "files",
                tmp,
                overrides={"mpc.dealer": "files"},
            )
        on = _run_step(_party_stage3_all_replay, world_size=2)
        np.testing.assert_array_equal(off["bm"]["y"], on["bm"]["y"])
        np.testing.assert_array_equal(files["bm"]["y"], on["bm"]["y"])
        np.testing.assert_array_equal(
            off["r4"]["gots"][128], on["r4"]["gots"][128]
        )
        np.testing.assert_array_equal(
            files["r4"]["gots"][128], on["r4"]["gots"][128]
        )
        np.testing.assert_array_equal(off["b2"]["y_st"], on["b2"]["y_st"])
        np.testing.assert_array_equal(files["b2"]["y_st"], on["b2"]["y_st"])

        self.assertEqual(
            ABLATION_VARIANTS["step_prob"][1],
            {"encoder.truncation": "prob", "encoder.matmul_defer_shift": True},
        )
        # Regression: small explicit cmp_chunk_bits must not crash F2 layout.
        lay_small = sum_kernels.resolve_sum_f2_layout(48, chunk_bits=2)
        self.assertEqual(lay_small.nbits, 48)
        self.assertLessEqual(sum_kernels.f2_lut_words(lay_small), 4)

    def test_step_y0_gate_step_prob_and_security_invariant(self):
        from scipy.special import erf

        from benchmarks.variants_ablation import ABLATION_VARIANTS

        sp_ov = dict(ABLATION_VARIANTS["step_prob"][1])
        saved_env = os.environ.get("PRIX_DISABLE_STEP_C")
        try:
            for ws, ov, dis in (
                (2, sp_ov, "0"),
                (2, sp_ov, "1"),
                (3, sp_ov, "0"),
                (
                    2,
                    {
                        **sp_ov,
                        "mpc.dealer": "simulated",
                        "mpc.simulated_dealer": True,
                    },
                    "0",
                ),
                (2, {**sp_ov, "mpc.prng": "chacha12"}, "0"),
                (2, {**sp_ov, "encoder.lut_defer_shift": False}, "0"),
            ):
                os.environ["PRIX_DISABLE_STEP_C"] = dis
                res = _run_step(
                    _party_stage3_y0_gates, world_size=ws, overrides=ov
                )
                xa = res["x_act"]
                np.testing.assert_allclose(
                    res["gelu"],
                    0.5 * xa * (1.0 + erf(xa / np.sqrt(2.0))),
                    atol=2e-3,
                )
                x_si = np.array(
                    [-20.0, -3.5, 0.0, 3.5, 15.8, 15.95, 20.0], dtype=np.float64
                )
                np.testing.assert_allclose(
                    res["silu"], x_si / (1.0 + np.exp(-x_si)), atol=5e-3
                )
                x_sg = np.array(
                    [-20.0, -4.0, 0.0, 4.0, 15.7, 15.95, 20.0], dtype=np.float64
                )
                np.testing.assert_allclose(
                    res["sigmoid"], 1.0 / (1.0 + np.exp(-x_sg)), atol=5e-3
                )
                x_th = np.array(
                    [-10.0, -2.0, 0.0, 2.0, 7.85, 7.95, 10.0], dtype=np.float64
                )
                np.testing.assert_allclose(
                    res["tanh"], np.tanh(x_th), atol=5e-3
                )
                x_ef = np.array(
                    [-6.0, -1.5, 0.0, 1.5, 3.92, 3.98, 6.0], dtype=np.float64
                )
                np.testing.assert_allclose(res["erf"], erf(x_ef), atol=5e-3)
                np.testing.assert_allclose(
                    res["nexp"], np.exp(-res["x_ne"]), atol=2e-3
                )
                ref_lg = (
                    0.5
                    * res["lin_ref"]
                    * (1.0 + erf(res["lin_ref"] / np.sqrt(2.0)))
                )
                np.testing.assert_allclose(res["lg"], ref_lg, atol=5e-3)
                self.assertEqual(res["h_prec"], 32)
                if ov.get("encoder.lut_defer_shift", True):
                    for fn in (
                        "gelu",
                        "silu",
                        "sigmoid",
                        "tanh",
                        "erf",
                        "nexp",
                    ):
                        self.assertEqual(res["rounds"][fn], 2, f"{fn} ws={ws}")
                    self.assertEqual(res["precs"]["gelu"], 25)
                    self.assertEqual(res["precs"]["nexp"], 28)
                    self.assertEqual(res["lg_rounds"], 3)
                else:
                    self.assertEqual(res["rounds"]["gelu"], 3)
                    self.assertEqual(res["precs"]["gelu"], 16)
                    self.assertEqual(res["lg_rounds"], 4)
        finally:
            if saved_env is None:
                os.environ.pop("PRIX_DISABLE_STEP_C", None)
            else:
                os.environ["PRIX_DISABLE_STEP_C"] = saved_env

        # Offline + files replay for step_y0_gate (s_in=0 and s_in=16).
        import prix.dealer as dealer

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger")
            try:
                cfg.set_mode("step")
                with cfg.temp_override(sp_ov):
                    tr = dealer.trace(_trace_stage3_y0, world_size=2)
                cfg.set_mode("step")
                with cfg.temp_override(
                    {
                        **sp_ov,
                        "communicator.verbose": True,
                        "mpc.dealer": "offline",
                    }
                ):
                    off = prix.run(
                        _party_stage3_y0_replay,
                        "offline",
                        world_size=2,
                        dealer=dealer.Job(tr, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)

            cfg.set_mode("step")
            with cfg.temp_override(sp_ov):
                tr_f = bundle_gen.trace(_trace_stage3_y0, world_size=2)
                setup_f, bundles_f = bundle_gen.generate(tr_f, n=1)
                bundle_gen.write_bundles(setup_f, bundles_f, tmp)
            files = _run_step(
                _party_stage3_y0_replay,
                "files",
                tmp,
                overrides={**sp_ov, "mpc.dealer": "files"},
            )
        on = _run_step(_party_stage3_y0_replay, world_size=2, overrides=sp_ov)
        self.assertEqual(off["rounds"], on["rounds"])
        self.assertEqual(off["bytes"], on["bytes"])
        self.assertEqual(files["rounds"], on["rounds"])
        self.assertEqual(files["bytes"], on["bytes"])
        self.assertEqual(off["lg_rounds"], on["lg_rounds"])
        self.assertEqual(files["lg_rounds"], on["lg_rounds"])
        ref_lg = (
            0.5 * res["lin_ref"] * (1.0 + erf(res["lin_ref"] / np.sqrt(2.0)))
        )
        for rep_res in (off, files, on):
            np.testing.assert_allclose(rep_res["lg"], ref_lg, atol=5e-3)
        for k in ("gelu", "sigmoid", "nexp"):
            np.testing.assert_allclose(off[k], on[k], atol=3e-3, err_msg=k)
            np.testing.assert_allclose(files[k], on[k], atol=3e-3, err_msg=k)
        np.testing.assert_allclose(off["lg"], on["lg"], atol=6e-3, err_msg="lg")
        np.testing.assert_allclose(
            files["lg"], on["lg"], atol=6e-3, err_msg="lg"
        )

        # Symbolic cost parity for Linear+GeLU under step_prob.
        from prix import nn

        def _sym_lg():
            with cost_model.meta_init():
                m = nn.Linear(8, 12)
                m.make_private(src=0)
                return m(cost_model.meta_array((4, 8))).gelu()

        est_lg = cost_model.estimate_cost(_sym_lg, mode="step", overrides=sp_ov)
        self.assertEqual(est_lg.rounds, on["lg_rounds"])
        self.assertEqual(est_lg.online_bytes, on["lg_bytes"])

        # CRITICAL SECURITY INVARIANT: `step` (step_ars_sum) ignores
        # matmul_defer_shift=True and never activates step_y0_gate.
        sec = _run_step(
            _party_stage3_y0_gates,
            world_size=2,
            overrides={"encoder.matmul_defer_shift": True},
        )
        self.assertEqual(sec["h_prec"], 16)
        self.assertEqual(sec["precs"]["gelu"], 24)
        self.assertEqual(sec["precs"]["nexp"], 24)
        self.assertEqual(sec["rounds"]["gelu"], 3)
        self.assertEqual(sec["lg_rounds"], 6)

        from prix.array import _gate_reads_deferred
        from prix.step import lut2r

        with cfg.temp_override({"encoder.matmul_defer_shift": True}):
            cfg.set_mode("step")
            cfg.encoder.matmul_defer_shift = True
            meta2f = cost_model.meta_array((4,), precision=32)
            self.assertFalse(_gate_reads_deferred("gelu", meta2f))
            self.assertFalse(
                lut2r.step_y0_gate_active(meta2f, "gelu", 64, 13, width=4.0)
            )

    def test_stage3_bert_layer_round_and_symbolic_parity(self):
        from benchmarks.variants_ablation import ABLATION_VARIANTS
        from prix.models.bert import BertLayer

        sp_ov = dict(ABLATION_VARIANTS["step_prob"][1])
        for label, ov, exp_r in (("step", {}, 54), ("step_prob", sp_ov, 36)):
            rds, nb, mae = _run_step(
                _party_stage3_bert_layer,
                world_size=2,
                overrides={
                    **ov,
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            )
            est = cost_model.estimate_cost(
                BertLayer(768, 12, eps=1e-12),
                (1, 128, 768),
                world_size=2,
                mode="step",
                overrides=ov,
            )
            self.assertEqual(rds, exp_r, label)
            self.assertEqual(rds, est.rounds, label)
            self.assertEqual(nb, est.online_bytes, label)
            self.assertLess(mae, 1.5e-2, label)

    def test_stage4_online_ffi_parity(self):
        """Bit-exact FFI vs JAX parity for bior2r, y0, and F2 XOR kernels."""
        from prix.step import lut2r

        rng = np.random.default_rng(2027)
        lay_b = sum_kernels.resolve_sum_layout_custom(
            13, "ars", k_masks=1, k_lut=3, base_words=6
        )
        w_b = lay_b.cdf_words + 3 * lay_b.lut_words + 3
        for n in (0, 1, 17, 4096):
            a0 = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(n,), dtype=np.int64)
            )
            dp = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(n,), dtype=np.int64)
            )
            dq = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(n,), dtype=np.int64)
            )
            dr = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(n,), dtype=np.int64)
            )
            sb = jnp.asarray(
                np.stack(
                    [
                        rng.integers(0, 1 << lk, size=(n,), dtype=np.uint32)
                        for lk in lay_b.l_ks
                    ],
                    axis=0,
                )
            )
            blk = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(w_b, n), dtype=np.int64)
            )
            for r0 in (False, True):
                ref = lut2r._bior2r_finish_win_jit(
                    a0, dp, dq, dr, sb, blk, lay_b, r0
                )
                got = lut2r._bior2r_finish_win(
                    a0, dp, dq, dr, sb, blk, lay_b, r0
                )
                np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

        lay_y = sum_kernels.resolve_sum_layout_custom(
            30, "ltz", k_masks=2, k_lut=6, base_words=9
        )
        for one_sided in (False, True):
            k_c = 1 if one_sided else 2
            wx_opts = (False,) if one_sided else (False, True)
            for with_x_mask in wx_opts:
                ln_opts = (
                    (False,) if (one_sided or with_x_mask) else (False, True)
                )
                w_y = (
                    lay_y.cdf_words
                    + (7 if with_x_mask else 5)
                    + 3 * k_c * lay_y.lut_words
                )
                for n in (0, 1, 17, 4096):
                    cf = jnp.asarray(
                        rng.integers(
                            -(1 << 29), 1 << 29, size=(n,), dtype=np.int64
                        )
                    )
                    offs = jnp.asarray(
                        rng.integers(
                            -(1 << 28), 1 << 28, size=(k_c,), dtype=np.int64
                        )
                    )
                    da = jnp.asarray(
                        rng.integers(
                            -(1 << 62), 1 << 62, size=(n,), dtype=np.int64
                        )
                    )
                    db = jnp.asarray(
                        rng.integers(
                            -(1 << 62), 1 << 62, size=(n,), dtype=np.int64
                        )
                    )
                    dx = jnp.asarray(
                        rng.integers(
                            -(1 << 62), 1 << 62, size=(n,), dtype=np.int64
                        )
                    )
                    xs = jnp.asarray(
                        rng.integers(
                            -(1 << 62), 1 << 62, size=(n,), dtype=np.int64
                        )
                    )
                    u32 = np.uint32
                    sc = jnp.asarray(
                        np.stack(
                            [
                                np.stack(
                                    [
                                        rng.integers(
                                            0, 1 << lk, size=(n,), dtype=u32
                                        )
                                        for lk in lay_y.l_ks
                                    ],
                                    axis=0,
                                )
                                for _ in range(k_c)
                            ],
                            axis=0,
                        )
                    )
                    cblk = jnp.asarray(
                        rng.integers(
                            -(1 << 62), 1 << 62, size=(w_y, n), dtype=np.int64
                        )
                    )
                    for left_neg_one in ln_opts:
                        for r0 in (False, True):
                            ref = lut2r._y0_finish_jit(
                                cf,
                                offs,
                                da,
                                db,
                                dx,
                                xs,
                                sc,
                                cblk,
                                lay_y,
                                r0,
                                one_sided,
                                with_x_mask,
                                left_neg_one,
                                25,
                            )
                            got = lut2r._y0_finish(
                                cf,
                                offs,
                                da,
                                db,
                                dx,
                                xs,
                                sc,
                                cblk,
                                lay_y,
                                r0,
                                one_sided,
                                with_x_mask,
                                left_neg_one,
                                25,
                            )
                            np.testing.assert_array_equal(
                                np.asarray(got), np.asarray(ref)
                            )

        lay_f = sum_kernels.resolve_sum_f2_layout(48, 0)
        f2_w = sum_kernels.f2_lut_words(lay_f)
        for n in (0, 1, 11, 64, 65, 4096):
            c6 = jnp.asarray(
                rng.integers(-(1 << 47), 1 << 47, size=(6, n), dtype=np.int64)
            )
            s6 = jnp.asarray(
                np.stack(
                    [
                        np.stack(
                            [
                                rng.integers(
                                    0, 1 << lk, size=(n,), dtype=np.uint32
                                )
                                for lk in lay_f.l_ks
                            ],
                            axis=0,
                        )
                        for _ in range(6)
                    ],
                    axis=0,
                )
            )
            lut6 = jnp.asarray(
                rng.integers(
                    -(1 << 62), 1 << 62, size=(6, f2_w, n), dtype=np.int64
                )
            )
            for r0 in (False, True):
                ref = sum_kernels._sum_f2_output_xor_bits_packed_jit(
                    c6, s6, lut6, lay_f, r0
                )
                got = sum_kernels.sum_f2_output_xor_bits_packed(
                    c6, s6, lut6, lay_f, r0
                )
                np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    def test_bior2r_slice_zero_copy_and_noncontig_windows(self):
        """Contiguous and non-contiguous window slicing in fused R1 JIT."""
        from prix.step import lut2r

        arr = jnp.asarray(np.arange(3 * 5 * 8, dtype=np.int64).reshape(3, 5, 8))
        v_single = lut2r._slice_e_act_jax(arr, (1,), 5, 8)
        self.assertEqual(v_single.shape, (5, 8))
        np.testing.assert_array_equal(np.asarray(v_single), np.asarray(arr[1]))

        v_contig = lut2r._slice_e_act_jax(arr, (0, 1, 2), 5, 8)
        self.assertEqual(v_contig.shape, (15, 8))
        np.testing.assert_array_equal(
            np.asarray(v_contig), np.asarray(arr).reshape(15, 8)
        )

        v_noncontig = lut2r._slice_e_act_jax(arr, (0, 2), 5, 8)
        self.assertEqual(v_noncontig.shape, (10, 8))
        np.testing.assert_array_equal(
            np.asarray(v_noncontig),
            np.concatenate([np.asarray(arr[0]), np.asarray(arr[2])], axis=0),
        )

        # 2PC online-dealer run with middle j==0 window: jd=(12, 0, 16).
        ys = _run_step(_party_bior2r_noncontig_zero_win, world_size=2)
        self.assertEqual(ys.shape, (3, 5))
        x_np = np.array([0.5, 1.25, 2.5, 16.0, 32.0], dtype=np.float64)
        np.testing.assert_allclose(ys[2, 3:], 1.0 / x_np[3:], atol=1e-2)
        np.testing.assert_allclose(ys[0, 1:3], 1.0 / x_np[1:3], atol=1e-2)


def _party_stage5_ops_inner(layer):
    x_pos = prix.array(
        np.linspace(0.25, 8.0, 16, dtype=np.float64),
        src=0,
    )
    x_act = prix.array(
        np.linspace(-3.5, 3.5, 16, dtype=np.float64),
        src=0,
    )
    x_mat = prix.array(
        np.arange(3 * 13, dtype=np.float64).reshape(3, 13) * 0.25 - 2.0,
        src=0,
    )
    y_inv = x_pos.inv_sqrt()
    y_gelu = x_act.gelu()
    y_exp = (x_act - 3.5).exp()
    y_max = x_mat.max(dim=-1, return_argmax=False)

    x_b = prix.array(
        np.linspace(-1.0, 1.0, 2 * 4 * 64, dtype=np.float64).reshape(2, 4, 64),
        src=0,
    )
    y_b = layer(x_b)
    return {
        "inv": np.asarray(y_inv.reconstruct()),
        "gelu": np.asarray(y_gelu.reconstruct()),
        "exp": np.asarray(y_exp.reconstruct()),
        "max": np.asarray(y_max.reconstruct()),
        "bert": np.asarray(y_b.reconstruct()),
    }


def _party_stage5_ops(kind="online", bundle_dir=None):
    import prix.dealer as dealer
    from prix.models.bert import BertLayer

    np.random.seed(123)
    layer = BertLayer(64, 4, eps=1e-12)
    layer.make_private(src=0)
    if kind == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            return _party_stage5_ops_inner(layer)
    if kind == "files":
        r = comm.get().get_rank()
        setup = bundle_gen.load(f"{bundle_dir}/setup_party{r}.prixpre")
        dealer.bind_setup(setup)
        pre = bundle_gen.prepare(
            bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
        )
        with bundle_replay.replay(pre):
            return _party_stage5_ops_inner(layer)
    return _party_stage5_ops_inner(layer)


def _trace_stage5_ops():
    return _party_stage5_ops()


class TestStage5Optimizations(unittest.TestCase):
    """Bit-exact parity and 2PC regressions for Stage 5 CPU optimizations."""

    def test_vaes256_ctr_parity(self):
        import ctypes

        from prix.runtime.csrc_loader import _get_aes_lib

        lib = _get_aes_lib()
        if lib is None or lib.prix_aes_vaes() == 0:
            self.skipTest("VAES not available on this host")
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        rng = np.random.default_rng(501)
        seed = rng.integers(0, 1 << 63, size=2, dtype=np.uint64)
        saved = os.environ.get("PRIX_DISABLE_VAES")
        try:
            for off in (0, 1, 2, 7, 15, 16, 17):
                for n in (0, 1, 7, 15, 16, 17, 63, 64, 65, 257):
                    out_vaes = np.empty((n,), dtype=np.uint64)
                    out_aesni = np.empty((n,), dtype=np.uint64)
                    os.environ.pop("PRIX_DISABLE_VAES", None)
                    lib.prix_aes128_ctr_u64(
                        int(seed[0]),
                        int(seed[1]),
                        off,
                        out_vaes.ctypes.data_as(u64_p),
                        n,
                    )
                    os.environ["PRIX_DISABLE_VAES"] = "1"
                    lib.prix_aes128_ctr_u64(
                        int(seed[0]),
                        int(seed[1]),
                        off,
                        out_aesni.ctypes.data_as(u64_p),
                        n,
                    )
                    np.testing.assert_array_equal(
                        out_vaes, out_aesni, err_msg=f"off={off} n={n}"
                    )
        finally:
            if saved is None:
                os.environ.pop("PRIX_DISABLE_VAES", None)
            else:
                os.environ["PRIX_DISABLE_VAES"] = saved

    def test_lut_dot_simd_ffi_parity(self):
        from prix import protocols

        rng = np.random.default_rng(502)
        for k_wins in (1, 3, 7):
            rows_per_win = 17
            n_rows = k_wins * rows_per_win
            for size in (8, 16, 32, 64, 128, 37):
                oh = jnp.asarray(
                    rng.integers(-(1 << 60), 1 << 60, size=(n_rows, size)),
                    dtype=jnp.int64,
                )
                for z_dt in (np.int64, np.int32, np.uint32):
                    lo = 0 if z_dt is np.uint32 else -1000
                    z_np = rng.integers(lo, 1000, size=(n_rows,), dtype=z_dt)
                    z = jnp.asarray(z_np)
                    z_i64 = z.astype(jnp.int64)
                    sh = (
                        z_i64 & jnp.int64(size - 1)
                        if (size & (size - 1)) == 0
                        else z_i64 % size
                    )
                    for m_tables in (1, 2, 3, 4):
                        tbls = jnp.asarray(
                            rng.integers(
                                -(1 << 60),
                                1 << 60,
                                size=(k_wins, m_tables, size),
                            ),
                            dtype=jnp.int64,
                        )
                        got = protocols._lut_dot_cpu_ffi(
                            oh, z, tbls, n_rows, k_wins, m_tables, size
                        )
                        if k_wins == 1:
                            ref = jnp.stack(
                                protocols._lut_dot_1win(oh, sh, tbls[0]), axis=0
                            )
                        else:
                            ref = jnp.stack(
                                protocols._lut_dot_multi(oh, sh, tbls), axis=0
                            )
                        np.testing.assert_array_equal(
                            np.asarray(got),
                            np.asarray(ref),
                            err_msg=(
                                f"k={k_wins} m={m_tables} s={size} dt={z_dt}"
                            ),
                        )

    def test_sim_dealer_ffi_bit_exact_parity(self):
        from prix.dealer import kernels as dk
        from prix.runtime.csrc_loader import ensure_aes_ctr_ffi
        from prix.runtime.csrc_loader import ensure_step_sum_prg_ffi

        self.assertTrue(ensure_aes_ctr_ffi())
        self.assertTrue(ensure_step_sum_prg_ffi())
        rng = np.random.default_rng(503)
        s_loc = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))
        s0 = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))
        s1 = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))
        for r0 in (False, True):
            for n in (1, 7, 17, 65, 129):
                # 1. radix-4 max
                ref_r4 = dk._sim_step_radix4_max_jit(
                    13, 101, 203, s_loc, s0, s1, (n,), 48, 0, r0
                )
                got_r4 = dk._sim_step_radix4_max_ffi_jit(
                    13, 101, 203, s_loc, s0, s1, (n,), 48, 0, r0
                )
                for idx, (g, r) in enumerate(zip(got_r4, ref_r4, strict=True)):
                    np.testing.assert_array_equal(
                        np.asarray(g),
                        np.asarray(r),
                        err_msg=f"radix4 idx={idx} r0={r0} n={n}",
                    )

                # 2. y0 gate (s_in=0/7, one_sided / with_x_mask)
                for one_sided, wx, s_in in (
                    (True, False, 0),
                    (False, True, 0),
                    (False, False, 7),
                ):
                    k_c = 1 if one_sided else 2
                    ref_y0 = dk._sim_step_y0_gate_jit(
                        17,
                        211,
                        313,
                        s_loc,
                        s0,
                        s1,
                        n,
                        64,
                        13,
                        30,
                        k_c,
                        s_in,
                        wx,
                        0,
                        r0,
                    )
                    got_y0 = dk._sim_step_y0_gate_ffi_jit(
                        17,
                        211,
                        313,
                        s_loc,
                        s0,
                        s1,
                        n,
                        64,
                        13,
                        30,
                        k_c,
                        s_in,
                        wx,
                        0,
                        r0,
                    )
                    for idx, (g, r) in enumerate(
                        zip(got_y0, ref_y0, strict=True)
                    ):
                        if r is None:
                            self.assertIsNone(g)
                        else:
                            np.testing.assert_array_equal(
                                np.asarray(g),
                                np.asarray(r),
                                err_msg=(
                                    f"y0 idx={idx} r0={r0} n={n} s_in={s_in}"
                                ),
                            )

                # 3. bior2r
                for jd, k_c in (((12, 0, 16), 2), ((13, 13), 0)):
                    ref_b2 = dk._sim_step_bior2r_jit(
                        19, 401, 503, s_loc, s0, s1, n, jd, 64, 30, k_c, 0, r0
                    )
                    got_b2 = dk._sim_step_bior2r_ffi_jit(
                        19, 401, 503, s_loc, s0, s1, n, jd, 64, 30, k_c, 0, r0
                    )
                    self.assertEqual(len(got_b2), len(ref_b2))
                    for idx in (0, 1, 2):
                        np.testing.assert_array_equal(
                            np.asarray(got_b2[idx]), np.asarray(ref_b2[idx])
                        )
                    for g_b, r_b in zip(got_b2[3], ref_b2[3], strict=True):
                        np.testing.assert_array_equal(
                            np.asarray(g_b), np.asarray(r_b)
                        )
                    for g_b, r_b in zip(got_b2[4], ref_b2[4], strict=True):
                        np.testing.assert_array_equal(
                            np.asarray(g_b), np.asarray(r_b)
                        )
                    for idx in (5, 6):
                        if ref_b2[idx] is None:
                            self.assertIsNone(got_b2[idx])
                        else:
                            np.testing.assert_array_equal(
                                np.asarray(got_b2[idx]), np.asarray(ref_b2[idx])
                            )

    def test_finish_cache_tiled_parallel_parity(self):
        from prix.step import lut2r

        rng = np.random.default_rng(504)
        lay_b = sum_kernels.resolve_sum_layout_custom(
            13, "ars", k_masks=1, k_lut=3, base_words=6
        )
        w_b = lay_b.cdf_words + 3 * lay_b.lut_words + 3
        lay_y = sum_kernels.resolve_sum_layout_custom(
            30, "ltz", k_masks=2, k_lut=6, base_words=9
        )
        w_y = lay_y.cdf_words + 7 + 6 * lay_y.lut_words

        for n in (1, 63, 64, 65, 129, 2500):
            a0 = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
            )
            dp = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
            )
            dq = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
            )
            dr = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
            )
            sb = jnp.asarray(
                np.stack(
                    [
                        rng.integers(0, 1 << lk, size=n, dtype=np.uint32)
                        for lk in lay_b.l_ks
                    ],
                    axis=0,
                )
            )
            blk = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(w_b, n), dtype=np.int64)
            )
            for r0 in (False, True):
                np.testing.assert_array_equal(
                    np.asarray(
                        lut2r._bior2r_finish_win(
                            a0, dp, dq, dr, sb, blk, lay_b, r0
                        )
                    ),
                    np.asarray(
                        lut2r._bior2r_finish_win_jit(
                            a0, dp, dq, dr, sb, blk, lay_b, r0
                        )
                    ),
                )

            cf = jnp.asarray(
                rng.integers(-(1 << 29), 1 << 29, size=n, dtype=np.int64)
            )
            offs = jnp.asarray([-4096, 4096], dtype=np.int64)
            da = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
            )
            db = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
            )
            dx = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
            )
            xs = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
            )
            sc = jnp.asarray(
                np.stack(
                    [
                        np.stack(
                            [
                                rng.integers(
                                    0, 1 << lk, size=n, dtype=np.uint32
                                )
                                for lk in lay_y.l_ks
                            ],
                            axis=0,
                        )
                        for _ in range(2)
                    ],
                    axis=0,
                )
            )
            cblk = jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=(w_y, n), dtype=np.int64)
            )
            for r0 in (False, True):
                np.testing.assert_array_equal(
                    np.asarray(
                        lut2r._y0_finish(
                            cf,
                            offs,
                            da,
                            db,
                            dx,
                            xs,
                            sc,
                            cblk,
                            lay_y,
                            r0,
                            False,
                            True,
                            False,
                            25,
                        )
                    ),
                    np.asarray(
                        lut2r._y0_finish_jit(
                            cf,
                            offs,
                            da,
                            db,
                            dx,
                            xs,
                            sc,
                            cblk,
                            lay_y,
                            r0,
                            False,
                            True,
                            False,
                            25,
                        )
                    ),
                )

    def test_step_and_step_prob_dealer_and_c_parity(self):
        from benchmarks.variants_ablation import ABLATION_VARIANTS
        from prix import dealer

        sp_ov = dict(ABLATION_VARIANTS["step_prob"][1])
        saved_c = os.environ.get("PRIX_DISABLE_STEP_C")
        try:
            for label, base_ov in (("step", {}), ("step_prob", sp_ov)):
                os.environ["PRIX_DISABLE_STEP_C"] = "0"
                sim_c1 = _run_step(
                    _party_stage5_ops,
                    world_size=2,
                    overrides={
                        **base_ov,
                        "mpc.dealer": "simulated",
                        "mpc.simulated_dealer": True,
                    },
                )
                os.environ["PRIX_DISABLE_STEP_C"] = "1"
                sim_c0 = _run_step(
                    _party_stage5_ops,
                    world_size=2,
                    overrides={
                        **base_ov,
                        "mpc.dealer": "simulated",
                        "mpc.simulated_dealer": True,
                    },
                )
                os.environ["PRIX_DISABLE_STEP_C"] = "0"
                online_c1 = _run_step(
                    _party_stage5_ops, world_size=2, overrides=base_ov
                )

                with tempfile.TemporaryDirectory() as tmp:
                    os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(
                        tmp, "ledger.db"
                    )
                    try:
                        cfg.set_mode("step")
                        with cfg.temp_override(base_ov):
                            tr = dealer.trace(_trace_stage5_ops, world_size=2)
                        cfg.set_mode("step")
                        with cfg.temp_override(
                            {**base_ov, "mpc.dealer": "offline"}
                        ):
                            off_res = prix.run(
                                _party_stage5_ops,
                                "offline",
                                world_size=2,
                                dealer=dealer.Job(tr, n=1),
                            )
                    finally:
                        os.environ.pop("PRIX_BUNDLE_LEDGER", None)

                    cfg.set_mode("step")
                    with cfg.temp_override(base_ov):
                        tr_f = bundle_gen.trace(_trace_stage5_ops, world_size=2)
                        setup_f, bundles_f = bundle_gen.generate(tr_f, n=1)
                        bundle_gen.write_bundles(setup_f, bundles_f, tmp)
                    files_res = _run_step(
                        _party_stage5_ops,
                        "files",
                        tmp,
                        overrides={**base_ov, "mpc.dealer": "files"},
                    )

                for k in ("inv", "gelu", "exp", "max", "bert"):
                    if label == "step":
                        np.testing.assert_array_equal(
                            sim_c1[k],
                            sim_c0[k],
                            err_msg=f"{label} sim C parity {k}",
                        )
                    else:
                        np.testing.assert_allclose(
                            sim_c1[k],
                            sim_c0[k],
                            atol=1.5e-2,
                            rtol=1e-2,
                            err_msg=f"{label} sim C parity {k}",
                        )
                    np.testing.assert_allclose(
                        off_res[k],
                        online_c1[k],
                        atol=1.5e-2,
                        rtol=1e-2,
                        err_msg=f"{label} offline parity {k}",
                    )
                    np.testing.assert_allclose(
                        files_res[k],
                        online_c1[k],
                        atol=1.5e-2,
                        rtol=1e-2,
                        err_msg=f"{label} files parity {k}",
                    )
        finally:
            if saved_c is None:
                os.environ.pop("PRIX_DISABLE_STEP_C", None)
            else:
                os.environ["PRIX_DISABLE_STEP_C"] = saved_c


def _run_with_dealer_kind(inner_fn, kind="online", bundle_dir=None):
    import prix.dealer as dealer

    if kind == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            return inner_fn()
    if kind == "files":
        r = comm.get().get_rank()
        setup = bundle_gen.load(f"{bundle_dir}/setup_party{r}.prixpre")
        dealer.bind_setup(setup)
        pre = bundle_gen.prepare(
            bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
        )
        with bundle_replay.replay(pre):
            return inner_fn()
    return inner_fn()


def _party_stage6_y0_multi_inner(rn):
    """Test step_y0_multi_gate on inv_sqrt + reciprocal across boundaries."""
    from prix.step import lut2r

    c = comm.get()
    c.reset_communication_stats()
    # Cover boundaries (3.99, 15.99, 63.99, 255.9, 4095, 65526) + tails
    x_isq_np = np.asarray(
        [
            1e-5,
            2.0**-16,
            0.05,
            0.25,
            0.99,
            1.0,
            3.99,
            15.99,
            63.99,
            255.9,
            4095.0,
            65526.0,
            1e5,
        ],
        dtype=np.float32,
    )
    x_isq = prix.array(x_isq_np, src=0)
    c.reset_communication_stats()
    y_isq = x_isq.inv_sqrt()
    isq_stats = (int(c.comm_rounds), int(c.comm_bytes))

    # Scaled out_scale != 1.0 + s_in > 0 path matching RMSNorm (d=768).
    rng = np.random.default_rng(606)
    x_rn_np = rng.normal(0.0, 1.5, size=(1, 8, 768)).astype(np.float32)
    _ = rn(prix.array(x_rn_np, src=0))
    c.reset_communication_stats()
    rn_out = rn(prix.array(x_rn_np, src=0))
    rn_stats = (int(c.comm_rounds), int(c.comm_bytes))

    # Reciprocal (at_least_one=True, saturate=False) with boundary inputs
    x_rec_np = np.asarray(
        [1.0, 1.5, 3.99, 4.0, 15.98675, 16.0, 63.73684, 64.0, 100.0, 127.0],
        dtype=np.float32,
    )
    with cfg.temp_override(
        {
            "functions.reciprocal.lut_max_bits": 8,
            "functions.reciprocal.range_scales": [6, 4, 2, 0],
            "functions.reciprocal.saturate": False,
        }
    ):
        x_rec = prix.array(x_rec_np, src=0)
        c.reset_communication_stats()
        y_rec = x_rec.reciprocal(at_least_one=True)
        rec_stats = (int(c.comm_rounds), int(c.comm_bytes))

    # Multi-window with a j_k == 0 finest bin:
    # max=4, S=16 => e=14 gives jd=0 ([2^-16, 2^-12)).
    x_fine_np = np.asarray(
        [2.0**-15, 2.0**-14, 2.0**-13, 1.0, 2.5, 3.5], dtype=np.float32
    )
    y_fine = lut2r.step_y0_multi_gate(
        prix.array(x_fine_np, src=0),
        "inv_sqrt",
        2,
        (0, 14),
        16,
        [2.0**-12, 4.0, 2.0**-16],
        20,
        x_hi_out=0.5,
        x_lo_out=256.0,
        saturate=True,
    )

    return {
        "x_isq": x_isq_np,
        "y_isq": np.asarray(y_isq.reconstruct()),
        "isq_stats": isq_stats,
        "x_rn": x_rn_np,
        "rn_out": np.asarray(rn_out.reconstruct()),
        "rn_stats": rn_stats,
        "x_rec": x_rec_np,
        "y_rec": np.asarray(y_rec.reconstruct()),
        "rec_stats": rec_stats,
        "x_fine": x_fine_np,
        "y_fine": np.asarray(y_fine.reconstruct()),
    }


def _party_stage6_y0_multi(kind="online", bundle_dir=None):
    rn = prix.nn.RMSNorm(768)
    rn.make_private(src=0)
    return _run_with_dealer_kind(
        lambda: _party_stage6_y0_multi_inner(rn),
        kind=kind,
        bundle_dir=bundle_dir,
    )


def _trace_stage6_y0_multi():
    return _party_stage6_y0_multi()


def _party_stage6_radix8_inner():
    from prix.step import comparisons as step_comparisons

    c = comm.get()
    rng = np.random.default_rng(607)
    # Direct step_max_radix8 on normal, all-equal, duplicate ties & negatives
    x8_np = rng.normal(0.0, 4.0, size=(8, 17)).astype(np.float32)
    x8_np[:, 0] = 2.75
    x8_np[0, 1] = 8.5
    x8_np[7, 1] = 8.5
    x8_np[:, 2] = -np.abs(x8_np[:, 2]) - 1.0
    xs = [prix.array(x8_np[i], src=0) for i in range(8)]
    c.reset_communication_stats()
    y8 = step_comparisons.step_max_radix8(*xs)
    stats8 = (int(c.comm_rounds), int(c.comm_bytes))

    # Empty n=0 check
    z8 = [prix.array(np.zeros((0,), dtype=np.float32), src=0) for _ in range(8)]
    y0 = step_comparisons.step_max_radix8(*z8)

    # Reduction tree across m in (5, 6, 7, 8, 32, 128)
    tree_out = {}
    tree_ref = {}
    tree_stats = {}
    for m in (5, 6, 7, 8, 32, 128):
        arr_np = rng.normal(0.0, 2.0, size=(4, m)).astype(np.float32)
        if m == 5:
            arr_np[0, :] = 1.25  # all-equal padded row
        arr = prix.array(arr_np, src=0)
        c.reset_communication_stats()
        ym = arr.max(-1, keepdim=False, return_argmax=False)
        tree_stats[m] = (int(c.comm_rounds), int(c.comm_bytes))
        tree_out[m] = np.asarray(ym.reconstruct())
        tree_ref[m] = arr_np.max(axis=-1)

    return {
        "y8": np.asarray(y8.reconstruct()),
        "ref8": x8_np.max(axis=0),
        "stats8": stats8,
        "y0_shape": tuple(y0.size()),
        "tree_out": tree_out,
        "tree_ref": tree_ref,
        "tree_stats": tree_stats,
    }


def _party_stage6_radix8(kind="online", bundle_dir=None):
    return _run_with_dealer_kind(
        _party_stage6_radix8_inner, kind=kind, bundle_dir=bundle_dir
    )


def _trace_stage6_radix8():
    return _party_stage6_radix8()


def _make_small_llama():
    from prix.models.llama import Llama

    return Llama(128, 32, 1, 4, 64, 32, 1.0, 64).layers[0]


def _make_small_gemma():
    from prix.models.modern import DecoderBlock
    from prix.models.modern import DecoderConfig

    small_cfg = DecoderConfig(
        "Gemma3-Small",
        dim=64,
        n_heads=4,
        n_kv_heads=1,
        head_dim=32,
        ffn_dim=128,
        n_layers=1,
        act="gelu_tanh",
        qk_norm=True,
        sandwich_norm=True,
        query_scale=32**-0.5,
        rope_theta=1e6,
    )
    return DecoderBlock(small_cfg)


def _party_stage6_blocks():
    rng = np.random.default_rng(608)
    c = comm.get()
    res = {}
    for name, ctor, shp in (
        ("llama", _make_small_llama, (1, 16, 128)),
        ("gemma", _make_small_gemma, (1, 16, 64)),
    ):
        m = ctor()
        x_np = rng.normal(0.0, 0.5, size=shp).astype(np.float32)
        ref = np.asarray(m(jnp.asarray(x_np)))
        m.make_private(src=0)
        x_a = prix.array(x_np, src=0)
        # Warmup static weight mask openings before counting rounds
        _ = m(x_a)
        c.reset_communication_stats()
        out = m(x_a)
        stats = (int(c.comm_rounds), int(c.comm_bytes))
        got = np.asarray(out.reconstruct())
        mae = float(np.mean(np.abs(got - ref)))
        nmae = mae / max(1e-6, float(np.mean(np.abs(ref))))
        res[name] = (stats, nmae)
    return res


class TestStage6ProtocolRounds(unittest.TestCase):
    """Regressions for Stage 6 protocol round reductions (step + step_prob)."""

    def test_security_step_never_activates_y0_multi(self):
        from prix.step import lut2r

        with cfg.temp_override({"encoder.matmul_defer_shift": True}):
            cfg.set_mode("step")
            cfg.encoder.matmul_defer_shift = True
            m = cost_model.meta_array((16,), precision=16)
            self.assertFalse(
                lut2r.step_y0_multi_gate_active(
                    m,
                    "inv_sqrt",
                    256,
                    (24, 20, 16, 12, 8, 4, 0),
                    34,
                    k_cmp=8,
                )
            )
            self.assertFalse(
                lut2r.step_y0_multi_gate_active(
                    m,
                    "reciprocal",
                    64,
                    (18, 16, 14, 12),
                    34,
                    k_cmp=3,
                )
            )
            est_isq = cost_model.estimate_cost(
                lambda: cost_model.meta_array((16,), precision=16).inv_sqrt(),
                world_size=2,
                mode="step",
            )
            self.assertEqual(est_isq.rounds, 3)

    def test_y0_multi_gate_accuracy_and_4dealer_parity(self):
        from benchmarks.variants_ablation import ABLATION_VARIANTS
        from prix import dealer

        sp_ov = dict(ABLATION_VARIANTS["step_prob"][1])
        on_res = _run_step(
            _party_stage6_y0_multi, world_size=2, overrides=sp_ov
        )
        sim_res = _run_step(
            _party_stage6_y0_multi,
            world_size=2,
            overrides={
                **sp_ov,
                "mpc.dealer": "simulated",
                "mpc.simulated_dealer": True,
            },
        )
        ws3_res = _run_step(
            _party_stage6_y0_multi,
            world_size=3,
            overrides={
                **sp_ov,
                "mpc.dealer": "simulated",
                "mpc.simulated_dealer": True,
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger.db")
            try:
                cfg.set_mode("step")
                with cfg.temp_override(sp_ov):
                    tr = dealer.trace(_trace_stage6_y0_multi, world_size=2)
                cfg.set_mode("step")
                with cfg.temp_override(
                    {
                        **sp_ov,
                        "mpc.dealer": "offline",
                        "communicator.verbose": True,
                    }
                ):
                    off_res = prix.run(
                        _party_stage6_y0_multi,
                        "offline",
                        world_size=2,
                        dealer=dealer.Job(tr, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)
            cfg.set_mode("step")
            with cfg.temp_override(sp_ov):
                tr_f = bundle_gen.trace(_trace_stage6_y0_multi, world_size=2)
                setup_f, bundles_f = bundle_gen.generate(tr_f, n=1)
                bundle_gen.write_bundles(setup_f, bundles_f, tmp)
            files_res = _run_step(
                _party_stage6_y0_multi,
                "files",
                tmp,
                overrides={**sp_ov, "mpc.dealer": "files"},
            )

        self.assertEqual(on_res["isq_stats"][0], 2)
        self.assertEqual(on_res["rec_stats"][0], 2)
        self.assertEqual(on_res["rn_stats"][0], 5)
        for name, res in (
            ("online", on_res),
            ("sim", sim_res),
            ("offline", off_res),
            ("files", files_res),
            ("ws3", ws3_res),
        ):
            self.assertEqual(res["isq_stats"][0], 2, name)
            self.assertEqual(res["rec_stats"][0], 2, name)
            if name != "ws3":
                self.assertEqual(res["isq_stats"], on_res["isq_stats"], name)
                self.assertEqual(res["rec_stats"], on_res["rec_stats"], name)
                self.assertEqual(res["rn_stats"], on_res["rn_stats"], name)

            ref_isq = 1.0 / np.sqrt(np.clip(res["x_isq"], 2.0**-16, 65536.0))
            np.testing.assert_allclose(
                res["y_isq"],
                ref_isq,
                rtol=1.5e-2,
                atol=5e-3,
                err_msg=f"{name}/isq",
            )
            ref_rec = 1.0 / res["x_rec"]
            np.testing.assert_allclose(
                res["y_rec"],
                ref_rec,
                rtol=1e-2,
                atol=2e-3,
                err_msg=f"{name}/rec",
            )
            ref_rn = res["x_rn"] / np.sqrt(
                np.mean(res["x_rn"] ** 2, axis=-1, keepdims=True) + 1e-5
            )
            np.testing.assert_allclose(
                res["rn_out"], ref_rn, atol=5e-3, err_msg=f"{name}/rmsnorm"
            )
            ref_fine = 1.0 / np.sqrt(np.clip(res["x_fine"], 2.0**-16, 4.0))
            np.testing.assert_allclose(
                res["y_fine"],
                ref_fine,
                rtol=1e-2,
                atol=5e-3,
                err_msg=f"{name}/fine",
            )

        # Symbolic == live parity for inv_sqrt & reciprocal
        est_isq = cost_model.estimate_cost(
            lambda: cost_model.meta_array((13,), precision=16).inv_sqrt(),
            world_size=2,
            mode="step",
            overrides=sp_ov,
        )
        self.assertEqual(
            (est_isq.rounds, est_isq.online_bytes), on_res["isq_stats"]
        )

    def test_step_max_radix8_accuracy_and_4dealer_parity(self):
        from prix import dealer
        from prix.step import comparisons as step_comparisons

        on_res = _run_step(_party_stage6_radix8, world_size=2)
        sim_res = _run_step(
            _party_stage6_radix8,
            world_size=2,
            overrides={"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        )
        ws3_res = _run_step(
            _party_stage6_radix8,
            world_size=3,
            overrides={"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        )
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger.db")
            try:
                cfg.set_mode("step")
                tr = dealer.trace(_trace_stage6_radix8, world_size=2)
                cfg.set_mode("step")
                with cfg.temp_override(
                    {"mpc.dealer": "offline", "communicator.verbose": True}
                ):
                    off_res = prix.run(
                        _party_stage6_radix8,
                        "offline",
                        world_size=2,
                        dealer=dealer.Job(tr, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)
            cfg.set_mode("step")
            tr_f = bundle_gen.trace(_trace_stage6_radix8, world_size=2)
            setup_f, bundles_f = bundle_gen.generate(tr_f, n=1)
            bundle_gen.write_bundles(setup_f, bundles_f, tmp)
            files_res = _run_step(
                _party_stage6_radix8,
                "files",
                tmp,
                overrides={"mpc.dealer": "files"},
            )

        for name, res in (
            ("online", on_res),
            ("sim", sim_res),
            ("offline", off_res),
            ("files", files_res),
            ("ws3", ws3_res),
        ):
            self.assertEqual(res["stats8"][0], 3, name)
            self.assertEqual(res["y0_shape"], (0,), name)
            np.testing.assert_allclose(
                res["y8"], res["ref8"], atol=1e-4, err_msg=f"{name}/r8"
            )
            if name != "ws3":
                self.assertEqual(res["stats8"], on_res["stats8"], name)
            exp_tree = {5: 3, 6: 3, 7: 3, 8: 3, 32: 6, 128: 9}
            for m, exp_r in exp_tree.items():
                self.assertEqual(
                    res["tree_stats"][m][0], exp_r, f"{name}/m={m}"
                )
                if name != "ws3":
                    self.assertEqual(
                        res["tree_stats"][m],
                        on_res["tree_stats"][m],
                        f"{name}/m={m}",
                    )
                np.testing.assert_allclose(
                    res["tree_out"][m],
                    res["tree_ref"][m],
                    atol=1e-4,
                    err_msg=f"{name}/m={m}",
                )

        est_r8 = cost_model.estimate_cost(
            lambda: step_comparisons.step_max_radix8(
                *[cost_model.meta_array((17,), precision=16) for _ in range(8)]
            ),
            world_size=2,
            mode="step",
        )
        self.assertEqual((est_r8.rounds, est_r8.online_bytes), on_res["stats8"])

    def test_transformer_blocks_round_reductions_and_parity(self):
        from benchmarks.variants_ablation import ABLATION_VARIANTS
        from prix.models.bert import BertLayer
        from prix.models.llama import Llama
        from prix.models.modern import GEMMA3_270M
        from prix.models.modern import DecoderBlock

        sp_ov = dict(ABLATION_VARIANTS["step_prob"][1])

        # Full-size symbolic verification for all 3 target architectures
        def _bert():
            with cost_model.meta_init():
                m = BertLayer(768, 12, eps=1e-12)
            m.make_private(src=0)
            return m(cost_model.meta_array((1, 128, 768)))

        def _llama():
            with cost_model.meta_init():
                m = Llama(2048, 32, 1, 8, 256, 256, 1.5, 128).layers[0]
            m.make_private(src=0)
            return m(cost_model.meta_array((1, 128, 2048)))

        def _gemma():
            with cost_model.meta_init():
                m = DecoderBlock(GEMMA3_270M)
            m.make_private(src=0)
            return m(cost_model.meta_array((1, 128, 640)))

        expected_full = (
            ("bert", _bert, 54, 36),
            ("llama", _llama, 59, 37),
            ("gemma", _gemma, 86, 54),
        )
        for name, fn, exp_step, exp_sp in expected_full:
            est_s = cost_model.estimate_cost(fn, world_size=2, mode="step")
            est_p = cost_model.estimate_cost(
                fn, world_size=2, mode="step", overrides=sp_ov
            )
            self.assertEqual(est_s.rounds, exp_step, f"{name}/step")
            self.assertEqual(est_p.rounds, exp_sp, f"{name}/step_prob")

        # Live 2PC accuracy + live==symbolic parity on small blocks
        for label, ov in (("step", {}), ("step_prob", sp_ov)):
            live = _run_step(
                _party_stage6_blocks,
                world_size=2,
                overrides={
                    **ov,
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            )
            for bname, ctor, shp in (
                ("llama", _make_small_llama, (1, 16, 128)),
                ("gemma", _make_small_gemma, (1, 16, 64)),
            ):

                def _sym_blk(c=ctor, s=shp):
                    with cost_model.meta_init():
                        m = c()
                    m.make_private(src=0)
                    return m(cost_model.meta_array(s))

                est = cost_model.estimate_cost(
                    _sym_blk, world_size=2, mode="step", overrides=ov
                )
                stats, nmae = live[bname]
                self.assertEqual(stats[0], est.rounds, f"{label}/{bname}")
                self.assertEqual(stats[1], est.online_bytes, f"{label}/{bname}")
                self.assertLess(nmae, 2e-2, f"{label}/{bname} nmae={nmae}")


def _make_seeded_online_dealer(ws: int, seed_base: int = 700):
    from prix.dealer.online_server import OnlineDealerServer
    from prix.random import PRNGGenerator
    from prix.random import seed_to_key

    srv = OnlineDealerServer.__new__(OnlineDealerServer)
    srv.dealer_group = None
    srv._weight_masks = {}
    srv._weight_view_cache = {}
    srv._pending_fusefss_r = []
    srv._local_gen = PRNGGenerator(
        seed=seed_to_key(
            int(seed_base + 999).to_bytes(16, "little", signed=False)
        )
    )
    srv.generators = [
        PRNGGenerator(
            seed=seed_to_key(
                int(seed_base + i).to_bytes(16, "little", signed=False)
            )
        )
        for i in range(ws)
    ]
    return srv


def _party_stage7_ops_inner(m, x_np, ref):
    c = comm.get()
    rng = np.random.default_rng(701)

    x_a = prix.array(x_np, src=0)
    _ = m(x_a)
    c.reset_communication_stats()
    y = m(x_a)
    bert_stats = (int(c.comm_rounds), int(c.comm_bytes))
    got = np.asarray(y.reconstruct())
    nmae = float(np.mean(np.abs(got - ref)) / (np.mean(np.abs(ref)) + 1e-12))

    # Standard step exp precision + softmax_matmul check
    x_exp_np = rng.uniform(-6.0, 0.0, size=(4, 8)).astype(np.float32)
    x_exp = prix.array(x_exp_np, src=0)
    ex = x_exp.exp()
    sm = x_exp.softmax(axis=-1)
    max_v = x_exp.max(-1, keepdim=False, return_argmax=False)
    prod = (x_exp * x_exp).sum(-1)
    ex_ref = np.exp(x_exp_np)
    sm_num = np.exp(x_exp_np - np.max(x_exp_np, axis=-1, keepdims=True))
    sm_ref = sm_num / np.sum(sm_num, axis=-1, keepdims=True)
    return {
        "bert_stats": bert_stats,
        "bert_nmae": nmae,
        "ex_prec": int(ex.precision),
        "ex_val": np.asarray(ex.reconstruct()),
        "ex_ref": ex_ref,
        "sm_val": np.asarray(sm.reconstruct()),
        "sm_ref": sm_ref,
        "max_val": np.asarray(max_v.reconstruct()),
        "max_ref": x_exp_np.max(axis=-1),
        "prod_val": np.asarray(prod.reconstruct()),
        "prod_ref": (x_exp_np * x_exp_np).sum(axis=-1),
    }


def _party_stage7_ops(kind="online", bundle_dir=None):
    from prix.models.bert import BertLayer

    rng = np.random.default_rng(700)
    m = BertLayer(64, 4, eps=1e-12)
    x_np = rng.normal(0.0, 0.5, size=(1, 16, 64)).astype(np.float32)
    ref = np.asarray(m(jnp.asarray(x_np)))
    m.make_private(src=0)
    return _run_with_dealer_kind(
        lambda: _party_stage7_ops_inner(m, x_np, ref),
        kind=kind,
        bundle_dir=bundle_dir,
    )


def _trace_stage7_ops():
    return _party_stage7_ops()


class TestStage7OnlineDealerAndPreproc(unittest.TestCase):
    """Regressions for Stage 7 dealer IPC/kernels and step preproc."""

    def test_c_dealer_kernels_bit_exact_parity(self):
        from prix.runtime.csrc_loader import _get_aes_lib

        if _get_aes_lib() is None:
            self.skipTest("aes_prng C library unavailable")

        prev_disable = os.environ.get("PRIX_DISABLE_STEP_C")
        try:
            with cfg.temp_override({"mpc.prng": "aes128-ni"}):
                for ws in (2, 3):
                    for method_name, call_args in (
                        (
                            "step_y0_multi_gate",
                            (0, 64, (12, 10, 8), 48, 2, False, 0),
                        ),
                        (
                            "step_y0_multi_gate",
                            (37, 64, (12, 10, 8), 48, 2, False, 0),
                        ),
                        (
                            "step_y0_multi_gate",
                            (37, 64, (12, 10, 8), 48, 4, True, 0),
                        ),
                        (
                            "step_y0_multi_gate",
                            (37, 64, (12, 10, 8), 48, 2, False, 8),
                        ),
                        (
                            "step_y0_multi_gate",
                            (37, 64, (12, 10, 8), 48, 4, True, 8),
                        ),
                        ("step_radix8_max", ((0,), 48)),
                        ("step_radix8_max", ((2, 13), 48)),
                        ("prob_trunc", ((0,), 48, 16)),
                        ("prob_trunc", ((5, 7), 48, 16)),
                        ("prob_trunc", ((5, 7), 64, 16)),
                        ("prob_trunc", ((5, 7), 16, 16)),
                        ("bit_mul", ((0,),)),
                        ("bit_mul", ((4, 9),)),
                        ("square", ((0,),)),
                        ("square", ((3, 11),)),
                        ("additive", ((3, 11), (3, 11), "mul")),
                        ("square_and_mul", ((3, 11), (3, 11))),
                    ):
                        os.environ.pop("PRIX_DISABLE_STEP_C", None)
                        srv_c = _make_seeded_online_dealer(ws, seed_base=710)
                        out_c = getattr(srv_c, method_name)(*call_args)

                        os.environ["PRIX_DISABLE_STEP_C"] = "1"
                        srv_py = _make_seeded_online_dealer(ws, seed_base=710)
                        out_py = getattr(srv_py, method_name)(*call_args)

                        c_tup = out_c if isinstance(out_c, tuple) else (out_c,)
                        p_tup = (
                            out_py if isinstance(out_py, tuple) else (out_py,)
                        )
                        self.assertEqual(
                            len(c_tup),
                            len(p_tup),
                            f"ws={ws} {method_name}{call_args}",
                        )
                        msg_base = f"ws={ws} {method_name}{call_args}"
                        for idx, (ca, pa) in enumerate(
                            zip(c_tup, p_tup, strict=True)
                        ):
                            np.testing.assert_array_equal(
                                np.asarray(ca, dtype=np.int64),
                                np.asarray(pa, dtype=np.int64),
                                err_msg=f"{msg_base}[{idx}]",
                            )
        finally:
            if prev_disable is None:
                os.environ.pop("PRIX_DISABLE_STEP_C", None)
            else:
                os.environ["PRIX_DISABLE_STEP_C"] = prev_disable

    def test_dealer_shm_channel_edge_cases(self):
        import multiprocessing as mp
        import threading

        from prix.communicator.process_communicator import _DealerShmChannel

        slot_bytes = 16 * 1024 * 1024
        shm_buf = mp.RawArray("B", 2 * slot_bytes)
        c_send, c_recv = mp.Pipe(duplex=True)
        ch_send = _DealerShmChannel(c_send, shm_buf, slot_bytes)
        ch_recv = _DealerShmChannel(c_recv, shm_buf, slot_bytes)

        rng = np.random.default_rng(707)
        tree_sample = (
            np.arange(12, dtype=np.int64).reshape(3, 4),
            None,
            [np.arange(4, dtype=np.uint64)],
        )
        big_16m = rng.integers(
            -(1 << 62), 1 << 62, size=(2 * 1024 * 1024,), dtype=np.int64
        )
        big_40m = rng.integers(
            -(1 << 62), 1 << 62, size=(5 * 1024 * 1024,), dtype=np.int64
        )
        payloads = [
            np.zeros((0,), dtype=np.int64),
            np.asarray([42], dtype=np.int64),
            tree_sample,
            ("fallback_obj", 123, np.arange(5, dtype=np.int64)),
            big_16m,
            big_40m,
        ]

        received = []
        errs = []

        def _sender():
            try:
                for p in payloads:
                    ch_send.send(p)
            except BaseException as exc:
                errs.append(exc)

        t = threading.Thread(target=_sender, daemon=True)
        t.start()
        for _ in payloads:
            received.append(ch_recv.recv())
        t.join(timeout=30.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(errs, [])

        # Verify bit-exact values and write=False on SHM tree leaves
        for idx, (exp, got) in enumerate(zip(payloads, received, strict=True)):
            if idx == 2:
                self.assertIsInstance(got, tuple)
                self.assertIsNone(got[1])
                self.assertFalse(got[0].flags.writeable)
                self.assertFalse(got[2][0].flags.writeable)
                np.testing.assert_array_equal(got[0], exp[0])
                np.testing.assert_array_equal(got[2][0], exp[2][0])
            elif idx == 3:
                self.assertEqual(got[0], exp[0])
                self.assertEqual(got[1], exp[1])
                np.testing.assert_array_equal(got[2], exp[2])
            else:
                self.assertFalse(got.flags.writeable, f"payload {idx}")
                np.testing.assert_array_equal(got, exp)

    def test_dealer_shm_channel_arena_and_no_aliasing(self):
        import multiprocessing as mp
        import threading

        import jax

        from prix.communicator.process_communicator import _DealerShmChannel

        slot_bytes = 4 * 1024 * 1024
        shm_buf = mp.RawArray("B", 2 * slot_bytes)
        c_send, c_recv = mp.Pipe(duplex=True)
        ch_send = _DealerShmChannel(c_send, shm_buf, slot_bytes)
        ch_recv = _DealerShmChannel(c_recv, shm_buf, slot_bytes)

        rng = np.random.default_rng(708)
        # Call 1 & 2 mix single-slot ("one") and multi-slot ("tree") trees.
        call1 = (
            rng.integers(
                -(1 << 62), 1 << 62, size=(320 * 1024,), dtype=np.int64
            ),
            rng.integers(-(1 << 62), 1 << 62, size=(64,), dtype=np.int64),
            rng.integers(0, 255, size=(2 * 1024 * 1024 + 17,), dtype=np.uint8),
            np.zeros((0,), dtype=np.int64),
        )
        call2 = (
            rng.integers(
                -(1 << 62), 1 << 62, size=(700 * 1024,), dtype=np.int64
            ),
            rng.integers(-(1 << 62), 1 << 62, size=(64,), dtype=np.int64),
            rng.integers(0, 255, size=(2 * 1024 * 1024 + 17,), dtype=np.uint8),
            np.zeros((0,), dtype=np.int64),
        )
        small1 = (
            rng.integers(-(1 << 62), 1 << 62, size=(128,), dtype=np.int64),
            rng.integers(0, 255, size=(512,), dtype=np.uint8),
        )
        small2 = (
            rng.integers(-(1 << 62), 1 << 62, size=(128,), dtype=np.int64),
            rng.integers(0, 255, size=(512,), dtype=np.uint8),
        )
        expected = [small1, call1, small2, call2]

        for to_jax_cpu in (False, True):
            received = []
            errs = []

            def _sender(errs_out=errs):
                try:
                    for item in expected:
                        ch_send.send(item)
                except BaseException as exc:
                    errs_out.append(exc)

            t = threading.Thread(target=_sender, daemon=True)
            t.start()
            for _ in expected:
                received.append(ch_recv.recv(to_jax_cpu=to_jax_cpu))
            t.join(timeout=30.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(errs, [])

            for idx, (exp, got) in enumerate(
                zip(expected, received, strict=True)
            ):
                for j, (ea, ga) in enumerate(zip(exp, got, strict=True)):
                    if to_jax_cpu and j == 0 and ea.nbytes >= (2 << 20):
                        self.assertIsInstance(ga, jax.Array)
                    else:
                        self.assertIsInstance(ga, np.ndarray)
                        self.assertFalse(ga.flags.writeable)
                    np.testing.assert_array_equal(
                        np.asarray(ga),
                        ea,
                        err_msg=f"to_jax_cpu={to_jax_cpu} item={idx}[{j}]",
                    )

    def test_online_dealer_ws3_offline_and_preproc_reductions(self):
        from benchmarks.variants_ablation import ABLATION_VARIANTS
        from prix import dealer
        from prix.models.bert import BertLayer

        sp_ov = dict(ABLATION_VARIANTS["step_prob"][1])

        # Verify symbolic standard step preproc reduction on BertLayer (f=16)
        def _bert_sym():
            with cost_model.meta_init():
                m = BertLayer(768, 12, eps=1e-12)
            m.make_private(src=0)
            return m(cost_model.meta_array((1, 128, 768)))

        est_step_full = cost_model.estimate_cost(
            _bert_sym, world_size=2, mode="step"
        )
        self.assertEqual(est_step_full.rounds, 54)
        self.assertLess(est_step_full.preproc_bytes, 1_019_160_000)

        # Live parity across online, simulated, offline (ws=2) and online (ws=3)
        for label, ov in (("step", {}), ("step_prob", sp_ov)):
            on_res = _run_step(_party_stage7_ops, world_size=2, overrides=ov)
            sim_res = _run_step(
                _party_stage7_ops,
                world_size=2,
                overrides={
                    **ov,
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            )
            ws3_on = _run_step(_party_stage7_ops, world_size=3, overrides=ov)
            if label == "step":
                self.assertEqual(on_res["ex_prec"], 24)
                with tempfile.TemporaryDirectory() as tmp:
                    os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(
                        tmp, "ledger.db"
                    )
                    try:
                        cfg.set_mode("step")
                        tr = dealer.trace(_trace_stage7_ops, world_size=2)
                        cfg.set_mode("step")
                        with cfg.temp_override(
                            {
                                "mpc.dealer": "offline",
                                "communicator.verbose": True,
                            }
                        ):
                            off_res = prix.run(
                                _party_stage7_ops,
                                "offline",
                                world_size=2,
                                dealer=dealer.Job(tr, n=1),
                            )
                    finally:
                        os.environ.pop("PRIX_BUNDLE_LEDGER", None)
                cases = (
                    ("online", on_res),
                    ("sim", sim_res),
                    ("offline", off_res),
                    ("ws3_online", ws3_on),
                )
            else:
                cases = (
                    ("online", on_res),
                    ("sim", sim_res),
                    ("ws3_online", ws3_on),
                )

            def _bert_small_sym():
                with cost_model.meta_init():
                    m = BertLayer(64, 4, eps=1e-12)
                m.make_private(src=0)
                return m(cost_model.meta_array((1, 16, 64)))

            est_small = cost_model.estimate_cost(
                _bert_small_sym, world_size=2, mode="step", overrides=ov
            )
            for dname, res in cases:
                if dname != "ws3_online":
                    self.assertEqual(
                        res["bert_stats"],
                        (est_small.rounds, est_small.online_bytes),
                        f"{label}/{dname}",
                    )
                self.assertLess(res["bert_nmae"], 5e-3, f"{label}/{dname}")
                np.testing.assert_allclose(
                    res["ex_val"],
                    res["ex_ref"],
                    atol=1e-2,
                    err_msg=f"{label}/{dname}/exp",
                )
                np.testing.assert_allclose(
                    res["sm_val"],
                    res["sm_ref"],
                    atol=5e-3,
                    err_msg=f"{label}/{dname}/sm",
                )
                np.testing.assert_allclose(
                    res["max_val"],
                    res["max_ref"],
                    atol=2e-3,
                    err_msg=f"{label}/{dname}/max",
                )
                np.testing.assert_allclose(
                    res["prod_val"],
                    res["prod_ref"],
                    atol=5e-3,
                    err_msg=f"{label}/{dname}/prod",
                )

        # Verify pure-TCP fallback (PRIX_DEALER_SHM=0) parity & accuracy.
        prev_dshm = os.environ.get("PRIX_DEALER_SHM")
        os.environ["PRIX_DEALER_SHM"] = "0"
        try:
            tcp_res = _run_step(_party_stage7_ops, world_size=2)
        finally:
            if prev_dshm is None:
                os.environ.pop("PRIX_DEALER_SHM", None)
            else:
                os.environ["PRIX_DEALER_SHM"] = prev_dshm

        def _bert_tcp_sym():
            with cost_model.meta_init():
                m = BertLayer(64, 4, eps=1e-12)
            m.make_private(src=0)
            return m(cost_model.meta_array((1, 16, 64)))

        est_tcp = cost_model.estimate_cost(
            _bert_tcp_sym, world_size=2, mode="step"
        )
        self.assertEqual(
            tcp_res["bert_stats"], (est_tcp.rounds, est_tcp.online_bytes)
        )
        self.assertLess(tcp_res["bert_nmae"], 5e-3)
        np.testing.assert_allclose(
            tcp_res["sm_val"], tcp_res["sm_ref"], atol=5e-3
        )


def _party_stage8_chacha_ops_inner(m, x_np, ref):
    from prix.nn import GELU
    from prix.nn import SiLU

    c = comm.get()
    rng = np.random.default_rng(801)
    x_a = prix.array(x_np, src=0)
    _ = m(x_a)
    c.reset_communication_stats()
    y = m(x_a)
    bert_stats = (int(c.comm_rounds), int(c.comm_bytes))
    got = np.asarray(y.reconstruct())
    nmae = float(np.mean(np.abs(got - ref)) / (np.mean(np.abs(ref)) + 1e-12))

    x_act_np = rng.uniform(-3.0, 3.0, size=(32,)).astype(np.float32)
    x_act = prix.array(x_act_np, src=0)
    gelu_v = np.asarray(GELU()(x_act).reconstruct())
    silu_v = np.asarray(SiLU()(x_act).reconstruct())
    gelu_r = np.asarray(
        0.5
        * x_act_np
        * (
            1.0
            + np.tanh(
                np.sqrt(2.0 / np.pi) * (x_act_np + 0.044715 * x_act_np**3)
            )
        )
    )
    silu_r = x_act_np / (1.0 + np.exp(-x_act_np))

    x_sm_np = rng.uniform(-5.0, 0.0, size=(4, 8)).astype(np.float32)
    x_sm = prix.array(x_sm_np, src=0)
    ex = x_sm.exp()
    sm = x_sm.softmax(axis=-1)
    mx = x_sm.max(-1, keepdim=False, return_argmax=False)
    sm_num = np.exp(x_sm_np - np.max(x_sm_np, axis=-1, keepdims=True))
    return {
        "bert_stats": bert_stats,
        "bert_nmae": nmae,
        "gelu_v": gelu_v,
        "gelu_r": gelu_r,
        "silu_v": silu_v,
        "silu_r": silu_r,
        "ex_v": np.asarray(ex.reconstruct()),
        "ex_r": np.exp(x_sm_np),
        "sm_v": np.asarray(sm.reconstruct()),
        "sm_r": sm_num / np.sum(sm_num, axis=-1, keepdims=True),
        "mx_v": np.asarray(mx.reconstruct()),
        "mx_r": x_sm_np.max(axis=-1),
    }


def _party_stage8_chacha_ops():
    from prix.models.bert import BertLayer

    rng = np.random.default_rng(800)
    m = BertLayer(64, 4, eps=1e-12)
    x_np = rng.normal(0.0, 0.5, size=(1, 16, 64)).astype(np.float32)
    ref = np.asarray(m(jnp.asarray(x_np)))
    m.make_private(src=0)
    return _party_stage8_chacha_ops_inner(m, x_np, ref)


class TestStage8ChaChaAndAccelKernels(unittest.TestCase):
    """Regressions for Stage 8 SIMD ChaCha12 and GPU/TPU Step kernels."""

    def test_chacha12_c_scalar_simd_ffi_jax_bit_exact_parity(self):
        import subprocess
        import sys

        import jax

        from prix import random as prng
        from prix.runtime import csrc_loader

        lib = csrc_loader._get_aes_lib()
        if lib is None:
            self.skipTest("aes_prng C library unavailable")
        self.assertGreaterEqual(
            int(csrc_loader.aes_info().get("chacha12_isa", 0)), 1
        )

        seed = (np.uint64(0x0123456789ABCDEF), np.uint64(0xFEDCBA9876543210))
        seed_jax = (jnp.uint64(seed[0]), jnp.uint64(seed[1]))
        offsets = [0, 1, 3, 7, 8, 15, ((1 << 32) - 2) * 8 + 3]
        lengths = [0, 1, 7, 8, 9, 63, 64, 65, 257, 4099]

        prev_disable = os.environ.get("PRIX_DISABLE_STEP_C")
        try:
            for off in offsets:
                for n in lengths:
                    os.environ.pop("PRIX_DISABLE_STEP_C", None)
                    ref = prng._chacha12_np_py(seed, off, (n,))
                    got_c = prng.chacha12_ctr_np(seed, off, (n,))
                    np.testing.assert_array_equal(
                        got_c, ref, err_msg=f"c_ctr off={off} n={n}"
                    )
                    got_ffi = np.asarray(
                        prng._chacha12_raw(seed_jax, off, (n,))
                    ).view(np.uint64)
                    np.testing.assert_array_equal(
                        got_ffi, ref, err_msg=f"ffi off={off} n={n}"
                    )
                    os.environ["PRIX_DISABLE_STEP_C"] = "1"
                    got_jax = np.asarray(
                        jax.jit(
                            lambda sj, o, _n=n: prng._chacha12_raw(sj, o, (_n,))
                        )(seed_jax, jnp.uint64(off))
                    ).view(np.uint64)
                    np.testing.assert_array_equal(
                        got_jax, ref, err_msg=f"jax_u32 off={off} n={n}"
                    )

            os.environ.pop("PRIX_DISABLE_STEP_C", None)
            for off in [0, 1, 7, 8, ((1 << 32) - 2) * 8 + 3]:
                for width, n_rows in [(1, 17), (3, 19), (8, 33), (20, 129)]:
                    for row0, rows in [(0, n_rows), (3, max(0, n_rows - 5))]:
                        ref_soa = np.stack(
                            [
                                prng._chacha12_np_py(
                                    seed, off + w * n_rows + row0, (rows,)
                                )
                                for w in range(width)
                            ],
                            axis=0,
                        )
                        got_soa = prng.chacha12_ctr_soa_np(
                            seed, off, n_rows, row0, width, rows
                        )
                        np.testing.assert_array_equal(
                            got_soa,
                            ref_soa,
                            err_msg=(
                                f"soa off={off} nr={n_rows} r0={row0} w={width}"
                            ),
                        )
        finally:
            if prev_disable is None:
                os.environ.pop("PRIX_DISABLE_STEP_C", None)
            else:
                os.environ["PRIX_DISABLE_STEP_C"] = prev_disable

        # Scalar C path via PRIX_DISABLE_CHACHA_SIMD=1 in a child process
        env = dict(
            os.environ, JAX_PLATFORMS="cpu", PRIX_DISABLE_CHACHA_SIMD="1"
        )
        code = (
            "import numpy as np; from prix import random as prng; "
            "from prix.runtime import csrc_loader; "
            "assert csrc_loader.aes_info()['chacha12_isa'] == 0; "
            "s = (np.uint64(0x1122334455667788), "
            "np.uint64(0x99AABBCCDDEEFF00)); "
            "[np.testing.assert_array_equal("
            "prng.chacha12_ctr_np(s, o, (n,)), "
            "prng._chacha12_np_py(s, o, (n,))) "
            "for o in (0, 3, ((1 << 32) - 2) * 8 + 3) "
            "for n in (1, 15, 65, 513)]"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_chacha12_online_and_sim_dealer_bit_exact_parity(self):
        from prix.dealer import kernels as dk
        from prix.runtime import csrc_loader
        from prix.step import sum_kernels

        if csrc_loader._get_aes_lib() is None:
            self.skipTest("aes_prng C library unavailable")
        self.assertTrue(csrc_loader.ensure_chacha12_ctr_ffi())
        self.assertTrue(csrc_loader.ensure_step_sum_prg_ffi())

        def _assert_tree_equal(got, exp, label):
            if exp is None:
                self.assertIsNone(got, label)
            elif isinstance(exp, (tuple, list)):
                self.assertEqual(len(got), len(exp), label)
                for j, (ga, ea) in enumerate(zip(got, exp, strict=True)):
                    _assert_tree_equal(ga, ea, f"{label}[{j}]")
            else:
                np.testing.assert_array_equal(
                    np.asarray(got, dtype=np.int64),
                    np.asarray(exp, dtype=np.int64),
                    err_msg=label,
                )

        prev_disable = os.environ.get("PRIX_DISABLE_STEP_C")
        try:
            with cfg.temp_override({"mpc.prng": "chacha12"}):
                for ws in (2, 3):
                    for method_name, call_args in (
                        ("additive", ((3, 11), (3, 11), "mul")),
                        ("square", ((3, 11),)),
                        ("square_and_mul", ((3, 11), (3, 11))),
                        ("bit_mul", ((4, 9),)),
                        ("one_hot", ((5, 7), 64)),
                        ("step_sum", (37, "ltz", 48, 0, "multi_2")),
                        ("step_radix4_max", ((3, 7), 48)),
                        ("step_radix8_max", ((2, 13), 48)),
                        ("step_bior2r", (37, (12, 0, 16), 64, 30, 2, 0)),
                        ("step_y0_gate", (37, 64, 13, 30, 2, 7, False, 0)),
                        (
                            "step_y0_multi_gate",
                            (37, 64, (12, 10, 8), 48, 4, True, 8),
                        ),
                        ("prob_trunc", ((5, 7), 48, 16)),
                    ):
                        os.environ.pop("PRIX_DISABLE_STEP_C", None)
                        srv_c = _make_seeded_online_dealer(ws, seed_base=810)
                        out_c = getattr(srv_c, method_name)(*call_args)

                        os.environ["PRIX_DISABLE_STEP_C"] = "1"
                        srv_py = _make_seeded_online_dealer(ws, seed_base=810)
                        out_py = getattr(srv_py, method_name)(*call_args)

                        _assert_tree_equal(
                            out_c, out_py, f"chacha ws={ws} {method_name}"
                        )

                # SimulatedDealer C FFI vs pure-JAX PRNG under chacha12
                os.environ.pop("PRIX_DISABLE_STEP_C", None)
                rng = np.random.default_rng(803)
                s_loc = jnp.asarray(
                    rng.integers(0, 1 << 63, size=2, dtype=np.uint64)
                )
                s0 = jnp.asarray(
                    rng.integers(0, 1 << 63, size=2, dtype=np.uint64)
                )
                s1 = jnp.asarray(
                    rng.integers(0, 1 << 63, size=2, dtype=np.uint64)
                )
                lay_s = sum_kernels.resolve_sum_layout(
                    48, 0, kind="ltz", mode="multi_2"
                )
                for r0 in (False, True):
                    for n in (7, 65):
                        ref_oh = dk._sim_one_hot_jit(
                            11, 101, 203, s_loc, s0, s1, (n,), 64, r0
                        )
                        got_oh = dk._sim_one_hot_ffi_jit(
                            11,
                            101,
                            203,
                            s_loc,
                            s0,
                            s1,
                            (n,),
                            64,
                            r0,
                            prg_id=1,
                        )
                        for g, r in zip(got_oh, ref_oh, strict=True):
                            np.testing.assert_array_equal(
                                np.asarray(g), np.asarray(r)
                            )

                        ref_ss = dk._sim_step_sum_jit(
                            11, 101, 203, s_loc, s0, s1, n, lay_s, "multi_2", r0
                        )
                        got_ss = dk._sim_step_sum_ffi_jit(
                            11,
                            101,
                            203,
                            s_loc,
                            s0,
                            s1,
                            n,
                            lay_s,
                            "multi_2",
                            r0,
                            prg_id=1,
                        )
                        for g, r in zip(got_ss, ref_ss, strict=True):
                            np.testing.assert_array_equal(
                                np.asarray(g), np.asarray(r)
                            )

                        ref_r4 = dk._sim_step_radix4_max_jit(
                            13, 101, 203, s_loc, s0, s1, (n,), 48, 0, r0
                        )
                        got_r4 = dk._sim_step_radix4_max_ffi_jit(
                            13,
                            101,
                            203,
                            s_loc,
                            s0,
                            s1,
                            (n,),
                            48,
                            0,
                            r0,
                            prg_id=1,
                        )
                        for g, r in zip(got_r4, ref_r4, strict=True):
                            np.testing.assert_array_equal(
                                np.asarray(g), np.asarray(r)
                            )

                        ref_y0 = dk._sim_step_y0_gate_jit(
                            17,
                            211,
                            313,
                            s_loc,
                            s0,
                            s1,
                            n,
                            64,
                            13,
                            30,
                            2,
                            7,
                            False,
                            0,
                            r0,
                        )
                        got_y0 = dk._sim_step_y0_gate_ffi_jit(
                            17,
                            211,
                            313,
                            s_loc,
                            s0,
                            s1,
                            n,
                            64,
                            13,
                            30,
                            2,
                            7,
                            False,
                            0,
                            r0,
                            prg_id=1,
                        )
                        for g, r in zip(got_y0, ref_y0, strict=True):
                            np.testing.assert_array_equal(
                                np.asarray(g), np.asarray(r)
                            )

                        ref_b2 = dk._sim_step_bior2r_jit(
                            19,
                            401,
                            503,
                            s_loc,
                            s0,
                            s1,
                            n,
                            (12, 0, 16),
                            64,
                            30,
                            2,
                            0,
                            r0,
                        )
                        got_b2 = dk._sim_step_bior2r_ffi_jit(
                            19,
                            401,
                            503,
                            s_loc,
                            s0,
                            s1,
                            n,
                            (12, 0, 16),
                            64,
                            30,
                            2,
                            0,
                            r0,
                            prg_id=1,
                        )
                        for idx in (0, 1, 2, 5, 6):
                            np.testing.assert_array_equal(
                                np.asarray(got_b2[idx]), np.asarray(ref_b2[idx])
                            )
                        for t_idx in (3, 4):
                            for g, r in zip(
                                got_b2[t_idx], ref_b2[t_idx], strict=True
                            ):
                                np.testing.assert_array_equal(
                                    np.asarray(g), np.asarray(r)
                                )
        finally:
            if prev_disable is None:
                os.environ.pop("PRIX_DISABLE_STEP_C", None)
            else:
                os.environ["PRIX_DISABLE_STEP_C"] = prev_disable

    def test_gpu_tpu_chunked_dealer_and_batched_r2_parity(self):
        import jax

        from prix.dealer import kernels as dk
        from prix.step import comparisons as step_cmp
        from prix.step import lut2r
        from prix.step import sum_kernels

        rng = np.random.default_rng(804)
        s_loc = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))
        s0 = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))
        s1 = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))

        # 1. Chunked GPU/TPU PRZS paths (_PRZS_CHUNK_U64 = 256) vs large-chunk
        prev_chunk = dk._PRZS_CHUNK_U64
        try:
            n = 137
            for r0 in (False, True):
                dk._PRZS_CHUNK_U64 = 1 << 30
                jax.clear_caches()

                ref_b2 = dk._sim_step_bior2r_jit(
                    19, 401, 503, s_loc, s0, s1, n, (12, 16), 64, 30, 2, 0, r0
                )
                ref_y0 = dk._sim_step_y0_gate_jit(
                    17,
                    211,
                    313,
                    s_loc,
                    s0,
                    s1,
                    n,
                    64,
                    13,
                    30,
                    2,
                    0,
                    True,
                    0,
                    r0,
                )
                ref_y0m = dk._sim_step_y0_multi_gate_jit(
                    23,
                    311,
                    413,
                    s_loc,
                    s0,
                    s1,
                    n,
                    64,
                    (12, 10, 8),
                    (0, 0, 0),
                    (12, 10, 8),
                    48,
                    4,
                    True,
                    0,
                    0,
                    r0,
                )
                ref_r8 = dk._sim_step_radix8_max_jit(
                    29, 501, 603, s_loc, s0, s1, (n,), 48, 0, r0
                )

                dk._PRZS_CHUNK_U64 = 256
                jax.clear_caches()

                got_b2 = dk._sim_step_bior2r_jit(
                    19, 401, 503, s_loc, s0, s1, n, (12, 16), 64, 30, 2, 0, r0
                )
                got_y0 = dk._sim_step_y0_gate_jit(
                    17,
                    211,
                    313,
                    s_loc,
                    s0,
                    s1,
                    n,
                    64,
                    13,
                    30,
                    2,
                    0,
                    True,
                    0,
                    r0,
                )
                got_y0m = dk._sim_step_y0_multi_gate_jit(
                    23,
                    311,
                    413,
                    s_loc,
                    s0,
                    s1,
                    n,
                    64,
                    (12, 10, 8),
                    (0, 0, 0),
                    (12, 10, 8),
                    48,
                    4,
                    True,
                    0,
                    0,
                    r0,
                )
                got_r8 = dk._sim_step_radix8_max_jit(
                    29, 501, 603, s_loc, s0, s1, (n,), 48, 0, r0
                )

                for name, got_t, ref_t in (
                    ("bior2r", got_b2, ref_b2),
                    ("y0", got_y0, ref_y0),
                    ("y0m", got_y0m, ref_y0m),
                    ("radix8", got_r8, ref_r8),
                ):
                    for idx, (g, r) in enumerate(
                        zip(got_t, ref_t, strict=True)
                    ):
                        if isinstance(r, tuple):
                            for j, (ga, ra) in enumerate(
                                zip(g, r, strict=True)
                            ):
                                np.testing.assert_array_equal(
                                    np.asarray(ga),
                                    np.asarray(ra),
                                    err_msg=f"{name}[{idx}][{j}] r0={r0}",
                                )
                        elif r is None:
                            self.assertIsNone(g)
                        else:
                            np.testing.assert_array_equal(
                                np.asarray(g),
                                np.asarray(r),
                                err_msg=f"{name}[{idx}] r0={r0}",
                            )
        finally:
            dk._PRZS_CHUNK_U64 = prev_chunk
            jax.clear_caches()

        # 2. _eval_lut_sum_batched vs _eval_lut_sum (both lk <= 5 and lk > 5)
        for lay in (
            sum_kernels.resolve_sum_layout_custom(
                13, "ars", k_masks=1, k_lut=3, base_words=6
            ),
            sum_kernels.resolve_sum_layout(10, 6, kind="ltz", mode="cmp"),
        ):
            n_eval = 100
            lw = lay.lut_words
            s_in = jnp.stack(
                [
                    jnp.asarray(
                        rng.integers(0, 1 << lk, size=n_eval, dtype=np.int64)
                    )
                    for lk in lay.l_ks
                ],
                axis=0,
            )
            b_cnt = 4
            off0 = 5
            blk = jnp.asarray(
                rng.integers(
                    -(1 << 62),
                    1 << 62,
                    size=(off0 + b_cnt * lw, n_eval),
                    dtype=np.int64,
                )
            )
            z_coeffs = jnp.asarray(
                rng.integers(
                    -(1 << 62), 1 << 62, size=(b_cnt, n_eval), dtype=np.int64
                )
            )
            got_batched = sum_kernels._eval_lut_sum_batched(
                s_in, blk, lay, off0, z_coeffs
            )
            refs = [
                sum_kernels._eval_lut_sum(
                    s_in,
                    blk,
                    lay,
                    off0 + b * lw,
                    [jnp.int64(dk_i) * z_coeffs[b] for dk_i in lay.d_ks],
                )
                for b in range(b_cnt)
            ]
            np.testing.assert_array_equal(
                np.asarray(got_batched), np.asarray(jnp.stack(refs, axis=0))
            )

        # 3. Chunked Round-2 finishes (chunk_size=17 vs chunk_size=0 on n=100)
        n_r2 = 100
        lay_b = sum_kernels.resolve_sum_layout_custom(
            13, "ars", k_masks=1, k_lut=3, base_words=6
        )
        w_b = lay_b.cdf_words + 3 * lay_b.lut_words + 3
        a0, dp, dq, dr = (
            jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n_r2, dtype=np.int64)
            )
            for _ in range(4)
        )
        s_b = jnp.stack(
            [
                jnp.asarray(rng.integers(0, 1 << lk, size=n_r2, dtype=np.int64))
                for lk in lay_b.l_ks
            ],
            axis=0,
        )
        blk_b = jnp.asarray(
            rng.integers(-(1 << 62), 1 << 62, size=(w_b, n_r2), dtype=np.int64)
        )
        for r0 in (False, True):
            ref = lut2r._bior2r_finish_win_jit(
                a0, dp, dq, dr, s_b, blk_b, lay_b, r0, chunk_size=0
            )
            got = lut2r._bior2r_finish_win_jit(
                a0, dp, dq, dr, s_b, blk_b, lay_b, r0, chunk_size=17
            )
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

        lay_y = sum_kernels.resolve_sum_layout_custom(
            30, "ltz", k_masks=2, k_lut=6, base_words=9
        )
        w_y = lay_y.cdf_words + 7 + 6 * lay_y.lut_words
        cf, da, db, dx, xsh = (
            jnp.asarray(
                rng.integers(-(1 << 62), 1 << 62, size=n_r2, dtype=np.int64)
            )
            for _ in range(5)
        )
        offs_y = jnp.asarray([0, 12345], dtype=jnp.int64)
        blk_y = jnp.asarray(
            rng.integers(-(1 << 62), 1 << 62, size=(w_y, n_r2), dtype=np.int64)
        )
        s_y = jnp.stack(
            [
                jnp.stack(
                    [
                        jnp.asarray(
                            rng.integers(0, 1 << lk, size=n_r2, dtype=np.int64)
                        )
                        for lk in lay_y.l_ks
                    ],
                    axis=0,
                )
                for _ in range(2)
            ],
            axis=0,
        )
        for r0 in (False, True):
            for one_s, wx, lneg in (
                (True, False, False),
                (False, True, False),
                (False, False, True),
            ):
                k_c = 1 if one_s else 2
                n_sc = 7 if wx else 5
                blk_sub = blk_y[
                    : lay_y.cdf_words + n_sc + 3 * k_c * lay_y.lut_words
                ]
                ref = lut2r._y0_finish_jit(
                    cf,
                    offs_y[:k_c],
                    da,
                    db,
                    dx,
                    xsh,
                    s_y[:k_c],
                    blk_sub,
                    lay_y,
                    r0,
                    one_s,
                    wx,
                    lneg,
                    16,
                    chunk_size=0,
                )
                got = lut2r._y0_finish_jit(
                    cf,
                    offs_y[:k_c],
                    da,
                    db,
                    dx,
                    xsh,
                    s_y[:k_c],
                    blk_sub,
                    lay_y,
                    r0,
                    one_s,
                    wx,
                    lneg,
                    16,
                    chunk_size=17,
                )
                np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

        k_wins = 3
        for sat in (False, True):
            k_c = 4 if sat else 2
            n_lut_b = 4 * (k_wins - 1) + (6 if sat else 0)
            n_sc = 1 + 2 * k_wins + 2 * k_c + (0 if sat else 1)
            lay_m = sum_kernels.resolve_sum_layout_custom(
                48, "ltz", k_masks=k_c, k_lut=n_lut_b, base_words=2 + n_sc
            )
            w_m = lay_m.cdf_words + n_sc + n_lut_b * lay_m.lut_words
            kn = k_wins * n_r2
            wc = (k_c * n_r2 * sum(lay_m.l_ks) + 63) // 64
            g_pair = (
                jnp.asarray(
                    rng.integers(
                        -(1 << 62), 1 << 62, size=2 * kn + wc, dtype=np.int64
                    )
                ),
                jnp.asarray(
                    rng.integers(
                        -(1 << 62), 1 << 62, size=2 * kn + wc, dtype=np.int64
                    )
                ),
            )
            blk_m = jnp.asarray(
                rng.integers(
                    -(1 << 62), 1 << 62, size=(w_m, n_r2), dtype=np.int64
                )
            )
            thrs = tuple(1000 * (i + 1) for i in range(k_c))
            for r0 in (False, True):
                ref = lut2r._y0_multi_r2_all_jit(
                    cf,
                    da,
                    g_pair,
                    blk_m,
                    (n_r2,),
                    n_r2,
                    k_wins,
                    k_c,
                    sat,
                    123,
                    -456,
                    lay_m,
                    r0,
                    thrs,
                    chunk_size=0,
                )
                got = lut2r._y0_multi_r2_all_jit(
                    cf,
                    da,
                    g_pair,
                    blk_m,
                    (n_r2,),
                    n_r2,
                    k_wins,
                    k_c,
                    sat,
                    123,
                    -456,
                    lay_m,
                    r0,
                    thrs,
                    chunk_size=17,
                )
                np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

        # 4. _radix8_r2_combine_jit including idx_i == 127 out-of-table tail
        n_r8 = 32
        x0_sh = jnp.asarray(
            rng.integers(-(1 << 62), 1 << 62, size=(n_r8,), dtype=np.int64)
        )
        d_hat = jnp.asarray(
            rng.integers(-(1 << 62), 1 << 62, size=(7, n_r8), dtype=np.int64)
        )
        r_in_sh = jnp.asarray(
            rng.integers(-(1 << 62), 1 << 62, size=(7, n_r8), dtype=np.int64)
        )
        n_words_r8 = (28 * n_r8 + 63) // 64
        # Force bits at win 0 to produce idx_i == 127 on half the columns
        h_bits = rng.integers(0, 2, size=(28, n_r8), dtype=np.uint64)
        wp0 = step_cmp._RADIX8_WIN_PAIRS[0]
        tgt0 = int(step_cmp._RADIX8_WIN_TARGET[0])
        for bit_pos, w_idx in enumerate(wp0):
            h_bits[w_idx, : n_r8 // 2] = ((127 ^ tgt0) >> bit_pos) & 1
        flat_h = h_bits.reshape(-1)
        pad_h = (-len(flat_h)) % 64
        if pad_h:
            flat_h = np.concatenate([flat_h, np.zeros(pad_h, dtype=np.uint64)])
        packed_words = np.zeros((n_words_r8,), dtype=np.uint64)
        for b_pos in range(64):
            packed_words |= flat_h[b_pos::64] << np.uint64(b_pos)
        packed_h = jnp.asarray(packed_words.astype(np.int64))
        e127 = jnp.asarray(
            rng.integers(
                -(1 << 62), 1 << 62, size=(7, 127, n_r8), dtype=np.int64
            )
        )
        re127 = jnp.asarray(
            rng.integers(
                -(1 << 62), 1 << 62, size=(7, 127, n_r8), dtype=np.int64
            )
        )
        for r0 in (False, True):
            got_c = step_cmp._radix8_r2_combine_jit(
                x0_sh, d_hat, r_in_sh, packed_h, e127, re127, r0
            )
            h_np = np.asarray(h_bits, dtype=np.int64)
            acc_ref = np.asarray(x0_sh, dtype=np.int64).copy()
            one_v = np.int64(1 if r0 else 0)
            e_np = np.asarray(e127, dtype=np.int64)
            re_np = np.asarray(re127, dtype=np.int64)
            dh_np = np.asarray(d_hat, dtype=np.int64)
            ri_np = np.asarray(r_in_sh, dtype=np.int64)
            with np.errstate(over="ignore"):
                for i in range(7):
                    wp = step_cmp._RADIX8_WIN_PAIRS[i]
                    pub = np.zeros(n_r8, dtype=np.int64)
                    for bp, w_idx in enumerate(wp):
                        pub |= h_np[w_idx] << bp
                    idx_i = pub ^ int(step_cmp._RADIX8_WIN_TARGET[i])
                    for col in range(n_r8):
                        ii = int(idx_i[col])
                        if ii < 127:
                            wi = e_np[i, ii, col]
                            rwi = re_np[i, ii, col]
                        else:
                            wi = one_v - np.sum(e_np[i, :, col])
                            rwi = ri_np[i, col] - np.sum(re_np[i, :, col])
                        acc_ref[col] += wi * dh_np[i, col] - rwi
            np.testing.assert_array_equal(np.asarray(got_c), acc_ref)

    def test_chacha12_e2e_step_and_step_prob(self):
        from benchmarks.variants_ablation import ABLATION_VARIANTS
        from prix.models.bert import BertLayer

        sp_ov = dict(ABLATION_VARIANTS["step_prob"][1])

        def _bert_small_sym():
            with cost_model.meta_init():
                m = BertLayer(64, 4, eps=1e-12)
            m.make_private(src=0)
            return m(cost_model.meta_array((1, 16, 64)))

        for label, extra in (("step", {}), ("step_prob", sp_ov)):
            est = cost_model.estimate_cost(
                _bert_small_sym, world_size=2, mode="step", overrides=extra
            )
            for d_name, d_ov in (
                ("online", {}),
                (
                    "simulated",
                    {"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
                ),
            ):
                ov = {**extra, **d_ov, "mpc.prng": "chacha12"}
                res = _run_step(
                    _party_stage8_chacha_ops, world_size=2, overrides=ov
                )
                self.assertEqual(
                    res["bert_stats"],
                    (est.rounds, est.online_bytes),
                    f"{label}/{d_name}",
                )
                self.assertLess(res["bert_nmae"], 5e-3, f"{label}/{d_name}")
                np.testing.assert_allclose(
                    res["gelu_v"], res["gelu_r"], atol=1e-2
                )
                np.testing.assert_allclose(
                    res["silu_v"], res["silu_r"], atol=1e-2
                )
                np.testing.assert_allclose(res["sm_v"], res["sm_r"], atol=5e-3)
                np.testing.assert_allclose(res["ex_v"], res["ex_r"], atol=1e-2)
                np.testing.assert_allclose(res["mx_v"], res["mx_r"], atol=2e-3)


def _tele_extreme_ints(m: int) -> np.ndarray:
    """Gap-valid signed int64 inputs for Telescoping-Step tests."""
    rng = np.random.default_rng(2026 + m)
    full = 1 << m
    edge = list(_ars_test_ints(m)) + [
        -(1 << 62),
        -(1 << 62) + 1,
        -(1 << 62) + full,
        (1 << 62) - 1,
        ((1 << 62) - 1) & ~(full - 1),
    ]
    rand_hi = rng.integers(-(1 << 62), 1 << 62, size=64, dtype=np.int64)
    multiples = (
        rng.integers(
            -(1 << max(0, 61 - m)),
            1 << max(0, 61 - m),
            size=32,
            dtype=np.int64,
        )
        << m
    )
    return np.asarray(
        edge + rand_hi.tolist() + multiples.tolist(), dtype=np.int64
    )


def _party_tele_sweep(mode: str, max_chunks: int):
    from prix.step import tele_kernels

    if max_chunks == 2:
        shifts = (1, 12, 16, 20)
    elif max_chunks == 4:
        shifts = (1, 12, 16, 32, 42)
    else:
        shifts = (1, 12, 16, 42, 62)
    out = {}
    for m in shifts:
        vals = _tele_extreme_ints(m)
        x = prix.Array.from_shares(
            vals if comm.get().get_rank() == 0 else np.zeros_like(vals),
            precision=0,
        )
        comm.get().reset_communication_stats()
        reset_preproc_stats()
        y = x.trunc_pr(62, m)
        rds = comm.get().comm_rounds
        bts = comm.get().comm_bytes
        pre = get_preproc_stats()
        y_rec = np.asarray(comm.get().all_reduce(y.share), dtype=np.int64)
        lay = tele_kernels.resolve_tele_layout(m, max_chunks=max_chunks)
        out[m] = {
            "vals": vals,
            "got": y_rec,
            "rounds": rds,
            "bytes": bts,
            "pre_bits": round(pre.get("bytes", 0.0) * 8),
            "exp_bits": tele_kernels.preproc_bits(lay, vals.shape[0]),
            "c_chunks": lay.c_chunks,
        }
    return out


def _party_tele_stats():
    from prix.dealer import get_dealer
    from prix.step import tele_kernels
    from prix.step.truncation import _ARS_GAP_BITS

    n = 4096
    m = 16
    vals = np.full((n,), (17 << m) + 16384, dtype=np.int64)
    vals[n // 2 :] = -(3 << m) - 49152
    x_share = vals if comm.get().get_rank() == 0 else np.zeros_like(vals)
    max_chunks = 16 if cfg.encoder.truncation == "step_tele" else 4
    lay = tele_kernels.resolve_tele_layout(m, max_chunks=max_chunks)
    r_sh, blk_sh = get_dealer().generate_step_tele(n, m, max_chunks=max_chunks)
    off = (1 << _ARS_GAP_BITS) if comm.get().get_rank() == 0 else 0
    c_u = np.asarray(
        comm.get().all_reduce(
            (x_share.astype(np.int64) + np.int64(off)) + np.asarray(r_sh.share),
            op="sum",
        ),
        dtype=np.uint64,
    )
    y_sh = tele_kernels.tele_output_share(
        jnp.asarray(c_u.astype(np.int64)),
        blk_sh.share,
        lay,
        comm.get().get_rank() == 0,
    )
    y = np.asarray(comm.get().all_reduce(y_sh), dtype=np.int64)
    return {
        "vals": vals,
        "y": y,
        "c_lo": (c_u & np.uint64((1 << m) - 1)).astype(np.float64),
        "c_chunks": lay.c_chunks,
    }


def _party_tele_dealer_parity():
    from prix.step import tele_kernels

    vals = _tele_extreme_ints(16)[:32]
    x = prix.Array.from_shares(
        vals if comm.get().get_rank() == 0 else np.zeros_like(vals),
        precision=0,
    )

    def fn(inp):
        return inp.trunc_pr(62, 16)

    comm.get().reset_communication_stats()
    reset_preproc_stats()
    live = fn(x)
    live_stats = (comm.get().comm_rounds, comm.get().comm_bytes)
    live_pre = round(get_preproc_stats()["bytes"] * 8)

    pre = bundle_replay.record(fn, x)
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        rep = fn(x)
    rep_stats = (comm.get().comm_rounds, comm.get().comm_bytes)

    return {
        "vals": vals,
        "live": np.asarray(comm.get().all_reduce(live.share), dtype=np.int64),
        "rep": np.asarray(comm.get().all_reduce(rep.share), dtype=np.int64),
        "live_stats": live_stats,
        "rep_stats": rep_stats,
        "live_pre": live_pre,
        "n": int(vals.size),
        "width": tele_kernels.resolve_tele_layout(16, max_chunks=16).width,
    }


def _trace_tele_step():
    x = prix.array(np.zeros(8, dtype=np.float64), src=0)
    return x.trunc_pr(62, 16)


def _party_tele_file_replay(bundle_dir):
    x_np = np.asarray(
        [-5.25, -1.5, -0.25, 0.0, 0.25, 1.5, 9.75, 127.125], dtype=np.float64
    )
    x = prix.array(x_np, src=0)
    r = comm.get().get_rank()
    pre = bundle_gen.prepare(
        bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
    )
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        out = x.trunc_pr(62, 16)
    rds = comm.get().comm_rounds
    bts = comm.get().comm_bytes
    return (
        np.asarray(out.reconstruct()),
        rds,
        bts,
    )


def _party_tele_batch_and_pipeline():
    from prix.protocols import _trunc_pr_batch

    rng = np.random.default_rng(77)
    a_np = rng.uniform(-50.0, 50.0, size=(3, 4))
    b_np = rng.uniform(-20.0, 20.0, size=(2, 5))
    a = prix.array(a_np, src=0)
    b = prix.array(b_np, src=1)

    comm.get().reset_communication_stats()
    ya_same, yb_same = _trunc_pr_batch([(a, 16), (b, 16)], 62)
    r_same = comm.get().comm_rounds
    comm.get().reset_communication_stats()
    ya_mix, yb_mix = _trunc_pr_batch([(a, 12), (b, 20)], 62)
    r_mix = comm.get().comm_rounds

    x_mbs = [
        prix.array(np.ones((3, 8), dtype=np.float64) * 1.5, src=0)
        for _ in range(2)
    ]
    w = prix.array(np.ones((4, 8), dtype=np.float64) * -0.5, src=1)
    bias = prix.array(np.ones((4,), dtype=np.float64) * 0.25, src=0)
    pipe_outs = pipelined_linear(x_mbs, w, bias=bias)
    pipe_cat = prix.cat(pipe_outs, axis=0)
    return {
        "ya_same": np.asarray(ya_same.reconstruct()),
        "yb_same": np.asarray(yb_same.reconstruct()),
        "r_same": r_same,
        "ya_mix": np.asarray(ya_mix.reconstruct()),
        "yb_mix": np.asarray(yb_mix.reconstruct()),
        "r_mix": r_mix,
        "pipe": np.asarray(pipe_cat.reconstruct()),
        "a_np": a_np,
        "b_np": b_np,
    }


def _trace_tele_layernorm():
    return _party_tele_layernorm_live(offline=False)


def _party_tele_layernorm_live(offline: bool = True):
    from prix import dealer
    from prix.approximations import activations

    rng = np.random.default_rng(123)
    x_np = rng.normal(0.0, 1.5, size=(2, 768)).astype(np.float64)
    w_np = rng.uniform(0.5, 1.5, size=(768,)).astype(np.float64)
    b_np = rng.normal(0.0, 0.25, size=(768,)).astype(np.float64)
    x = prix.array(x_np, src=0)
    w = prix.array(w_np, src=1)
    b = prix.array(b_np, src=0)
    if offline:
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        comm.get().reset_communication_stats()
        with dealer.replay(pre):
            out = activations.layernorm(x, w, b, eps=1e-12)
    else:
        comm.get().reset_communication_stats()
        out = activations.layernorm(x, w, b, eps=1e-12)
    rds = comm.get().comm_rounds
    bts = comm.get().comm_bytes
    return (
        np.asarray(out.reconstruct()),
        rds,
        bts,
        x_np,
        w_np,
        b_np,
    )


def _party_tele_layernorm_offline(bundle_dir):
    from prix.approximations import activations

    rng = np.random.default_rng(123)
    x_np = rng.normal(0.0, 1.5, size=(2, 768)).astype(np.float64)
    w_np = rng.uniform(0.5, 1.5, size=(768,)).astype(np.float64)
    b_np = rng.normal(0.0, 0.25, size=(768,)).astype(np.float64)
    x = prix.array(x_np, src=0)
    w = prix.array(w_np, src=1)
    b = prix.array(b_np, src=0)
    r = comm.get().get_rank()
    pre = bundle_gen.prepare(
        bundle_gen.load(f"{bundle_dir}/party{r}_00000.prixpre")
    )
    comm.get().reset_communication_stats()
    with bundle_replay.replay(pre):
        out = activations.layernorm(x, w, b, eps=1e-12)
    rds = comm.get().comm_rounds
    bts = comm.get().comm_bytes
    return (
        np.asarray(out.reconstruct()),
        rds,
        bts,
        x_np,
        w_np,
        b_np,
    )


def _party_tele_layernorm_suite():
    from prix.approximations import activations

    rng = np.random.default_rng(321)
    x_np = rng.normal(0.0, 1.5, size=(2, 768)).astype(np.float64)
    w_np = rng.uniform(0.5, 1.5, size=(768,)).astype(np.float64)
    b_np = rng.normal(0.0, 0.25, size=(768,)).astype(np.float64)
    x = prix.array(x_np, src=0)
    w_priv = prix.array(w_np, src=1)
    b_priv = prix.array(b_np, src=0)

    comm.get().reset_communication_stats()
    y_priv = activations.layernorm(x, w_priv, b_priv, eps=1e-12)
    r_priv, b_priv_bytes = comm.get().comm_rounds, comm.get().comm_bytes

    comm.get().reset_communication_stats()
    y_pub = activations.layernorm(x, w_np, b_np, eps=1e-12)
    r_pub, b_pub_bytes = comm.get().comm_rounds, comm.get().comm_bytes

    comm.get().reset_communication_stats()
    y_none = activations.layernorm(x, None, None, eps=1e-12)
    r_none, b_none_bytes = comm.get().comm_rounds, comm.get().comm_bytes

    xr_np = rng.normal(0.0, 1.5, size=(2, 512)).astype(np.float64)
    wr_np = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float64)
    xr = prix.array(xr_np, src=0)
    wr = prix.array(wr_np, src=1)
    rn = prix.nn.RMSNorm(512, 1e-12)
    rn.weight = wr
    comm.get().reset_communication_stats()
    y_rms = rn(xr)
    r_rms, b_rms_bytes = comm.get().comm_rounds, comm.get().comm_bytes

    return {
        "y_priv": np.asarray(y_priv.reconstruct()),
        "r_priv": r_priv,
        "b_priv": b_priv_bytes,
        "y_pub": np.asarray(y_pub.reconstruct()),
        "r_pub": r_pub,
        "b_pub": b_pub_bytes,
        "y_none": np.asarray(y_none.reconstruct()),
        "r_none": r_none,
        "b_none": b_none_bytes,
        "y_rms": np.asarray(y_rms.reconstruct()),
        "r_rms": r_rms,
        "b_rms": b_rms_bytes,
        "x_np": x_np,
        "w_np": w_np,
        "b_np": b_np,
        "xr_np": xr_np,
        "wr_np": wr_np,
    }


def _party_tele_lut_check(trunc_mode: str, lut_indexing: str, cmp_mode: str):
    x = prix.array(np.asarray([-2.5, -0.5, 0.5, 2.5], dtype=np.float64), src=0)
    with cfg.temp_override(
        {
            "encoder.truncation": trunc_mode,
            "encoder.lut_indexing": lut_indexing,
            "mpc.cmp": cmp_mode,
        }
    ):
        return np.asarray(x.gelu().reconstruct())


class TestStepTeleTruncation(unittest.TestCase):
    """Tests for 1-round Telescoping-Step unbiased probabilistic truncation."""

    def test_2pc_and_3pc_bounds_across_modes_and_shifts(self):
        from prix.config.config import STEP_TELE_MODES

        for ws in (2, 3):
            for mode, kw in STEP_TELE_MODES.items():
                res = _run_step(
                    _party_tele_sweep,
                    mode,
                    kw["max_chunks"],
                    world_size=ws,
                    overrides={"encoder.truncation": mode},
                )
                for m, info in res.items():
                    vals = info["vals"]
                    got = info["got"]
                    c_chunks = info["c_chunks"]
                    self.assertEqual(info["rounds"], 1, f"ws={ws} {mode} m={m}")
                    self.assertEqual(
                        info["bytes"],
                        (ws - 1) * 8 * vals.size,
                        f"ws={ws} {mode} m={m}",
                    )
                    self.assertEqual(
                        info["pre_bits"],
                        info["exp_bits"],
                        f"ws={ws} {mode} m={m}",
                    )
                    q_floor = np.asarray(
                        [int(v) >> m for v in vals], dtype=np.int64
                    )
                    err = got - q_floor
                    max_float_err = float(
                        max(
                            abs(int(g) - int(v) / (1 << m))
                            for g, v in zip(got, vals, strict=True)
                        )
                    )
                    self.assertLessEqual(
                        max_float_err,
                        c_chunks / 2.0 + 1.0,
                        f"ws={ws} {mode} m={m}",
                    )
                    if mode == "step_tele_2":
                        self.assertTrue(
                            np.all((err == 0) | (err == 1)),
                            f"ws={ws} step_tele_2 m={m} err={err}",
                        )
                        mult_mask = (vals & ((1 << m) - 1)) == 0
                        self.assertTrue(np.all(err[mult_mask] == 0))

    def test_step_tele_2_rejects_large_shift(self):
        from prix.step import tele_kernels

        with self.assertRaises(ValueError):
            tele_kernels.resolve_tele_layout(25, max_chunks=2)
        with self.assertRaises(ValueError):
            tele_kernels.resolve_tele_layout(49, max_chunks=4)

    def test_unbiased_and_independent_of_opening(self):
        for mode in ("step_tele", "step_tele_4"):
            res = _run_step(
                _party_tele_stats,
                world_size=2,
                overrides={"encoder.truncation": mode},
            )
            vals = res["vals"]
            y = res["y"]
            c_lo = res["c_lo"]
            c_chunks = res["c_chunks"]
            n = vals.size
            true_frac = np.full(n, 0.25, dtype=np.float64)
            q_floor = np.asarray([int(v) >> 16 for v in vals], dtype=np.int64)
            err = (y - q_floor).astype(np.float64)
            bias = float(np.mean(err - true_frac))
            se = math.sqrt((c_chunks / 12.0) / n)
            self.assertLess(abs(bias), 4.0 * se, f"{mode} bias={bias}")
            var = float(np.var(err - true_frac))
            expected_var = 0.25 * 0.75 + (c_chunks - 1) / 12.0
            self.assertLess(
                abs(var - expected_var),
                max(0.35, 0.35 * expected_var),
                f"{mode} var={var} vs {expected_var}",
            )
            corr = float(np.corrcoef(err - true_frac, c_lo)[0, 1])
            self.assertLess(abs(corr), 0.08, f"{mode} corr={corr}")

    def test_all_four_dealers_and_symbolic_cost_parity(self):
        from prix.config.config import STEP_TELE_MODES
        from prix.step import tele_kernels

        expected_pre_bytes = {
            "step_tele": 152,
            "step_tele_bits": 152,
            "step_tele_4": 504,
            "step_tele_2": 4104,
        }
        for mode, exp_b in expected_pre_bytes.items():
            lay = tele_kernels.resolve_tele_layout(
                16, max_chunks=STEP_TELE_MODES[mode]["max_chunks"]
            )
            self.assertEqual(tele_kernels.preproc_bits(lay, 1) // 8, exp_b)

        on = _run_step(
            _party_tele_dealer_parity,
            world_size=2,
            overrides={"encoder.truncation": "step_tele"},
        )
        sim = _run_step(
            _party_tele_dealer_parity,
            world_size=2,
            overrides={
                "encoder.truncation": "step_tele",
                "mpc.dealer": "simulated",
                "mpc.simulated_dealer": True,
            },
        )
        for tag, res in (("online", on), ("simulated", sim)):
            for key_name in ("live", "rep"):
                errs = [
                    abs(int(g) - int(v) / (1 << 16))
                    for g, v in zip(res[key_name], res["vals"], strict=True)
                ]
                self.assertLessEqual(
                    max(errs), 16 / 2.0 + 1.0, f"{tag}/{key_name}"
                )
        self.assertEqual(on["live_stats"], (1, 8 * on["n"]))
        self.assertEqual(on["rep_stats"], (1, 8 * on["n"]))
        self.assertEqual(on["live_pre"], 152 * 8 * on["n"])
        self.assertEqual(sim["live_stats"], on["live_stats"])
        self.assertEqual(sim["rep_stats"], on["rep_stats"])
        self.assertEqual(sim["live_pre"], on["live_pre"])

        with tempfile.TemporaryDirectory() as tmp:
            cfg.set_mode("step")
            with cfg.temp_override(
                {
                    "communicator.verbose": True,
                    "encoder.truncation": "step_tele",
                }
            ):
                tr = bundle_gen.trace(_trace_tele_step, world_size=2)
                setup, bundles = bundle_gen.generate(tr, n=1)
                bundle_gen.write_bundles(setup, bundles, tmp)
            got, rds, bts = _run_step(
                _party_tele_file_replay,
                tmp,
                world_size=2,
                overrides={
                    "mpc.dealer": "files",
                    "encoder.truncation": "step_tele",
                },
            )
            self.assertEqual(rds, 1)
            self.assertEqual(bts, 8 * 8)
            self.assertEqual(got.shape, (8,))

        def _sym_fn():
            x = cost_model.meta_array((1, 64), precision=32)
            return x.trunc_pr(62, 16)

        est = cost_model.estimate_cost(
            _sym_fn,
            world_size=2,
            mode="step",
            overrides={"encoder.truncation": "step_tele"},
        )
        self.assertEqual(est.rounds, 1)
        self.assertEqual(est.online_bytes, 64 * 8)
        self.assertEqual(est.preproc_bytes, 64 * 152)

    def test_c_ffi_vs_jax_and_chacha_parity(self):
        from prix.dealer import kernels as dk
        from prix.runtime.csrc_loader import ensure_step_sum_prg_ffi
        from prix.step import tele_kernels

        os.environ.pop("PRIX_DISABLE_STEP_C", None)
        self.assertTrue(ensure_step_sum_prg_ffi())

        rng = np.random.default_rng(909)
        s_loc = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))
        s0 = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))
        s1 = jnp.asarray(rng.integers(0, 1 << 63, size=2, dtype=np.uint64))
        c_open = jnp.asarray(
            rng.integers(-(1 << 60), 1 << 60, size=67, dtype=np.int64)
        )
        try:
            for prg_name, prg_id in (("aes128-ni", 0), ("chacha12", 1)):
                cases = ((16, 16), (0, 42), (4, 32), (2, 16), (16, 1), (16, 62))
                for max_chunks, m in cases:
                    lay = tele_kernels.resolve_tele_layout(
                        m, max_chunks=max_chunks
                    )
                    for is_r0 in (False, True):
                        os.environ.pop("PRIX_DISABLE_STEP_C", None)
                        with cfg.temp_override({"mpc.prng": prg_name}):
                            r_c, b_c = dk._sim_step_tele_ffi_jit(
                                13,
                                107,
                                211,
                                s_loc,
                                s0,
                                s1,
                                67,
                                lay,
                                is_r0,
                                prg_id=prg_id,
                            )
                            r_j, b_j = dk._sim_step_tele_jit(
                                13,
                                107,
                                211,
                                s_loc,
                                s0,
                                s1,
                                67,
                                lay,
                                is_r0,
                            )
                            np.testing.assert_array_equal(
                                np.asarray(r_c), np.asarray(r_j)
                            )
                            np.testing.assert_array_equal(
                                np.asarray(b_c), np.asarray(b_j)
                            )
                            y_c = np.asarray(
                                tele_kernels.tele_output_share(
                                    c_open, b_c, lay, is_r0
                                )
                            )
                            os.environ["PRIX_DISABLE_STEP_C"] = "1"
                            y_j = np.asarray(
                                tele_kernels.tele_output_share(
                                    c_open, b_c, lay, is_r0
                                )
                            )
                            np.testing.assert_array_equal(y_c, y_j)

                os.environ.pop("PRIX_DISABLE_STEP_C", None)
                with cfg.temp_override({"mpc.prng": prg_name}):
                    srv_c = _make_seeded_online_dealer(3, seed_base=915)
                    out_c = srv_c.step_tele(65, 16, 16)
                    os.environ["PRIX_DISABLE_STEP_C"] = "1"
                    srv_py = _make_seeded_online_dealer(3, seed_base=915)
                    out_py = srv_py.step_tele(65, 16, 16)
                    np.testing.assert_array_equal(
                        np.asarray(out_c), np.asarray(out_py)
                    )
        finally:
            os.environ.pop("PRIX_DISABLE_STEP_C", None)

    def test_batch_pipeline_and_lut_guards(self):
        res = _run_step(
            _party_tele_batch_and_pipeline,
            world_size=2,
            overrides={"encoder.truncation": "step_tele"},
        )
        self.assertEqual(res["r_same"], 1)
        self.assertEqual(res["r_mix"], 1)
        np.testing.assert_allclose(
            res["ya_same"], res["a_np"] / (1 << 16), atol=2e-3
        )
        np.testing.assert_allclose(
            res["yb_same"], res["b_np"] / (1 << 16), atol=2e-3
        )
        np.testing.assert_allclose(
            res["ya_mix"], res["a_np"] / (1 << 12), atol=2e-3
        )
        np.testing.assert_allclose(
            res["yb_mix"], res["b_np"] / (1 << 20), atol=2e-3
        )
        # (6, 8) of 1.5 @ (8, 4) of -0.5 + 0.25 = -6.0 + 0.25 = -5.75
        np.testing.assert_allclose(res["pipe"], -5.75, atol=1e-3)

        for bad_mode in ("step_tele", "step_tele_bits", "step_tele_4"):
            with self.assertRaises(ValueError):
                _run_step(_party_tele_lut_check, bad_mode, "prob", "step_sum")
        g2 = _run_step(_party_tele_lut_check, "step_tele_2", "prob", "step_sum")
        self.assertEqual(g2.shape, (4,))
        g_gmw = _run_step(_party_tele_lut_check, "step_tele", "exact", "gmw")
        self.assertEqual(g_gmw.shape, (4,))

    def test_layernorm_rmsnorm_6rounds_and_bert42_parity(self):
        from prix import dealer
        from prix.models.bert import BertLayer

        def _ref_ln(x_np, w_np, b_np, eps=1e-12):
            m = x_np.mean(axis=-1, keepdims=True)
            v = np.mean((x_np - m) ** 2, axis=-1, keepdims=True)
            y = (x_np - m) / np.sqrt(v + eps)
            if w_np is not None:
                y = y * w_np
            if b_np is not None:
                y = y + b_np
            return y

        def _ref_rms(x_np, w_np, eps=1e-12):
            v = np.mean(x_np**2, axis=-1, keepdims=True)
            return (x_np / np.sqrt(v + eps)) * w_np

        for ws, extra_ov in (
            (2, {}),
            (
                2,
                {
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            ),
            (
                3,
                {
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                },
            ),
        ):
            res = _run_step(
                _party_tele_layernorm_suite,
                world_size=ws,
                overrides={"encoder.truncation": "step_tele", **extra_ov},
            )
            for key, exp_r in (
                ("r_priv", 7),
                ("r_pub", 7),
                ("r_none", 7),
                ("r_rms", 6),
            ):
                self.assertEqual(res[key], exp_r, f"ws={ws} {extra_ov} {key}")
            ref_priv = _ref_ln(res["x_np"], res["w_np"], res["b_np"])
            ref_none = _ref_ln(res["x_np"], None, None)
            ref_rms = _ref_rms(res["xr_np"], res["wr_np"])
            np.testing.assert_allclose(res["y_priv"], ref_priv, atol=2e-3)
            np.testing.assert_allclose(res["y_pub"], ref_priv, atol=2e-3)
            np.testing.assert_allclose(res["y_none"], ref_none, atol=2e-3)
            np.testing.assert_allclose(res["y_rms"], ref_rms, atol=2e-3)

            if ws == 2 and not extra_ov:
                ln_mod = prix.nn.LayerNorm(768, eps=1e-12)
                ln_mod.weight = res["w_np"]
                ln_mod.bias = res["b_np"]
                est_pub = cost_model.estimate_cost(
                    ln_mod,
                    (2, 768),
                    world_size=2,
                    mode="step",
                    overrides={"encoder.truncation": "step_tele"},
                )
                self.assertEqual(est_pub.rounds, 7)
                self.assertEqual(est_pub.online_bytes, res["b_pub"])

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(tmp, "ledger.db")
            try:
                cfg.set_mode("step")
                with cfg.temp_override(
                    {
                        "communicator.verbose": True,
                        "encoder.truncation": "step_tele",
                    }
                ):
                    tr_off = dealer.trace(_trace_tele_layernorm, world_size=2)
                cfg.set_mode("step")
                with cfg.temp_override(
                    {
                        "communicator.verbose": True,
                        "encoder.truncation": "step_tele",
                        "mpc.dealer": "offline",
                    }
                ):
                    y_dlr_off, r_dlr_off, _, x_np, w_np, b_np = prix.run(
                        _party_tele_layernorm_live,
                        world_size=2,
                        dealer=dealer.Job(tr_off, n=1),
                    )
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)
        self.assertEqual(r_dlr_off, 7)
        np.testing.assert_allclose(
            y_dlr_off, _ref_ln(x_np, w_np, b_np), atol=2e-3
        )

        with tempfile.TemporaryDirectory() as bdir:
            cfg.set_mode("step")
            with cfg.temp_override(
                {
                    "communicator.verbose": True,
                    "encoder.truncation": "step_tele",
                }
            ):
                tr = bundle_gen.trace(_trace_tele_layernorm, world_size=2)
                setup, bundles = bundle_gen.generate(tr, n=1)
                bundle_gen.write_bundles(setup, bundles, bdir)
            y_off, r_off, _, x_np, w_np, b_np = _run_step(
                _party_tele_layernorm_offline,
                bdir,
                world_size=2,
                overrides={
                    "encoder.truncation": "step_tele",
                    "mpc.dealer": "files",
                },
            )
            self.assertEqual(r_off, 7)
            np.testing.assert_allclose(
                y_off, _ref_ln(x_np, w_np, b_np), atol=2e-3
            )

        est_42 = cost_model.estimate_cost(
            BertLayer(768, 12, eps=1e-12),
            (1, 128, 768),
            world_size=2,
            mode="step",
            overrides={"encoder.truncation": "step_tele"},
        )
        est_54 = cost_model.estimate_cost(
            BertLayer(768, 12, eps=1e-12),
            (1, 128, 768),
            world_size=2,
            mode="step",
        )
        self.assertEqual(est_42.rounds, 42)
        self.assertEqual(est_54.rounds, 54)
        rds, nb, mae = _run_step(
            _party_stage3_bert_layer,
            world_size=2,
            overrides={
                "encoder.truncation": "step_tele",
                "mpc.dealer": "simulated",
                "mpc.simulated_dealer": True,
            },
        )
        self.assertEqual(rds, 42)
        self.assertEqual(rds, est_42.rounds)
        self.assertEqual(nb, est_42.online_bytes)
        self.assertLess(mae, 1.5e-2)

    def test_step_tele_single_chunk_shift_gt1_and_tele2_pipelines(self):
        """c_chunks==1 shift>1 is exact floor; step_tele_2 avoids >24 shifts."""
        from prix.approximations import activations as act_mod
        from prix.dealer import kernels as dlr_kernels
        from prix.dealer.online_server import OnlineDealerServer
        from prix.diagnostics import cost_model
        from prix.nn.norm import RMSNorm
        from prix.step import tele_kernels

        lay = tele_kernels.resolve_tele_layout(4, max_chunks=1)
        self.assertEqual(lay.c_chunks, 1)
        self.assertEqual(lay.width, 17)
        self.assertEqual(lay.signs, (-1,))

        r_np = np.array([0, 7, 15, (1 << 63) + 9], dtype=np.uint64).view(
            np.int64
        )
        u_empty = np.zeros((0, 4), dtype=np.uint64)
        blk_jax = np.asarray(
            tele_kernels.dealer_material(
                jnp.asarray(r_np, dtype=jnp.int64),
                jnp.asarray(u_empty, dtype=jnp.uint64),
                lay,
            )
        )
        blk_np = tele_kernels.dealer_material_np(r_np, u_empty, lay)
        self.assertEqual(blk_jax.shape, (17, 4))
        np.testing.assert_array_equal(blk_jax, blk_np)

        # Verify exact floor reconstruction against C FFI sim_prg + eval
        from prix.runtime import csrc_loader

        self.assertTrue(csrc_loader.ensure_step_sum_prg_ffi())
        x_vals = np.array([32, 48, -32, 16, 15, -1, 0, -17], dtype=np.int64)
        n = x_vals.shape[0]
        s_loc = jnp.asarray([11, 22], dtype=jnp.uint64)
        s0 = jnp.asarray([33, 44], dtype=jnp.uint64)
        s1 = jnp.asarray([55, 66], dtype=jnp.uint64)
        r0, b0 = dlr_kernels._sim_step_tele_ffi_jit(
            0, 0, 0, s_loc, s0, s1, n, lay, True, prg_id=0
        )
        r1, b1 = dlr_kernels._sim_step_tele_ffi_jit(
            0, 0, 0, s_loc, s1, s0, n, lay, False, prg_id=0
        )
        r_sum = (
            np.asarray(r0, dtype=np.int64).view(np.uint64)
            + np.asarray(r1, dtype=np.int64).view(np.uint64)
        ).view(np.int64)
        c_open = (
            x_vals.view(np.uint64) + np.uint64(1 << 62) + r_sum.view(np.uint64)
        ).view(np.int64)
        y0 = tele_kernels.tele_output_share(
            jnp.asarray(c_open), b0, lay, is_rank0=True
        )
        y1 = tele_kernels.tele_output_share(
            jnp.asarray(c_open), b1, lay, is_rank0=False
        )
        y = np.asarray(y0, dtype=np.int64) + np.asarray(y1, dtype=np.int64)
        np.testing.assert_array_equal(y, x_vals >> 4)

        # step_tele_2 must not crash in softmax_matmul
        class _SmmMod(prix.nn.Module):
            def forward(self, q, v):
                return act_mod.softmax_matmul(q, v)

        est_bior = cost_model.estimate_cost(
            _SmmMod(),
            (1, 2, 16, 16),
            (1, 2, 16, 8),
            world_size=2,
            mode="step",
            overrides={"encoder.truncation": "step_tele_2"},
        )
        self.assertGreater(est_bior.rounds, 0)
        est_sp2 = cost_model.estimate_cost(
            _SmmMod(),
            (1, 2, 16, 16),
            (1, 2, 16, 8),
            world_size=2,
            mode="step",
            overrides={
                "encoder.truncation": "step_tele_2",
                "functions.exp.method": "step_spline_2r",
                "functions.reciprocal.method": "step_spline_2r",
            },
        )
        self.assertGreater(est_sp2.rounds, 0)

        # Large hidden dims (d=16384, 32768) under step_tele must not wrap
        for d_big in (16384, 32768):
            est_rn = cost_model.estimate_cost(
                RMSNorm(d_big),
                (1, 2, d_big),
                world_size=2,
                mode="step",
                overrides={"encoder.truncation": "step_tele"},
            )
            self.assertGreater(est_rn.rounds, 0)

        # OnlineDealerServer cache eviction handles "__cat__" composite views
        cat_chain = (("cat", (0, (("w0", ()), ("w1", ())))),)
        self.assertTrue(
            OnlineDealerServer._wview_contains_wid("__cat__", cat_chain, "w1")
        )
        self.assertFalse(
            OnlineDealerServer._wview_contains_wid("__cat__", cat_chain, "w2")
        )


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Chunked full-domain LUT evaluation (bounded memory) and network profiles."""

import os
import time
import unittest

import numpy as np

import prix


def _lut_party(chunk):
    import prix.fss.wave as wave

    if chunk:
        os.environ["PRIX_LUT_CHUNK"] = str(chunk)
    calls = []
    orig = wave._map_chunks

    def spy(fn, n, ch, per_elem, **st):
        calls.append((n, ch))
        return orig(fn, n, ch, per_elem, **st)

    wave._map_chunks = spy  # every LUT path calls the wave-module name
    prix.cfg.functions.inv_sqrt.method = "spline_lut_scaled"
    xs = (
        np.random.default_rng(0)
        .uniform(0.05, 50, size=(2000,))
        .astype(np.float32)
    )
    y = np.asarray(
        prix.array(xs, src=0).inv_sqrt().reconstruct()
    )  # per-window 4096-entry tables
    return float(np.abs(y - 1 / np.sqrt(xs)).max()), calls


def _rounds_party(k):
    x = prix.array(np.ones(4, dtype=np.float32), src=0)
    x.reconstruct()  # warm up (JIT) outside the timed window
    prix.comm.get().barrier()
    t0 = time.perf_counter()
    for _ in range(k):
        x.reconstruct()
    elapsed = time.perf_counter() - t0
    # A barrier over a delayed link does not release both parties at the same
    # instant: the party whose barrier message arrived first leaves up to one
    # one-way latency earlier, and the other party's first opening then waits
    # correspondingly less. One party's clock therefore sees between (k-1) and
    # (k+1) latencies; the mean over both parties is k.
    times = prix.comm.get().all_gather(np.array([elapsed], dtype=np.float64))
    return float(np.mean([float(np.asarray(t).reshape(-1)[0]) for t in times]))


class TestChunkedLut(unittest.TestCase):
    def test_chunked_matches_unchunked(self):
        err_full, _ = prix.run(_lut_party, None, world_size=2, mode="spline")
        err_chunk, calls = prix.run(
            _lut_party, 333, world_size=2, mode="spline"
        )
        self.assertTrue(
            any(n > ch for n, ch in calls),
            "the LUT was not evaluated in chunks",
        )
        # bior_scaled inv_sqrt on spline's Wave LUTs; worst case is ~1.1e-3 near
        # the bottom window (x ~ 0.15).
        self.assertLess(err_chunk, 1.5e-3)
        self.assertLess(abs(err_chunk - err_full), 5e-4)


class TestNetworkProfiles(unittest.TestCase):
    def test_latency_is_applied(self):
        from prix.communicator.tcp_communicator import network_env

        self.assertEqual(
            network_env("wan"),
            {"PRIX_NET_LATENCY_MS": "20.0", "PRIX_NET_BANDWIDTH_MBPS": "100.0"},
        )
        with self.assertRaises(ValueError):
            network_env("moon")
        fast = prix.run(_rounds_party, 5, world_size=2)
        slow = prix.run(_rounds_party, 5, world_size=2, network=(40, None))
        self.assertGreater(
            slow,
            fast + 5 * 0.04 * 0.9,
            "5 openings at 40 ms one-way should take >= 0.2 s longer",
        )
        self.assertNotIn(
            "PRIX_NET_LATENCY_MS", {k for k, v in os.environ.items() if v}
        )


if __name__ == "__main__":
    unittest.main()

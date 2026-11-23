#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""prix.diagnostics.profiling: breakdown is consistent and leaves no patches."""

import unittest

import numpy as np

import prix


def _profiled():
    from prix.communicator.communicator import Communicator
    from prix.dealer import get_dealer
    import prix.diagnostics.profiling

    cls = type(get_dealer())
    before = {n: cls.__dict__.get(n) for n in dir(cls)}
    rng = np.random.default_rng(0)
    x = prix.array(rng.uniform(-2, 2, size=(8, 32)).astype(np.float32), src=0)
    w = prix.array(rng.uniform(-1, 1, size=(32, 16)).astype(np.float32), src=1)
    with prix.diagnostics.profiling.profile() as prof:
        y = (x @ w).relu().reconstruct()
    parties = prof.gather()
    after = {n: cls.__dict__.get(n) for n in dir(cls)}
    return dict(
        parties=[
            (
                p.rank,
                p.backend,
                p.total_ms,
                p.comm_ms,
                p.preproc_ms,
                p.local_ms,
                p.rounds,
                p.mbytes,
            )
            for p in parties
        ],
        restored=before == after,
        verbose=Communicator.is_verbose(),
        sync=Communicator.sync_before_timing,
        y=np.asarray(y),
    )


class TestProfiling(unittest.TestCase):
    def test_profile_two_parties(self):
        r = prix.run(_profiled, world_size=2, device="cpu")
        self.assertTrue(r["restored"], "dealer methods were not restored")
        self.assertFalse(r["verbose"])
        self.assertFalse(r["sync"])
        self.assertEqual([p[0] for p in r["parties"]], [0, 1])
        for (
            _rank,
            backend,
            total,
            comm,
            pre,
            _local,
            rounds,
            mb,
        ) in r["parties"]:
            self.assertEqual(backend, "cpu")
            self.assertGreater(total, 0)
            self.assertGreater(pre, 0)  # matmul triple + comparison randomness
            self.assertGreaterEqual(comm, 0)
            self.assertLessEqual(
                comm + pre, total * 1.01 + 1.0
            )  # fixed-point gather rounding
            self.assertGreater(rounds, 0)
            self.assertGreater(mb, 0)
        self.assertEqual(r["y"].shape, (8, 16))


if __name__ == "__main__":
    unittest.main()

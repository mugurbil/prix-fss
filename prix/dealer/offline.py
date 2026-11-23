#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline network dealer (`cfg.mpc.dealer = 'offline'`).

Unlike `OnlineDealerServer`, which responds to per-operation requests during
inference, `OfflineDealerServer` pre-generates every bundle upfront from a
`Trace` (in the offline phase) and then serves each party's setup and inference
bundles in order over the transport.
"""

import numpy as np

import prix.communicator as comm
from prix.dealer.bundle_gen import generate
from prix.dealer.bundle_replay import Trace
from prix.dealer.codec import dumps
from prix.dealer.codec import loads

__all__ = [
    "Job",
    "OfflineDealerServer",
    "receive",
    "receive_setup",
]


class Job:
    """Offline network dealer job: generate `n` bundles for `trace`."""

    def __init__(self, tr, n=1):
        """Construct a `Job` from a `Trace` or JSON string and bundle count."""
        self.trace_json = tr.to_json() if isinstance(tr, Trace) else tr
        self.n = int(n)


def _dealer_rank():
    return comm.get().get_dealer_rank()


def _fetch(device):
    c = comm.get()
    # Pull: the dealer sends a bundle when the party asks.
    c.send_obj("next", _dealer_rank())
    return loads(
        np.asarray(c.recv(src=_dealer_rank())).tobytes(), device=device
    )


def receive_setup(device=None):
    """Fetch this party's setup bundle from the offline dealer server."""
    return _fetch(device)


def receive(device=None):
    """Fetch this party's next inference bundle from the offline dealer."""
    return _fetch(device)


class OfflineDealerServer:
    """Offline network dealer server running in the dealer slot (`world_size`).

    Pre-generates every bundle upfront via `generate(job.trace_json, n=job.n)`,
    then serves each party's requests in order: the setup bundle, then one
    inference bundle per request. Returns when party 0 shuts down or once all
    steps are served and party 0 exits.
    """

    def __init__(self, job):
        """Generate all bundles for `job` upfront and serve party pulls."""
        c = comm.get()
        setup, bundles = generate(job.trace_json, n=job.n)
        queue = [setup] + bundles  # per step: one bundle per party
        del setup, bundles
        while queue:
            step = queue.pop(0)
            for r in range(len(step)):
                pre = step[r]
                step[r] = None
                if c.recv_obj(r) == "terminate":  # party 0 finished early
                    return
                c.send(np.frombuffer(dumps(pre), dtype=np.uint8), r)
                del pre
        # Stay connected until party 0 is done so queued data flushes.
        c.recv_obj(0)

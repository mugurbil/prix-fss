#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Per-party time breakdown of an MPC computation.

Inside a party function (e.g. one passed to `prix.run`):

    import prix.profiling

    with prix.profiling.profile() as prof:
        y = model(x).reconstruct()
    parties = prof.gather()  # collective: list of PartyProfile, one per party

Each PartyProfile splits the party's wall-clock time into
  - comm_ms:    time inside communication calls, i.e. waiting for the other
                parties (whose compute is on the critical path) plus transfer,
  - preproc_ms: generating correlated randomness (Beaver triples, FSS keys,
                ...), minus any communication it performed,
  - local_ms:   everything else on this party: its share arithmetic, kernels,
                Python overhead.

JAX dispatches device work asynchronously, so with `sync=True` (default) the
profiler waits for device results at phase boundaries (outputs of each
randomness call, inputs of each communication call) to attribute device time to
the phase that issued it. This adds a little overhead; use the profile to find
bottlenecks, and time unprofiled runs for headline numbers.

`offline_online(step)` records `step`'s correlated randomness (offline, see
`prix.preprocessing`) and then replays it (online), returning one profile per
party for each phase.
"""

import contextlib
import dataclasses
import time

import jax
import numpy as np

_BACKENDS = ("cpu", "gpu", "tpu")


@dataclasses.dataclass
class PartyProfile:
    """Timing and communication breakdown for a single MPC party."""

    rank: int
    backend: str
    total_ms: float
    comm_ms: float
    preproc_ms: float
    rounds: int
    mbytes: float
    preproc_mbytes: float = (
        0.0  # correlated randomness held for the online phase (offline_online)
    )

    @property
    def local_ms(self):
        """Local compute time in milliseconds."""
        return max(0.0, self.total_ms - self.comm_ms - self.preproc_ms)

    def row(self):
        """Format this party's profile as a human-readable summary row."""
        return (
            f"party {self.rank} ({self.backend}): "
            f"total {self.total_ms:9.1f} ms | "
            f"comm wait {self.comm_ms:9.1f} | "
            f"randomness {self.preproc_ms:8.1f} | "
            f"local compute {self.local_ms:9.1f} | "
            f"{self.rounds:5d} rounds {self.mbytes:9.2f} MB sent"
            + (
                f" | {self.preproc_mbytes:9.2f} MB preprocessing held"
                if self.preproc_mbytes
                else ""
            )
        )


class _Profile:
    def __init__(self):
        self.result = None

    def gather(self):
        """Collect every party's PartyProfile (call on all parties)."""
        import prix
        from prix import communicator as comm

        r = self.result
        mine = np.array(
            [
                r.total_ms,
                r.comm_ms,
                r.preproc_ms,
                r.rounds,
                r.mbytes,
                _BACKENDS.index(r.backend),
                r.preproc_mbytes,
            ],
            dtype=np.float64,
        )
        out = []
        for src in range(comm.get().get_world_size()):
            v = np.asarray(
                prix.array(mine, src=src).reconstruct(), dtype=np.float64
            )
            out.append(
                PartyProfile(
                    src,
                    _BACKENDS[int(round(v[5]))],
                    float(v[0]),
                    float(v[1]),
                    float(v[2]),
                    int(round(v[3])),
                    float(v[4]),
                    float(v[6]),
                )
            )
        return out


class _Timer:
    """Provider interceptor timing correlated-randomness requests."""

    def __init__(self, c, sync):
        self.c, self.sync, self.preproc = c, sync, 0.0

    def call(self, provider, name, call, *args, **kwargs):
        from prix.communicator.communicator import _block_until_ready

        if self.sync and args:
            _block_until_ready(args)
        comm0, t0 = self.c.comm_time, time.perf_counter()
        try:
            out = call(*args, **kwargs)
            if self.sync:
                _block_until_ready(out)
            return out
        finally:
            self.preproc += (time.perf_counter() - t0) - (
                self.c.comm_time - comm0
            )


@contextlib.contextmanager
def profile(sync=True):
    """Profile the enclosed MPC code on this party; see module docstring."""
    from prix import communicator as comm
    from prix import provider as prov
    from prix.communicator.communicator import Communicator

    c = comm.get()
    timer = _Timer(c, bool(sync))
    # Outermost interceptor: times record-time generation and replay serving.
    prov.push_interceptor(timer, outermost=True)
    old_verbose, old_sync = (
        Communicator.is_verbose(),
        Communicator.sync_before_timing,
    )
    Communicator.set_verbosity(True)
    Communicator.sync_before_timing = bool(sync)
    if not hasattr(c, "comm_wire_bytes"):
        c.reset_communication_stats()
    c.begin_round_window()
    rounds0, bytes0, comm0 = c.comm_rounds, c.comm_bytes, c.comm_time
    prof = _Profile()
    t0 = time.perf_counter()
    try:
        yield prof
    finally:
        total = time.perf_counter() - t0
        Communicator.set_verbosity(old_verbose)
        Communicator.sync_before_timing = old_sync
        prov.pop_interceptor(timer)
        prof.result = PartyProfile(
            rank=c.get_rank(),
            backend=jax.default_backend(),
            total_ms=1e3 * total,
            comm_ms=1e3 * (c.comm_time - comm0),
            preproc_ms=1e3 * timer.preproc,
            rounds=int(c.comm_rounds - rounds0),
            mbytes=(c.comm_bytes - bytes0) / 1e6,
        )


def offline_online(step, sync=True):
    """Record `step`'s correlated randomness (offline), then replay it.

    Returns {"offline": [PartyProfile...], "online": [PartyProfile...],
    "nbytes": [bytes held per party], "result": the online run's return value}.
    The offline profile is the record run, i.e. generation plus one online
    pass (an upper bound on a dealer's work; its `preproc_ms` is the
    generation part).
    """
    from prix import preprocessing

    with profile(sync=sync) as p_off:
        pre = preprocessing.record(step)
    nbytes = pre.nbytes
    with profile(sync=sync) as p_on:
        with preprocessing.replay(pre):
            result = step()
    p_off.result.preproc_mbytes = nbytes / 1e6
    p_on.result.preproc_mbytes = nbytes / 1e6
    off, on = p_off.gather(), p_on.gather()
    return {
        "offline": off,
        "online": on,
        "nbytes": [int(round(p.preproc_mbytes * 1e6)) for p in on],
        "result": result,
    }

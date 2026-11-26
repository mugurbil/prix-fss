#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Lockstep execution of independent round-based sub-protocols.

A round-based sub-protocol is written as a generator that issues each
round's messages with `async_op=True` and yields the handle (or a list /
tuple of handles); the driver sends back the waited values. Only the
generator's final local computation follows its last yield.

- `drive(gen)` runs one generator to completion: the same messages and rounds
  as the blocking protocol.
- `run_concurrently(*gens)` advances several generators in lockstep: every
  generator's round-k messages are issued before any round-k message is
  waited for, so independent protocols share rounds (`max` instead of `sum`)
  while sending exactly the same bytes.

Every party runs the same deterministic interleaving, so messages pair up in
issue order (as in `prix.fss.wave_gated`) and dealer requests keep one order
for record/replay. A generator must not make blocking communication calls
between its yields; dealer requests (a separate channel) are allowed.
"""


def _wait(item):
    if isinstance(item, (list, tuple)):
        return type(item)(_wait(h) for h in item)
    return item.wait() if hasattr(item, "wait") else item


def drive(gen):
    """Run round generator `gen` to completion and return its value."""
    try:
        item = next(gen)
        while True:
            item = gen.send(_wait(item))
    except StopIteration as stop:
        return stop.value


def run_concurrently(*gens):
    """Run round generators in lockstep; return their values in order."""
    results = [None] * len(gens)
    pending = {}
    for i, g in enumerate(gens):
        try:
            pending[i] = next(g)
        except StopIteration as stop:
            results[i] = stop.value
    while pending:
        waited = {i: _wait(item) for i, item in pending.items()}
        nxt = {}
        for i, val in waited.items():
            try:
                nxt[i] = gens[i].send(val)
            except StopIteration as stop:
                results[i] = stop.value
        pending = nxt
    return results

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
  while sending exactly the same bytes. When multiple generators issue
  compatible `all_reduce` / `all_gather` collectives in the same round,
  `run_concurrently` coalesces them into one transport collective so
  accelerators pay one D2H/H2D/sync instead of one per generator.

Every party runs the same deterministic interleaving, so messages pair up in
issue order (as in `prix.fss.wave_gated`) and dealer requests keep one order
for record/replay. A generator must not make blocking communication calls
between its yields; dealer requests (a separate channel) are allowed.
"""

import functools
import operator

import jax
import jax.numpy as jnp
import numpy as np

from prix.communicator.communicator import AsyncCommHandle
from prix.communicator.communicator import set_lockstep_batch

_COALESCE_OPS = frozenset(("sum", "xor", "bxor"))


@jax.jit
def _concat_1d_jit(arrays):
    return jnp.concatenate([a.reshape(-1) for a in arrays], axis=0)


@functools.partial(jax.jit, static_argnames=("specs",))
def _split_1d_jit(arr, specs):
    return tuple(arr[s:e].reshape(shp) for s, e, shp in specs)


@functools.partial(jax.jit, static_argnames=("specs",))
def _split_gathered_jit(gathered, specs):
    outs = []
    for kind, op, s, e, shp in specs:
        slices = tuple(g[s:e] for g in gathered)
        if kind == "all_gather":
            outs.append(tuple(x.reshape(shp) for x in slices))
        elif op == "sum":
            acc = slices[0]
            for x in slices[1:]:
                acc = acc + x
            outs.append(acc.reshape(shp))
        else:
            acc = slices[0]
            for x in slices[1:]:
                acc = acc ^ x
            outs.append(acc.reshape(shp))
    return tuple(outs)


def _split_gathered_np(gathered, specs):
    outs = []
    with np.errstate(over="ignore"):
        for kind, op, s, e, shp in specs:
            slices = [g[s:e] for g in gathered]
            if kind == "all_gather":
                outs.append([x.reshape(shp) for x in slices])
            elif op == "sum":
                outs.append(functools.reduce(operator.add, slices).reshape(shp))
            else:
                outs.append(functools.reduce(operator.xor, slices).reshape(shp))
    return outs


class _LockstepBatch:
    """Buffers async collectives issued in one lockstep round and coalesces."""

    def __init__(self):
        self.entries = []  # list of (comm_inst, kind, array, op)
        self._flushed = False
        self._resolved = False
        self._shared_handle = None
        self._shared_unpack = None
        self._individual_handles = None
        self._results = None

    def try_defer(self, comm_inst, kind, args, kwargs):
        """Buffer an eligible async collective and return its handle."""
        if self._flushed:
            return None
        if kind == "all_reduce":
            if not args and "array" not in kwargs:
                return None
            array = args[0] if args else kwargs["array"]
            op = args[1] if len(args) > 1 else kwargs.get("op", "sum")
            batched = args[2] if len(args) > 2 else kwargs.get("batched", False)
            async_op = (
                args[3] if len(args) > 3 else kwargs.get("async_op", False)
            )
            if not async_op or batched or op not in _COALESCE_OPS:
                return None
        elif kind == "all_gather":
            if not args and "array" not in kwargs:
                return None
            array = args[0] if args else kwargs["array"]
            async_op = (
                args[1] if len(args) > 1 else kwargs.get("async_op", False)
            )
            if not async_op:
                return None
            op = None
        else:
            return None

        raw = array.share if hasattr(array, "share") else array
        if not isinstance(raw, (jax.Array, np.ndarray)):
            return None

        idx = len(self.entries)
        self.entries.append((comm_inst, kind, array, op))
        return AsyncCommHandle(
            lambda i=idx: self._wait_entry(i),
            lambda i=idx: self._entry_ready(i),
        )

    def _can_shm_coalesce(self, comm_inst, raws):
        if getattr(comm_inst, "_shm", None) is None:
            return True
        limit = getattr(type(comm_inst), "SHM_SLOT_BYTES", 0)
        if limit <= 0:
            return True
        sizes = [int(r.nbytes) for r in raws]
        total = sum(((nb + 7) & ~7) for nb in sizes)
        # Never push individually SHM-eligible messages onto mailbox queues.
        if total > limit and any(nb <= limit for nb in sizes):
            return False
        return True

    def _issue_individual(self):
        handles = []
        for c, kind, arr, op in self.entries:
            if kind == "all_reduce":
                handles.append(
                    type(c).all_reduce(
                        c, arr, op=op, batched=False, async_op=True
                    )
                )
            else:
                handles.append(type(c).all_gather(c, arr, async_op=True))
        self._individual_handles = handles

    def flush(self):
        """Dispatch buffered collectives (coalesced into one when eligible)."""
        if self._flushed:
            return
        self._flushed = True
        n = len(self.entries)
        if n == 0:
            return

        # Clear TLS batch while invoking the real transport methods.
        prev = set_lockstep_batch(None)
        try:
            if n == 1:
                self._issue_individual()
                return

            c0 = self.entries[0][0]
            if any(e[0] is not c0 for e in self.entries):
                self._issue_individual()
                return

            raws = [
                a.share if hasattr(a, "share") else a
                for _, _, a, _ in self.entries
            ]
            if not self._can_shm_coalesce(c0, raws):
                self._issue_individual()
                return

            devs = [c0._get_device(a) for _, _, a, _ in self.entries]
            same_dev = all(d == devs[0] for d in devs) and not isinstance(
                devs[0], jax.sharding.Sharding
            )
            dtypes = [r.dtype for r in raws]
            same_dtype = all(dt == dtypes[0] for dt in dtypes)
            all_jax = all(isinstance(r, jax.Array) for r in raws)
            kinds = [e[1] for e in self.entries]
            ops = [e[3] for e in self.entries]

            # Path 1: All all_reduce with same op & same dtype & same device ->
            # single concatenated all_reduce (1 D2H, 1 send, 1 recv, 1 H2D).
            if (
                all(k == "all_reduce" for k in kinds)
                and all(o == ops[0] for o in ops)
                and same_dtype
                and same_dev
            ):
                specs = []
                off = 0
                for r in raws:
                    sz = int(r.size)
                    specs.append((off, off + sz, tuple(r.shape)))
                    off += sz
                specs_t = tuple(specs)
                cat = (
                    _concat_1d_jit(tuple(raws))
                    if all_jax
                    else np.concatenate(
                        [np.asarray(r).reshape(-1) for r in raws], axis=0
                    )
                )
                self._shared_handle = type(c0).all_reduce(
                    c0, cat, op=ops[0], batched=False, async_op=True
                )

                def _unpack_ar(res):
                    if isinstance(res, jax.Array):
                        return list(_split_1d_jit(res, specs_t))
                    return [res[s:e].reshape(shp) for s, e, shp in specs_t]

                self._shared_unpack = _unpack_ar
                return

            # Path 2: All all_gather or mixed all_reduce+all_gather, same dtype
            # and same device -> single concatenated all_gather + fused unpack.
            if same_dtype and same_dev:
                specs = []
                off = 0
                for (_, kind, _, op), r in zip(self.entries, raws, strict=True):
                    sz = int(r.size)
                    specs.append((kind, op, off, off + sz, tuple(r.shape)))
                    off += sz
                specs_t = tuple(specs)
                cat = (
                    _concat_1d_jit(tuple(raws))
                    if all_jax
                    else np.concatenate(
                        [np.asarray(r).reshape(-1) for r in raws], axis=0
                    )
                )
                self._shared_handle = type(c0).all_gather(
                    c0, cat, async_op=True
                )

                def _unpack_ag(gathered):
                    if gathered and isinstance(gathered[0], jax.Array):
                        raw_out = _split_gathered_jit(tuple(gathered), specs_t)
                        return [
                            list(item)
                            if specs_t[i][0] == "all_gather"
                            else item
                            for i, item in enumerate(raw_out)
                        ]
                    return _split_gathered_np(gathered, specs_t)

                self._shared_unpack = _unpack_ag
                return

            # Path 3: All all_reduce with same op but mixed dtypes ->
            # native batched all_reduce.
            if all(k == "all_reduce" for k in kinds) and all(
                o == ops[0] for o in ops
            ):
                self._shared_handle = type(c0).all_reduce(
                    c0,
                    [a for _, _, a, _ in self.entries],
                    op=ops[0],
                    batched=True,
                    async_op=True,
                )
                self._shared_unpack = lambda res: list(res)
                return

            self._issue_individual()
        finally:
            set_lockstep_batch(prev)

    def _entry_ready(self, idx):
        if not self._flushed:
            return False
        if self._resolved:
            return True
        if self._shared_handle is not None:
            return self._shared_handle.is_completed()
        return self._individual_handles[idx].is_completed()

    def _wait_entry(self, idx):
        if not self._flushed:
            self.flush()
        if self._shared_handle is not None:
            if not self._resolved:
                self._results = self._shared_unpack(self._shared_handle.wait())
                self._resolved = True
            return self._results[idx]
        return self._individual_handles[idx].wait()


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


def concurrent_gen(*gens):
    """Compose round generators concurrently inside an outer round generator."""
    results = [None] * len(gens)
    pending = {}
    for i, g in enumerate(gens):
        try:
            pending[i] = next(g)
        except StopIteration as stop:
            results[i] = stop.value
    while pending:
        keys = tuple(pending.keys())
        vals = yield tuple(pending[k] for k in keys)
        nxt = {}
        for k, val in zip(keys, vals, strict=True):
            try:
                nxt[k] = gens[k].send(val)
            except StopIteration as stop:
                results[k] = stop.value
        pending = nxt
    return results


def run_concurrently(*gens):
    """Run round generators in lockstep; return their values in order."""
    results = [None] * len(gens)
    pending = {}
    batch = _LockstepBatch() if len(gens) >= 2 else None
    prev_batch = set_lockstep_batch(batch)
    try:
        for i, g in enumerate(gens):
            try:
                pending[i] = next(g)
            except StopIteration as stop:
                results[i] = stop.value
    finally:
        set_lockstep_batch(prev_batch)
    if batch is not None:
        batch.flush()

    while pending:
        waited = {i: _wait(item) for i, item in pending.items()}
        nxt = {}
        batch = _LockstepBatch() if len(waited) >= 2 else None
        prev_batch = set_lockstep_batch(batch)
        try:
            for i, val in waited.items():
                try:
                    nxt[i] = gens[i].send(val)
                except StopIteration as stop:
                    results[i] = stop.value
        finally:
            set_lockstep_batch(prev_batch)
        if batch is not None:
            batch.flush()
        pending = nxt
    return results

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Single-process threaded communicator for `prix.simulate()`."""

import collections
import functools
import sys
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

from prix.runtime.tls import PartyLocal

from .communicator import AsyncCommHandle
from .communicator import Communicator
from .communicator import _logging
from .desync import RankDesyncError
from .desync import capture_callsite
from .desync import format_stack_brief
from .desync import payload_shape_sig
from .desync import trace_comm_enabled
from .desync import unwrap_trace_envelope
from .desync import wrap_trace_envelope


class _InProcCluster:
    """Shared in-memory mailbox fabric for one `prix.simulate()` session.

    Provides zero-copy in-memory queues, peer crash propagation, and immediate
    deadlock / rank-desync detection across party threads.
    """

    def __init__(self, world_size, total_ranks, timeout=60.0):
        self.world_size = int(world_size)
        self.total_ranks = int(total_ranks)
        self.timeout = float(timeout)
        self.cv = threading.Condition()
        self.channels = {
            (s, d): collections.deque()
            for s in range(self.total_ranks)
            for d in range(self.total_ranks)
            if s != d
        }
        self.waiting = {}  # rank -> (src, tag, op, callsite, thread_id)
        self.exited = set()  # ranks that exited normally
        self.abort_error = None
        self._barrier_gen = 0
        self._barrier_arrived = set()

    def send(self, src, dst, tag, payload):
        """Enqueue `(tag, payload)` on channel `(src, dst)`."""
        with self.cv:
            if self.abort_error is not None:
                raise self.abort_error
            self.channels[(int(src), int(dst))].append((tag, payload))
            self.cv.notify_all()

    def _has_msg(self, src, dst, tag):
        q = self.channels[(int(src), int(dst))]
        return any(t == tag for t, _ in q)

    def _pop_msg(self, src, dst, tag):
        q = self.channels[(int(src), int(dst))]
        for idx, (t, payload) in enumerate(q):
            if t == tag:
                del q[idx]
                return payload
        raise KeyError(tag)

    def _format_waiters(self):
        frames = sys._current_frames()
        lines = []
        for r in range(self.world_size):
            if r in self.exited:
                lines.append(f"  rank {r}: already exited")
            elif r in self.waiting:
                src, _tag, op, callsite, tid = self.waiting[r]
                extra = ""
                fr = frames.get(tid)
                if fr is not None:
                    brief = format_stack_brief(fr, limit=4)
                    if brief:
                        extra = "\n" + brief
                lines.append(
                    f"  rank {r}: waiting on rank {src} in {op} "
                    f"at {callsite}{extra}"
                )
            else:
                lines.append(f"  rank {r}: running")
        return "\n".join(lines)

    def _detect_deadlock(self, dst, src, tag):
        """Return a reason string if waiting on `src` is deadlocked."""
        if src in self.exited and not self._has_msg(src, dst, tag):
            return (
                f"rank {dst} is waiting on rank {src}, which already exited:\n"
                + self._format_waiters()
            )
        # Check if every computing rank is either waiting or exited, and NO
        # waiting rank already has a matching message queued (which just means
        # it has not yet woken up from cv.wait()).
        if dst < self.world_size:
            all_stalled = all(
                (r in self.waiting or r in self.exited)
                for r in range(self.world_size)
            )
            if all_stalled and self.waiting:
                any_ready = any(
                    w_op != "barrier" and self._has_msg(w_src, r, w_tag)
                    for r, (w_src, w_tag, w_op, _, _) in self.waiting.items()
                )
                dealer_waiting = any(
                    w_src >= self.world_size and w_src not in self.exited
                    for w_src, _, _, _, _ in self.waiting.values()
                )
                if not any_ready and not dealer_waiting:
                    return (
                        "MPC deadlock detected (all parties blocked with no "
                        "matching messages):\n" + self._format_waiters()
                    )
        return None

    def recv(self, dst, src, tag=None, op="recv", callsite="<unknown>"):
        """Receive message from `src` to `dst`, detecting peer deadlocks."""
        dst = int(dst)
        src = int(src)
        deadline = time.monotonic() + self.timeout
        tid = threading.get_ident()
        with self.cv:
            while True:
                if self.abort_error is not None:
                    raise self.abort_error
                if self._has_msg(src, dst, tag):
                    self.waiting.pop(dst, None)
                    return self._pop_msg(src, dst, tag)
                self.waiting[dst] = (src, tag, op, callsite, tid)
                reason = self._detect_deadlock(dst, src, tag)
                if reason is not None:
                    err = RankDesyncError(reason)
                    self.abort_error = err
                    self.cv.notify_all()
                    raise err
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self.waiting.pop(dst, None)
                    raise TimeoutError(
                        f"prix.simulate: rank {dst} timed out after "
                        f"{self.timeout}s waiting on rank {src} in {op}:\n"
                        + self._format_waiters()
                    )
                self.cv.wait(timeout=min(rem, 0.25))

    def has(self, dst, src, tag=None):
        """Return True if a matching message from `src` to `dst` is queued."""
        with self.cv:
            return self._has_msg(src, dst, tag)

    def barrier(self, rank, callsite="<unknown>"):
        """Synchronize all computing parties (ranks < world_size)."""
        if self.world_size <= 1 or rank >= self.world_size:
            return
        deadline = time.monotonic() + self.timeout
        tid = threading.get_ident()
        with self.cv:
            gen = self._barrier_gen
            self._barrier_arrived.add(rank)
            if len(self._barrier_arrived) == self.world_size:
                self._barrier_arrived.clear()
                self._barrier_gen += 1
                for r in range(self.world_size):
                    self.waiting.pop(r, None)
                self.cv.notify_all()
                return
            self.waiting[rank] = (rank, None, "barrier", callsite, tid)
            while self._barrier_gen == gen:
                if self.abort_error is not None:
                    raise self.abort_error
                if any(
                    r in self.exited and r not in self._barrier_arrived
                    for r in range(self.world_size)
                ):
                    err = RankDesyncError(
                        f"rank {rank} blocked in barrier after a peer exited:\n"
                        + self._format_waiters()
                    )
                    self.abort_error = err
                    self.cv.notify_all()
                    raise err
                # Deadlock if all remaining ranks are waiting on non-barrier ops
                # with no ready messages.
                other_stalled = all(
                    (
                        r in self._barrier_arrived
                        or r in self.waiting
                        or r in self.exited
                    )
                    for r in range(self.world_size)
                )
                if other_stalled:
                    dealer_waiting = any(
                        r < self.world_size
                        and w_src >= self.world_size
                        and w_src not in self.exited
                        for r, (w_src, _, _, _, _) in self.waiting.items()
                    )
                    non_barrier_waiters = [
                        r
                        for r, (w_src, w_tag, op, _, _) in self.waiting.items()
                        if r < self.world_size
                        and op != "barrier"
                        and not self._has_msg(w_src, r, w_tag)
                    ]
                    if non_barrier_waiters and not dealer_waiting:
                        err = RankDesyncError(
                            "MPC parties diverged (barrier vs collective):\n"
                            + self._format_waiters()
                        )
                        self.abort_error = err
                        self.cv.notify_all()
                        raise err
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self._barrier_arrived.discard(rank)
                    self.waiting.pop(rank, None)
                    raise TimeoutError(
                        f"prix.simulate: rank {rank} timed out in barrier:\n"
                        + self._format_waiters()
                    )
                self.cv.wait(timeout=min(rem, 0.25))
            self.waiting.pop(rank, None)

    def mark_exited(self, rank):
        """Record normal exit of `rank` and wake any waiting peers."""
        with self.cv:
            self.exited.add(int(rank))
            self.waiting.pop(int(rank), None)
            self.cv.notify_all()

    def abort(self, rank, exc):
        """Record an error from `rank` and wake every blocked thread."""
        with self.cv:
            if self.abort_error is None:
                self.abort_error = exc
            self.waiting.pop(int(rank), None)
            self.cv.notify_all()


class ThreadCommunicator(Communicator):
    """In-process multi-thread communicator used by `prix.simulate()`."""

    BYTES_PER_ELEMENT = 8
    _tls = PartyLocal()

    @classmethod
    def initialize(
        cls,
        rank,
        world_size,
        cluster=None,
        init_dealer=False,
        **_ignored,
    ):
        """Initialize the thread-local communicator instance."""
        if cluster is None:
            raise ValueError("ThreadCommunicator requires a shared `cluster`")
        cls._tls.instance = cls(
            rank=rank,
            world_size=world_size,
            cluster=cluster,
            init_dealer=init_dealer,
        )

    @classmethod
    def get(cls):
        """Return this thread's communicator instance."""
        return getattr(cls._tls, "instance", None)

    @classmethod
    def is_initialized(cls):
        """Return True if this thread has an initialized communicator."""
        return getattr(cls._tls, "instance", None) is not None

    @classmethod
    def shutdown(cls):
        """Clear this thread's communicator instance."""
        cls._tls.instance = None

    def __init__(self, rank, world_size, cluster, init_dealer=False):
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.cluster = cluster
        self.inproc = True
        self.dealer_initialized = bool(init_dealer)
        self.dealer_offset = 1 if init_dealer else 0
        self._seq_id = 0
        self._group_seq_ids = {}
        self.reset_communication_stats()
        self.dealer_group = (
            list(range(self.world_size + 1)) if init_dealer else []
        )

    @staticmethod
    def _from_transport(payload, device=None):
        if isinstance(payload, tuple):
            return tuple(
                ThreadCommunicator._from_transport(x, device=device)
                for x in payload
            )
        if isinstance(payload, np.ndarray):
            if device is not None:
                from prix.encoder import adapt_sharding

                return jax.device_put(
                    payload, adapt_sharding(device, payload.shape)
                )
            return jnp.asarray(payload)
        return payload

    @staticmethod
    def _np_reduce(arrays, op):
        if op == "sum":
            return functools.reduce(np.add, arrays)
        if op in ("xor", "bxor"):
            return functools.reduce(np.bitwise_xor, arrays)
        raise NotImplementedError(f"Unsupported reduction op: {op}")

    def _send_raw(self, dst, payload, tag=None, op="send", callsite=None):
        if isinstance(payload, np.ndarray) and payload.flags.writeable:
            payload = payload.copy()
        elif isinstance(payload, list):
            payload = [
                p.copy()
                if isinstance(p, np.ndarray) and p.flags.writeable
                else p
                for p in payload
            ]
        elif isinstance(payload, tuple):
            payload = tuple(
                p.copy()
                if isinstance(p, np.ndarray) and p.flags.writeable
                else p
                for p in payload
            )
        self._account_send(dst, payload)
        out = (
            wrap_trace_envelope(op, payload, callsite)
            if (callsite is not None and trace_comm_enabled())
            else payload
        )
        self.cluster.send(self.rank, dst, tag, out)

    def _recv_raw(
        self, src, tag=None, op="recv", expected_sig=None, callsite=None
    ):
        cs = callsite or "<unknown>"
        raw = self.cluster.recv(self.rank, src, tag=tag, op=op, callsite=cs)
        self._account_wait(src)
        if callsite is not None and trace_comm_enabled():
            return unwrap_trace_envelope(
                op, expected_sig, self.rank, src, cs, raw
            )
        return raw

    @_logging
    def send_obj(self, obj, dst, group=None):
        """Send a Python object to `dst`."""
        self._send_raw(dst, obj, tag=None, op="send_obj")

    def recv_obj(self, src, group=None):
        """Receive a Python object from `src`."""
        if src is None:
            raise ValueError("ThreadCommunicator.recv_obj requires `src`")
        return self._recv_raw(src, tag=None, op="recv_obj")

    @_logging
    def broadcast_obj(self, obj, src, group=None):
        """Broadcast a Python object from `src` to `group`."""
        targets = range(self.world_size) if group is None else group
        if self.rank == src:
            for dst in targets:
                if dst != self.rank:
                    self._send_raw(dst, obj, tag=None, op="broadcast_obj")
            return obj
        return self._recv_raw(src, tag=None, op="broadcast_obj")

    @_logging
    def send(self, array, dst):
        """Send an array to `dst`."""
        self._send_raw(dst, self._to_transport(array), tag=None, op="send")

    @_logging
    def recv(self, array=None, src=None):
        """Receive an array from `src`."""
        if src is None:
            raise ValueError("ThreadCommunicator.recv requires `src`")
        raw = self._recv_raw(src, tag=None, op="recv")
        return self._from_transport(raw, device=self._get_device(array))

    @_logging
    def scatter(self, scatter_list, src, size=None, async_op=False):
        """Scatter arrays from `src` to all parties."""
        cs = capture_callsite()
        seq_id = self._next_seq_id()
        if self.rank == src:
            for dst in range(self.world_size):
                if dst != self.rank:
                    self._send_raw(
                        dst,
                        self._to_transport(scatter_list[dst]),
                        tag=seq_id,
                        op="scatter",
                        callsite=cs,
                    )
            res = self._from_transport(self._to_transport(scatter_list[src]))
        else:
            raw = self._recv_raw(
                src, tag=seq_id, op="scatter", expected_sig=None, callsite=cs
            )
            res = self._from_transport(raw)
        return AsyncCommHandle(lambda: res, lambda: True) if async_op else res

    @_logging
    def reduce(self, array, dst, op="sum", batched=False, async_op=False):
        """Reduce arrays across all parties to `dst`."""
        cs = capture_callsite()
        payload = (
            [self._to_transport(a) for a in array]
            if batched
            else self._to_transport(array)
        )
        sig = payload_shape_sig(payload)
        op_name = f"reduce:{op}:dst={dst}"
        seq_id = self._next_seq_id()
        if self.rank != dst:
            self._send_raw(dst, payload, tag=seq_id, op=op_name, callsite=cs)
            if async_op:
                return AsyncCommHandle(lambda: None, lambda: True)
            return None

        devices = (
            [self._get_device(a) for a in array]
            if batched
            else self._get_device(array)
        )

        def _do_wait():
            received = [
                payload
                if r == self.rank
                else self._recv_raw(
                    r, tag=seq_id, op=op_name, expected_sig=sig, callsite=cs
                )
                for r in range(self.world_size)
            ]
            if batched:
                return [
                    self._from_transport(
                        self._np_reduce(
                            [received[r][k] for r in range(self.world_size)], op
                        ),
                        device=devices[k],
                    )
                    for k in range(len(payload))
                ]
            return self._from_transport(
                self._np_reduce(received, op), device=devices
            )

        if async_op:
            return AsyncCommHandle(
                _do_wait,
                lambda: all(
                    r == self.rank or self.cluster.has(self.rank, r, seq_id)
                    for r in range(self.world_size)
                ),
            )
        return _do_wait()

    @_logging
    def all_reduce(self, array, op="sum", batched=False, async_op=False):
        """Reduce arrays across all parties and return to all."""
        cs = capture_callsite()
        payload = (
            [self._to_transport(a) for a in array]
            if batched
            else self._to_transport(array)
        )
        sig = payload_shape_sig(payload)
        op_name = f"all_reduce:{op}"
        seq_id = self._next_seq_id()
        for dst in range(self.world_size):
            if dst != self.rank:
                self._send_raw(
                    dst, payload, tag=seq_id, op=op_name, callsite=cs
                )

        devices = (
            [self._get_device(a) for a in array]
            if batched
            else self._get_device(array)
        )

        def _do_wait():
            received = [
                payload
                if r == self.rank
                else self._recv_raw(
                    r, tag=seq_id, op=op_name, expected_sig=sig, callsite=cs
                )
                for r in range(self.world_size)
            ]
            if batched:
                return [
                    self._from_transport(
                        self._np_reduce(
                            [received[r][k] for r in range(self.world_size)], op
                        ),
                        device=devices[k],
                    )
                    for k in range(len(payload))
                ]
            return self._from_transport(
                self._np_reduce(received, op), device=devices
            )

        if async_op:
            return AsyncCommHandle(
                _do_wait,
                lambda: all(
                    r == self.rank or self.cluster.has(self.rank, r, seq_id)
                    for r in range(self.world_size)
                ),
            )
        return _do_wait()

    @_logging
    def gather(self, array, dst, async_op=False):
        """Gather arrays from all parties to `dst`."""
        cs = capture_callsite()
        dev = self._get_device(array)
        payload = self._to_transport(array)
        sig = payload_shape_sig(payload)
        op_name = f"gather:dst={dst}"
        seq_id = self._next_seq_id()
        if self.rank != dst:
            self._send_raw(dst, payload, tag=seq_id, op=op_name, callsite=cs)
            return (
                AsyncCommHandle(lambda: None, lambda: True)
                if async_op
                else None
            )

        def _do_wait():
            out = []
            for r in range(self.world_size):
                if r == self.rank:
                    out.append(self._from_transport(payload, device=dev))
                else:
                    raw = self._recv_raw(
                        r, tag=seq_id, op=op_name, expected_sig=sig, callsite=cs
                    )
                    out.append(self._from_transport(raw, device=dev))
            return out

        def _is_ready():
            return all(
                self.cluster.has(self.rank, r, seq_id)
                for r in range(self.world_size)
                if r != self.rank
            )

        return AsyncCommHandle(_do_wait, _is_ready) if async_op else _do_wait()

    @_logging
    def all_gather(self, array, async_op=False):
        """Gather arrays from all parties to every party."""
        cs = capture_callsite()
        dev = self._get_device(array)
        payload = self._to_transport(array)
        sig = payload_shape_sig(payload)
        seq_id = self._next_seq_id()
        for dst in range(self.world_size):
            if dst != self.rank:
                self._send_raw(
                    dst, payload, tag=seq_id, op="all_gather", callsite=cs
                )

        def _do_wait():
            out = []
            for r in range(self.world_size):
                if r == self.rank:
                    out.append(self._from_transport(payload, device=dev))
                else:
                    raw = self._recv_raw(
                        r,
                        tag=seq_id,
                        op="all_gather",
                        expected_sig=sig,
                        callsite=cs,
                    )
                    out.append(self._from_transport(raw, device=dev))
            return out

        def _is_ready():
            return all(
                self.cluster.has(self.rank, r, seq_id)
                for r in range(self.world_size)
                if r != self.rank
            )

        return AsyncCommHandle(_do_wait, _is_ready) if async_op else _do_wait()

    @_logging
    def broadcast(self, array, src, group=None, async_op=False):
        """Broadcast an array from `src` to `group`."""
        cs = capture_callsite()
        dev = self._get_device(array)
        if group is None:
            targets = tuple(range(self.world_size))
            tag = self._next_seq_id()
        else:
            targets = tuple(dict.fromkeys(int(r) for r in group))
            if self.rank != src and self.rank not in targets:
                return (
                    AsyncCommHandle(lambda: array, lambda: True)
                    if async_op
                    else array
                )
            key = (int(src), tuple(sorted(set(targets) | {int(src)})))
            sub_seq = self._group_seq_ids.get(key, 0) + 1
            self._group_seq_ids[key] = sub_seq
            tag = f"bcast:{key[0]}:{','.join(map(str, key[1]))}:{sub_seq}"
        op_name = f"broadcast:src={src}"
        if self.rank == src:
            payload = self._to_transport(array)
            for dst in targets:
                if dst != self.rank:
                    self._send_raw(
                        dst, payload, tag=tag, op=op_name, callsite=cs
                    )
            out = self._from_transport(payload, device=dev)
            return (
                AsyncCommHandle(lambda: out, lambda: True) if async_op else out
            )

        def _do_wait():
            raw = self._recv_raw(
                src, tag=tag, op=op_name, expected_sig=None, callsite=cs
            )
            return self._from_transport(raw, device=dev)

        if async_op:
            return AsyncCommHandle(
                _do_wait, lambda: self.cluster.has(self.rank, src, tag)
            )
        return _do_wait()

    @_logging
    def barrier(self):
        """Synchronize all computing parties."""
        cs = capture_callsite()
        self.cluster.barrier(self.rank, callsite=cs)
        self._account_sync_point()

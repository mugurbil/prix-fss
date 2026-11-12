#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""In-process and multiprocess communicator using queues and shared memory."""

import functools
import struct
import threading

import jax
import jax.numpy as jnp
import numpy as np

from .communicator import AsyncCommHandle
from .communicator import Communicator
from .communicator import _logging
from .tcp_communicator import _is_non_cpu_jax_array
from .tcp_communicator import _reduce_2p_on_device

_SHM_MSG = struct.Struct("<BIII")  # kind, seq_id, slot, n_elements
_SHM_DATA = 0
_SHM_ACK = 1


class _ShmChannel:
    """Two-party shared-memory channel used by the "shm" transport.

    Each party owns NUM_SLOTS slots in its own buffer and writes outgoing data
    there; a small notification (seq_id, slot, n) goes over a pipe. A reader
    thread on the receiving side copies the data out of the peer's slot as
    soon as the notification arrives and sends an ACK; a sender never
    overwrites a slot before the ACK for that slot's previous use has
    arrived. Because the copy happens on the reader thread, a slot is
    released even if the receiving party's main thread is busy (computing, or
    blocked in another collective), so the ACK wait can never deadlock
    against the peer's program order.
    """

    NUM_SLOTS = 4

    def __init__(self, conn, my_shm, peer_shm, timeout=600.0):
        self.conn = conn
        self.my_shm = my_shm
        self.peer_shm = peer_shm
        self.timeout = timeout
        self.cv = threading.Condition()
        self.send_lock = threading.Lock()
        self.slot_free = [True] * self.NUM_SLOTS
        self.next_slot = 0
        self.received = {}
        self.error = None
        self.thread = threading.Thread(
            target=self._reader, name="prix-shm-reader", daemon=True
        )
        self.thread.start()

    def _reader(self):
        try:
            while True:
                kind, seq_id, slot, n = _SHM_MSG.unpack(self.conn.recv_bytes())
                if kind == _SHM_DATA:
                    data = np.array(self.peer_shm[slot, :n], copy=True)
                    with self.send_lock:
                        self.conn.send_bytes(
                            _SHM_MSG.pack(_SHM_ACK, seq_id, slot, 0)
                        )
                    with self.cv:
                        self.received[seq_id] = data
                        self.cv.notify_all()
                elif kind == _SHM_ACK:
                    with self.cv:
                        self.slot_free[slot] = True
                        self.cv.notify_all()
        except (EOFError, OSError, struct.error) as e:
            with self.cv:
                self.error = e
                self.cv.notify_all()

    def _check(self, ok, what):
        if self.error is not None:
            raise ConnectionError(
                f"PriX shm: peer channel closed while waiting for {what}: "
                f"{self.error!r}"
            )
        if not ok:
            raise TimeoutError(
                f"PriX shm: timed out after {self.timeout}s waiting for {what}"
            )

    def send(self, seq_id, flat_parts, total_n):
        """Write `flat_parts` (1-D int64) into the next free slot."""
        with self.cv:
            slot = self.next_slot
            ok = self.cv.wait_for(
                lambda: self.slot_free[slot] or self.error is not None,
                self.timeout,
            )
            self._check(ok, f"the peer to release slot {slot}")
            self.slot_free[slot] = False
            self.next_slot = (slot + 1) % self.NUM_SLOTS
        offset = 0
        for part in flat_parts:
            sz = part.size
            self.my_shm[slot, offset : offset + sz] = part
            offset += sz
        with self.send_lock:
            self.conn.send_bytes(
                _SHM_MSG.pack(_SHM_DATA, seq_id, slot, total_n)
            )

    def has(self, seq_id):
        """Return whether message `seq_id` has been received."""
        with self.cv:
            return seq_id in self.received

    def recv(self, seq_id):
        """Block until message `seq_id` arrives and return its array."""
        with self.cv:
            ok = self.cv.wait_for(
                lambda: seq_id in self.received or self.error is not None,
                self.timeout,
            )
            if seq_id in self.received:
                return self.received.pop(seq_id)
            self._check(ok, f"message {seq_id}")


class InProcessCommunicator(Communicator):
    """In-process / multiprocess communicator using queues and shared memory."""

    BYTES_PER_ELEMENT = 8
    SHM_SLOT_ELEMS = 2 * 1024 * 1024
    tls = threading.local()
    mailbox = None
    barrier_obj = None
    shm_buffers = None
    peer_pipes = None
    lock = threading.Lock()

    @classmethod
    def initialize(
        cls,
        rank,
        world_size,
        evaluator_size=0,
        mailbox=None,
        barrier=None,
        init_dealer=False,
    ):
        """Initialize the thread-local communicator instance."""
        if mailbox is not None:
            InProcessCommunicator.mailbox = mailbox
        if barrier is not None:
            InProcessCommunicator.barrier_obj = barrier
        cls.tls.instance = cls(
            rank, world_size, evaluator_size, init_dealer=init_dealer
        )

    def __init__(self, rank, world_size, evaluator_size=0, init_dealer=False):
        self.rank = rank
        self.world_size = world_size
        self.evaluator_size = evaluator_size
        self.dealer_initialized = init_dealer
        self.dealer_offset = 1 if init_dealer else 0
        self._pending = []
        self._shm = None
        if (
            self.world_size == 2
            and self.rank < 2
            and InProcessCommunicator.shm_buffers is not None
            and InProcessCommunicator.peer_pipes is not None
        ):
            self._shm = InProcessCommunicator._get_shm_channel(self.rank)
        self.reset_communication_stats()
        self._name = f"rank_{rank}"
        self._seq_id = 0

        # Setup evaluator & dealer groups
        eval_base = self.world_size + self.dealer_offset
        self.eval_groups = [
            [[i, eval_base + j] for j in range(self.evaluator_size)]
            for i in range(self.world_size)
        ]
        self.eval_comm_group = [
            eval_base + i for i in range(self.evaluator_size)
        ]
        self.dealer_group = (
            list(range(self.world_size + 1)) if init_dealer else []
        )
        self.dealer_comm_group = [0, self.world_size] if init_dealer else []

    def _next_seq_id(self):
        s = self._seq_id
        self._seq_id += 1
        return s

    # One reader thread per process and pipe (survives re-initialisation).
    _shm_channel = None

    @classmethod
    def _get_shm_channel(cls, rank):
        conn = cls.peer_pipes[rank]
        ch = cls._shm_channel
        if ch is None or ch.conn is not conn or ch.error is not None:
            nslots = _ShmChannel.NUM_SLOTS
            my_shm = np.frombuffer(
                cls.shm_buffers[rank], dtype=np.int64
            ).reshape(nslots, cls.SHM_SLOT_ELEMS)
            peer_shm = np.frombuffer(
                cls.shm_buffers[1 - rank], dtype=np.int64
            ).reshape(nslots, cls.SHM_SLOT_ELEMS)
            ch = cls._shm_channel = _ShmChannel(conn, my_shm, peer_shm)
        return ch

    @classmethod
    def _shm_eligible(cls, payload, batched):
        """Return True if payload can use shared memory (dtype and size)."""
        parts = payload if batched else [payload]
        if not all(
            isinstance(p, np.ndarray) and p.dtype == np.int64 for p in parts
        ):
            return False
        return sum(int(p.size) for p in parts) <= cls.SHM_SLOT_ELEMS

    @classmethod
    def get(cls):
        """Return the thread-local communicator instance, or None."""
        if not hasattr(cls.tls, "instance"):
            return None
        return cls.tls.instance

    @classmethod
    def is_initialized(cls):
        """Return whether the thread-local communicator is initialized."""
        return hasattr(cls.tls, "instance") and cls.tls.instance is not None

    @classmethod
    def shutdown(cls):
        """Reset the thread-local communicator state."""
        cls.tls = threading.local()

    def _put_to_mailbox(self, dst, payload, tag=None):
        # multiprocessing.Queue pickles on a feeder thread: snapshot mutable
        # arrays now.
        if isinstance(payload, np.ndarray) and payload.flags.writeable:
            payload = payload.copy()
        elif isinstance(payload, tuple):
            payload = tuple(
                p.copy()
                if isinstance(p, np.ndarray) and p.flags.writeable
                else p
                for p in payload
            )
        self._account_send(dst, payload)
        self.mailbox[dst].put((self.rank, tag, payload))

    def _get_from_mailbox(self, src=None, tag=None):
        for idx, (sender_rank, t, payload) in enumerate(self._pending):
            if (src is None or sender_rank == src) and (
                tag is None or t == tag
            ):
                self._pending.pop(idx)
                self._account_wait(sender_rank)
                return sender_rank, payload

        while True:
            item = self.mailbox[self.rank].get()
            if len(item) == 3:
                sender_rank, t, payload = item
            else:
                sender_rank, payload = item
                t = None
            if (src is None or sender_rank == src) and (
                tag is None or t == tag
            ):
                self._account_wait(sender_rank)
                return sender_rank, payload
            self._pending.append((sender_rank, t, payload))

    @staticmethod
    @functools.cache
    def _default_device():
        return jax.devices()[0]

    @classmethod
    def _get_device(cls, array):
        if hasattr(array, "share"):
            array = array.share
        if isinstance(array, jnp.ndarray):
            devs = array.devices()
            if len(devs) == 1:
                dev = next(iter(devs))
                if dev != cls._default_device():
                    return dev
            elif len(devs) > 1:
                return array.sharding
        return None

    @staticmethod
    def _to_transport(array):
        if isinstance(array, tuple):
            return tuple(InProcessCommunicator._to_transport(x) for x in array)
        if hasattr(array, "share"):
            array = array.share
        if isinstance(array, (np.ndarray, jnp.ndarray)):
            return np.asarray(array)
        return array

    @staticmethod
    def _to_transport_batch(arrays):
        raw = [a.share if hasattr(a, "share") else a for a in arrays]
        return [np.asarray(x) for x in jax.device_get(raw)]

    @staticmethod
    def _from_transport(payload, device=None):
        if isinstance(payload, tuple):
            return tuple(
                InProcessCommunicator._from_transport(x, device=device)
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

    @_logging
    def send_obj(self, obj, dst, group=None):
        """Sends the specified object to the destination dst."""
        self._put_to_mailbox(dst, obj)

    def recv_obj(self, src=None, group=None):
        """Receives an object from an (optional) source src."""
        _, result = self._get_from_mailbox(src=src)
        return result

    @_logging
    def broadcast_obj(self, obj, src, group=None):
        """Broadcasts a Python object from `src` to all parties in `group`."""
        targets = range(self.world_size) if group is None else group
        if self.rank == src:
            for dst in targets:
                if dst != self.rank:
                    self._put_to_mailbox(dst, obj)
            return obj
        else:
            _, result = self._get_from_mailbox(src=src)
            return result

    @_logging
    def send(self, array, dst):
        """Sends the specified array to the destination dst."""
        self._put_to_mailbox(dst, self._to_transport(array))

    @_logging
    def recv(self, array=None, src=None):
        """Receives an array from an (optional) source src."""
        _, result = self._get_from_mailbox(src=src)
        return self._from_transport(result, device=self._get_device(array))

    def isend(self, array, dst):
        """Asynchronously sends the specified array to the destination dst."""
        self.send(array, dst)

        class Result:
            def is_completed(self):
                """Return True since send completes immediately."""
                return True

            def wait(self):
                """Return None since send is synchronous."""
                return None

        return Result()

    def irecv(self, array=None, src=None):
        """Asynchronously receives an array from an (optional) source src."""
        comm_self = self

        class Result:
            def __init__(self):
                self.completed = False
                self.value = None

            def is_completed(self):
                """Return whether the receive has completed."""
                return self.completed

            def wait(self):
                """Block until the receive completes and return the array."""
                if not self.completed:
                    self.value = comm_self.recv(array, src=src)
                    self.completed = True
                return self.value

        return Result()

    @_logging
    def scatter(self, scatter_list, src, size=None, async_op=False):
        """Scatters a list of arrays to all parties."""
        res = self._scatter(scatter_list, src)
        return AsyncCommHandle(lambda: res, lambda: True) if async_op else res

    def _scatter(self, scatter_list, src):
        if src == self.rank:
            for i in range(self.world_size):
                if i != self.rank:
                    self._put_to_mailbox(i, self._to_transport(scatter_list[i]))
            return self._from_transport(
                self._to_transport(scatter_list[self.rank])
            )
        else:
            _, payload = self._get_from_mailbox(src=src)
            return self._from_transport(payload)

    def _reduce_arrays(self, arrays, op="sum", device=None):
        if len(arrays) == 2:
            if op == "sum":
                res = arrays[0] + arrays[1]
            elif op in ("xor", "bxor"):
                res = arrays[0] ^ arrays[1]
            else:
                raise NotImplementedError(f"Unsupported reduction op: {op}")
            return self._from_transport(res, device=device)
        if op == "sum":
            res = np.add.reduce(arrays)
        elif op in ("xor", "bxor"):
            res = np.bitwise_xor.reduce(arrays)
        else:
            raise NotImplementedError(f"Unsupported reduction op: {op}")
        return self._from_transport(res, device=device)

    @_logging
    def reduce(self, array, dst, op="sum", batched=False, async_op=False):
        """Reduces the array data across all parties to `dst`."""
        if batched:
            payload = self._to_transport_batch(array)
        else:
            payload = self._to_transport(array)

        seq_id = self._next_seq_id()
        if self.rank != dst:
            self._put_to_mailbox(dst, payload, tag=seq_id)
            if async_op:
                return AsyncCommHandle(lambda: None, lambda: True)
            return None
        else:

            def _do_wait():
                gathered = {self.rank: payload}
                for other in range(self.world_size):
                    if other == self.rank:
                        continue
                    _, other_payload = self._get_from_mailbox(
                        src=other, tag=seq_id
                    )
                    gathered[other] = other_payload

                ordered = [gathered[r] for r in range(self.world_size)]
                if batched:
                    num_items = len(array)
                    return [
                        self._reduce_arrays(
                            [ordered[r][k] for r in range(self.world_size)],
                            op=op,
                            device=self._get_device(array[k]),
                        )
                        for k in range(num_items)
                    ]
                else:
                    dev = self._get_device(array)
                    return self._reduce_arrays(
                        ordered,
                        op=op,
                        device=dev,
                    )

            if async_op:
                return AsyncCommHandle(_do_wait, lambda: True)
            return _do_wait()

    @_logging
    def all_reduce(self, array, op="sum", batched=False, async_op=False):
        """Reduces array data across all parties; all get the final result."""
        raw = (
            [a.share if hasattr(a, "share") else a for a in array]
            if batched
            else (array.share if hasattr(array, "share") else array)
        )
        if batched:
            payload = self._to_transport_batch(array)
        else:
            payload = self._to_transport(raw)

        # The shared-memory path is chosen only from symmetric data (op, dtype,
        # size), so both parties always take the same path for the same
        # collective.
        if (
            self._shm is not None
            and op in ("sum", "xor", "bxor")
            and self._shm_eligible(payload, batched)
        ):
            peer = 1 - self.rank
            parts = payload if batched else [payload]
            raw_parts = raw if batched else [raw]
            total_n = sum(int(p.size) for p in parts)
            seq_id = self._next_seq_id()
            self._shm.send(seq_id, [p.reshape(-1) for p in parts], total_n)
            self._account_send(peer, nbytes=total_n * 8)
            devices = (
                [self._get_device(a) for a in array]
                if batched
                else self._get_device(array)
            )

            def _do_wait():
                other = self._shm.recv(seq_id)
                self._account_wait(peer)
                out = []
                offset = 0
                for k, p in enumerate(parts):
                    sz = int(p.size)
                    o = other[offset : offset + sz].reshape(p.shape)
                    offset += sz
                    rk = raw_parts[k]
                    if _is_non_cpu_jax_array(rk):
                        out.append(_reduce_2p_on_device(rk, o, op))
                    else:
                        res = p + o if op == "sum" else p ^ o
                        out.append(
                            self._from_transport(
                                res, device=devices[k] if batched else devices
                            )
                        )
                return out if batched else out[0]

            if async_op:
                return AsyncCommHandle(_do_wait, lambda: self._shm.has(seq_id))
            return _do_wait()

        seq_id = self._next_seq_id()
        for i in range(self.world_size):
            if i != self.rank:
                self._put_to_mailbox(i, payload, tag=seq_id)

        def _do_wait_mailbox():
            gathered = {self.rank: payload}
            for other in range(self.world_size):
                if other == self.rank:
                    continue
                _, other_payload = self._get_from_mailbox(src=other, tag=seq_id)
                gathered[other] = other_payload

            ordered = [gathered[r] for r in range(self.world_size)]
            if batched:
                num_items = len(array)
                dev = self._get_device(array[0]) if num_items > 0 else None
                return [
                    self._reduce_arrays(
                        [ordered[r][k] for r in range(self.world_size)],
                        op=op,
                        device=dev,
                    )
                    for k in range(num_items)
                ]
            else:
                dev = self._get_device(array)
                return self._reduce_arrays(
                    ordered,
                    op=op,
                    device=dev,
                )

        if async_op:
            return AsyncCommHandle(_do_wait_mailbox, lambda: True)
        return _do_wait_mailbox()

    @_logging
    def gather(self, array, dst, async_op=False):
        """Gathers a list of arrays in a single party."""
        res = self._gather(array, dst)
        return AsyncCommHandle(lambda: res, lambda: True) if async_op else res

    def _gather(self, array, dst):
        dev = self._get_device(array)
        payload = self._to_transport(array)
        if self._shm is not None and self._shm_eligible(payload, batched=False):
            peer = 1 - self.rank
            seq_id = self._next_seq_id()
            n = int(payload.size)
            if self.rank != dst:
                self._shm.send(seq_id, [payload.reshape(-1)], n)
                self._account_send(peer, nbytes=n * 8)
                return None
            other = self._shm.recv(seq_id).reshape(payload.shape)
            self._account_wait(peer)
            my_arr = (
                array
                if isinstance(array, jax.Array)
                else self._from_transport(payload, device=dev)
            )
            other_arr = self._from_transport(other, device=dev)
            return [my_arr, other_arr] if dst == 0 else [other_arr, my_arr]

        if self.rank != dst:
            self._put_to_mailbox(dst, payload)
            return None
        else:
            gathered = {self.rank: self._from_transport(payload, device=dev)}
            for other in range(self.world_size):
                if other == self.rank:
                    continue
                _, other_payload = self._get_from_mailbox(src=other)
                gathered[other] = self._from_transport(
                    other_payload, device=dev
                )
            return [gathered[r] for r in range(self.world_size)]

    @_logging
    def all_gather(self, array, async_op=False):
        """Gathers arrays from all parties in a list."""
        dev = self._get_device(array)
        payload = self._to_transport(array)
        seq_id = self._next_seq_id()
        for i in range(self.world_size):
            if i != self.rank:
                self._put_to_mailbox(i, payload, tag=seq_id)

        def _do_wait():
            gathered = {self.rank: self._from_transport(payload, device=dev)}
            for other in range(self.world_size):
                if other == self.rank:
                    continue
                _, other_payload = self._get_from_mailbox(src=other, tag=seq_id)
                gathered[other] = self._from_transport(
                    other_payload, device=dev
                )
            return [gathered[r] for r in range(self.world_size)]

        if async_op:
            return AsyncCommHandle(_do_wait, lambda: True)
        return _do_wait()

    @_logging
    def broadcast(self, array, src, group=None, async_op=False):
        """Broadcasts the array to all parties in `group`."""
        dev = self._get_device(array)
        targets = range(self.world_size) if group is None else group
        seq_id = self._next_seq_id()
        if self.rank == src:
            payload = self._to_transport(array)
            for i in targets:
                if i != self.rank:
                    self._put_to_mailbox(i, payload, tag=seq_id)
            if async_op:
                return AsyncCommHandle(
                    lambda: self._from_transport(payload, device=dev),
                    lambda: True,
                )
            return self._from_transport(payload, device=dev)
        else:

            def _do_wait():
                _, payload = self._get_from_mailbox(src=src, tag=seq_id)
                return self._from_transport(payload, device=dev)

            if async_op:
                return AsyncCommHandle(_do_wait, lambda: True)
            return _do_wait()

    @_logging
    def broadcast_parallel(self, inputs_list, src_list, groups_list):
        """Broadcasts a list of arrays across (src, group) pairs."""
        assert len(inputs_list) == len(groups_list) == len(src_list), (
            f"inputs_list ({len(inputs_list)}), src_list ({len(src_list)}), "
            f"and groups_list ({len(groups_list)}) must have the same length"
        )

        for idx, (item, src, group) in enumerate(
            zip(inputs_list, src_list, groups_list, strict=True)
        ):
            if self.rank == src:
                payload = self._to_transport(item)
                for dst in group:
                    if dst != self.rank:
                        self._put_to_mailbox(dst, payload)
            elif self.rank in group:
                _, payload = self._get_from_mailbox(src=src)
                recv_arr = self._from_transport(
                    payload, device=self._get_device(item)
                )
                if hasattr(item, "share"):
                    item.share = recv_arr
                else:
                    inputs_list[idx] = recv_arr
        return inputs_list

    @_logging
    def barrier(self):
        """Synchronize all processes at the barrier."""
        if self.barrier_obj is not None and self.rank < self.world_size:
            self.barrier_obj.wait()
            self._account_sync_point()

    def get_world_size(self):
        """Returns the size of the world."""
        return self.world_size

    def get_evaluators_size(self):
        """Returns the number of evaluators."""
        return self.evaluator_size

    def get_rank(self):
        """Returns the rank of the current process."""
        return self.rank

    def get_name(self):
        """Returns the party name of the current rank."""
        return self._name

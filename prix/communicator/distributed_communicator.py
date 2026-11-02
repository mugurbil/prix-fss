#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Distributed communicator backed by jax.distributed."""

import functools
import logging
import os

from jax._src.distributed import global_state
import jax.distributed as jdist
import jax.numpy as jnp
import numpy as np

from . import wire
from .communicator import AsyncCommHandle
from .communicator import Communicator
from .communicator import _logging


def _maybe_async(result, async_op):
    """Wrap a finished result in AsyncCommHandle when async_op is True."""
    if async_op:
        return AsyncCommHandle(lambda: result, lambda: True)
    return result


class DistributedCommunicator(Communicator):
    """Distributed communicator backed by jax.distributed's KV store."""

    BYTES_PER_ELEMENT = 8
    _instance = None
    _TIMEOUT_MS = 600_000

    @classmethod
    def initialize(
        cls,
        rank=None,
        world_size=None,
        evaluator_size=0,
        coordinator_address=None,
        init_ttp=False,
    ):
        """Initialize the singleton communicator instance."""
        if cls._instance is not None:
            return

        if rank is None:
            rank = int(
                os.environ.get("JAX_PROCESS_INDEX", os.environ.get("RANK", 0))
            )
        if world_size is None:
            world_size = int(
                os.environ.get(
                    "JAX_PROCESS_COUNT", os.environ.get("WORLD_SIZE", 1)
                )
            )
        if coordinator_address is None:
            coordinator_address = os.environ.get(
                "JAX_COORDINATOR_ADDRESS",
                os.environ.get("COORDINATOR_ADDRESS", "127.0.0.1:12345"),
            )

        total_processes = world_size + (1 if init_ttp else 0) + evaluator_size
        if global_state.client is None and total_processes > 1:
            jdist.initialize(
                coordinator_address=coordinator_address,
                num_processes=total_processes,
                process_id=rank,
            )

        cls._instance = cls(
            rank=rank,
            world_size=world_size,
            evaluator_size=evaluator_size,
            init_ttp=init_ttp,
        )

    def __init__(self, rank, world_size, evaluator_size=0, init_ttp=False):
        self.rank = rank
        self.world_size = world_size
        self.evaluator_size = evaluator_size
        self.ttp_initialized = init_ttp
        self.ttp_offset = 1 if init_ttp else 0
        self._seq_counters = {}
        self._barrier_counter = 0
        self.reset_communication_stats()
        self._name = f"rank_{rank}"
        if type(self) is DistributedCommunicator:
            logging.warning(
                "PriX DistributedCommunicator routes messages through the "
                "unencrypted jax.distributed coordinator KV store. Use "
                "transport='tcp' with tls={...} for multi-host deployments "
                "with untrusted networks or coordinators."
            )

        eval_base = self.world_size + self.ttp_offset
        self.eval_groups = [
            [[i, eval_base + j] for j in range(self.evaluator_size)]
            for i in range(self.world_size)
        ]
        self.eval_comm_group = [
            eval_base + i for i in range(self.evaluator_size)
        ]
        self.ttp_group = list(range(self.world_size + 1)) if init_ttp else []
        self.ttp_comm_group = [0, self.world_size] if init_ttp else []

    @classmethod
    def get(cls):
        """Return the singleton communicator instance."""
        return cls._instance

    @classmethod
    def is_initialized(cls):
        """Return whether the communicator is initialized."""
        return cls._instance is not None

    @classmethod
    def shutdown(cls):
        """Shut down the jax.distributed client and reset the singleton."""
        if global_state.client is not None:
            try:
                jdist.shutdown()
            except Exception:
                pass
        cls._instance = None

    def _next_seq(self, src, dst):
        key = (src, dst)
        seq = self._seq_counters.get(key, 0)
        self._seq_counters[key] = seq + 1
        return seq

    def _kv_put(self, src, dst, payload):
        seq = self._next_seq(src, dst)
        key = f"prix_msg_{src}_{dst}_{seq}"
        data = b"".join(
            bytes(p) if isinstance(p, memoryview) else p
            for p in wire.encode(payload)
        )
        global_state.client.key_value_set(key, data)
        self._account_send(dst, payload, wire_bytes=len(data))

    def _kv_get(self, src, dst):
        seq = self._next_seq(src, dst)
        key = f"prix_msg_{src}_{dst}_{seq}"
        client = global_state.client
        data = client.blocking_key_value_get(key, self._TIMEOUT_MS)
        # Each key is read exactly once (by `dst`): delete it so the
        # coordinator's store does not grow for the lifetime of the run.
        delete = getattr(client, "key_value_delete", None)
        if delete is not None:
            try:
                delete(key)
            except Exception as e:  # noqa: BLE001
                logging.debug(f"PriX: could not delete KV key {key}: {e}")
        self._account_wait(src)
        return wire.decode(bytearray(data))

    def _put_to_mailbox(self, dst, payload):
        self._kv_put(self.rank, dst, payload)

    def _get_from_mailbox(self, src):
        if src is None:
            raise ValueError(
                "DistributedCommunicatorrequires an explicit `src` rank."
            )
        return src, self._kv_get(src, self.rank)

    @staticmethod
    def _to_transport(array):
        if hasattr(array, "share"):
            array = array.share
        if isinstance(array, (np.ndarray, jnp.ndarray)):
            return np.asarray(array)
        return array

    @staticmethod
    def _from_transport(payload):
        if isinstance(payload, np.ndarray):
            return jnp.asarray(payload)
        return payload

    @_logging
    def send_obj(self, obj, dst, group=None):
        """Send an object to destination rank `dst`."""
        self._kv_put(self.rank, dst, obj)

    def recv_obj(self, src, group=None):
        """Receive an object from source rank `src`."""
        if src is None:
            raise ValueError(
                "DistributedCommunicator.recv_obj requires an explicit "
                "`src` rank."
            )
        return self._kv_get(src, self.rank)

    @_logging
    def broadcast_obj(self, obj, src, group=None):
        """Broadcast an object from `src` to all parties in `group`."""
        targets = range(self.world_size) if group is None else group
        if self.rank == src:
            for dst in targets:
                if dst != self.rank:
                    self._kv_put(self.rank, dst, obj)
            return obj
        else:
            return self._kv_get(src, self.rank)

    @_logging
    def send(self, array, dst):
        """Send an array to destination rank `dst`."""
        self._kv_put(self.rank, dst, self._to_transport(array))

    @_logging
    def recv(self, array=None, src=None):
        """Receive an array from source rank `src`."""
        if src is None:
            raise ValueError(
                "DistributedCommunicator.recv requires an explicit `src` rank."
            )
        return self._from_transport(self._kv_get(src, self.rank))

    def isend(self, array, dst):
        """Asynchronously send an array to destination rank `dst`."""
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
        """Asynchronously receive an array from source rank `src`."""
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
        """Scatter a list of arrays from `src` to all parties."""
        if self.rank == src:
            for i in range(self.world_size):
                if i != self.rank:
                    self._kv_put(
                        self.rank, i, self._to_transport(scatter_list[i])
                    )
            res = self._from_transport(
                self._to_transport(scatter_list[self.rank])
            )
        else:
            res = self._from_transport(self._kv_get(src, self.rank))
        return _maybe_async(res, async_op)

    def _reduce_arrays(self, arrays, op="sum"):
        stacked = jnp.stack(arrays, axis=0)
        if op == "sum":
            return jnp.sum(stacked, axis=0)
        elif op in ("xor", "bxor"):
            return functools.reduce(jnp.bitwise_xor, arrays)
        else:
            raise NotImplementedError(f"Unsupported reduction op: {op}")

    @_logging
    def reduce(self, array, dst, op="sum", batched=False, async_op=False):
        """Reduce array data across all parties to `dst`."""
        if batched:
            payload = [self._to_transport(a) for a in array]
        else:
            payload = self._to_transport(array)

        if self.rank != dst:
            self._kv_put(self.rank, dst, payload)
            return _maybe_async(None, async_op)
        ordered = []
        for r in range(self.world_size):
            if r == self.rank:
                ordered.append(payload)
            else:
                ordered.append(self._kv_get(r, self.rank))
        return _maybe_async(
            self._combine(ordered, array, batched, op), async_op
        )

    def _combine(self, ordered, array, batched, op):
        if batched:
            return [
                self._reduce_arrays(
                    [
                        self._from_transport(ordered[r][k])
                        for r in range(self.world_size)
                    ],
                    op=op,
                )
                for k in range(len(array))
            ]
        return self._reduce_arrays(
            [self._from_transport(ordered[r]) for r in range(self.world_size)],
            op=op,
        )

    @_logging
    def all_reduce(self, array, op="sum", batched=False, async_op=False):
        """Reduce array data across all parties and return to all."""
        if batched:
            payload = [self._to_transport(a) for a in array]
        else:
            payload = self._to_transport(array)

        for dst in range(self.world_size):
            if dst != self.rank:
                self._kv_put(self.rank, dst, payload)

        ordered = []
        for r in range(self.world_size):
            if r == self.rank:
                ordered.append(payload)
            else:
                ordered.append(self._kv_get(r, self.rank))
        return _maybe_async(
            self._combine(ordered, array, batched, op), async_op
        )

    @_logging
    def gather(self, array, dst, async_op=False):
        """Gather arrays from all parties to `dst`."""
        payload = self._to_transport(array)
        if self.rank != dst:
            self._kv_put(self.rank, dst, payload)
            return _maybe_async(None, async_op)
        result = []
        for r in range(self.world_size):
            if r == self.rank:
                result.append(self._from_transport(payload))
            else:
                result.append(self._from_transport(self._kv_get(r, self.rank)))
        return _maybe_async(result, async_op)

    @_logging
    def all_gather(self, array, async_op=False):
        """Gather arrays from all parties to every party."""
        payload = self._to_transport(array)
        for dst in range(self.world_size):
            if dst != self.rank:
                self._kv_put(self.rank, dst, payload)

        result = []
        for r in range(self.world_size):
            if r == self.rank:
                result.append(self._from_transport(payload))
            else:
                result.append(self._from_transport(self._kv_get(r, self.rank)))
        return _maybe_async(result, async_op)

    @_logging
    def broadcast(self, array, src, group=None, async_op=False):
        """Broadcast an array from `src` to all parties in `group`."""
        targets = range(self.world_size) if group is None else group
        if self.rank == src:
            payload = self._to_transport(array)
            for dst in targets:
                if dst != self.rank:
                    self._kv_put(self.rank, dst, payload)
            return _maybe_async(self._from_transport(payload), async_op)
        return _maybe_async(
            self._from_transport(self._kv_get(src, self.rank)), async_op
        )

    @_logging
    def broadcast_parallel(self, inputs_list, src_list, groups_list):
        """Broadcast a list of arrays across (src, group) pairs."""
        assert len(inputs_list) == len(groups_list) == len(src_list)
        for idx, (item, src, group) in enumerate(
            zip(inputs_list, src_list, groups_list, strict=True)
        ):
            if self.rank == src:
                payload = self._to_transport(item)
                for dst in group:
                    if dst != self.rank:
                        self._kv_put(self.rank, dst, payload)
            elif self.rank in group:
                recv_arr = self._from_transport(self._kv_get(src, self.rank))
                if hasattr(item, "share"):
                    item.share = recv_arr
                else:
                    inputs_list[idx] = recv_arr
        return inputs_list

    @_logging
    def barrier(self):
        """Synchronize all parties at a barrier."""
        if self.world_size <= 1:
            return
        self._barrier_counter += 1
        tag = self._barrier_counter
        for dst in range(self.world_size):
            if dst != self.rank:
                self._kv_put(self.rank, dst, ("barrier", tag))
        for src in range(self.world_size):
            if src != self.rank:
                self._kv_get(src, self.rank)

    def get_world_size(self):
        """Return the number of computing parties."""
        return self.world_size

    def get_evaluators_size(self):
        """Return the number of evaluator processes."""
        return self.evaluator_size

    def get_rank(self):
        """Return the rank of the current process."""
        return self.rank

    def get_name(self):
        """Return the party name of the current process."""
        return self._name

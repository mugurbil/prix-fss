#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Abstract communicator interface, async handles, and stats accounting."""

import functools
import threading
import timeit

import jax
import jax.numpy as jnp
import numpy as np

from prix.runtime.tls import PartyLocal

# Per-thread active staggered micro-batch lane `(scheduler, lane_id)`.
# Intentionally a raw `threading.local()` (not `PartyLocal`) so each worker
# lane thread has its own lane_id while sharing party state via `PartyLocal`.
_PIPELINE_LANE = threading.local()

# Per-thread active same-round lockstep collective batch (`_LockstepBatch`).
_LOCKSTEP_BATCH = threading.local()

_ASYNC_ARG_POS = {
    "all_reduce": 3,
    "reduce": 4,
    "all_gather": 1,
    "broadcast": 3,
}


def set_pipeline_lane(lane_state):
    """Set this thread's active staggered pipeline lane `(sched, lane_id)`."""
    prev = getattr(_PIPELINE_LANE, "state", None)
    _PIPELINE_LANE.state = lane_state
    return prev


def get_pipeline_lane():
    """Return `(sched, lane_id)` if this thread is a staggered pipeline lane."""
    return getattr(_PIPELINE_LANE, "state", None)


def set_lockstep_batch(batch):
    """Set this thread's active lockstep round batch and return the previous."""
    prev = getattr(_LOCKSTEP_BATCH, "batch", None)
    _LOCKSTEP_BATCH.batch = batch
    return prev


def get_lockstep_batch():
    """Return the active lockstep round batch on this thread, or None."""
    return getattr(_LOCKSTEP_BATCH, "batch", None)


class AsyncCommHandle:
    """Handle for an asynchronous collective communication operation in PriX.

    Enables overlapping socket communication with local accelerator execution.
    """

    def __init__(self, wait_fn, is_completed_fn=None):
        self._wait_fn = wait_fn
        self._is_completed_fn = is_completed_fn or (lambda: False)
        self._completed = False
        self._result = None

    def wait(self):
        """Block until the collective communication completes, then return it.

        Safe to call multiple times (cached).
        """
        if not self._completed:
            lane = getattr(_PIPELINE_LANE, "state", None)
            if lane is not None:
                sched, lane_id = lane
                if sched.can_yield():
                    sched.yield_before_wait(lane_id)
            self._result = self._wait_fn()
            self._completed = True
        return self._result

    def is_completed(self):
        """Returns True if the result is ready without blocking."""
        if self._completed:
            return True
        if self._is_completed_fn():
            self.wait()
            return True
        return False


class Communicator:
    """Abstract base class defining the Communicator interface."""

    BYTES_PER_ELEMENT = 8
    _verbosity_tls = PartyLocal()
    # When True (set by prix.diagnostics.profiling), verbose logging first waits
    # device work producing a call's arguments, so comm_time measures only
    # waiting + transfer.
    sync_before_timing = False

    @classmethod
    def is_verbose(cls):
        """Return whether verbose communication logging is enabled."""
        return bool(getattr(Communicator._verbosity_tls, "verbose", False))

    @classmethod
    def set_verbosity(cls, verbosity):
        """Enable or disable verbose communication logging."""
        assert isinstance(verbosity, bool), "Verbosity must be a boolean value"
        Communicator._verbosity_tls.verbose = verbosity

    @classmethod
    def is_initialized(cls):
        """Returns whether the communicator has been initialized."""
        raise NotImplementedError("is_initialized is not implemented")

    @classmethod
    def get(cls):
        """Returns an instance of the communicator."""
        raise NotImplementedError("get is not implemented")

    @classmethod
    def initialize(cls, **kwargs):
        """Initializes the communicator. Call this function before using it."""
        raise NotImplementedError("initialize is not implemented")

    @classmethod
    def shutdown(cls):
        """Shut down the communicator and release resources."""
        raise NotImplementedError("shutdown is not implemented")

    def send(self, array, dst):
        """Sends the specified array to the destination dst."""
        raise NotImplementedError("send is not implemented")

    def recv(self, array=None, src=None):
        """Receives an array from an (optional) source src."""
        raise NotImplementedError("recv is not implemented")

    def scatter(self, scatter_list, src, size=None, async_op=False):
        """Scatters a list of arrays to all parties."""
        raise NotImplementedError("scatter is not implemented")

    def reduce(self, array, dst, op="sum", batched=False, async_op=False):
        """Reduces the array data across all parties."""
        raise NotImplementedError("reduce is not implemented")

    def all_reduce(self, array, op="sum", batched=False, async_op=False):
        """Reduces array data across all parties; all get the final result."""
        raise NotImplementedError("all_reduce is not implemented")

    def gather(self, array, dst, async_op=False):
        """Gathers a list of arrays in a single party."""
        raise NotImplementedError("gather is not implemented")

    def all_gather(self, array, async_op=False):
        """Gathers arrays from all parties in a list."""
        raise NotImplementedError("all_gather is not implemented")

    def broadcast(self, array, src, group=None, async_op=False):
        """Broadcasts the array to all parties."""
        raise NotImplementedError("broadcast is not implemented")

    def barrier(self):
        """Synchronizes all processes."""
        raise NotImplementedError("barrier is not implemented")

    def send_obj(self, obj, dst, group=None):
        """Sends the specified object to the destination `dst`."""
        raise NotImplementedError("send_obj is not implemented")

    def recv_obj(self, src, group=None):
        """Receives an object from a source `src`."""
        raise NotImplementedError("recv_obj is not implemented")

    def broadcast_obj(self, obj, src, group=None):
        """Broadcasts a given object to all parties."""
        raise NotImplementedError("broadcast_obj is not implemented")

    def get_world_size(self):
        """Returns the number of computing parties."""
        return self.world_size

    def get_dealer_rank(self):
        """Returns the rank of the dedicated dealer server process."""
        return self.get_world_size()

    def get_rank(self):
        """Returns the rank of the current process."""
        return self.rank

    def _next_seq_id(self):
        s = self._seq_id
        self._seq_id += 1
        return s

    @staticmethod
    @functools.cache
    def _default_device():
        return jax.devices()[0]

    @classmethod
    def _get_device(cls, array):
        """Returns the non-default device or sharding `array` lives on."""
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
        """Converts arrays (or tuples of them) to host numpy for sending."""
        if isinstance(array, tuple):
            return tuple(Communicator._to_transport(x) for x in array)
        if hasattr(array, "share"):
            array = array.share
        if isinstance(array, jnp.ndarray):
            out = np.asarray(array)
            # Fresh D2H copies from accelerators are not aliased to caller
            # buffers; marking them read-only lets TCP `_send_msg` send them
            # zero-copy without allocating a duplicate `bytes(mv)`.
            if jax.default_backend() != "cpu" and out.flags.owndata:
                out.flags.writeable = False
            return out
        if isinstance(array, np.ndarray):
            return array
        return array

    def reset_communication_stats(self):
        """Resets communication statistics.

        Definitions (see docs/transports.md):
          * ``comm_bytes``: payload bytes this party *sent* to other computing
            parties, summed over destinations (an all_reduce among 3 parties
            counts its payload twice). Arrays count ``nbytes`` at their true
            dtype; other objects count their wire-encoded size.
          * ``eval_comm_bytes``: the same for traffic to/from the dealer
            server, or all traffic of the dealer process.
          * ``comm_wire_bytes``: everything sent including framing / headers
            (TCP, jax KV).
          * ``comm_bytes_by_dst``: ``{dst_rank: payload bytes}``.
          * ``comm_rounds`` / ``eval_comm_rounds``: synchronous wait points,
            i.e. the number of times this party blocked on data from a peer
            after having sent something since its previous wait (the first
            wait after a reset also counts). Overlapped asynchronous openings
            that are dispatched together and then waited on count once; a
            receive that follows another receive without an intervening send
            is part of the same round. Sends alone (e.g. the non-root side of
            ``reduce``) never count.
        Statistics are only collected while verbose mode is on
        (``set_verbosity(True)``).
        """
        self.comm_rounds = 0
        self.comm_bytes = 0
        self.comm_time = 0.0
        self.eval_comm_rounds = 0
        self.eval_comm_bytes = 0
        self.eval_comm_time = 0.0
        self.comm_wire_bytes = 0
        self.comm_bytes_by_dst = {}
        self.begin_round_window()

    def begin_round_window(self):
        """Start a measurement window so the next wait counts as a new round."""
        self._sent_since_wait = {"mpc": True, "eval": True}

    def get_communication_stats(self):
        """Return communication statistics (see reset_communication_stats)."""
        return {
            "rounds": self.comm_rounds,
            "bytes": self.comm_bytes,
            "time_s": self.comm_time,
            "eval_rounds": self.eval_comm_rounds,
            "eval_bytes": self.eval_comm_bytes,
            "eval_time_s": self.eval_comm_time,
            "wire_bytes": self.comm_wire_bytes,
            "bytes_by_dst": dict(self.comm_bytes_by_dst),
        }

    # --------------------------------------------------------------- accounting
    # Transports call _account_send for every message they put on a channel
    # (once per destination) and _account_wait every time they block for a
    # message from a peer.
    def _traffic_kind(self, peer):
        ws = self.get_world_size()
        return "mpc" if (self.get_rank() < ws and peer < ws) else "eval"

    def _account_send(self, dst, payload=None, nbytes=None, wire_bytes=None):
        if not self.is_verbose() or dst == self.get_rank():
            return
        if not hasattr(self, "_sent_since_wait"):
            self.reset_communication_stats()
        if nbytes is None:
            nbytes = payload_nbytes(payload)
        nbytes = int(nbytes)
        kind = self._traffic_kind(dst)
        if kind == "mpc":
            self.comm_bytes += nbytes
        else:
            self.eval_comm_bytes += nbytes
        self.comm_wire_bytes += int(
            nbytes if wire_bytes is None else wire_bytes
        )
        self.comm_bytes_by_dst[dst] = (
            self.comm_bytes_by_dst.get(dst, 0) + nbytes
        )
        self._sent_since_wait[kind] = True

    def _account_wait(self, src):
        if not self.is_verbose() or src == self.get_rank():
            return
        if not hasattr(self, "_sent_since_wait"):
            self.reset_communication_stats()
        kind = self._traffic_kind(src)
        if self._sent_since_wait[kind]:
            self._sent_since_wait[kind] = False
            if kind == "mpc":
                self.comm_rounds += 1
            else:
                self.eval_comm_rounds += 1

    def _account_sync_point(self):
        """Record a synchronization without payload (e.g. a barrier)."""
        if not self.is_verbose():
            return
        if not hasattr(self, "_sent_since_wait"):
            self.reset_communication_stats()
        self.comm_rounds += 1
        self._sent_since_wait["mpc"] = False

    def _log_communication_time(self, comm_time):
        self.comm_time += comm_time

    def _log_eval_communication_time(self, comm_time):
        self.eval_comm_time += comm_time


def payload_nbytes(obj, _depth=0):
    """Return payload size of a message in bytes (excluding framing headers).

    Arrays count ``nbytes`` at their true dtype, scalars and strings their
    wire-encoded size (see prix.communicator.wire), and containers the sum of
    their items.
    """
    if _depth > 64:
        return 0
    if obj is None or isinstance(obj, bool):
        return 1
    if isinstance(obj, int):
        return 8 if -(2**63) <= obj < 2**63 else (obj.bit_length() + 8) // 8 + 4
    if isinstance(obj, float):
        return 8
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, memoryview):
        return obj.nbytes
    if isinstance(obj, (np.ndarray, np.generic)):
        return int(obj.nbytes)
    if hasattr(obj, "share"):
        return payload_nbytes(obj.share, _depth + 1)
    if hasattr(obj, "dtype") and hasattr(obj, "shape"):
        try:
            return int(np.dtype(obj.dtype).itemsize * int(np.prod(obj.shape)))
        except TypeError:
            pass
    if isinstance(obj, (list, tuple)):
        return sum(payload_nbytes(o, _depth + 1) for o in obj)
    if isinstance(obj, dict):
        return sum(
            payload_nbytes(k, _depth + 1) + payload_nbytes(v, _depth + 1)
            for k, v in obj.items()
        )
    try:
        import pickle

        return len(pickle.dumps(obj))
    except Exception:  # noqa: BLE001
        return 0


def _block_until_ready(tree):
    """Wait for every JAX array (or PriX Array share) in nested containers."""
    if hasattr(tree, "share"):
        tree = tree.share
    if hasattr(tree, "block_until_ready"):
        tree.block_until_ready()
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            _block_until_ready(item)
    elif isinstance(tree, dict):
        for item in tree.values():
            _block_until_ready(item)


def _logging(func):
    """Decorator that performs logging of communication statistics."""
    async_pos = _ASYNC_ARG_POS.get(func.__name__)

    @functools.wraps(func)
    def logging_wrapper(self, *args, **kwargs):
        lane = (
            getattr(_PIPELINE_LANE, "state", None)
            if async_pos is not None
            else None
        )
        force_async = False
        if lane is not None:
            sched, lane_id = lane
            if sched.can_yield():
                if len(args) > async_pos:
                    is_async = bool(args[async_pos])
                else:
                    is_async = bool(kwargs.get("async_op", False))
                if not is_async:
                    force_async = True
                    if len(args) > async_pos:
                        args = (
                            args[:async_pos] + (True,) + args[async_pos + 1 :]
                        )
                    else:
                        kwargs = {**kwargs, "async_op": True}
        else:
            sched = lane_id = None

        if not force_async and func.__name__ in ("all_reduce", "all_gather"):
            batch = getattr(_LOCKSTEP_BATCH, "batch", None)
            if batch is not None:
                deferred = batch.try_defer(self, func.__name__, args, kwargs)
                if deferred is not None:
                    return deferred

        if self.is_verbose():
            # Bytes and rounds are counted by the transports
            # (_account_send / _account_wait); this wrapper only measures time.
            if Communicator.sync_before_timing:
                _block_until_ready((args, kwargs))
            tic = timeit.default_timer()
            result = func(self, *args, **kwargs)
            if lane is not None and sched.can_yield():
                sched.mark_sent(lane_id)

            if isinstance(result, AsyncCommHandle):
                dispatch_time = timeit.default_timer() - tic
                orig_wait = result._wait_fn

                def _timed_wait():
                    wait_tic = timeit.default_timer()
                    res = orig_wait()
                    wait_toc = timeit.default_timer()
                    total_comm = dispatch_time + (wait_toc - wait_tic)
                    if func.__name__ == "send_obj":
                        self._log_eval_communication_time(total_comm)
                    else:
                        self._log_communication_time(total_comm)
                    return res

                result._wait_fn = _timed_wait
                return result.wait() if force_async else result

            toc = timeit.default_timer()

            if func.__name__ == "send_obj":
                self._log_eval_communication_time(toc - tic)
            else:
                self._log_communication_time(toc - tic)
            return result

        result = func(self, *args, **kwargs)
        if lane is not None and sched.can_yield():
            sched.mark_sent(lane_id)
        if force_async and isinstance(result, AsyncCommHandle):
            return result.wait()
        return result

    return logging_wrapper

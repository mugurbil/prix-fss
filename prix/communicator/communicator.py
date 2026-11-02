#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Abstract communicator interface, async handles, and stats accounting."""

import functools
import timeit

import numpy as np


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
    __verbosity = False
    # When True (set by prix.profiling), verbose logging first waits for the
    # device work producing a call's arguments, so comm_time measures only
    # waiting + transfer.
    sync_before_timing = False

    @classmethod
    def is_verbose(cls):
        """Return whether verbose communication logging is enabled."""
        return cls.__verbosity

    @classmethod
    def set_verbosity(cls, verbosity):
        """Enable or disable verbose communication logging."""
        assert isinstance(verbosity, bool), "Verbosity must be a boolean value"
        cls.__verbosity = verbosity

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
        """Returns the size of the world."""
        raise NotImplementedError("get_world_size is not implemented")

    def get_evaluators_size(self):
        """Returns the number of evaluator processes."""
        return getattr(self, "evaluator_size", 0)

    def get_evaluator_size(self):
        """Alias for get_evaluators_size."""
        return self.get_evaluators_size()

    def get_ttp_rank(self):
        """Returns the rank of the Trusted Third Party (TTP) server."""
        return self.get_world_size()

    def get_rank(self):
        """Returns the rank of the current process."""
        raise NotImplementedError("get_rank is not implemented")

    def set_name(self, name: str):
        """Sets the party name of the current process."""
        self._name = name

    def get_name(self):
        """Returns the party name of the current process."""
        return getattr(self, "_name", f"rank_{self.get_rank()}")

    def reset_communication_stats(self):
        """Resets communication statistics.

        Definitions (see docs/transports.md):
          * ``comm_bytes``: payload bytes this party *sent* to other computing
            parties, summed over destinations (an all_reduce among 3 parties
            counts its payload twice). Arrays count ``nbytes`` at their true
            dtype; other objects count their wire-encoded size.
          * ``eval_comm_bytes``: the same for traffic to/from helpers (the
            dealer / TTP and Fission evaluators), or all traffic of a helper
            process.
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

    def print_communication_stats(self):
        """Prints communication statistics."""
        import prix

        prix.log("====Communication Stats====")
        prix.log(f"MPC  Rounds: {self.comm_rounds}")
        prix.log(f"MPC  Bytes : {self.comm_bytes}")
        prix.log(f"MPC  Comm time: {self.comm_time}")
        prix.log(f"Eval Rounds: {self.eval_comm_rounds}")
        prix.log(f"Eval Bytes : {self.eval_comm_bytes}")
        prix.log(f"Eval Comm time: {self.eval_comm_time}")
        prix.log(f"Wire Bytes : {getattr(self, 'comm_wire_bytes', 0)}")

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

    def _log_communication(self, nelement):
        """Record one round and `nelement` 8-byte elements (legacy helper)."""
        self.comm_rounds += 1
        self.comm_bytes += int(nelement) * self.BYTES_PER_ELEMENT

    def _log_eval_communication(self, nelement):
        """Legacy helper for evaluator traffic (kept for external callers)."""
        self.eval_comm_rounds += 1
        self.eval_comm_bytes += int(nelement) * self.BYTES_PER_ELEMENT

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


def _num_elements(x):
    if x is None:
        return 0
    if hasattr(x, "share"):
        return int(x.share.size)
    if hasattr(x, "size"):
        return int(x.size() if callable(x.size) else x.size)
    if isinstance(x, (list, tuple)):
        return sum(_num_elements(item) for item in x)
    return 1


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

    @functools.wraps(func)
    def logging_wrapper(self, *args, **kwargs):
        if self.is_verbose():
            # Bytes and rounds are counted by the transports
            # (_account_send / _account_wait); this wrapper only measures time.
            if Communicator.sync_before_timing:
                _block_until_ready((args, kwargs))
            tic = timeit.default_timer()
            result = func(self, *args, **kwargs)

            if isinstance(result, AsyncCommHandle):
                dispatch_time = timeit.default_timer() - tic
                orig_wait = result._wait_fn

                def _timed_wait():
                    wait_tic = timeit.default_timer()
                    res = orig_wait()
                    wait_toc = timeit.default_timer()
                    total_comm = dispatch_time + (wait_toc - wait_tic)
                    if func.__name__ in ("broadcast_parallel", "send_obj"):
                        self._log_eval_communication_time(total_comm)
                    else:
                        self._log_communication_time(total_comm)
                    return res

                result._wait_fn = _timed_wait
                return result

            toc = timeit.default_timer()

            if func.__name__ in ("broadcast_parallel", "send_obj"):
                self._log_eval_communication_time(toc - tic)
            else:
                self._log_communication_time(toc - tic)
            return result

        return func(self, *args, **kwargs)

    return logging_wrapper

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Transcript consistency checking and Beaver sacrifice checks.

Provides `TranscriptAuditor`, `malicious_audit` and `verify_beaver_sacrifice`.

1. `TranscriptAuditor` & `malicious_audit` -- a consistency / debugging check,
   NOT a security mechanism. While active, every `all_reduce` opening is hashed
   into a running Blake2b-256 state; `verify()` (run on exit from
   `with prix.diagnostics.security.malicious_audit():`) exchanges digests and
   raises `SecurityError` if the parties' views differ. This catches bugs
   (desynchronised protocols, transport corruption, mismatched code versions).
   It gives no protection against a malicious party: in 2PC a cheating party
   knows exactly what the honest party opened and can always send a matching
   digest, digests are not committed before they are revealed, and only
   `all_reduce` openings are covered (not `reduce`, `gather`, `broadcast` or
   `send_obj` traffic). PriX is semi-honest secure only.
2. `verify_beaver_sacrifice`: exact 64-bit ring Beaver triple sacrifice check
   for `mul`, `matmul`, `conv1d`, and `conv2d` (invoked when
   `cfg.mpc.active_security` is enabled; a Beaver-consistency check, not
   malicious security).
"""

import contextlib
import hashlib

import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.runtime.tls import PartyLocal


class SecurityError(RuntimeError, ValueError):
    """Raised when transcript or Beaver sacrifice verification fails."""


class TranscriptAuditor:
    """Running Blake2b-256 hash over opened MPC protocol messages.

    This detects honest-but-buggy divergence between the parties' views. It is
    not a defence against malicious parties (see the module docstring).
    """

    def __init__(self, domain: bytes = b"PriX-Transcr-v1"):
        self._hasher = hashlib.blake2b(digest_size=32, person=domain[:16])
        self.num_events = 0
        self.num_bytes = 0
        self._next_dispatch_seq = 0
        self._next_commit_seq = 0
        self._pending_records = {}
        self._pending_handles = []

    def _commit_one(self, opened_array, tag: str = "open"):
        if isinstance(opened_array, (list, tuple)):
            for item in opened_array:
                self._commit_one(item, tag=tag)
            return
        np_arr = np.asarray(opened_array)
        if np_arr.dtype == np.uint64:
            arr = np.ascontiguousarray(np_arr)
        else:
            arr = np.ascontiguousarray(np_arr.astype(np.int64, copy=False))
        header = f"{tag}:{arr.shape}:".encode()
        view = memoryview(arr).cast("B")
        self._hasher.update(header)
        self._hasher.update(view)
        self.num_events += 1
        self.num_bytes += len(view)

    def _drain_pending(self):
        while self._next_commit_seq in self._pending_records:
            arr, tag = self._pending_records.pop(self._next_commit_seq)
            self._commit_one(arr, tag=tag)
            self._next_commit_seq += 1

    def record(self, opened_array, tag: str = "open", seq: int = None):
        """Record an opened array into the transcript hash at `seq`."""
        if seq is None:
            seq = self._next_dispatch_seq
            self._next_dispatch_seq += 1
        self._pending_records[seq] = (opened_array, tag)
        self._drain_pending()

    def _flush_handles(self):
        while self._pending_handles:
            h = self._pending_handles.pop(0)
            h.wait()
        self._drain_pending()

    def digest(self) -> bytes:
        """Flush pending handles and return the 32-byte Blake2b digest."""
        self._flush_handles()
        return self._hasher.digest()

    def hexdigest(self) -> str:
        """Flush pending handles and return the hex transcript digest."""
        self._flush_handles()
        return self._hasher.hexdigest()

    def verify(self) -> bytes:
        """Exchange 32-byte transcript digests across all MPC parties.

        Checks in 1 round that every party computed the same digest
        (consistency check only: a malicious party can always echo a matching
        digest).
        """
        my_digest = self.digest()
        c = comm.get()
        world_size = c.get_world_size()
        rank = c.get_rank()
        if world_size < 2:
            return my_digest

        for dst in range(world_size):
            if dst != rank:
                c.send_obj(my_digest, dst)
        for src in range(world_size):
            if src != rank:
                peer_digest = c.recv_obj(src)
                if peer_digest != my_digest:
                    raise SecurityError(
                        f"Transcript digest mismatch between rank {rank} and "
                        f"rank {src}: {my_digest.hex()} != {peer_digest.hex()}"
                    )
        return my_digest


_ACTIVE_AUDITOR_TLS = PartyLocal()


def get_active_auditor() -> TranscriptAuditor:
    """Return the currently active TranscriptAuditor, or None."""
    return getattr(_ACTIVE_AUDITOR_TLS, "auditor", None)


@contextlib.contextmanager
def malicious_audit(verify_on_exit: bool = True):
    """Context manager hashing all `all_reduce` openings across parties.

    Checks on exit that every party saw the same openings. A debugging /
    consistency aid only, not malicious security.
    """
    prev = getattr(_ACTIVE_AUDITOR_TLS, "auditor", None)
    auditor = TranscriptAuditor()
    _ACTIVE_AUDITOR_TLS.auditor = auditor
    c = comm.get()
    orig_all_reduce = c.all_reduce

    def _audited_all_reduce(array, op="sum", batched=False, async_op=False):
        seq = auditor._next_dispatch_seq
        auditor._next_dispatch_seq += 1
        res = orig_all_reduce(array, op=op, batched=batched, async_op=async_op)
        tag = f"all_reduce:{op}"
        if async_op and isinstance(res, comm.AsyncCommHandle):
            orig_wait = res._wait_fn

            def _audited_wait():
                val = orig_wait()
                auditor.record(val, tag=tag, seq=seq)
                try:
                    auditor._pending_handles.remove(res)
                except ValueError:
                    pass
                return val

            res._wait_fn = _audited_wait
            auditor._pending_handles.append(res)
            return res
        auditor.record(res, tag=tag, seq=seq)
        return res

    c.all_reduce = _audited_all_reduce
    try:
        yield auditor
        if verify_on_exit:
            auditor.verify()
    finally:
        c.all_reduce = orig_all_reduce
        _ACTIVE_AUDITOR_TLS.auditor = prev


def verify_beaver_sacrifice(a, b, c, f, g, h, op: str = "mul", *args, **kwargs):
    """Verify Beaver triple `(a, b, c)` by sacrificing `(f, g, h)` in Z_{2^64}.

    Supports elementwise `mul`, `matmul`, `conv1d`, and `conv2d`. Uses an exact
    64-bit ring challenge `t` (per-element for `mul`, scalar for bilinear
    contractions `matmul`/`conv1d`/`conv2d`), opens `rho = t * a - f` and
    `sigma = b - g` in one batched round, and verifies
    `t * c - h - op(f, sigma) - op(rho, g) - op(rho, sigma) == 0 (mod 2^64)`.
    Raises `SecurityError` if any entry is non-zero.
    """
    from prix.random import generate_random_ring_element
    from prix.ring import _eval_ring_op

    c_comm = comm.get()
    t_shape = a.share.shape if op == "mul" else ()
    t_share = generate_random_ring_element(t_shape, device=a.device)
    # Force odd challenge (a unit in Z_{2^64}) so zero-divisors cannot
    # annihilate MSB errors (+2^63) with probability 1/2.
    t_ring = c_comm.all_reduce(t_share, op="sum") | jnp.int64(1)

    rho_share = t_ring * a.share - f.share
    sigma_share = b.share - g.share
    rho, sigma = c_comm.all_reduce(
        [rho_share, sigma_share], op="sum", batched=True
    )

    check_share = (
        t_ring * c.share
        - h.share
        - _eval_ring_op(op, f.share, sigma, *args, **kwargs)
        - _eval_ring_op(op, rho, g.share, *args, **kwargs)
    )
    if c_comm.get_rank() == 0:
        check_share = check_share - _eval_ring_op(
            op, rho, sigma, *args, **kwargs
        )
    check_open = c_comm.all_reduce(check_share, op="sum")
    if bool(jnp.any(check_open != 0)):
        raise SecurityError("Beaver Triples verification failed!")
    return True


__all__ = [
    "SecurityError",
    "TranscriptAuditor",
    "get_active_auditor",
    "malicious_audit",
    "verify_beaver_sacrifice",
]

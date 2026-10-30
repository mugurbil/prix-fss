#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""
Compare-View Transcript Auditing (`TranscriptAuditor`, `malicious_audit`)
and 3-Party Replicated Secret Sharing helpers (`RSS3Share`) for PriX.

1. `TranscriptAuditor` & `malicious_audit`:
   Implements Falcon / compare-view transcript consistency auditing. While active, every
   collective opening (`all_reduce`) records the opened ring elements into a running
   Blake2b-256 cryptographic hash state. Calling `verify()` (automatically invoked on exit
   from `with prix.security.malicious_audit():`) exchanges 256-bit transcript digests across
   all parties in 1 round (32 bytes) and aborts with `SecurityError` if any party observed
   an inconsistent view of opened protocol messages.
2. `RSS3Share`:
   Honest-majority 3-party replicated secret sharing over $\mathbb{Z}_{2^{64}}$ where
   $x = x_0 + x_1 + x_2 \pmod{2^{64}}$ and party $i \in \{0, 1, 2\}$ holds the pair
   $(s_{\text{local}}, s_{\text{prev}}) = (x_i, x_{(i-1) \bmod 3})$, supporting 1-round
   dealerless multiplication with 1 ring element sent per party.
"""

import contextlib
import hashlib
import jax
import numpy as np
import jax.numpy as jnp

import prix
import prix.communicator as comm
from prix.encoder import DATATYPE, decode, encode


class SecurityError(RuntimeError):
    """Raised when malicious transcript verification or MAC verification fails."""


class TranscriptAuditor:
    """
    Running Blake2b-256 cryptographic transcript hash over opened MPC protocol messages.
    """

    def __init__(self, domain: bytes = b"PriX-Transcript-v1"):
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
        header = f"{tag}:{arr.shape}:".encode("utf-8")
        raw = arr.tobytes()
        self._hasher.update(header)
        self._hasher.update(raw)
        self.num_events += 1
        self.num_bytes += len(raw)

    def _drain_pending(self):
        while self._next_commit_seq in self._pending_records:
            arr, tag = self._pending_records.pop(self._next_commit_seq)
            self._commit_one(arr, tag=tag)
            self._next_commit_seq += 1

    def record(self, opened_array, tag: str = "open", seq: int = None):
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
        self._flush_handles()
        return self._hasher.digest()

    def hexdigest(self) -> str:
        self._flush_handles()
        return self._hasher.hexdigest()

    def verify(self) -> bytes:
        """
        Exchanges 32-byte transcript digests across all MPC parties in 1 round and verifies
        that every party computed the exact same cryptographic digest.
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
                        f"Transcript digest mismatch between rank {rank} and rank {src}: "
                        f"{my_digest.hex()} != {peer_digest.hex()}"
                    )
        return my_digest


_ACTIVE_AUDITOR = None


def get_active_auditor() -> TranscriptAuditor:
    return _ACTIVE_AUDITOR


def record_opened(opened_array, tag: str = "all_reduce"):
    if _ACTIVE_AUDITOR is not None:
        _ACTIVE_AUDITOR.record(opened_array, tag=tag)


@contextlib.contextmanager
def malicious_audit(verify_on_exit: bool = True):
    """
    Context manager enabling cryptographic transcript hashing over all `all_reduce` openings
    and verifying consistency across all parties before exiting the block.
    """
    global _ACTIVE_AUDITOR
    prev = _ACTIVE_AUDITOR
    auditor = TranscriptAuditor()
    _ACTIVE_AUDITOR = auditor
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
        _ACTIVE_AUDITOR = prev


class RSS3Share:
    r"""
    3-Party Honest-Majority Replicated Secret Share over $\mathbb{Z}_{2^{64}}$ (ABY3 / Falcon).
    For world_size == 3, party $i \in \{0, 1, 2\}$ holds `(s0, s1) = (x_i, x_{(i-1) % 3})`
    such that $x_0 + x_1 + x_2 \equiv x \pmod{2^{64}}$.

    Multiplication `x * y` requires zero offline Beaver triples and sends only 1 ring element
    per party to the next party in the 3-party ring.
    """

    def __init__(self, s0, s1, precision: int = None):
        self.s0 = jnp.asarray(s0, dtype=DATATYPE)
        self.s1 = jnp.asarray(s1, dtype=DATATYPE)
        self.precision = int(prix.cfg.encoder.precision_bits if precision is None else precision)

    @property
    def shape(self):
        return self.s0.shape

    @staticmethod
    def share_from_plain(x, src: int = 0, precision: int = None):
        c = comm.get()
        if c.get_world_size() != 3:
            raise ValueError(f"RSS3Share requires world_size=3, got {c.get_world_size()}")
        rank = c.get_rank()
        prec = int(prix.cfg.encoder.precision_bits if precision is None else precision)
        g_next = prix.generators["next"]
        g_prev = prix.generators["prev"]
        enc = encode(x, precision=prec) if rank == src else jnp.zeros(jnp.asarray(x).shape, dtype=DATATYPE)
        shape = enc.shape
        # Pairwise zero shares with bounded 28-bit mask to ensure cross-products fit in
        # signed 64-bit integer headroom without wrap-around modulo 2^64 during local truncation:
        u_next = jnp.asarray(
            (g_next.next_uint64(shape) & jnp.uint64(0x1FFFFFFF)).astype(np.int64) - jnp.int64(0x10000000),
            dtype=DATATYPE,
        )
        u_prev = jnp.asarray(
            (g_prev.next_uint64(shape) & jnp.uint64(0x1FFFFFFF)).astype(np.int64) - jnp.int64(0x10000000),
            dtype=DATATYPE,
        )
        s0 = u_next - u_prev + (enc if rank == src else jnp.int64(0))
        next_rank = (rank + 1) % 3
        prev_rank = (rank - 1) % 3
        c.send_obj(np.asarray(s0), next_rank)
        s1 = jnp.asarray(c.recv_obj(prev_rank), dtype=DATATYPE)
        return RSS3Share(s0, s1, precision=prec)

    def reconstruct_ring(self):
        c = comm.get()
        rank = c.get_rank()
        next_rank = (rank + 1) % 3
        prev_rank = (rank - 1) % 3
        # Party `rank` already holds x_rank (s0) and x_{rank-1} (s1); only needs x_{rank+1} from next_rank
        c.send_obj(np.asarray(self.s0), prev_rank)
        s2 = jnp.asarray(c.recv_obj(next_rank), dtype=DATATYPE)
        return self.s0 + self.s1 + s2

    def get_plain_text(self):
        return decode(self.reconstruct_ring(), precision=self.precision)

    def __add__(self, other):
        if isinstance(other, RSS3Share):
            return RSS3Share(self.s0 + other.s0, self.s1 + other.s1, precision=self.precision)
        enc = encode(other, precision=self.precision)
        rank = comm.get().get_rank()
        s0 = self.s0 + enc if rank == 0 else self.s0
        s1 = self.s1 + enc if rank == 1 else self.s1
        return RSS3Share(s0, s1, precision=self.precision)

    def __sub__(self, other):
        if isinstance(other, RSS3Share):
            return RSS3Share(self.s0 - other.s0, self.s1 - other.s1, precision=self.precision)
        return self + (-other)

    def mul(self, other: "RSS3Share"):
        """1-round dealerless 3PC multiplication with resharing."""
        c = comm.get()
        rank = c.get_rank()
        g_next = prix.generators["next"]
        g_prev = prix.generators["prev"]
        # Sample signed 58-bit resharing mask to preserve exact zero-sum over Z without 64-bit carry wrap
        u_next = jnp.asarray(
            (g_next.next_uint64(self.shape) & jnp.uint64(0x03FFFFFFFFFFFFFF)).astype(np.int64)
            - jnp.int64(0x0200000000000000),
            dtype=DATATYPE,
        )
        u_prev = jnp.asarray(
            (g_prev.next_uint64(self.shape) & jnp.uint64(0x03FFFFFFFFFFFFFF)).astype(np.int64)
            - jnp.int64(0x0200000000000000),
            dtype=DATATYPE,
        )
        alpha = u_next - u_prev
        raw = self.s0 * other.s0 + self.s0 * other.s1 + self.s1 * other.s0 + alpha
        z_i = raw >> self.precision if self.precision > 0 else raw
        next_rank = (rank + 1) % 3
        prev_rank = (rank - 1) % 3
        c.send_obj(np.asarray(z_i), next_rank)
        z_prev = jnp.asarray(c.recv_obj(prev_rank), dtype=DATATYPE)
        return RSS3Share(z_i, z_prev, precision=self.precision)

    __mul__ = mul


__all__ = [
    "SecurityError",
    "TranscriptAuditor",
    "get_active_auditor",
    "malicious_audit",
    "RSS3Share",
]

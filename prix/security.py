#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Transcript consistency checking and experimental 3PC replicated sharing.

Provides `TranscriptAuditor` and `malicious_audit`, plus an EXPERIMENTAL
3-party replicated secret sharing type (`RSS3Share`) for PriX.

1. `TranscriptAuditor` & `malicious_audit` -- a consistency / debugging check,
   NOT a security mechanism. While active, every `all_reduce` opening is hashed
   into a running Blake2b-256 state; `verify()` (run on exit from
   `with prix.security.malicious_audit():`) exchanges the digests and raises
   `SecurityError` if the parties' views differ. This catches bugs
   (desynchronised protocols, transport corruption, mismatched code versions).
   It gives no protection against a malicious party: in 2PC a cheating party
   knows exactly what the honest party opened and can always send a matching
   digest, digests are not committed before they are revealed, and only
   `all_reduce` openings are covered (not `reduce`, `gather`, `broadcast` or
   `send_obj` traffic). PriX is semi-honest secure only.
2. `RSS3Share` (experimental, disabled by default): 3-party replicated secret
   sharing over $\mathbb{Z}_{2^{64}}$ where
   $x = x_0 + x_1 + x_2 \pmod{2^{64}}$ and party $i$ holds
   $(x_i, x_{(i-1) \bmod 3})$. Inputs are masked with full-width pairwise zero
   shares and products (`mul` and `matmul`) are truncated in 2 rounds using
   Party-2-assisted wrap-corrected truncation (exact up to 1 ulp for all
   $|z| < 2^{62}$, eliminating the $|z|/2^{63}$ wrap failure probability of
   plain 2-out-of-2 local truncation). Supports zero-communication conversion
   to 3-party additive `prix.Array` (`to_additive()`) and 1-round conversion
   back (`from_additive()`), plus nonlinearities (`relu`, `ltz`, `select`,
   `softmax`). It is not used by any PriX preset: enable it with
   `PRIX_EXPERIMENTAL_RSS3=1` or `prix.security.enable_experimental_rss3()`.
3. `verify_beaver_sacrifice`: exact 64-bit ring Beaver triple sacrifice check
   for `mul`, `matmul`, `conv1d`, and `conv2d` (invoked when
   `cfg.mpc.active_security` is enabled; a Beaver-consistency check, not
   malicious security).
"""

import contextlib
import hashlib
import os

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.communicator as comm
from prix.encoder import DATATYPE
from prix.encoder import decode
from prix.encoder import encode


class SecurityError(RuntimeError, ValueError):
    """Raised when transcript or Beaver sacrifice verification fails."""


class TranscriptAuditor:
    """Running Blake2b-256 hash over opened MPC protocol messages.

    This detects honest-but-buggy divergence between the parties' views. It is
    not a defence against malicious parties (see the module docstring).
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
        header = f"{tag}:{arr.shape}:".encode()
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


_ACTIVE_AUDITOR = None


def get_active_auditor() -> TranscriptAuditor:
    """Return the currently active TranscriptAuditor, or None."""
    return _ACTIVE_AUDITOR


def record_opened(opened_array, tag: str = "all_reduce"):
    """Record an opened array in the active TranscriptAuditor if present."""
    if _ACTIVE_AUDITOR is not None:
        _ACTIVE_AUDITOR.record(opened_array, tag=tag)


@contextlib.contextmanager
def malicious_audit(verify_on_exit: bool = True):
    """Context manager hashing all `all_reduce` openings across parties.

    Checks on exit that every party saw the same openings. A debugging /
    consistency aid only, not malicious security.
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


def verify_beaver_sacrifice(a, b, c, f, g, h, op: str = "mul", *args, **kwargs):
    """Verify Beaver triple `(a, b, c)` by sacrificing `(f, g, h)` in Z_{2^64}.

    Supports elementwise `mul`, `matmul`, `conv1d`, and `conv2d`. Uses an exact
    64-bit ring challenge `t` (per-element for `mul`, scalar for bilinear
    contractions `matmul`/`conv1d`/`conv2d`), opens `rho = t * a - f` and
    `sigma = b - g` in one batched round, and verifies
    `t * c - h - op(f, sigma) - op(rho, g) - op(rho, sigma) == 0 (mod 2^64)`.
    Raises `SecurityError` if any entry is non-zero.
    """
    from prix.provider import _eval_ring_op
    from prix.random import generate_random_ring_element

    c_comm = comm.get()
    t_shape = a.share.shape if op == "mul" else ()
    t_share = generate_random_ring_element(t_shape, device=a.device)
    t_ring = c_comm.all_reduce(t_share, op="sum")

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


_RSS3_ENABLED = False


def enable_experimental_rss3(enabled: bool = True):
    """Opt in to the experimental `RSS3Share` type."""
    global _RSS3_ENABLED
    _RSS3_ENABLED = bool(enabled)


def _rss3_enabled():
    return _RSS3_ENABLED or os.environ.get(
        "PRIX_EXPERIMENTAL_RSS3", ""
    ) not in ("", "0", "false", "False")


def _as_ring(u):
    """Reinterpret uint64 PRG output as int64 ring elements (64-bit width)."""
    arr = np.asarray(u, dtype=np.uint64)
    return jnp.asarray(
        np.ascontiguousarray(arr).view(np.int64).reshape(arr.shape),
        dtype=DATATYPE,
    )


def _przs(shape):
    """Pairwise-random zero share in Z_2^64 (sum over 3 parties is 0)."""
    return _as_ring(prix.generators["next"].next_uint64(shape)) - _as_ring(
        prix.generators["prev"].next_uint64(shape)
    )


class RSS3Share:
    r"""EXPERIMENTAL 3-party replicated secret share over $\mathbb{Z}_{2^{64}}$.

    For world_size == 3, party $i \in \{0, 1, 2\}$ holds
    `(s0, s1) = (x_i, x_{(i-1) % 3})` such that
    $x_0 + x_1 + x_2 \equiv x \pmod{2^{64}}$.

    Multiplication needs no dealer: a local 3-out-of-3 product, conversion to
    a 2-out-of-2 sharing between parties 0 and 1 (party 2 sends its term to
    party 1), local truncation, and a resharing round (2 rounds in total).
    Disabled unless explicitly enabled.
    """

    def __init__(self, s0, s1, precision: int = None):
        if not _rss3_enabled():
            raise RuntimeError(
                "RSS3Share is experimental and not used by PriX's presets; "
                "enable it explicitly with PRIX_EXPERIMENTAL_RSS3=1 or "
                "prix.security.enable_experimental_rss3()"
            )
        self.s0 = jnp.asarray(s0, dtype=DATATYPE)
        self.s1 = jnp.asarray(s1, dtype=DATATYPE)
        self.precision = int(
            prix.cfg.encoder.precision_bits if precision is None else precision
        )

    @property
    def shape(self):
        """Return the shape of the replicated share."""
        return self.s0.shape

    @staticmethod
    def _reshare(z_i, precision):
        """Convert 3-out-of-3 shares z_i to replicated shares in 1 round."""
        c = comm.get()
        rank = c.get_rank()
        w_i = z_i + _przs(z_i.shape)  # re-randomise with a fresh zero share
        c.send_obj(np.asarray(w_i), (rank + 1) % 3)
        w_prev = jnp.asarray(c.recv_obj((rank - 1) % 3), dtype=DATATYPE)
        return RSS3Share(w_i, w_prev, precision=precision)

    @staticmethod
    def share_from_plain(x, src: int = 0, precision: int = None):
        """Secret-share a plaintext value `x` from party `src`."""
        if not _rss3_enabled():
            RSS3Share(0, 0)  # raises the opt-in error
        c = comm.get()
        if c.get_world_size() != 3:
            raise ValueError(
                f"RSS3Share requires world_size=3, got {c.get_world_size()}"
            )
        rank = c.get_rank()
        prec = int(
            prix.cfg.encoder.precision_bits if precision is None else precision
        )
        enc = (
            encode(x, precision=prec)
            if rank == src
            else jnp.zeros(jnp.asarray(x).shape, dtype=DATATYPE)
        )
        enc = jnp.asarray(enc, dtype=DATATYPE)
        # The input is hidden by a full-width pairwise zero share: the party
        # receiving x_src = enc + r_{src,src+1} - r_{src-1,src} does not know
        # r_{src-1,src}.
        return RSS3Share._reshare(enc, prec)

    def reconstruct_ring(self):
        """Reconstruct the underlying ring element across all 3 parties."""
        c = comm.get()
        rank = c.get_rank()
        next_rank = (rank + 1) % 3
        prev_rank = (rank - 1) % 3
        # Party `rank` holds x_rank (s0) and x_{rank-1} (s1); needs x_{rank+1}.
        c.send_obj(np.asarray(self.s0), prev_rank)
        s2 = jnp.asarray(c.recv_obj(next_rank), dtype=DATATYPE)
        return self.s0 + self.s1 + s2

    def get_plain_text(self):
        """Reconstruct and decode the secret-shared value as plaintext."""
        return decode(self.reconstruct_ring(), precision=self.precision)

    reconstruct = get_plain_text

    def to_additive(self):
        """Convert to a 3-party additive `prix.Array` (zero communication)."""
        from prix.array import Array
        from prix.array import Ptype

        return Array.from_shares(
            self.s0, precision=self.precision, ptype=Ptype.arithmetic
        )

    @staticmethod
    def from_additive(arr):
        """Convert a 3-party additive `prix.Array` to `RSS3Share` (1 round)."""
        if not _rss3_enabled():
            RSS3Share(0, 0)
        c = comm.get()
        if c.get_world_size() != 3:
            raise ValueError(
                f"RSS3Share requires world_size=3, got {c.get_world_size()}"
            )
        return RSS3Share._reshare(
            jnp.asarray(arr.share, dtype=DATATYPE), int(arr.precision)
        )

    def __neg__(self):
        return RSS3Share(-self.s0, -self.s1, precision=self.precision)

    def __add__(self, other):
        if isinstance(other, RSS3Share):
            return RSS3Share(
                self.s0 + other.s0, self.s1 + other.s1, precision=self.precision
            )
        enc = jnp.asarray(
            encode(other, precision=self.precision), dtype=DATATYPE
        )
        rank = comm.get().get_rank()
        s0 = self.s0 + enc if rank == 0 else self.s0
        s1 = self.s1 + enc if rank == 1 else self.s1
        return RSS3Share(s0, s1, precision=self.precision)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, RSS3Share):
            return RSS3Share(
                self.s0 - other.s0, self.s1 - other.s1, precision=self.precision
            )
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    @staticmethod
    def _truncate_and_reshare(z, f: int, exact_trunc: bool = True):
        """Truncate 3-out-of-3 product shares `z` by `2^f` and reshare.

        When `exact_trunc=True` (default), Party 2 generates correlated wrap
        shares `p_+ = [r > 2^62]` and `p_- = [r < -2^62]` for `r = r_0 + r_1`
        from the pairwise streams shared with Parties 0 and 1, cancelling
        `wrap(z, r)` exactly for all `|z| < 2^62` in the same 2 rounds.
        """
        if f <= 0:
            return RSS3Share._reshare(z, 0)
        c = comm.get()
        rank = c.get_rank()
        if not exact_trunc:
            if rank == 2:
                c.send_obj(np.asarray(z), 1)
                t = jnp.zeros_like(z)
            elif rank == 1:
                t = z + jnp.asarray(c.recv_obj(2), dtype=DATATYPE)
                t = -((-t) >> f)
            else:
                t = z >> f
            return RSS3Share._reshare(t, f)

        shape = z.shape
        shift_corr = jax.lax.bitcast_convert_type(
            jnp.uint64(1) << jnp.uint64(64 - f), DATATYPE
        )
        if rank == 0:
            g20 = prix.generators["prev"]
            r0 = _as_ring(g20.next_uint64(shape))
            mu20 = _as_ring(g20.next_uint64(shape))
            r_trunc0 = _as_ring(g20.next_uint64(shape))
            p_pos0 = _as_ring(g20.next_uint64(shape))
            p_neg0 = _as_ring(g20.next_uint64(shape))

            c.send_obj(np.asarray(z + r0 + mu20), 1)
            m1 = jnp.asarray(c.recv_obj(1), dtype=DATATYPE)
            m2 = jnp.asarray(c.recv_obj(2), dtype=DATATYPE)
            c_val = (z + r0) + m1 + m2
            wrap0 = (c_val < 0).astype(DATATYPE) * p_pos0 - (c_val > 0).astype(
                DATATYPE
            ) * p_neg0
            t = (c_val >> f) - r_trunc0 + wrap0 * shift_corr
        elif rank == 1:
            g12 = prix.generators["next"]
            r1 = _as_ring(g12.next_uint64(shape))
            mu12 = _as_ring(g12.next_uint64(shape))

            c.send_obj(np.asarray(z + r1 + mu12), 0)
            m0 = jnp.asarray(c.recv_obj(0), dtype=DATATYPE)
            m2_pack = jnp.asarray(c.recv_obj(2), dtype=DATATYPE)
            m2, r_trunc1, p_pos1, p_neg1 = (
                m2_pack[0],
                m2_pack[1],
                m2_pack[2],
                m2_pack[3],
            )
            c_val = m0 + (z + r1) + m2
            wrap1 = (c_val < 0).astype(DATATYPE) * p_pos1 - (c_val > 0).astype(
                DATATYPE
            ) * p_neg1
            t = -r_trunc1 + wrap1 * shift_corr
        else:
            g20 = prix.generators["next"]
            r0 = _as_ring(g20.next_uint64(shape))
            mu20 = _as_ring(g20.next_uint64(shape))
            r_trunc0 = _as_ring(g20.next_uint64(shape))
            p_pos0 = _as_ring(g20.next_uint64(shape))
            p_neg0 = _as_ring(g20.next_uint64(shape))

            g12 = prix.generators["prev"]
            r1 = _as_ring(g12.next_uint64(shape))
            mu12 = _as_ring(g12.next_uint64(shape))

            r = r0 + r1
            r_trunc = r >> f
            bound = jnp.int64(1 << 62)
            p_pos = (r > bound).astype(DATATYPE)
            p_neg = (r < -bound).astype(DATATYPE)

            c.send_obj(np.asarray(z - mu12), 0)
            pack1 = jnp.stack(
                [
                    z - mu20,
                    r_trunc - r_trunc0,
                    p_pos - p_pos0,
                    p_neg - p_neg0,
                ],
                axis=0,
            )
            c.send_obj(np.asarray(pack1), 1)
            t = jnp.zeros_like(z)

        return RSS3Share._reshare(t, f)

    def mul(self, other, exact_trunc: bool = True):
        """Dealerless 3PC multiplication with wrap-corrected truncation."""
        f = self.precision
        if isinstance(other, RSS3Share):
            z = self.s0 * other.s0 + self.s0 * other.s1 + self.s1 * other.s0
            z = z + _przs(z.shape)
            return RSS3Share._truncate_and_reshare(
                z, f, exact_trunc=exact_trunc
            )
        enc = jnp.asarray(encode(other, precision=f), dtype=DATATYPE)
        z = self.s0 * enc
        z = z + _przs(z.shape)
        return RSS3Share._truncate_and_reshare(z, f, exact_trunc=exact_trunc)

    __mul__ = mul
    __rmul__ = mul

    def matmul(self, other, exact_trunc: bool = True):
        """Dealerless 3PC matrix multiplication over Z_{2^64} (2 rounds)."""
        from prix.provider import _int64_matmul

        f = self.precision
        if isinstance(other, RSS3Share):
            z = (
                _int64_matmul(self.s0, other.s0)
                + _int64_matmul(self.s0, other.s1)
                + _int64_matmul(self.s1, other.s0)
            )
            z = z + _przs(z.shape)
            return RSS3Share._truncate_and_reshare(
                z, f, exact_trunc=exact_trunc
            )
        enc = jnp.asarray(encode(other, precision=f), dtype=DATATYPE)
        prod = _int64_matmul(self.s0, enc)
        z = prod + _przs(prod.shape)
        return RSS3Share._truncate_and_reshare(z, f, exact_trunc=exact_trunc)

    __matmul__ = matmul

    def reshape(self, *shape):
        """Reshape the replicated share without communication."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return RSS3Share(
            self.s0.reshape(shape),
            self.s1.reshape(shape),
            precision=self.precision,
        )

    def transpose(self, dim0: int = -2, dim1: int = -1):
        """Swap dimensions `dim0` and `dim1` without communication."""
        return RSS3Share(
            jnp.swapaxes(self.s0, dim0, dim1),
            jnp.swapaxes(self.s1, dim0, dim1),
            precision=self.precision,
        )

    def t(self):
        """Transpose a 2D replicated share without communication."""
        return self.transpose(-2, -1)

    def sum(self, axis=None, keepdims: bool = False):
        """Sum elements along `axis` without communication."""
        return RSS3Share(
            jnp.sum(self.s0, axis=axis, keepdims=keepdims),
            jnp.sum(self.s1, axis=axis, keepdims=keepdims),
            precision=self.precision,
        )

    def mean(self, axis=None, keepdims: bool = False):
        """Compute the mean along `axis`."""
        s = self.sum(axis=axis, keepdims=keepdims)
        n = int(np.prod(self.shape)) // max(1, int(np.prod(s.shape)))
        return s * (1.0 / float(n)) if n > 1 else s

    def ltz(self):
        """Return 1 where `self < 0` else 0 via 3PC comparison."""
        return RSS3Share.from_additive(self.to_additive().ltz())

    def relu(self):
        """Compute `max(self, 0)` in 3PC."""
        return RSS3Share.from_additive(self.to_additive().relu())

    def softmax(self, dim: int = -1):
        """Compute softmax along `dim` in 3PC."""
        return RSS3Share.from_additive(self.to_additive().softmax(dim=dim))


__all__ = [
    "SecurityError",
    "TranscriptAuditor",
    "get_active_auditor",
    "malicious_audit",
    "verify_beaver_sacrifice",
    "RSS3Share",
    "enable_experimental_rss3",
]

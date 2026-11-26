#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Round-coalescing primitives for packing independent MPC operations.

Provides:
  - `open_all(arrays, *, decode=True, raw=False)`: open an arbitrary collection
    of `prix.Array`s in a single communication round per share type.
  - `batch_open()`: context manager for queuing independent openings and
    executing them together in one round on exit (or `.flush()`).
  - `batch_trunc(items, ring_bits=62)`: pack multiple truncations into a single
    round.
  - `batch_ltz(arrays, nbits=None, widen=False)` and
    `batch_relu(arrays, return_ltz=False)`: flatten and pack multiple
    same-precision comparisons or ReLUs into one vectorized protocol pass.
"""

import jax.numpy as jnp
import numpy as np

from prix.array import Array
from prix.array import Ptype
import prix.communicator as comm
from prix.diagnostics.breakdown import cost_scope
from prix.diagnostics.cost_model import _MetaShare
from prix.diagnostics.cost_model import is_symbolic_mode
from prix.encoder import decode as _decode_share


def _flatten_collection(obj):
    """Return `(flat_list, rebuild_fn)` for list, tuple, or dict of Arrays."""
    if isinstance(obj, dict):
        keys = list(obj.keys())
        vals = [obj[k] for k in keys]
        return vals, lambda out: dict(zip(keys, out, strict=True))
    if isinstance(obj, tuple):
        return list(obj), tuple
    if isinstance(obj, list):
        return list(obj), list
    raise TypeError(
        "open_all expects a list, tuple, or dict of prix.Array, "
        f"got {type(obj).__name__}"
    )


def open_all(arrays, *, decode=True, raw=False):
    """Reconstruct multiple `prix.Array`s in one round per share type.

    Packs all arithmetic shares into a single flattened `all_reduce(..., sum)`
    and all binary shares into a single flattened `all_reduce(..., xor)`. When
    all inputs share the same `Ptype` (the common case), the entire batch
    completes in **1 communication round** regardless of `len(arrays)` or
    heterogeneous shapes and precisions.

    Args:
      arrays: `list`, `tuple`, or `dict` of `prix.Array`.
      decode: If True (default) and `not raw`, return decoded floating-point
        arrays (or raw int64 for `precision == 0` / binary arrays).
      raw: If True, return raw reconstructed int64 ring elements.

    Returns:
      A container of the same type (`list`, `tuple`, or `dict`) holding each
      reconstructed array in its original shape.
    """
    items, rebuild = _flatten_collection(arrays)
    if not items:
        return rebuild([])
    for idx, arr in enumerate(items):
        if not isinstance(arr, Array):
            raise TypeError(
                f"open_all element {idx} must be a prix.Array, "
                f"got {type(arr).__name__}"
            )
    return_raw = bool(raw) or not bool(decode)
    with cost_scope("batch_open"):
        results = [None] * len(items)
        groups = {Ptype.arithmetic: [], Ptype.binary: []}
        for idx, arr in enumerate(items):
            groups[arr.ptype].append((idx, arr))

        for ptype, entries in groups.items():
            if not entries:
                continue
            op = "xor" if ptype == Ptype.binary else "sum"
            non_empty = []
            for idx, arr in entries:
                if arr.nelement() == 0:
                    sh = arr.shape
                    if is_symbolic_mode() or isinstance(arr.share, _MetaShare):
                        dt = (
                            np.int64
                            if (return_raw or ptype == Ptype.binary)
                            else np.float64
                        )
                        results[idx] = _MetaShare(sh, dt)
                    else:
                        dt = (
                            jnp.int64
                            if (return_raw or ptype == Ptype.binary)
                            else jnp.float64
                        )
                        results[idx] = jnp.zeros(sh, dtype=dt)
                else:
                    non_empty.append((idx, arr))
            if not non_empty:
                continue

            if is_symbolic_mode() or any(
                isinstance(a.share, _MetaShare) for _, a in non_empty
            ):
                total_n = sum(int(a.nelement()) for _, a in non_empty)
                comm.get().all_reduce(_MetaShare((total_n,), np.int64), op=op)
                for idx, arr in non_empty:
                    dt = (
                        np.int64
                        if (return_raw or ptype == Ptype.binary)
                        else np.float64
                    )
                    results[idx] = _MetaShare(arr.shape, dt)
                continue

            flats = [a.share.reshape(-1) for _, a in non_empty]
            cat = (
                flats[0] if len(flats) == 1 else jnp.concatenate(flats, axis=0)
            )
            opened = comm.get().all_reduce(cat, op=op)
            offset = 0
            for idx, arr in non_empty:
                n = int(arr.nelement())
                chunk = opened[offset : offset + n].reshape(arr.shape)
                offset += n
                if return_raw or ptype == Ptype.binary:
                    results[idx] = chunk
                else:
                    results[idx] = _decode_share(chunk, arr.precision)

        return rebuild(results)


class _DeferredOpen:
    """Handle returned by `batch_open.add(arr)`; `.value` populates on flush."""

    __slots__ = ("_arr", "_value", "_ready")

    def __init__(self, arr):
        self._arr = arr
        self._value = None
        self._ready = False

    @property
    def ready(self) -> bool:
        """True once the batch has been flushed."""
        return self._ready

    @property
    def value(self):
        """The reconstructed value (available after `flush()` or block exit)."""
        if not self._ready:
            raise RuntimeError(
                "Deferred open has not been flushed yet; exit the "
                "`with prix.batch_open()` block or call `batch.flush()` first."
            )
        return self._value


class _BatchOpenContext:
    """Context manager queuing independent openings into a single round."""

    def __init__(self, *, decode=True, raw=False):
        self._decode = decode
        self._raw = raw
        self._pending: list[_DeferredOpen] = []

    def add(self, arr: Array) -> _DeferredOpen:
        """Queue `arr` to be opened when this batch flushes."""
        if not isinstance(arr, Array):
            raise TypeError(
                f"batch_open.add expects a prix.Array, got {type(arr).__name__}"
            )
        h = _DeferredOpen(arr)
        self._pending.append(h)
        return h

    def flush(self):
        """Open all currently queued arrays in one batched round."""
        if not self._pending:
            return []
        handles = self._pending
        self._pending = []
        vals = open_all(
            [h._arr for h in handles], decode=self._decode, raw=self._raw
        )
        for h, v in zip(handles, vals, strict=True):
            h._value = v
            h._ready = True
        return vals

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None and self._pending:
            self.flush()
        else:
            self._pending.clear()
        return False


def batch_open(*, decode=True, raw=False):
    """Context manager that coalesces queued openings into one round.

    Example:
        with prix.batch_open() as b:
            hq = b.add(q_masked)
            hk = b.add(k_masked)
            hv = b.add(v_masked)
        # All three opened in a single communication round:
        q_val, k_val, v_val = hq.value, hk.value, hv.value
    """
    return _BatchOpenContext(decode=decode, raw=raw)


def batch_trunc(items, m=None, *, ring_bits=62):
    """Truncate multiple `prix.Array`s together in one batched round.

    Args:
      items: Either a sequence of `(array, shift_bits)` pairs, or a sequence
        of `prix.Array`s when `m` is given as a uniform integer shift.
      m: Optional uniform bit shift when `items` is a sequence of `Array`s.
      ring_bits: Ring bound for probabilistic truncation (default 62).
    """
    from prix.protocols import _trunc_pr_batch

    items_list = list(items)
    if not items_list:
        return ()
    if m is not None:
        pairs = [(x, int(m)) for x in items_list]
    else:
        pairs = []
        for entry in items_list:
            if isinstance(entry, Array):
                pairs.append((entry, int(entry.precision)))
            else:
                x, mi = entry
                pairs.append((x, int(mi)))
    return _trunc_pr_batch(pairs, ring_bits=int(ring_bits))


def _pack_same_precision(arrays):
    items, rebuild = _flatten_collection(arrays)
    if not items:
        return None, None, rebuild
    p0 = items[0].precision
    dev0 = items[0].device
    for idx, arr in enumerate(items):
        if not isinstance(arr, Array):
            raise TypeError(
                f"Element {idx} must be a prix.Array, got {type(arr).__name__}"
            )
        if arr.precision != p0:
            raise ValueError(
                f"All batched arrays must share the same precision "
                f"(got {p0} and {arr.precision})"
            )
    shapes = [arr.shape for arr in items]
    sizes = [int(arr.nelement()) for arr in items]
    total = sum(sizes)
    if is_symbolic_mode() or any(
        isinstance(a.share, _MetaShare) for a in items
    ):
        packed = Array.from_shares(
            _MetaShare((total,), np.int64), precision=p0, device=dev0
        )
    else:
        flats = [a.share.reshape(-1) for a in items]
        cat = flats[0] if len(flats) == 1 else jnp.concatenate(flats, axis=0)
        packed = Array.from_shares(cat, precision=p0, device=dev0)
    return packed, (shapes, sizes), rebuild


def _unpack_packed(packed_out, meta, rebuild):
    shapes, sizes = meta
    out = []
    offset = 0
    for shp, n in zip(shapes, sizes, strict=True):
        if is_symbolic_mode() or isinstance(packed_out.share, _MetaShare):
            sh = _MetaShare(shp, packed_out.share.dtype)
        else:
            sh = packed_out.share[offset : offset + n].reshape(shp)
        offset += n
        out.append(
            Array.from_shares(
                sh,
                precision=packed_out.precision,
                device=packed_out.device,
                ptype=packed_out.ptype,
            )
        )
    return rebuild(out)


def batch_ltz(arrays, nbits=None, widen: bool = False):
    """Evaluate `x < 0` across multiple `prix.Array`s in one comparison pass.

    Flattens and concatenates all inputs (which may have different shapes, as
    long as they share `precision`), runs a single `comparisons.ltz` call, and
    splits/reshapes the results back to the original container & shapes.
    """
    from prix import comparisons

    packed, meta, rebuild = _pack_same_precision(arrays)
    if packed is None:
        return rebuild([])
    res = comparisons.ltz(packed, nbits=nbits, widen=widen)
    return _unpack_packed(res, meta, rebuild)


def batch_relu(arrays, return_ltz: bool = False):
    """Evaluate `relu(x)` across multiple `prix.Array`s in one protocol pass."""
    from prix import comparisons

    packed, meta, rebuild = _pack_same_precision(arrays)
    if packed is None:
        return (rebuild([]), rebuild([])) if return_ltz else rebuild([])
    if return_ltz:
        rel, ltz_out = comparisons.relu(packed, return_ltz=True)
        return (
            _unpack_packed(rel, meta, rebuild),
            _unpack_packed(ltz_out, meta, rebuild),
        )
    rel = comparisons.relu(packed, return_ltz=False)
    return _unpack_packed(rel, meta, rebuild)

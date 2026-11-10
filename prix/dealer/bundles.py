#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Preprocessing traces, bundles, record/replay, and offline generation.

Correlated randomness can be generated ahead of time (by a non-colluding
dealer using `trace()` + `generate()` or via `OfflineDealerServer`), serialized
without pickle to `.prixpre` files, and replayed once online inside
`with prix.dealer.replay(bundle):`.

Every correlated-randomness request goes through one of the dealer methods in
`prix.dealer.base.RANDOMNESS_METHODS`. `record()` stores a fresh output of
each request in call order; `replay()` serves requests strictly from the bundle
in order (`BundleMismatch` otherwise) and enforces single-use both in memory and
via a persistent consumed-bundle ledger (`ledger_dir()`).
"""

import collections
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import functools
import glob
import hashlib
import io
import json
import os
import secrets
import shutil
import tempfile
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.dealer.base import _PREPROC_STATS
from prix.dealer.base import FUSED_RANDOMNESS_METHODS
from prix.dealer.base import _share_batch
from prix.dealer.base import _weight_registry
from prix.dealer.base import check_prg_security
from prix.dealer.base import get_preproc_stats
from prix.dealer.base import pop_interceptor
from prix.dealer.base import push_interceptor
from prix.dealer.base import reset_preproc_stats
from prix.dealer.base import resolve_wview
from prix.dealer.simulated import SimulatedDealer
from prix.ring import _eval_ring_op

__all__ = [
    "Bundle",
    "BundleMismatch",
    "FORMAT_VERSION",
    "Trace",
    "active",
    "bind_setup",
    "config_hash",
    "dumps",
    "generate",
    "generate_to_dir",
    "iter_bundles",
    "ledger_dir",
    "load",
    "loads",
    "masked_to_linear",
    "prepare",
    "record",
    "replay",
    "save",
    "trace",
    "trace_of",
    "write_bundles",
]

FORMAT_VERSION = 1

_HASH_EXCLUDE = {
    ("mpc", "dealer"),
    ("mpc", "simulated_dealer"),
    ("mpc", "allow_fission_reveal"),
    # Folded into the resolved fss_prg tag ("chacha12", ...).
    ("mpc", "fss_prg_rounds"),
}


class BundleMismatch(RuntimeError):  # noqa: N818
    """Raised when a replayed program mismatches its preprocessing bundle."""


class Bundle:
    """One party's recorded or pre-generated correlated randomness."""

    def __init__(self):
        """Initialize an empty preprocessing bundle."""
        self.items = collections.deque()  # (sig, fingerprint, (kind, payload))
        self.result = None
        self.nbytes = 0
        self.offline_ms = 0.0
        self.n_requests = 0
        self.replayed = False
        self.meta = None

    def __len__(self):
        return len(self.items)

    def __repr__(self):
        replayed = ", replayed" if self.replayed else ""
        return (
            f"Bundle({self.n_requests} requests, "
            f"{self.nbytes / 1e6:.2f} MB, "
            f"offline {self.offline_ms:.1f} ms{replayed})"
        )


def config_hash():
    """Return a hash of the configuration that dealer and parties must share.

    Dealer keys are excluded. `mpc.prng` and `mpc.fss_prg` enter as their
    resolved tags (e.g. "aes128-ni", "chacha12"), so a dealer and parties that
    would expand different PRGs never get matching hashes.
    """
    from prix.fss import fss_prg_tag
    from prix.random import prng_tag

    conf = object.__getattribute__(cfg, "config")
    d = conf.to_dict() if hasattr(conf, "to_dict") else conf
    d = json.loads(json.dumps(d, default=str))
    for sec, key in _HASH_EXCLUDE:
        if isinstance(d.get(sec), dict):
            d[sec].pop(key, None)
    d.setdefault("mpc", {})
    d["mpc"]["prng"] = prng_tag()
    d["mpc"]["fss_prg"] = fss_prg_tag()
    d.pop("debug", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[
        :16
    ]


class Trace:
    """Public request sequence of one inference: signatures and shapes."""

    def __init__(self, items, weights, world_size, cfg_hash):
        """Construct a `Trace` from normalized signatures and weight shapes."""
        self.items = list(items)
        self.weights = dict(weights)  # weight id -> base shape
        self.world_size = int(world_size)
        self.config_hash = cfg_hash

    def __len__(self):
        return len(self.items)

    def to_json(self):
        """Serialize this trace to a JSON string."""
        return json.dumps(
            dict(
                version=FORMAT_VERSION,
                world_size=self.world_size,
                config_hash=self.config_hash,
                weights={k: list(v) for k, v in self.weights.items()},
                items=[_enc(sig, []) for sig in self.items],
            )
        )

    @staticmethod
    def from_json(text):
        """Deserialize a `Trace` from a JSON string."""
        d = json.loads(text)
        return Trace(
            [_dec(s, []) for s in d["items"]],
            {k: tuple(v) for k, v in d["weights"].items()},
            d["world_size"],
            d["config_hash"],
        )

    def save(self, path):
        """Write this trace as JSON to `path`."""
        with open(path, "w") as f:
            f.write(self.to_json())

    @staticmethod
    def load(path):
        """Load a `Trace` from a JSON file at `path`."""
        with open(path) as f:
            return Trace.from_json(f.read())


# ----------------------------------------------------------------------------
# Signatures
# ----------------------------------------------------------------------------


@jax.jit
def _weight_fingerprint(w):
    w = jnp.asarray(w).astype(jnp.int64).reshape(-1)
    return jnp.sum(w * (jnp.arange(w.size, dtype=jnp.int64) + 1))


def _norm(v):
    from prix.array import Array

    if isinstance(v, Array):
        return (
            "Array",
            tuple(v.share.shape),
            str(v.share.dtype),
            str(v.ptype.value),
            int(v.precision),
        )
    if hasattr(v, "shape") and hasattr(v, "dtype"):
        return ("array", tuple(v.shape), str(v.dtype))
    if isinstance(v, (list, tuple)):
        return tuple(_norm(e) for e in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _norm(e)) for k, e in v.items()))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if hasattr(v, "platform") or "Device" in type(v).__name__:
        return str(v)
    return v


def _signature(name, args, kwargs):
    kw = {k: v for k, v in kwargs.items() if k not in ("device", "_w_plain")}
    return (name, _norm(args), _norm(kw))


def _describe(sig):
    name, args, kw = sig
    parts = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kw]
    return f"{name}({', '.join(parts)})"


# ----------------------------------------------------------------------------
# Snapshots and sizes
# ----------------------------------------------------------------------------


def _snapshot(v):
    """Copy containers and mutable wrappers of a dealer output."""
    from prix.array import Array

    if isinstance(v, Array):
        return copy.copy(v)
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, tuple):
        return tuple(_snapshot(e) for e in v)
    if isinstance(v, list):
        return [_snapshot(e) for e in v]
    if isinstance(v, dict):
        return {k: _snapshot(e) for k, e in v.items()}
    return v


def _nbytes(v):
    from prix.array import Array

    if isinstance(v, Array):
        return _nbytes(v.share)
    if isinstance(v, _StagedArray):
        return v.nbytes
    if hasattr(v, "nbytes") and hasattr(v, "shape"):
        return int(v.nbytes)
    if isinstance(v, (list, tuple)):
        return sum(_nbytes(e) for e in v)
    if isinstance(v, dict):
        return sum(_nbytes(e) for e in v.values())
    return 0


_HOST_STAGE_TRUE = ("1", "true", "yes", "on")
_SPILL_MIN_BYTES = 4096
_SPILL_CHUNK_BYTES = 16 << 20


def _host_stage_only():
    return (
        os.environ.get("PRIX_BUNDLE_HOST", "0").strip().lower()
        in _HOST_STAGE_TRUE
    )


def _bundle_ram_limit_bytes():
    """Return host RAM cap in bytes before spilling staged arrays to disk."""
    raw = os.environ.get("PRIX_BUNDLE_RAM_MB", "512").strip()
    try:
        mb = int(raw)
    except ValueError:
        mb = 512
    return max(0, mb) * 1024 * 1024


@functools.cache
def _default_spill_dir():
    """Pick a disk-backed temporary directory (avoiding tmpfs/ramfs)."""
    mounts = []
    try:
        with open("/proc/mounts") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    mounts.append((parts[1], parts[2]))
    except OSError:
        pass

    def _is_ram_fs(path):
        real = os.path.realpath(path)
        best = None
        for mp, fstype in mounts:
            if real == mp or real.startswith(mp.rstrip("/") + "/") or mp == "/":
                if best is None or len(mp) > len(best[0]):
                    best = (mp, fstype)
        return best is not None and best[1] in ("tmpfs", "ramfs")

    candidates = []
    for d in ("/var/tmp", tempfile.gettempdir()):
        if d not in candidates:
            candidates.append(d)

    fallback = None
    for d in candidates:
        if not (os.path.isdir(d) and os.access(d, os.W_OK | os.X_OK)):
            continue
        if _is_ram_fs(d):
            continue
        if fallback is None:
            fallback = d
        try:
            if shutil.disk_usage(d).free >= (1 << 30):
                return d
        except OSError:
            pass
    return fallback or tempfile.gettempdir()


def _spill_dir():
    d = os.environ.get("PRIX_SPILL_DIR", "").strip()
    return d or _default_spill_dir()


def _drop_page_cache(fd, length):
    if (
        length > 0
        and hasattr(os, "posix_fadvise")
        and hasattr(os, "POSIX_FADV_DONTNEED")
    ):
        try:
            os.posix_fadvise(fd, 0, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _ram_nbytes(v):
    """Return bytes held in host RAM (excluding disk-spilled arrays)."""
    from prix.array import Array

    if isinstance(v, Array):
        return _ram_nbytes(v.share)
    if isinstance(v, _StagedArray):
        return 0 if v._file is not None else v.nbytes
    if hasattr(v, "nbytes") and hasattr(v, "shape"):
        return int(v.nbytes)
    if isinstance(v, (list, tuple)):
        return sum(_ram_nbytes(e) for e in v)
    if isinstance(v, dict):
        return sum(_ram_nbytes(e) for e in v.values())
    return 0


class _StagedArray:
    """Host-buffered tensor staged off-device until replay unstages it."""

    __slots__ = ("_data", "_dtype", "_file", "_shape", "sharding")

    def __init__(self, data, sharding=None, spill=False):
        self._file = None
        self._data = None
        self.sharding = sharding
        arr = np.asarray(data)
        self._shape = tuple(arr.shape)
        self._dtype = np.dtype(arr.dtype)
        nbytes = int(arr.nbytes)
        if spill and nbytes >= _SPILL_MIN_BYTES and arr.ndim >= 1:
            f = None
            try:
                f = tempfile.TemporaryFile(dir=_spill_dir(), prefix="prix_pre_")
                if arr.flags.c_contiguous:
                    mv = memoryview(arr).cast("B")
                    for off in range(0, nbytes, _SPILL_CHUNK_BYTES):
                        f.write(mv[off : off + _SPILL_CHUNK_BYTES])
                    del mv
                else:
                    flat = arr.reshape(-1)
                    step = max(
                        1, _SPILL_CHUNK_BYTES // max(1, self._dtype.itemsize)
                    )
                    for off in range(0, flat.size, step):
                        f.write(
                            np.ascontiguousarray(
                                flat[off : off + step]
                            ).tobytes()
                        )
                f.flush()
                _drop_page_cache(f.fileno(), nbytes)
                self._file = f
                return
            except OSError:
                if f is not None:
                    try:
                        f.close()
                    except OSError:
                        pass
        self._data = arr.copy() if isinstance(data, np.memmap) else arr

    def __del__(self):
        f = getattr(self, "_file", None)
        if f is not None:
            self._file = None
            try:
                if not f.closed:
                    f.close()
            except OSError:
                pass

    @property
    def data(self):
        """Return host array contents, reading back from disk if spilled."""
        if self._data is not None:
            return self._data
        self._file.seek(0)
        cnt = int(np.prod(self._shape)) if self._shape else 1
        arr = np.fromfile(self._file, dtype=self._dtype, count=cnt).reshape(
            self._shape
        )
        _drop_page_cache(self._file.fileno(), arr.nbytes)
        return arr

    @property
    def nbytes(self):
        cnt = int(np.prod(self._shape)) if self._shape else 1
        return cnt * int(self._dtype.itemsize)

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype


def _stage_host(v, spill=False):
    """Copy JAX arrays in `v` to host buffers so VRAM is freed."""
    from prix.array import Array

    if isinstance(v, _StagedArray):
        if (
            spill
            and v._file is None
            and v.nbytes >= _SPILL_MIN_BYTES
            and len(v.shape) >= 1
        ):
            return _StagedArray(v.data, sharding=v.sharding, spill=True)
        return v
    if isinstance(v, Array):
        res = copy.copy(v)
        res.share = _stage_host(v.share, spill=spill)
        return res
    if isinstance(v, jax.Array):
        return _StagedArray(
            np.asarray(v), sharding=getattr(v, "sharding", None), spill=spill
        )
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, tuple):
        return tuple(_stage_host(e, spill=spill) for e in v)
    if isinstance(v, list):
        return [_stage_host(e, spill=spill) for e in v]
    if isinstance(v, dict):
        return {k: _stage_host(e, spill=spill) for k, e in v.items()}
    return v


def _unstage_device(v):
    """Move any `_StagedArray` values in `v` back onto their JAX device."""
    from prix.array import Array

    if isinstance(v, _StagedArray):
        arr = v.data
        if v.sharding is not None:
            out = jax.device_put(arr, v.sharding)
        else:
            out = jnp.asarray(arr)
        if v._file is not None and hasattr(out, "block_until_ready"):
            out.block_until_ready()
        del arr
        return out
    if isinstance(v, Array):
        if isinstance(v.share, _StagedArray):
            res = copy.copy(v)
            res.share = _unstage_device(v.share)
            return res
        return v
    if isinstance(v, tuple):
        elems = [_unstage_device(e) for e in v]
        if any(a is not b for a, b in zip(v, elems, strict=True)):
            return tuple(elems)
        return v
    if isinstance(v, list):
        elems = [_unstage_device(e) for e in v]
        if any(a is not b for a, b in zip(v, elems, strict=True)):
            return elems
        return v
    if isinstance(v, dict):
        items = {k: _unstage_device(e) for k, e in v.items()}
        if any(items[k] is not v[k] for k in v):
            return items
        return v
    return v


# ----------------------------------------------------------------------------
# Fused kernels: store input-independent part, recompute pre-step in replay
# ----------------------------------------------------------------------------


@jax.jit
def _mul_pre(x, y, a, b):
    return jnp.stack([x - a, y - b], axis=0)


@jax.jit
def _square_pre(x, r):
    return x - r


@jax.jit
def _egk_store(enc_c, x, k):
    return enc_c - jnp.left_shift(x, k)


@jax.jit
def _egk_pre(base, x, k):
    return base + jnp.left_shift(x, k)


@jax.jit
def _ltz_pre0(x, a0, b0):
    return jnp.stack([x ^ a0, b0], axis=0)


@jax.jit
def _ltz_pre1(x, a0, b0):
    return jnp.stack([a0, x ^ b0], axis=0)


def _ltz_pre(x, a0, b0, is_rank0):
    return _ltz_pre0(x, a0, b0) if is_rank0 else _ltz_pre1(x, a0, b0)


def _fused_store(name, args, kwargs, out):
    """Return the input-independent payload of a fused `*_and_pre` output."""
    if name == "generate_mul_triple_and_pre":
        return tuple(out[1:])  # (a, b, c)
    if name == "square_and_pre":
        return tuple(out[1:])  # (r, r2)
    if name == "egk_rng_and_pre":
        x = args[0] if args else kwargs["x_share"]
        bitlen = int(args[1] if len(args) > 1 else kwargs["l"])
        # enc_c = 2^(63-l) * (x [+ 2^(l-1)] + 2^l b + r''): linear in x, so
        # store enc_c - 2^(63-l) x.
        base = _egk_store(out[0], x, jnp.int64(64 - bitlen - 1))
        return (base, out[1], out[2])
    if name == "generate_ltz_rng_and_pre":
        return (comm.get().get_rank() == 0, tuple(out[1:]))
    raise AssertionError(name)


def _fused_replay(name, args, kwargs, payload):
    if name == "generate_mul_triple_and_pre":
        x = args[0] if args else kwargs["x_share"]
        y = args[1] if len(args) > 1 else kwargs["y_share"]
        a, b, c = payload
        return _mul_pre(x, y, a, b), a, b, c
    if name == "square_and_pre":
        x = args[0] if args else kwargs["x_share"]
        r, r2 = payload
        return _square_pre(x, r), r, r2
    if name == "egk_rng_and_pre":
        x = args[0] if args else kwargs["x_share"]
        bitlen = int(args[1] if len(args) > 1 else kwargs["l"])
        base, r_sh, b_sh = payload
        return _egk_pre(base, x, jnp.int64(64 - bitlen - 1)), r_sh, b_sh
    if name == "generate_ltz_rng_and_pre":
        x = args[0] if args else kwargs["x_share"]
        is_rank0, rest = payload
        return (_ltz_pre(x, rest[0], rest[1], is_rank0), *rest)
    raise AssertionError(name)


# ----------------------------------------------------------------------------
# Interceptors: record and replay
# ----------------------------------------------------------------------------

_STATE = (
    threading.local()
)  # per party (parties may be threads, see `prix.init_thread`)


def active():
    """Return the record or replay session active on this party, or None."""
    return getattr(_STATE, "active", None)


class _Recorder:
    def __init__(self, pre, store=True):
        self.pre = pre
        self.store = store
        self._ram_limit = _bundle_ram_limit_bytes()
        self._ram_bytes = 0

    def call(self, dealer, name, call, *args, **kwargs):
        sig = _signature(name, args, kwargs)
        out = call(*args, **kwargs)  # consumed by the live record run
        if not self.store:
            # Trace only (`prix.dealer.trace`): signatures, no material.
            self.pre.items.append((sig, None, ("plain", None)))
            self.pre.n_requests += 1
            return out
        # Store FRESH material that the record run never opens anything with.
        # All parties make the same request sequence, so generators stay in
        # lockstep. Both calls above invoke the dealer, so restore
        # _PREPROC_STATS around `fresh` to count key material once.
        saved_stats = dict(_PREPROC_STATS)
        try:
            fresh = call(*args, **kwargs)
        finally:
            _PREPROC_STATS.clear()
            _PREPROC_STATS.update(saved_stats)
        if name in FUSED_RANDOMNESS_METHODS:
            raw = _fused_store(name, args, kwargs, fresh)
            del fresh
            # Warm up replay pre-step kernel during record so replay is warm.
            _fused_replay(name, args, kwargs, raw)
            spill = self._ram_bytes + _nbytes(raw) > self._ram_limit
            payload = ("fused", _stage_host(raw, spill=spill))
            del raw
        else:
            spill = self._ram_bytes + _nbytes(fresh) > self._ram_limit
            payload = ("plain", _stage_host(fresh, spill=spill))
            del fresh
        fp = None
        w = kwargs.get("_w_plain")
        if w is not None:
            fp = _weight_fingerprint(w)
        self.pre.items.append((sig, fp, payload))
        self.pre.nbytes += _nbytes(payload[1])
        self._ram_bytes += _ram_nbytes(payload[1])
        self.pre.n_requests += 1
        return out


class _Replayer:
    def __init__(self, pre):
        self.pre = pre
        self.position = 0

    def call(self, dealer, name, call, *args, **kwargs):
        sig = _signature(name, args, kwargs)
        self.position += 1
        if not self.pre.items:
            raise BundleMismatch(
                f"call #{self.position} requested {_describe(sig)} but the "
                "bundle is exhausted"
            )
        rec_sig, rec_fp, (kind, payload) = self.pre.items.popleft()
        if rec_sig != sig:
            raise BundleMismatch(
                f"call #{self.position} requested {_describe(sig)} but the "
                f"bundle has {_describe(rec_sig)} at this position"
            )
        w = kwargs.get("_w_plain")
        if rec_fp == "masked":
            # Dealer bundle: the masked-weight check happened at setup.
            pass
        elif (w is None) != (rec_fp is None) or (
            w is not None and int(_weight_fingerprint(w)) != int(rec_fp)
        ):
            raise BundleMismatch(
                f"call #{self.position} {_describe(sig)}: model weights "
                "differ from the bundle"
            )
        payload = _unstage_device(payload)
        if kind == "fused":
            return _fused_replay(name, args, kwargs, payload)
        if kind == "masked":
            # Not converted at load time (`prepare`): convert now.
            return masked_to_linear(sig, payload)
        return payload


@contextlib.contextmanager
def _session(icpt):
    if active() is not None:
        raise RuntimeError(
            "a prix.dealer record/replay session is already active"
        )
    _STATE.active = icpt
    push_interceptor(icpt)
    try:
        yield icpt
    finally:
        pop_interceptor(icpt)
        _STATE.active = None


def record(step, *args, **kwargs):
    """Run `step(*args, **kwargs)` once and record its randomness requests.

    Returns a `Bundle` for this party (its `.result` is the record run's
    return value). The stored material is generated separately from (and never
    used by) the record run. Collective: call on every party, like `step`.
    """
    return _record(step, args, kwargs, store=True)


def _restage_to_device(pre):
    """Move host-staged bundle payloads back onto device after `step()`."""
    from prix.communicator.communicator import _block_until_ready

    if not pre.items:
        return
    promoted = []
    max_item = max(_nbytes(p) for _, _, (_, p) in pre.items)
    current = None
    try:
        while pre.items:
            current = pre.items.popleft()
            sig, fp, (kind, payload) = current
            dev_payload = _unstage_device(payload)
            _block_until_ready(dev_payload)
            current = None
            del payload
            promoted.append((sig, fp, (kind, dev_payload)))
        if promoted and jax.default_backend() != "cpu":
            # Ensure replay kernels still have VRAM headroom alongside staged
            # device payloads before declaring restaging successful.
            headroom = min(2 << 30, max(512 << 20, 2 * max_item))
            guard = jnp.zeros((max(1, headroom // 8),), dtype=jnp.int64)
            _block_until_ready(guard)
            del guard
    except RuntimeError:
        # Bundle exceeds remaining VRAM alongside live state: roll promoted
        # items back to host so `_Replayer.call` unstages one entry at a time.
        if current is not None:
            pre.items.appendleft(current)
            current = None
        ram_limit = _bundle_ram_limit_bytes()
        held = sum(_ram_nbytes(p) for _, _, (_, p) in pre.items)
        while promoted:
            sig, fp, (kind, p) = promoted.pop()
            nb = _nbytes(p)
            spill = held + nb > ram_limit
            staged = _stage_host(p, spill=spill)
            del p
            pre.items.appendleft((sig, fp, (kind, staged)))
            held += _ram_nbytes(staged)
        return
    pre.items.extend(promoted)


def _record(step, args, kwargs, store=True):
    pre = Bundle()
    t0 = time.perf_counter()
    with _session(_Recorder(pre, store=store)):
        pre.result = step(*args, **kwargs)
    from prix.communicator.communicator import _block_until_ready

    if store:
        if not _host_stage_only():
            _restage_to_device(pre)
        c = comm.get()
        bid = secrets.token_hex(16) if c.get_rank() == 0 else None
        if c.get_world_size() > 1:
            bid = _quiet(lambda: c.broadcast_obj(bid, 0))
        pre.meta = dict(
            bundle_id=bid,
            rank=c.get_rank(),
            world_size=c.get_world_size(),
            kind="recording",
        )
    _block_until_ready([p for _, _, (_, p) in pre.items if p is not None])
    pre.offline_ms = 1e3 * (time.perf_counter() - t0)
    return pre


def _quiet(fn):
    """Run a control-plane exchange without counting it in comm stats."""
    c = comm.get()
    old = c.is_verbose()
    c.set_verbosity(False)
    try:
        return fn()
    finally:
        c.set_verbosity(old)


@contextlib.contextmanager
def replay(bundle):
    """Serve the enclosed program's randomness requests from `bundle`."""
    if not isinstance(bundle, Bundle):
        raise TypeError("replay() expects a Bundle returned by record()")
    if bundle.replayed:
        raise BundleMismatch("this Bundle was already replayed (single use)")
    _check_meta(bundle)
    _check_bundle_id(bundle)
    if getattr(bundle, "_persisted", False):
        _ledger_consume(bundle)
    bundle.replayed = True
    icpt = _Replayer(bundle)
    with _session(icpt):
        yield bundle
    if bundle.items:
        n = len(bundle.items)
        nxt = _describe(bundle.items[0][0])
        bundle.items.clear()
        raise BundleMismatch(
            f"{n} bundle items were not consumed (next: {nxt}); the "
            "replayed program is shorter than the bundle"
        )


def _check_meta(bundle):
    meta = bundle.meta or {}
    if not meta:
        return
    c = comm.get()
    if "rank" in meta and int(meta["rank"]) != c.get_rank():
        raise BundleMismatch(
            f"bundle is for party {meta['rank']}, "
            f"but this is party {c.get_rank()}"
        )
    if "world_size" in meta and int(meta["world_size"]) != c.get_world_size():
        raise BundleMismatch(
            f"bundle is for {meta['world_size']} parties, "
            f"but this session has {c.get_world_size()}"
        )
    if "config_hash" in meta:
        if meta["config_hash"] != config_hash():
            raise BundleMismatch(
                "bundle was generated for a different configuration (mode / "
                "PRNG / precision); use the same preset and overrides as the "
                "dealer"
            )


def _check_bundle_id(bundle):
    """Verify all parties consume bundles with the same `bundle_id`."""
    meta = bundle.meta or {}
    bid = meta.get("bundle_id")
    c = comm.get()
    ws = c.get_world_size()
    if ws < 2:
        return
    rank = c.get_rank()

    def exchange():
        for dst in range(ws):
            if dst != rank:
                c.send_obj(bid, dst)
        return [bid if src == rank else c.recv_obj(src) for src in range(ws)]

    ids = _quiet(exchange)
    if bid is None or any(i != bid for i in ids):
        raise BundleMismatch(
            f"parties replay different (or unidentified) bundles {ids}: "
            "pairing bundles of different inferences reuses correlated "
            "randomness and leaks the inputs"
        )


def ledger_dir():
    """Return directory of the persistent consumed-bundle ledger."""
    return os.environ.get("PRIX_BUNDLE_LEDGER") or os.path.join(
        os.path.expanduser("~"), ".cache", "prix", "consumed_bundles"
    )


def _ledger_consume(bundle):
    """Atomically mark this party's copy of a bundle as consumed."""
    meta = bundle.meta or {}
    bid = meta.get("bundle_id")
    if not bid:
        raise BundleMismatch(
            "bundle has no bundle_id; regenerate it with prix.dealer.generate"
        )
    if not all(ch in "0123456789abcdef" for ch in str(bid)):
        raise BundleMismatch(f"malformed bundle_id {bid!r}")
    d = ledger_dir()
    os.makedirs(d, mode=0o700, exist_ok=True)
    path = os.path.join(
        d, f"{bid}.r{int(meta.get('rank', comm.get().get_rank()))}"
    )
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise BundleMismatch(
            f"bundle {bid} was already consumed (ledger entry {path}); "
            "correlated randomness must never be reused"
        ) from None
    with os.fdopen(fd, "w") as f:
        f.write(f"{time.time():.3f}\n")


def masked_to_linear(sig, payload):
    """Convert `([a], [a.view(b)])` from dealer to `([a], [a.view(W)])`."""
    _, args, kw = sig
    kw = dict(kw)
    wid, chain = kw["_wview"]

    def _get_delta(w_id):
        ent = _weight_registry().get(w_id)
        if ent is None or ent["delta"] is None:
            raise BundleMismatch(
                f"static weight {w_id!r} has no opened mask: call "
                "prix.dealer.bind_setup(setup) after make_private on the model"
            )
        if ent["base"].share is not ent["share"]:
            raise BundleMismatch(
                f"static weight {w_id!r} changed after its mask was opened"
            )
        return ent["delta"]

    delta_view = resolve_wview(wid, chain, _get_delta)
    a, c = payload
    op = args[2] if len(args) > 2 else kw.get("op", "matmul")
    c = copy.copy(c)
    c.share = c.share + _eval_ring_op(op, a.share, delta_view)
    return a, c


# ----------------------------------------------------------------------------
# Serialization (no pickle)
# ----------------------------------------------------------------------------


def trace_of(bundle):
    """Return the public request sequence of a bundle (signatures only)."""
    return [sig for sig, _, _ in bundle.items]


def _is_bit_array(arr):
    """Return True if `arr` is an int64/uint64 0/1 array worth bit-packing."""
    if arr.dtype not in (np.int64, np.uint64) or arr.size < 8:
        return False
    return bool(np.all((arr == 0) | (arr == 1)))


def _enc(v, arrays, compress=False):
    """Build a JSON-friendly skeleton of a signature or payload."""
    from prix.array import Array

    if isinstance(v, Array):
        share = v.share.data if isinstance(v.share, _StagedArray) else v.share
        arr = np.asarray(share)
        if compress and _is_bit_array(arr):
            arrays.append(np.packbits(arr.astype(np.uint8).reshape(-1)))
            return {
                "A": len(arrays) - 1,
                "pt": str(v.ptype.value),
                "p": int(v.precision),
                "bits": list(arr.shape),
            }
        arrays.append(arr)
        return {
            "A": len(arrays) - 1,
            "pt": str(v.ptype.value),
            "p": int(v.precision),
        }
    if isinstance(v, _StagedArray):
        v = v.data
    if (
        hasattr(v, "shape")
        and hasattr(v, "dtype")
        and not isinstance(v, (np.generic,))
    ):
        arr = np.asarray(v)
        if compress and _is_bit_array(arr):
            arrays.append(np.packbits(arr.astype(np.uint8).reshape(-1)))
            return {
                "a": len(arrays) - 1,
                "bits": list(arr.shape),
                "dt": str(arr.dtype),
            }
        arrays.append(arr)
        return {"a": len(arrays) - 1}
    if isinstance(v, tuple):
        return {"t": [_enc(e, arrays, compress=compress) for e in v]}
    if isinstance(v, list):
        return {"l": [_enc(e, arrays, compress=compress) for e in v]}
    if isinstance(v, (bool, np.bool_)):
        return {"b": bool(v)}
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if hasattr(v, "platform") or "Device" in type(v).__name__:
        return str(v)
    if v is None or isinstance(v, (int, float, str)):
        return v
    raise TypeError(f"cannot serialize {type(v).__name__} in a Bundle")


def _dec(v, arrays, device=None, stage=False, ram_budget=None):
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype
    from prix.encoder import DATATYPE
    from prix.encoder import to_jax

    if isinstance(v, dict):
        if "A" in v:
            res = Array(
                src=SENTINEL,
                precision=v["p"],
                device=device,
                ptype=Ptype(v["pt"]),
            )
            raw = arrays[v["A"]]
            if "bits" in v:
                shape = tuple(v["bits"])
                cnt = int(np.prod(shape)) if shape else 1
                raw = (
                    np.unpackbits(raw, count=cnt)
                    .reshape(shape)
                    .astype(np.int64)
                )
            if stage and device is None:
                arr = np.asarray(raw, dtype=DATATYPE)
                spill = (
                    ram_budget is not None
                    and arr.nbytes >= _SPILL_MIN_BYTES
                    and arr.nbytes > ram_budget[0]
                )
                res.share = _StagedArray(arr, spill=spill)
                if ram_budget is not None and res.share._file is None:
                    ram_budget[0] = max(0, ram_budget[0] - res.share.nbytes)
            else:
                res.share = to_jax(raw, device=device)
            return res
        if "a" in v:
            a = arrays[v["a"]]
            if "bits" in v:
                shape = tuple(v["bits"])
                cnt = int(np.prod(shape)) if shape else 1
                dt = np.dtype(v.get("dt", "int64"))
                a = np.unpackbits(a, count=cnt).reshape(shape).astype(dt)
            if stage and device is None:
                spill = (
                    ram_budget is not None
                    and a.nbytes >= _SPILL_MIN_BYTES
                    and a.nbytes > ram_budget[0]
                )
                staged = _StagedArray(a, spill=spill)
                if ram_budget is not None and staged._file is None:
                    ram_budget[0] = max(0, ram_budget[0] - staged.nbytes)
                return staged
            return to_jax(
                a, device=device, dtype=a.dtype
            )  # keep uint64 FSS seeds
        if "t" in v:
            return tuple(
                _dec(e, arrays, device, stage=stage, ram_budget=ram_budget)
                for e in v["t"]
            )
        if "l" in v:
            return [
                _dec(e, arrays, device, stage=stage, ram_budget=ram_budget)
                for e in v["l"]
            ]
        if "b" in v:
            return bool(v["b"])
    return v


def dumps(bundle, meta=None, compress=False):
    """Serialize a bundle to `.npz` bytes without pickle.

    When `compress=True`, 0/1 bit shares are bit-packed (64x reduction over
    int64) and the `.npz` archive uses DEFLATE compression. `loads()` reads both
    compressed and uncompressed bundles transparently.
    """
    arrays = []
    items = [
        [
            _enc(sig, arrays, compress=False),
            fp if isinstance(fp, (str, type(None))) else int(fp),
            _enc(payload, arrays, compress=compress),
        ]
        for sig, fp, payload in bundle.items
    ]
    manifest = dict(meta or getattr(bundle, "meta", None) or {})
    manifest.update(
        version=FORMAT_VERSION, n_requests=bundle.n_requests, items=items
    )
    buf = io.BytesIO()
    save_fn = np.savez_compressed if compress else np.savez
    save_fn(
        buf,
        __manifest__=np.frombuffer(
            json.dumps(manifest).encode(), dtype=np.uint8
        ),
        **{f"a{i}": a for i, a in enumerate(arrays)},
    )
    return buf.getvalue()


def loads(data, device=None):
    """Inverse of `dumps`."""
    with np.load(io.BytesIO(bytes(data)), allow_pickle=False) as z:
        manifest = json.loads(z["__manifest__"].tobytes().decode())
        if manifest.get("version") != FORMAT_VERSION:
            ver = manifest.get("version")
            raise ValueError(f"unsupported bundle version {ver!r}")
        n = sum(1 for k in z.files if k != "__manifest__")
        arrays = [z[f"a{i}"] for i in range(n)]
    stage = _host_stage_only() and device is None
    ram_budget = [_bundle_ram_limit_bytes()] if stage else None
    bundle = Bundle()
    for sig, fp, payload in manifest.pop("items"):
        bundle.items.append(
            (
                _dec(sig, arrays),
                fp,
                _dec(
                    payload,
                    arrays,
                    device,
                    stage=stage,
                    ram_budget=ram_budget,
                ),
            )
        )
    bundle.n_requests = manifest.pop("n_requests")
    bundle.nbytes = sum(_nbytes(p[1]) for _, _, p in bundle.items)
    bundle.meta = manifest
    bundle._persisted = True  # replay records it in the consumed-bundle ledger
    return bundle


def save(bundle, path, meta=None, compress=False):
    """Write serialized `bundle` to `path`."""
    with open(path, "wb") as f:
        f.write(dumps(bundle, meta, compress=compress))


def load(path, device=None):
    """Read a serialized `Bundle` from `path`."""
    with open(path, "rb") as f:
        return loads(f.read(), device=device)


# ----------------------------------------------------------------------------
# Trace & Offline Generation
# ----------------------------------------------------------------------------


def _trace_party(step):
    pre = _record(
        step, (), {}, store=False
    )  # signatures only: nothing is stored
    weights = {
        wid: tuple(ent["base"].share.shape)
        for wid, ent in _weight_registry().items()
    }
    mine = Trace(
        trace_of(pre),
        weights,
        comm.get().get_world_size(),
        config_hash(),
    ).to_json()
    if comm.get().broadcast_obj(mine, 0) != mine:
        raise RuntimeError(
            "parties produced different traces; the program is not "
            "data-oblivious"
        )
    return mine


def trace(step, world_size=2, mode=None, **run_kwargs):
    """Run `step()` once in a local session and return its `Trace`.

    `step` builds and secret-shares the model and runs one inference on dummy
    inputs, e.g. `lambda: model_fn().make_private()(x_dummy).reconstruct()`.
    The tracing session uses the simulated dealer (whose request sequence the
    offline dealer replays), which offers no privacy: never trace on real
    inputs.
    """
    import prix

    saved = copy.deepcopy(object.__getattribute__(cfg, "config"))
    try:
        cfg_file = run_kwargs.pop("cfg_file", None)
        if mode is not None or cfg_file is not None:
            cfg.load_config(mode if mode is not None else cfg_file)
        cfg.mpc.dealer = "simulated"
        cfg.mpc.simulated_dealer = True  # public dummy inputs only (see above)
        return Trace.from_json(
            prix.run(_trace_party, step, world_size=world_size, **run_kwargs)
        )
    finally:
        cfg.set_config(saved)


class _VirtualComm:
    """Stand-in communicator while the dealer plays party `rank`."""

    def __init__(self, rank, world_size, scatter_log):
        self._rank, self._ws = rank, world_size
        self._scatter_log, self._n_scatter = scatter_log, 0

    def scatter(self, values, src):
        # Party src deals one value per party (N > 2 wrap masks): the dealer
        # plays the ranks in order, so src's values are logged when src runs
        # and served to the others afterwards.
        if self._rank == src:
            self._scatter_log.append(list(values))
            out = values[src]
        else:
            if self._n_scatter >= len(self._scatter_log):
                raise RuntimeError(
                    "dealer scatter: the source party has not been played yet"
                )
            out = self._scatter_log[self._n_scatter][self._rank]
        self._n_scatter += 1
        return out

    def get_rank(self):
        return self._rank

    def get_world_size(self):
        return self._ws

    def is_verbose(self):
        return False

    def set_verbosity(self, v):
        pass

    def __getattr__(self, name):
        raise RuntimeError(
            f"dealer generation tried to communicate ({name}); this request "
            "type is not supported by the offline dealer"
        )


@contextlib.contextmanager
def _as_party(rank, world_size, seeds, scatter_log):
    import prix
    from prix.random import PRNGGenerator

    fake = _VirtualComm(rank, world_size, scatter_log)
    old_get, old_init = comm.get, comm.is_initialized
    old_gens = dict(prix.generators)
    comm.get, comm.is_initialized = (lambda: fake), (lambda: True)
    prix.generators.clear()
    prix.generators.update(
        prev=PRNGGenerator(seed=seeds["pair"][(rank - 1) % world_size]),
        next=PRNGGenerator(seed=seeds["pair"][rank]),
        local=PRNGGenerator(seed=seeds["local"][rank]),
        **{"global": PRNGGenerator(seed=seeds["global"])},
    )
    try:
        yield
    finally:
        comm.get, comm.is_initialized = old_get, old_init
        prix.generators.clear()
        prix.generators.update(old_gens)


def _rebuild(v):
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype

    if (
        isinstance(v, tuple)
        and len(v) == 5
        and v[0] == "Array"
        and isinstance(v[1], tuple)
    ):
        res = Array(src=SENTINEL, precision=v[4], ptype=Ptype(v[3]))
        res.share = jnp.zeros(v[1], dtype=v[2])
        return res
    if (
        isinstance(v, tuple)
        and len(v) == 3
        and v[0] == "array"
        and isinstance(v[1], tuple)
    ):
        return jnp.zeros(v[1], dtype=v[2])
    if isinstance(v, tuple):
        return tuple(_rebuild(e) for e in v)
    return v


def _gen_items(dealer, tr, rank, masks):
    pre = Bundle()
    for sig in tr.items:
        name, args, kw = sig
        args = list(_rebuild(args))
        kw = {k: _rebuild(v) for k, v in kw}
        if name == "generate_linear_triple":
            wid, chain = kw["_wview"]
            w = resolve_wview(wid, chain, lambda w_id: masks[w_id])
            # The masks play the weight; `_w_src` (default 0) plays its holder.
            holder = int(dict(kw).get("_w_src", 0) or 0)
            out = dealer.generate_linear_triple(
                *args, _w_plain=w if rank == holder else None, **kw
            )
            item = ("masked", _snapshot(out))
            fp = "masked"
        else:
            out = getattr(dealer, name)(*args, **kw)
            if name in FUSED_RANDOMNESS_METHODS:
                item = ("fused", _fused_store(name, tuple(args), kw, out))
            else:
                item = ("plain", _snapshot(out))
            fp = None
        got = _signature(name, tuple(args), kw)
        if got != sig:
            raise RuntimeError(
                f"dealer rebuilt {_describe(got)} for trace item "
                f"{_describe(sig)}"
            )
        pre.items.append((sig, fp, item))
        pre.nbytes += _nbytes(item[1])
        pre.n_requests += 1
    return pre


def generate(tr, n=1):
    """Generate `(setup, bundles)` for `tr`.

    `setup[r]` holds party r's shares of the weight masks (once per model),
    and `bundles[i][r]` holds party r's correlated randomness for inference i.
    """
    from prix.communicator.communicator import _block_until_ready
    from prix.random import SEED_BITS
    from prix.random import PRNGGenerator
    from prix.random import fresh_seed
    from prix.random import generate_random_ring_element
    from prix.random import sync_prng_mode

    if isinstance(tr, str):
        tr = Trace.from_json(tr)
    if tr.config_hash != config_hash():
        raise ValueError(
            "the trace was made with a different configuration than the "
            "dealer's"
        )
    prng_eff, fss_eff = check_prg_security()
    sync_prng_mode()
    ws = tr.world_size
    # 128-bit seeds from OS entropy that never leave the dealer.
    seeds = dict(
        pair=[fresh_seed() for _ in range(ws)],
        local=[fresh_seed() for _ in range(ws)],
        **{"global": fresh_seed()},
    )
    gmask = PRNGGenerator(seed=fresh_seed())
    masks = {
        wid: generate_random_ring_element(tuple(shape), generator=gmask)
        for wid, shape in tr.weights.items()
    }
    meta = dict(
        world_size=ws,
        config_hash=tr.config_hash,
        prng=prng_eff,
        fss_prg=fss_eff,
        seed_bits=SEED_BITS,
    )
    setup_id = secrets.token_hex(16)
    bundle_ids = [
        secrets.token_hex(16) for _ in range(n)
    ]  # one per inference, shared by all parties
    setup, bundles = [], [[None] * ws for _ in range(n)]

    t0 = time.perf_counter()
    # Per inference, summed over parties (the first includes compilation).
    gen_times = [0.0] * n
    scatter_log = []
    for r in range(ws):
        with _as_party(r, ws, seeds, scatter_log):
            sim = SimulatedDealer()
            s = Bundle()
            for wid, shape in tr.weights.items():
                (b,) = _share_batch(
                    [masks[wid] if r == 0 else None],
                    (tuple(shape),),
                    ("arithmetic",),
                )
                s.items.append(
                    (("weight_mask", wid, tuple(shape)), None, ("plain", b))
                )
                s.nbytes += _nbytes(b)
            s.n_requests = len(s.items)
            s.meta = dict(meta, rank=r, kind="setup", bundle_id=setup_id)
            setup.append(s)
            for i in range(n):
                reset_preproc_stats()
                ti = time.perf_counter()
                pre = _gen_items(sim, tr, r, masks)
                _block_until_ready([p for _, _, (_, p) in pre.items])
                gen_times[i] += time.perf_counter() - ti
                ks = get_preproc_stats()
                pre.meta = dict(
                    meta,
                    rank=r,
                    kind="inference",
                    index=i,
                    bundle_id=bundle_ids[i],
                    key_bytes_1p=ks["bytes"],
                    key_bytes_1p_l128=ks["bytes_l128"],
                )
                bundles[i][r] = pre
    elapsed = time.perf_counter() - t0
    for b in bundles:
        for pre in b:
            pre.offline_ms = 1e3 * elapsed / max(n, 1)
            pre.meta["gen_s"] = gen_times[pre.meta["index"]]
    return setup, bundles


def write_bundles(setup, bundles, out_dir, compress=False):
    """Write `setup_party{r}.prixpre` and `party{r}_{i:05d}.prixpre` files."""
    os.makedirs(out_dir, exist_ok=True)
    for r, s in enumerate(setup):
        save(
            s,
            os.path.join(out_dir, f"setup_party{r}.prixpre"),
            s.meta,
            compress=compress,
        )
    for i, b in enumerate(bundles):
        for r, pre in enumerate(b):
            save(
                pre,
                os.path.join(out_dir, f"party{r}_{i:05d}.prixpre"),
                pre.meta,
                compress=compress,
            )


def generate_to_dir(tr, out_dir, n=1, compress=False):
    """Generate setup and `n` inference bundles directly to `out_dir`.

    Unlike `generate()` + `write_bundles()`, this writes each bundle to disk as
    soon as it is generated and discards it from memory, keeping peak RAM usage
    at O(1) in `n`. Returns a summary dictionary.
    """
    from prix.communicator.communicator import _block_until_ready
    from prix.random import SEED_BITS
    from prix.random import PRNGGenerator
    from prix.random import fresh_seed
    from prix.random import generate_random_ring_element
    from prix.random import sync_prng_mode

    if isinstance(tr, str):
        tr = Trace.from_json(tr)
    if tr.config_hash != config_hash():
        raise ValueError(
            "the trace was made with a different configuration than the "
            "dealer's"
        )
    prng_eff, fss_eff = check_prg_security()
    sync_prng_mode()
    os.makedirs(out_dir, exist_ok=True)
    ws = tr.world_size
    seeds = dict(
        pair=[fresh_seed() for _ in range(ws)],
        local=[fresh_seed() for _ in range(ws)],
        **{"global": fresh_seed()},
    )
    gmask = PRNGGenerator(seed=fresh_seed())
    masks = {
        wid: generate_random_ring_element(tuple(shape), generator=gmask)
        for wid, shape in tr.weights.items()
    }
    meta = dict(
        world_size=ws,
        config_hash=tr.config_hash,
        prng=prng_eff,
        fss_prg=fss_eff,
        seed_bits=SEED_BITS,
    )
    setup_id = secrets.token_hex(16)
    bundle_ids = [secrets.token_hex(16) for _ in range(n)]
    t0 = time.perf_counter()
    scatter_log = []
    for r in range(ws):
        with _as_party(r, ws, seeds, scatter_log):
            sim = SimulatedDealer()
            s = Bundle()
            for wid, shape in tr.weights.items():
                (b,) = _share_batch(
                    [masks[wid] if r == 0 else None],
                    (tuple(shape),),
                    ("arithmetic",),
                )
                s.items.append(
                    (("weight_mask", wid, tuple(shape)), None, ("plain", b))
                )
                s.nbytes += _nbytes(b)
            s.n_requests = len(s.items)
            s.meta = dict(meta, rank=r, kind="setup", bundle_id=setup_id)
            save(
                s,
                os.path.join(out_dir, f"setup_party{r}.prixpre"),
                s.meta,
                compress=compress,
            )
            del s
            for i in range(n):
                reset_preproc_stats()
                ti = time.perf_counter()
                pre = _gen_items(sim, tr, r, masks)
                _block_until_ready([p for _, _, (_, p) in pre.items])
                dt = time.perf_counter() - ti
                ks = get_preproc_stats()
                pre.offline_ms = 1e3 * dt
                pre.meta = dict(
                    meta,
                    rank=r,
                    kind="inference",
                    index=i,
                    bundle_id=bundle_ids[i],
                    key_bytes_1p=ks["bytes"],
                    key_bytes_1p_l128=ks["bytes_l128"],
                    gen_s=dt,
                )
                save(
                    pre,
                    os.path.join(out_dir, f"party{r}_{i:05d}.prixpre"),
                    pre.meta,
                    compress=compress,
                )
                del pre
    elapsed = time.perf_counter() - t0
    return dict(
        out_dir=out_dir,
        world_size=ws,
        n=int(n),
        setup_id=setup_id,
        bundle_ids=bundle_ids,
        elapsed_s=elapsed,
    )


def iter_bundles(
    out_dir,
    rank=None,
    n=None,
    device=None,
    prepare_bundles=True,
    bind=True,
    prefetch=False,
):
    """Lazily yield prepared inference bundles from `out_dir` in O(1) memory.

    Args:
        out_dir: Directory written by `write_bundles` or `generate_to_dir`.
        rank: Party rank (defaults to `prix.comm.get().get_rank()`).
        n: Number of inference bundles to yield (defaults to all `party{r}_*`
            files in `out_dir`, sorted by index).
        device: Optional target JAX device for loaded arrays.
        prepare_bundles: If True (default), call `prepare(bundle)` before
            yielding.
        bind: If True (default), load `setup_party{r}.prixpre` and call
            `bind_setup(setup)` before yielding the first inference bundle.
        prefetch: If True, load and decompress the next bundle file in a
            background thread while the caller replays the current bundle.
    """
    if rank is None:
        rank = comm.get().get_rank()
    rank = int(rank)
    if bind:
        setup_path = os.path.join(out_dir, f"setup_party{rank}.prixpre")
        setup = load(setup_path, device=device)
        bind_setup(setup)
        del setup

    if n is not None:
        paths = [
            os.path.join(out_dir, f"party{rank}_{i:05d}.prixpre")
            for i in range(int(n))
        ]
    else:
        paths = sorted(
            glob.glob(os.path.join(out_dir, f"party{rank}_*.prixpre"))
        )

    if not paths:
        return

    if not prefetch or len(paths) == 1:
        for p in paths:
            pre = load(p, device=device)
            if prepare_bundles:
                prepare(pre)
            yield pre
        return

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load, paths[0], device=device)
        for next_path in paths[1:]:
            pre = fut.result()
            fut = pool.submit(load, next_path, device=device)
            if prepare_bundles:
                prepare(pre)
            yield pre
        pre = fut.result()
        if prepare_bundles:
            prepare(pre)
        yield pre


# ----------------------------------------------------------------------------
# Parties: setup binding and bundle preparation
# ----------------------------------------------------------------------------


def bind_setup(setup):
    """Open delta = W - b for every static weight in `setup` (collective)."""
    _check_meta(setup)
    _check_bundle_id(setup)  # every party must bind the same setup
    reg = _weight_registry()
    c = comm.get()
    for sig, _, (_, b) in setup.items:
        _, wid, shape = sig
        ent = reg.get(wid)
        if ent is None:
            raise BundleMismatch(
                f"setup has static weight {wid!r} but this session has no "
                "such weight (make_private the same model, in the same order, "
                "before bind_setup)"
            )
        if tuple(ent["base"].share.shape) != tuple(shape):
            raise BundleMismatch(
                f"static weight {wid!r}: shape {ent['base'].share.shape} "
                f"!= {shape}"
            )
        b = _unstage_device(b)
        ent["delta"] = c.all_reduce(ent["base"].share - b.share, op="sum")
        ent["share"] = ent["base"].share


def prepare(bundle):
    """Convert masked-weight items with the opened deltas locally."""
    host_only = _host_stage_only()
    ram_limit = _bundle_ram_limit_bytes()
    ram_held = 0
    items = []
    for sig, fp, (kind, payload) in bundle.items:
        if kind == "masked":
            kind, payload = (
                "plain",
                masked_to_linear(sig, _unstage_device(payload)),
            )
            if host_only:
                spill = ram_held + _nbytes(payload) > ram_limit
                payload = _stage_host(payload, spill=spill)
        if host_only:
            ram_held += _ram_nbytes(payload)
        items.append((sig, fp, (kind, payload)))
    bundle.items.clear()
    bundle.items.extend(items)
    return bundle

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline / online split of an MPC computation via record & replay.

Inside a party function (e.g. one passed to `prix.run`):

    import prix.preprocessing

    step = lambda: model(x).reconstruct()
    pre = prix.preprocessing.record(step)   # offline: runs `step` once
    with prix.preprocessing.replay(pre):    # online: served from `pre`
        y = step()

Every correlated-randomness request (Beaver triples, comparison and truncation
masks, one-hot LUT masks, trigonometric triples, FSS keys, ...) goes through one
of the provider methods in `prix.provider.RANDOMNESS_METHODS`. `record` stores
the output of each request in call order; `replay` serves the requests from the
store, so no randomness is generated online. The fused on-device kernels that
combine randomness with the first input-dependent step (`*_and_pre`) are
recorded from their unchanged output: only the input-independent part is stored,
and replay recomputes the cheap input-dependent step on device.

Replay is strict: the request at each position must have the same method and
signature as the recording (`PreprocessingMismatch` otherwise), material that
is left over at the end is an error, and a bundle can be replayed only once
(correlated randomness must never be reused). Triples for static plaintext
weights (`generate_linear_triple`) carry a fingerprint of the weights, checked
in replay.

The record run is a full dry run of `step` (PriX learns the request sequence by
running the program), so `Preprocessing.offline_ms` includes one online pass.
The record run consumes its OWN correlated randomness: every request is
generated twice, the first output feeds the record run and the second,
never-used output is stored. Otherwise the record run (on whatever inputs it
sees) and the replay would open values masked by the same randomness, and the
difference of the two transcripts would reveal the difference of the inputs.

Single use: a bundle can be replayed once (in memory), every party must replay
a bundle with the same `bundle_id` (checked with one message exchange before
the replay, not counted in the communication statistics), and bundles
deserialized with `loads` / `load` are recorded in a persistent consumed-bundle
ledger (`ledger_dir()`; `$PRIX_BUNDLE_LEDGER` or
~/.cache/prix/consumed_bundles), so a file cannot be replayed twice, even
across processes. Bundles stay in the memory of the device that produced them
and in this party's process. Input-sharing masks (`prix.array(..., src=...)`),
randomness that is part of the online protocol itself (e.g. `prix.rand` for
argmax tie-breaking), Fission evaluator round trips and the Fission permutation
remain online.
"""

import collections
import contextlib
import copy
import os
import secrets
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

from prix import provider as _prov

__all__ = [
    "Preprocessing",
    "PreprocessingMismatch",
    "record",
    "replay",
    "active",
]


class PreprocessingMismatch(RuntimeError):  # noqa: N818
    """Raised when a replayed program mismatches recorded randomness."""


class Preprocessing:
    """One party's recorded correlated randomness, in call order."""

    def __init__(self):
        self.items = collections.deque()  # (name, signature, payload)
        self.result = None
        self.nbytes = 0
        self.offline_ms = 0.0
        self.n_requests = 0
        self.replayed = False
        self.meta = (
            None  # bundles from prix.dealer: rank, world size, config hash, ...
        )

    def __len__(self):
        return len(self.items)

    def __repr__(self):
        replayed = ", replayed" if self.replayed else ""
        return (
            f"Preprocessing({self.n_requests} requests, "
            f"{self.nbytes / 1e6:.2f} MB, "
            f"offline {self.offline_ms:.1f} ms{replayed})"
        )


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
    """Copy containers and mutable wrappers of a provider output."""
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
    if hasattr(v, "nbytes") and hasattr(v, "shape"):
        return int(v.nbytes)
    if isinstance(v, (list, tuple)):
        return sum(_nbytes(e) for e in v)
    if isinstance(v, dict):
        return sum(_nbytes(e) for e in v.values())
    return 0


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
    """Input-independent payload of a fused `*_and_pre` output."""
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
        return (_prov.comm.get().get_rank() == 0, tuple(out[1:]))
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
# Interceptors
# ----------------------------------------------------------------------------


_STATE = (
    threading.local()
)  # per party (parties may be threads, see `prix.init_thread`)


def active():
    """The record or replay session active on this party, or None."""
    return getattr(_STATE, "active", None)


def _check_no_tuple_cache(provider):
    if object.__getattribute__(provider, "tracing") or len(
        object.__getattribute__(provider, "tuple_cache")
    ):
        raise RuntimeError(
            "prix.preprocessing cannot be combined with the tuple cache "
            "(trace / fill_cache / load_cache)"
        )


class _Recorder:
    def __init__(self, pre, store=True):
        self.pre = pre
        self.store = store

    def call(self, provider, name, call, *args, **kwargs):
        _check_no_tuple_cache(provider)
        sig = _signature(name, args, kwargs)
        out = call(*args, **kwargs)  # consumed by the live record run
        if (
            not self.store
        ):  # trace only (prix.dealer.trace): signatures, no material
            self.pre.items.append((sig, None, ("plain", None)))
            self.pre.n_requests += 1
            return out
        # Store FRESH material that the record run never opens anything with.
        # All parties make the same request sequence, so generators stay in
        # lockstep.
        fresh = call(*args, **kwargs)
        if name in _prov.FUSED_RANDOMNESS_METHODS:
            payload = ("fused", _fused_store(name, args, kwargs, fresh))
            # Warm up replay pre-step kernel during record so replay is warm.
            _fused_replay(name, args, kwargs, payload[1])
        else:
            payload = ("plain", _snapshot(fresh))
        fp = None
        w = kwargs.get("_w_plain")
        if w is not None:
            fp = _weight_fingerprint(w)
        self.pre.items.append((sig, fp, payload))
        self.pre.nbytes += _nbytes(payload[1])
        self.pre.n_requests += 1
        return out


class _Replayer:
    def __init__(self, pre):
        self.pre = pre
        self.position = 0

    def call(self, provider, name, call, *args, **kwargs):
        _check_no_tuple_cache(provider)
        sig = _signature(name, args, kwargs)
        self.position += 1
        if not self.pre.items:
            raise PreprocessingMismatch(
                f"call #{self.position} requested {_describe(sig)} but the "
                "recording is exhausted"
            )
        rec_sig, rec_fp, (kind, payload) = self.pre.items.popleft()
        if rec_sig != sig:
            raise PreprocessingMismatch(
                f"call #{self.position} requested {_describe(sig)} but the "
                f"recording has {_describe(rec_sig)} at this position"
            )
        w = kwargs.get("_w_plain")
        if (
            rec_fp == "masked"
        ):  # dealer bundle: the masked-weight check happened at setup
            pass
        elif (w is None) != (rec_fp is None) or (
            w is not None and int(_weight_fingerprint(w)) != int(rec_fp)
        ):
            raise PreprocessingMismatch(
                f"call #{self.position} {_describe(sig)}: model weights "
                "differ from the recording"
            )
        if kind == "fused":
            return _fused_replay(name, args, kwargs, payload)
        if (
            kind == "masked"
        ):  # not converted at load time (prix.dealer.prepare): convert now
            return masked_to_linear(sig, payload)
        return payload


@contextlib.contextmanager
def _session(icpt):
    if active() is not None:
        raise RuntimeError(
            "a prix.preprocessing record/replay session is already active"
        )
    _STATE.active = icpt
    _prov.push_interceptor(icpt)
    try:
        yield icpt
    finally:
        _prov.pop_interceptor(icpt)
        _STATE.active = None


def record(step, *args, **kwargs):
    """Run `step(*args, **kwargs)` once and record its randomness requests.

    Returns a `Preprocessing` bundle for this party (its `.result` is the
    record run's return value). The stored material is generated separately
    from (and never used by) the record run. Collective: call it on every
    party, like `step` itself.
    """
    return _record(step, args, kwargs, store=True)


def _record(step, args, kwargs, store=True):
    pre = Preprocessing()
    t0 = time.perf_counter()
    with _session(_Recorder(pre, store=store)):
        pre.result = step(*args, **kwargs)
    from prix.communicator.communicator import _block_until_ready

    _block_until_ready([p for _, _, (_, p) in pre.items if p is not None])
    if store:
        c = _prov.comm.get()
        bid = secrets.token_hex(16) if c.get_rank() == 0 else None
        if c.get_world_size() > 1:
            bid = _quiet(lambda: c.broadcast_obj(bid, 0))
        pre.meta = dict(
            bundle_id=bid,
            rank=c.get_rank(),
            world_size=c.get_world_size(),
            kind="recording",
        )
    pre.offline_ms = 1e3 * (time.perf_counter() - t0)
    return pre


def _quiet(fn):
    """Run a control-plane exchange without counting it in comm stats."""
    c = _prov.comm.get()
    old = c.is_verbose()
    c.set_verbosity(False)
    try:
        return fn()
    finally:
        c.set_verbosity(old)


@contextlib.contextmanager
def replay(pre):
    """Serve the enclosed program's randomness requests from `pre`."""
    if not isinstance(pre, Preprocessing):
        raise TypeError(
            "replay() expects a Preprocessing bundle returned by record()"
        )
    if pre.replayed:
        raise PreprocessingMismatch(
            "this Preprocessing bundle was already replayed (single use)"
        )
    _check_meta(pre)
    _check_bundle_id(pre)
    if getattr(pre, "_persisted", False):
        _ledger_consume(pre)
    pre.replayed = True
    icpt = _Replayer(pre)
    with _session(icpt):
        yield pre
    if pre.items:
        n = len(pre.items)
        nxt = _describe(pre.items[0][0])
        pre.items.clear()
        raise PreprocessingMismatch(
            f"{n} recorded items were not consumed (next: {nxt}); the "
            "replayed program is shorter than the recording"
        )


def _check_meta(pre):
    meta = pre.meta or {}
    if not meta:
        return
    c = _prov.comm.get()
    if "rank" in meta and int(meta["rank"]) != c.get_rank():
        raise PreprocessingMismatch(
            f"bundle is for party {meta['rank']}, "
            f"but this is party {c.get_rank()}"
        )
    if "world_size" in meta and int(meta["world_size"]) != c.get_world_size():
        raise PreprocessingMismatch(
            f"bundle is for {meta['world_size']} parties, "
            f"but this session has {c.get_world_size()}"
        )
    if "config_hash" in meta:
        from prix.dealer import config_hash

        if meta["config_hash"] != config_hash():
            raise PreprocessingMismatch(
                "bundle was generated for a different configuration (mode / "
                "PRNG / precision); use the same preset and overrides as the "
                "dealer"
            )


def _check_bundle_id(pre):
    """Verify all parties consume bundles with the same `bundle_id`."""
    meta = pre.meta or {}
    bid = meta.get("bundle_id")
    c = _prov.comm.get()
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
        raise PreprocessingMismatch(
            f"parties replay different (or unidentified) bundles {ids}: "
            "pairing bundles of different inferences reuses correlated "
            "randomness and leaks the inputs"
        )


def ledger_dir():
    """Directory of the persistent consumed-bundle ledger."""
    return os.environ.get("PRIX_BUNDLE_LEDGER") or os.path.join(
        os.path.expanduser("~"), ".cache", "prix", "consumed_bundles"
    )


def _ledger_consume(pre):
    """Atomically mark this party's copy of a bundle as consumed."""
    meta = pre.meta or {}
    bid = meta.get("bundle_id")
    if not bid:
        raise PreprocessingMismatch(
            "bundle has no bundle_id; regenerate it with prix.dealer.generate"
        )
    if not all(ch in "0123456789abcdef" for ch in str(bid)):
        raise PreprocessingMismatch(f"malformed bundle_id {bid!r}")
    d = ledger_dir()
    os.makedirs(d, mode=0o700, exist_ok=True)
    path = os.path.join(
        d, f"{bid}.r{int(meta.get('rank', _prov.comm.get().get_rank()))}"
    )
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise PreprocessingMismatch(
            f"bundle {bid} was already consumed (ledger entry {path}); "
            "correlated randomness must never be reused"
        ) from None
    with os.fdopen(fd, "w") as f:
        f.write(f"{time.time():.3f}\n")


def masked_to_linear(sig, payload):
    """Convert `([a], [a.view(b)])` from dealer to `([a], [a.view(W)])`."""
    from prix.provider import _eval_ring_op
    from prix.provider import _weight_registry
    from prix.provider import resolve_wview

    _, args, kw = sig
    kw = dict(kw)
    wid, chain = kw["_wview"]

    def _get_delta(w_id):
        ent = _weight_registry().get(w_id)
        if ent is None or ent["delta"] is None:
            raise PreprocessingMismatch(
                f"static weight {w_id!r} has no opened mask: call "
                "prix.dealer.bind_setup(setup) after make_private on the model"
            )
        if ent["base"].share is not ent["share"]:
            raise PreprocessingMismatch(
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
# Traces and files (prix.dealer)
# ----------------------------------------------------------------------------

FORMAT_VERSION = 1


def trace_of(pre):
    """Return the public request sequence of a recording (signatures only)."""
    return [sig for sig, _, _ in pre.items]


def _is_bit_array(arr):
    """Return True if `arr` is an int64/uint64 0/1 array worth bit-packing."""
    if arr.dtype not in (np.int64, np.uint64) or arr.size < 8:
        return False
    return bool(np.all((arr == 0) | (arr == 1)))


def _enc(v, arrays, compress=False):
    """Build a JSON-friendly skeleton of a signature or payload."""
    from prix.array import Array

    if isinstance(v, Array):
        arr = np.asarray(v.share)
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
    raise TypeError(
        f"cannot serialize {type(v).__name__} in a preprocessing bundle"
    )


def _dec(v, arrays, device=None):
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype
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
            res.share = to_jax(raw, device=device)
            return res
        if "a" in v:
            a = arrays[v["a"]]
            if "bits" in v:
                shape = tuple(v["bits"])
                cnt = int(np.prod(shape)) if shape else 1
                dt = np.dtype(v.get("dt", "int64"))
                a = np.unpackbits(a, count=cnt).reshape(shape).astype(dt)
            return to_jax(
                a, device=device, dtype=a.dtype
            )  # keep e.g. uint64 FSS seeds
        if "t" in v:
            return tuple(_dec(e, arrays, device) for e in v["t"])
        if "l" in v:
            return [_dec(e, arrays, device) for e in v["l"]]
        if "b" in v:
            return bool(v["b"])
    return v


def dumps(pre, meta=None, compress=False):
    """Serialize a bundle to `.npz` bytes without pickle.

    When `compress=True`, 0/1 bit shares are bit-packed (64x reduction over
    int64) and the `.npz` archive uses DEFLATE compression. `loads()` reads both
    compressed and uncompressed bundles transparently.
    """
    import io
    import json

    arrays = []
    items = [
        [
            _enc(sig, arrays, compress=False),
            fp if isinstance(fp, (str, type(None))) else int(fp),
            _enc(payload, arrays, compress=compress),
        ]
        for sig, fp, payload in pre.items
    ]
    manifest = dict(meta or getattr(pre, "meta", None) or {})
    manifest.update(
        version=FORMAT_VERSION, n_requests=pre.n_requests, items=items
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
    import io
    import json

    with np.load(io.BytesIO(bytes(data)), allow_pickle=False) as z:
        manifest = json.loads(z["__manifest__"].tobytes().decode())
        if manifest.get("version") != FORMAT_VERSION:
            ver = manifest.get("version")
            raise ValueError(
                f"unsupported preprocessing bundle version {ver!r}"
            )
        n = sum(1 for k in z.files if k != "__manifest__")
        arrays = [z[f"a{i}"] for i in range(n)]
    pre = Preprocessing()
    for sig, fp, payload in manifest.pop("items"):
        pre.items.append((_dec(sig, arrays), fp, _dec(payload, arrays, device)))
    pre.n_requests = manifest.pop("n_requests")
    pre.nbytes = sum(_nbytes(p[1]) for _, _, p in pre.items)
    pre.meta = manifest
    pre._persisted = True  # replay records it in the consumed-bundle ledger
    return pre


def save(pre, path, meta=None, compress=False):
    with open(path, "wb") as f:
        f.write(dumps(pre, meta, compress=compress))


def load(path, device=None):
    with open(path, "rb") as f:
        return loads(f.read(), device=device)

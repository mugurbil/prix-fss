#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bundle recording, replay interceptors, single-use ledger, and setup."""

import collections
import contextlib
import copy
import hashlib
import json
import os
import secrets
import time

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.dealer import staging as _staging
from prix.dealer.base import _PREPROC_STATS
from prix.dealer.base import FUSED_RANDOMNESS_METHODS
from prix.dealer.base import _weight_registry
from prix.dealer.base import pop_interceptor
from prix.dealer.base import push_interceptor
from prix.dealer.base import resolve_wview
from prix.dealer.staging import _bundle_ram_limit_bytes
from prix.dealer.staging import _host_stage_only
from prix.dealer.staging import _nbytes
from prix.dealer.staging import _ram_nbytes
from prix.dealer.staging import _restage_to_device
from prix.dealer.staging import _stage_host
from prix.ring import _eval_ring_op
from prix.runtime.tls import PartyLocal

FORMAT_VERSION = 1

_HASH_EXCLUDE = {
    ("communicator", "verbose"),
    ("mpc", "dealer"),
    ("mpc", "simulated_dealer"),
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
        # Time to produce this bundle's material: generation and staging of
        # the stored randomness (for `record`, not its live pass).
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

    conf = cfg.config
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

    def __init__(
        self,
        items,
        weights,
        world_size,
        cfg_hash,
        prng=None,
        fss_prg=None,
    ):
        """Construct a `Trace` from normalized signatures and weight shapes."""
        self.items = list(items)
        self.weights = dict(weights)  # weight id -> base shape
        self.world_size = int(world_size)
        self.config_hash = cfg_hash
        self.prng = prng
        self.fss_prg = fss_prg

    def __len__(self):
        return len(self.items)

    def to_json(self):
        """Serialize this trace to a JSON string."""
        from prix.dealer.codec import _enc

        payload = dict(
            version=FORMAT_VERSION,
            world_size=self.world_size,
            config_hash=self.config_hash,
            weights={k: list(v) for k, v in self.weights.items()},
            items=[_enc(sig, []) for sig in self.items],
        )
        if self.prng is not None:
            payload["prng"] = self.prng
        if self.fss_prg is not None:
            payload["fss_prg"] = self.fss_prg
        return json.dumps(payload)

    @staticmethod
    def from_json(text):
        """Deserialize a `Trace` from a JSON string."""
        from prix.dealer.codec import _dec

        d = json.loads(text)
        return Trace(
            [_dec(s, []) for s in d["items"]],
            {k: tuple(v) for k, v in d["weights"].items()},
            d["world_size"],
            d["config_hash"],
            prng=d.get("prng"),
            fss_prg=d.get("fss_prg"),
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


@jax.jit
def _mul_pre(x, y, a, b):
    return jnp.stack([x - a, y - b], axis=0)


@jax.jit
def _square_pre(x, r):
    return x - r


@jax.jit
def _prob_trunc_store(enc_c, x, k):
    return enc_c - jnp.left_shift(x, k)


@jax.jit
def _prob_trunc_pre(base, x, k):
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
    if name == "prob_trunc_rng_and_pre":
        x = args[0] if args else kwargs["x_share"]
        bitlen = int(
            args[1]
            if len(args) > 1
            else (kwargs["l_bits"] if "l_bits" in kwargs else kwargs["l"])
        )
        # enc_c = 2^(63-l) * (x [+ 2^(l-1)] + 2^l b + r''): linear in x, so
        # store enc_c - 2^(63-l) x.
        base = _prob_trunc_store(out[0], x, jnp.int64(64 - bitlen - 1))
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
    if name == "prob_trunc_rng_and_pre":
        x = args[0] if args else kwargs["x_share"]
        bitlen = int(
            args[1]
            if len(args) > 1
            else (kwargs["l_bits"] if "l_bits" in kwargs else kwargs["l"])
        )
        base, r_sh, b_sh = payload
        return _prob_trunc_pre(base, x, jnp.int64(64 - bitlen - 1)), r_sh, b_sh
    if name == "generate_ltz_rng_and_pre":
        x = args[0] if args else kwargs["x_share"]
        is_rank0, rest = payload
        return (_ltz_pre(x, rest[0], rest[1], is_rank0), *rest)
    raise AssertionError(name)


# ----------------------------------------------------------------------------
# Interceptors: record and replay
# ----------------------------------------------------------------------------

_STATE = PartyLocal()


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
        from prix.communicator.communicator import _block_until_ready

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
        # `offline_ms` times only the stored material (generation and staging),
        # not `out` or the live pass that consumes it.
        _block_until_ready(out)
        t0 = time.perf_counter()
        saved_stats = dict(_PREPROC_STATS)
        try:
            fresh = call(*args, **kwargs)
        finally:
            _PREPROC_STATS.clear()
            _PREPROC_STATS.update(saved_stats)
        if name in FUSED_RANDOMNESS_METHODS:
            raw = _fused_store(name, args, kwargs, fresh)
            del fresh
            _block_until_ready(raw)
            gen_s = time.perf_counter() - t0
            # Warm up replay pre-step kernel during record so replay is warm
            # (a compile warm-up, not generation: untimed).
            _fused_replay(name, args, kwargs, raw)
            t0 = time.perf_counter()
            spill = self._ram_bytes + _nbytes(raw) > self._ram_limit
            payload = ("fused", _stage_host(raw, spill=spill))
            del raw
        else:
            gen_s = 0.0
            spill = self._ram_bytes + _nbytes(fresh) > self._ram_limit
            payload = ("plain", _stage_host(fresh, spill=spill))
            del fresh
        _block_until_ready(payload[1])
        self.pre.offline_ms += 1e3 * (gen_s + time.perf_counter() - t0)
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
        if rec_fp in ("masked", "masked_f2"):
            # Dealer bundle: the masked-weight check happened at setup.
            pass
        elif (w is None) != (rec_fp is None) or (
            w is not None and int(_weight_fingerprint(w)) != int(rec_fp)
        ):
            raise BundleMismatch(
                f"call #{self.position} {_describe(sig)}: model weights "
                "differ from the bundle"
            )
        payload = _staging._unstage_device(payload)
        if kind == "fused":
            return _fused_replay(name, args, kwargs, payload)
        if kind == "masked":
            # Not converted at load time (`prepare`): convert now.
            return masked_to_linear(sig, payload)
        if kind == "masked_f2":
            return masked_f2_to_embed(sig, payload)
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
    used by) the record run. `.offline_ms` is the time spent generating and
    staging that stored material only: the record run's live pass and the
    randomness it consumes are excluded, so `offline_ms` plus the replay time
    is one whole run. Collective: call on every party, like `step`.
    """
    return _record(step, args, kwargs, store=True)


def _record(step, args, kwargs, store=True):
    pre = Bundle()
    with _session(_Recorder(pre, store=store)):
        pre.result = step(*args, **kwargs)
    from prix.communicator.communicator import _block_until_ready

    t0 = time.perf_counter()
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
            config_hash=config_hash(),
            kind="recording",
        )
    _block_until_ready([p for _, _, (_, p) in pre.items if p is not None])
    if store:
        pre.offline_ms += 1e3 * (time.perf_counter() - t0)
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
    _check_meta(bundle, disallow_kind="setup")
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


def _check_meta(bundle, expected_kind=None, disallow_kind=None):
    meta = bundle.meta or {}
    persisted = bool(getattr(bundle, "_persisted", False))
    if persisted:
        required = ("rank", "world_size", "config_hash", "bundle_id", "kind")
        missing = [k for k in required if k not in meta or meta[k] is None]
        if missing:
            raise BundleMismatch(
                f"persisted bundle is missing required metadata key(s): "
                f"{missing}"
            )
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
    if expected_kind is not None and meta.get("kind") != expected_kind:
        raise BundleMismatch(
            f"expected bundle kind {expected_kind!r}, got {meta.get('kind')!r}"
        )
    if disallow_kind is not None and meta.get("kind") == disallow_kind:
        raise BundleMismatch(
            f"cannot pass a {disallow_kind!r} bundle here; use bind_setup()"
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
    """Convert masked-weight tuple `([a], ..., [c(b)])` to `c(W)`."""
    name, args, kw = sig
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
    if name == "generate_square_and_linear_mul":
        r, r2, c = payload
        c = copy.copy(c)
        c.share = c.share + r.share * delta_view
        return r, r2, c
    a, c = payload
    op = args[2] if len(args) > 2 else kw.get("op", "matmul")
    extra_args = args[3:] if len(args) > 3 else ()
    op_kw = {
        k: v
        for k, v in kw.items()
        if k in ("stride", "padding", "dilation", "groups")
    }
    c = copy.copy(c)
    c.share = c.share + _eval_ring_op(
        op, a.share, delta_view, *extra_args, **op_kw
    )
    return a, c


def masked_f2_to_embed(sig, payload):
    """Fold ``a_bits ^T xor_delta`` into ``c_xor_rbit`` for replay."""
    from prix.step.embedding import f2_xor_dot

    _, args, kw = sig
    kw = dict(kw)
    wid, chain = kw["_wview"]
    vocab_size = int(args[1] if len(args) > 1 else kw["vocab_size"])
    k_bits = int(args[3] if len(args) > 3 else kw["k_bits"])

    def _get_xor_delta(w_id):
        ent = _weight_registry().get(w_id)
        if ent is None or ent["xor_delta"].get(k_bits) is None:
            raise BundleMismatch(
                f"static weight {w_id!r} has no opened XOR mask for "
                f"k={k_bits}: call prix.dealer.bind_setup(setup) after "
                "make_private on the model"
            )
        if ent["base"].share is not ent["xor_share"]:
            raise BundleMismatch(
                f"static weight {w_id!r} changed after its XOR mask was opened"
            )
        return ent["xor_delta"][k_bits]

    xor_delta = resolve_wview(wid, chain, _get_xor_delta)
    r, oh_r, a_bits, c_xor_rbit, b2a_packed, r_lift, r_lift_msb = payload
    c_xor_rbit = c_xor_rbit ^ f2_xor_dot(a_bits, xor_delta, vocab_size, k_bits)
    return r, oh_r, a_bits, c_xor_rbit, b2a_packed, r_lift, r_lift_msb


# ----------------------------------------------------------------------------
# Serialization (no pickle)
# ----------------------------------------------------------------------------


def trace_of(bundle):
    """Return the public request sequence of a bundle (signatures only)."""
    return [sig for sig, _, _ in bundle.items]


def bind_setup(setup):
    """Open delta = W - b for every static weight in `setup` (collective)."""
    if not isinstance(setup, Bundle):
        raise TypeError("bind_setup() expects a setup Bundle")
    if setup.replayed:
        raise BundleMismatch("this setup Bundle was already bound (single use)")
    _check_meta(setup, expected_kind="setup")
    _check_bundle_id(setup)  # every party must bind the same setup
    if getattr(setup, "_persisted", False):
        _ledger_consume(setup)
    setup.replayed = True
    reg = _weight_registry()
    c = comm.get()
    for sig, _, (_, b) in setup.items:
        kind = sig[0]
        if kind == "weight_mask":
            _, wid, shape = sig
            ent = reg.get(wid)
            if ent is None:
                raise BundleMismatch(
                    f"setup has static weight {wid!r} but this session has "
                    "no such weight (make_private the same model, in the "
                    "same order, before bind_setup)"
                )
            if tuple(ent["base"].share.shape) != tuple(shape):
                raise BundleMismatch(
                    f"static weight {wid!r}: shape {ent['base'].share.shape} "
                    f"!= {shape}"
                )
            b = _staging._unstage_device(b)
            ent["delta"] = c.all_reduce(ent["base"].share - b.share, op="sum")
            ent["share"] = ent["base"].share
        elif kind == "weight_xor_mask":
            from prix.communicator.bits import reveal_packed_row_bits
            from prix.step.embedding import encode_embed_kbits

            _, wid, shape, k_bits = sig
            k_i = int(k_bits)
            ent = reg.get(wid)
            if ent is None:
                raise BundleMismatch(
                    f"setup has static weight {wid!r} but this session has "
                    "no such weight (make_private the same model, in the "
                    "same order, before bind_setup)"
                )
            if tuple(ent["base"].share.shape) != tuple(shape):
                raise BundleMismatch(
                    f"static weight {wid!r}: shape {ent['base'].share.shape} "
                    f"!= {shape}"
                )
            from prix.distributed.sharding import replicated_device
            from prix.runtime.device import to_jax

            out_dt = jnp.uint32 if k_i <= 32 else jnp.uint64
            rep_dev = replicated_device(getattr(ent["base"], "device", None))
            b_xor = to_jax(
                _staging._unstage_device(b), device=rep_dev, dtype=out_dt
            )
            w_src = int(getattr(ent["base"], "_w_src", 0) or 0)
            if c.get_rank() == w_src:
                e_bits = to_jax(
                    encode_embed_kbits(ent["base"]._plain_encoded, k_i),
                    device=rep_dev,
                    dtype=out_dt,
                )
                msg = e_bits ^ b_xor
            else:
                msg = b_xor
            xor_delta = reveal_packed_row_bits(msg, k_i, out_u32=(k_i <= 32))
            xor_delta = to_jax(xor_delta, device=rep_dev, dtype=out_dt)
            ent["xor_delta"][k_i] = xor_delta
            ent["xor_e_share"][k_i] = (
                (xor_delta ^ b_xor) if c.get_rank() == 0 else b_xor
            )
            ent["xor_share"] = ent["base"].share
        else:
            raise BundleMismatch(f"unknown setup item {kind!r}")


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
                masked_to_linear(sig, _staging._unstage_device(payload)),
            )
            if host_only:
                spill = ram_held + _nbytes(payload) > ram_limit
                payload = _stage_host(payload, spill=spill)
        elif kind == "masked_f2":
            kind, payload = (
                "plain",
                masked_f2_to_embed(sig, _staging._unstage_device(payload)),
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

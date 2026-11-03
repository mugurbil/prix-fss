#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Base TupleProvider, security checks, interceptors, and weight registry."""

import contextlib
import functools
import os
import tempfile
import threading

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.communicator import wire
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import resolve_device
from prix.encoder import to_jax

# ==============================================================================
# Security of the correlated-randomness source.
#
#   - "TTP" (default): a separate, non-colluding dealer process (`TTPServer`)
#     generates every correlation; each party expands only the stream it shares
#     with the dealer.
#   - `cfg.mpc.dealer = True`: an offline dealer (`prix.dealer`) ships
#     preprocessing bundles; parties replay them (`prix.preprocessing.replay`).
#     Parties then hold a `TrustedFirstParty` only as a stand-in that MUST NOT
#     generate anything: requests outside a replay raise.
#   - "TFP": the SIMULATED dealer. Both parties derive the dealer's randomness
#     from seeds they share (the "global" seed gives both parties every FSS
#     mask and DPF root key; party 0 draws the Beaver triples in the clear), so
#     it provides NO security against the other party. Its online communication
#     and computation are those of a real dealer, so it is kept for cost
#     benchmarks, behind an explicit opt-in: `cfg.mpc.simulated_dealer = True`,
#     provider name "TFP_INSECURE_SIMULATION", or the environment variable
#     PRIX_SIMULATED_DEALER=1. `prix.init` raises for TFP with 2+ parties
#     otherwise; `prix.security_profile()` records it.
# ==============================================================================
SIMULATED_PROVIDER_ALIAS = "TFP_INSECURE_SIMULATION"
_SIM_STATE = {
    "armed": False
}  # True on dealer-mode parties: TFP generation is forbidden
_SIM_ALLOW = (
    threading.local()
)  # depth > 0: TFP generation explicitly allowed (prix.dealer)


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_SESSION = {
    "single_party": False
}  # prix.init(world_size=1): no other party, no dealer needed


def set_single_party_session(flag):
    """Marks whether the current session has only a single party."""
    _SESSION["single_party"] = bool(flag)


def dealer_mode():
    """Return True if an offline dealer provides the randomness."""
    v = getattr(cfg.mpc, "dealer", False)
    return bool(v) and str(v).strip().lower() not in (
        "false",
        "0",
        "none",
        "off",
    )


def network_dealer():
    """Return True if the offline dealer occupies the TTP slot."""
    v = getattr(cfg.mpc, "dealer", False)
    return dealer_mode() and str(v).strip().lower() not in (
        "files",
        "file",
        "offline",
    )


def canonical_provider_name(name=None):
    """Return the normalized provider name ('TFP' or 'TTP')."""
    from_cfg = name is None
    name = str(cfg.mpc.provider if name is None else name).strip().upper()
    if name == SIMULATED_PROVIDER_ALIAS:
        return "TFP"
    if from_cfg and name == "TTP" and _SESSION["single_party"]:
        return "TFP"  # a single party has nobody to hide its randomness from
    return name


def simulated_dealer_opt_in():
    """Return True if the user opted into the insecure simulated dealer."""
    mpc = getattr(cfg, "mpc", None)
    return (
        bool(getattr(mpc, "simulated_dealer", False))
        or str(getattr(mpc, "provider", "")).strip().upper()
        == SIMULATED_PROVIDER_ALIAS
        or _env_flag("PRIX_SIMULATED_DEALER")
    )


def simulated_dealer_active(world_size=None):
    """Return True if parties derive dealer randomness from shared seeds."""
    if canonical_provider_name() != "TFP" or dealer_mode():
        return False
    if world_size is None:
        world_size = comm.get().get_world_size() if comm.is_initialized() else 2
    return int(world_size) >= 2


def normalize_provider_config():
    """Normalize `cfg.mpc.provider` for simulated and offline dealer modes.

    Maps the provider alias "TFP_INSECURE_SIMULATION" to provider "TFP" with
    `simulated_dealer = True`, and dealer mode (`cfg.mpc.dealer`) to the TFP
    stand-in (the offline dealer occupies the TTP slot; parties only consume
    its bundles).
    """
    if str(cfg.mpc.provider).strip().upper() == SIMULATED_PROVIDER_ALIAS:
        cfg.mpc.provider = "TFP"
        cfg.mpc.simulated_dealer = True
    name = canonical_provider_name()
    if name not in ("TFP", "TTP"):
        raise ValueError(
            f"unknown cfg.mpc.provider {cfg.mpc.provider!r} "
            f"(expected 'TTP', 'TFP' or {SIMULATED_PROVIDER_ALIAS!r})"
        )
    if dealer_mode() and name == "TTP":
        cfg.mpc.provider = "TFP"
    elif (
        str(cfg.mpc.provider).strip().upper() != name
        and not _SESSION["single_party"]
    ):
        cfg.mpc.provider = name


def check_provider_security(world_size):
    """Validate provider security on every MPC party during `prix.init`.

    Refuses the simulated dealer without an explicit opt-in, logs a loud
    warning when it is used, and arms the dealer-mode TFP guard.
    """
    normalize_provider_config()
    name = canonical_provider_name()
    dealer = dealer_mode()
    _SIM_STATE["armed"] = bool(
        dealer
        and name == "TFP"
        and int(world_size) >= 2
        and not simulated_dealer_opt_in()
    )
    if name == "TFP" and not dealer and int(world_size) >= 2:
        if not simulated_dealer_opt_in():
            raise RuntimeError(
                "cfg.mpc.provider = 'TFP' is the INSECURE simulated dealer: "
                "both parties derive the dealer's randomness from shared "
                "seeds, so each party learns the other's inputs. Use provider "
                "'TTP' (a separate dealer process; the default) or "
                "cfg.mpc.dealer = True (offline dealer bundles). For cost "
                "benchmarks only, opt in explicitly with "
                "cfg.mpc.simulated_dealer = True, provider "
                "'TFP_INSECURE_SIMULATION', or the environment variable "
                "PRIX_SIMULATED_DEALER=1."
            )
        from prix.random import warn_once

        warn_once(
            (
                "simulated_dealer",
                comm.get().get_rank() if comm.is_initialized() else 0,
            ),
            "the SIMULATED dealer (provider 'TFP') is active: every party can "
            "compute the other parties' masks, triples and FSS keys, so this "
            "run provides NO privacy. Use it only to measure costs (online "
            "communication and computation equal a real dealer's).",
        )


def disarm_simulated_dealer_guard():
    """Reset simulated-dealer guard and single-party session flags."""
    _SIM_STATE["armed"] = False
    _SESSION["single_party"] = False


@contextlib.contextmanager
def allow_simulated_dealer():
    """Allow this thread to run `TrustedFirstParty` generation."""
    _SIM_ALLOW.depth = getattr(_SIM_ALLOW, "depth", 0) + 1
    try:
        yield
    finally:
        _SIM_ALLOW.depth -= 1


def _simulated_dealer_blocked(provider):
    from prix.provider.tfp import TrustedFirstParty

    return (
        _SIM_STATE["armed"]
        and type(provider) is TrustedFirstParty
        and not getattr(_SIM_ALLOW, "depth", 0)
    )


def _raise_simulated_dealer_blocked(name, *args, **kwargs):
    raise RuntimeError(
        f"dealer mode (cfg.mpc.dealer = True): {name} was requested outside "
        "prix.preprocessing.replay(bundle), and generating it locally would "
        "use the insecure simulated dealer. Run the step inside replay() with "
        "a bundle from prix.dealer."
    )


# ==============================================================================
# Preprocessing (dealer key) size accounting.
#
# PriX's TFP provider is a *simulated* dealer: both parties expand the same PRG
# seeds locally, so no key material is ever transmitted. To report what a real
# dealer would have to send to each party, every TFP generation routine calls
# `_acct_preproc` with the number of bits of non-seed-derivable material in the
# key of ONE party:
#   - FSS correction words (received identically by both parties): one 64-bit
#     word per DPF level in PriX (62-bit seed + 2 control bits). `bits_l128`
#     re-counts each seed CW at lambda = 128 (16 B / level, as in SIGMA / Orca)
#     for a like-for-like comparison.
#   - Shared ring elements (Beaver triples, masks, B2A bits): with pairwise
#     dealer<->party seeds only ONE party receives each share explicitly; we
#     charge the full 64 bits (1 bit for binary masks) per shared value, i.e.
#     the worst-case party.
# ==============================================================================
_PREPROC_STATS = {"bits": 0, "bits_l128": 0, "calls": 0}


def reset_preproc_stats():
    """Reset accumulated preprocessing byte and call counters."""
    _PREPROC_STATS["bits"] = 0
    _PREPROC_STATS["bits_l128"] = 0
    _PREPROC_STATS["calls"] = 0


def get_preproc_stats():
    """Return preprocessing stats accumulated since the last reset."""
    return {
        "bytes": _PREPROC_STATS["bits"] / 8.0,
        "bytes_l128": _PREPROC_STATS["bits_l128"] / 8.0,
        "calls": _PREPROC_STATS["calls"],
    }


def _check_trig_period(period_scaled):
    """Checks that P*2^f divides 2^64.

    Fourier masks are uniform over the ring and reduced mod the period, so a
    full-ring t gives a consistent t mod P*2^f only for a power-of-two period.
    """
    p = int(period_scaled)
    if p <= 0 or p & (p - 1):
        raise ValueError(
            f"Fourier period * 2^f = {p} must be a power of two (the "
            "trig-triple mask is uniform over the ring and reduced mod the "
            "period)"
        )


def _acct_preproc(bits, bits_l128=None):
    _PREPROC_STATS["bits"] += int(bits)
    _PREPROC_STATS["bits_l128"] += int(bits if bits_l128 is None else bits_l128)
    _PREPROC_STATS["calls"] += 1


def _seed_shape(n):
    """Return raw randomness shape for `n` FSS root seeds."""
    from prix.fss import fss_prg_lanes

    return (n,) if fss_prg_lanes() == 1 else (2, n)


def _seed(raw):
    """Root seeds from raw ring randomness drawn with `_seed_shape`."""
    from prix.fss import seed_from_raw

    return (
        seed_from_raw(raw) if raw.ndim == 1 else seed_from_raw(raw[0], raw[1])
    )


def _acct_fss_key(n, dpf_levels=0, dcf_levels=0, ring_elems=0, bit_elems=0):
    """Account for one party's FSS key size for `n` elements.

    - DPF: `dpf_levels` seed correction words (64 bits each in PriX, 128 at
      lambda=128).
    - Arithmetic DCF: `dcf_levels` seed CWs + `dcf_levels` 64-bit value CWs + 1
      final 64-bit CW.
    - `ring_elems` 64-bit shares and `bit_elems` 1-bit shares.
    """
    seed_bits = dpf_levels + dcf_levels
    value_bits = (dcf_levels + (1 if dcf_levels > 0 else 0)) * 64
    share_bits = ring_elems * 64 + bit_elems
    bits_l128 = n * (seed_bits * 128 + value_bits + share_bits)
    from prix.fss import fss_prg_lanes

    # With 128-bit seeds (ChaCha PRG) the key PriX produces IS the lambda = 128
    # key.
    bits = (
        bits_l128
        if fss_prg_lanes() == 2
        else n * (seed_bits * 64 + value_bits + share_bits)
    )
    _acct_preproc(bits, bits_l128)


# ------------------------------------------------------------------------------
# Correlated-randomness interceptors (shared by prix.preprocessing and
# prix.profiling)
# ------------------------------------------------------------------------------

# Every provider method that hands out correlated randomness. The fused methods
# also compute the first input-dependent step (e.g. x - a) in the same kernel.
FUSED_RANDOMNESS_METHODS = frozenset(
    [
        "generate_mul_triple_and_pre",
        "square_and_pre",
        "egk_rng_and_pre",
        "generate_ltz_rng_and_pre",
    ]
)
RANDOMNESS_METHODS = (
    frozenset(
        [
            "generate_additive_triple",
            "generate_linear_triple",
            "square",
            "generate_binary_triple",
            "generate_spk_triples",
            "wrap_rng",
            "B2A_rng",
            "generate_one_hot",
            "generate_onehot_cmp",
            "egk_trunc_pr_rng",
            "generate_trig_triple",
            "generate_permutation",
            "generate_dcf_key",
            "generate_sigma_tr_key",
            "generate_wave_key",
        ]
    )
    | FUSED_RANDOMNESS_METHODS
)

_ICPT = (
    threading.local()
)  # per party: parties may be threads (prix.init_thread)


def _interceptors():
    stack = getattr(_ICPT, "stack", None)
    if stack is None:
        stack = _ICPT.stack = []
    return stack


def push_interceptor(icpt, outermost=False):
    """Install a correlated-randomness interceptor on the current party.

    `icpt` is an object with `.call(provider, name, call, *args, **kwargs)`
    that must return the request's result (typically by invoking
    `call(*args, **kwargs)`). Only the outermost randomness request is
    intercepted (not requests made from inside one).
    """
    stack = _interceptors()
    if outermost:
        stack.insert(0, icpt)
    else:
        stack.append(icpt)


def pop_interceptor(icpt):
    """Remove `icpt` from the current party's interceptor stack."""
    stack = _interceptors()
    for i in range(len(stack) - 1, -1, -1):
        if stack[i] is icpt:
            del stack[i]
            return
    raise ValueError("interceptor is not installed")


def _dispatch(provider, name, bound, *args, **kwargs):
    if getattr(_ICPT, "depth", 0):  # a request made from inside another one
        return bound(*args, **kwargs)
    _ICPT.depth = 1
    try:
        call = bound
        for icpt in reversed(
            list(_interceptors())
        ):  # stack[0] ends up outermost
            call = functools.partial(icpt.call, provider, name, call)
        return call(*args, **kwargs)
    finally:
        _ICPT.depth = 0


# ------------------------------------------------------------------------------
# Masked static weights: a real dealer (TTP, prix.dealer) never sees the model
# weights
# ------------------------------------------------------------------------------
#
# A static weight W (an encrypted model parameter) is used with linear triples
# ([a], [a.W]): online, only x - a is opened. A real dealer cannot compute a.W
# without W, so it instead gives the parties random shares [b] of a mask per
# weight; the parties open delta = W - b once (b is uniform, so delta reveals
# nothing), and per use the dealer sends ([a], [a.view(b)]). Each party then
# computes [a.view(W)] = [a.view(b)] + [a].view(delta) locally. The online phase
# is unchanged. A parameter's uses are views of it (transpose, reshape, basic
# indexing); `_wview` = (weight id, view chain) records which view, so the
# dealer can apply the same view to b.

_WREG = (
    threading.local()
)  # per party: weight id -> [base Array, delta cache, share identity]


def _weight_registry():
    reg = getattr(_WREG, "reg", None)
    if reg is None:
        reg = _WREG.reg = {}
    return reg


def reset_weight_registry():
    """Clear the current party's static weight registry."""
    _WREG.reg = {}


def register_weight(arr):
    """Assign encrypted parameter `arr` a deterministic weight id."""
    reg = _weight_registry()
    wid = f"w{len(reg)}"
    reg[wid] = {"base": arr, "delta": None, "share": None}
    arr._wview = (wid, ())
    return wid


def _encode_index(index):
    """Return JSON-friendly basic index form, or None if unsupported."""
    items = index if isinstance(index, tuple) else (index,)
    out = []
    for it in items:
        if isinstance(it, (bool, np.bool_)):
            return None
        if isinstance(it, (int, np.integer)):
            out.append(("i", int(it)))
        elif isinstance(it, slice):
            if not all(
                v is None or isinstance(v, (int, np.integer))
                for v in (it.start, it.stop, it.step)
            ):
                return None
            out.append(
                (
                    "s",
                    *(
                        None if v is None else int(v)
                        for v in (it.start, it.stop, it.step)
                    ),
                )
            )
        elif it is None:
            out.append(("n",))
        elif it is Ellipsis:
            out.append(("e",))
        else:
            return None
    return tuple(out)


def _decode_index(enc):
    dec = {
        "i": lambda t: t[1],
        "s": lambda t: slice(t[1], t[2], t[3]),
        "n": lambda t: None,
        "e": lambda t: Ellipsis,
    }
    return tuple(dec[t[0]](t) for t in enc)


def extend_wview(wview, op, arg):
    """Return the weight view after applying `op` to `wview`."""
    if wview is None:
        return None
    if op == "index":
        arg = _encode_index(arg)
        if arg is None:
            return None
    else:
        arg = tuple(int(v) for v in arg)
    return (wview[0], wview[1] + ((op, arg),))


def apply_wview(x, chain):
    """Apply a sequence of view operations `chain` to tensor `x`."""
    for op, arg in chain:
        if op == "perm":
            x = jnp.transpose(x, arg)
        elif op == "reshape":
            x = x.reshape(arg)
        elif op == "index":
            x = x[_decode_index(arg)]
        else:
            raise ValueError(f"unknown weight view op {op!r}")
    return x


def cat_wview(wviews, axis=0):
    """Return a composite weight view representing `jnp.concatenate`."""
    if not wviews or any(wv is None for wv in wviews):
        return None
    return ("__cat__", (("cat", (int(axis), tuple(wviews))),))


def resolve_wview(wid, chain, get_base):
    """Resolve `(wid, chain)` using `get_base(base_wid)` for base tensors."""
    if wid == "__cat__":
        if not chain or chain[0][0] != "cat":
            raise ValueError(f"malformed composite weight view: {chain!r}")
        axis, subviews = chain[0][1]
        parts = [
            resolve_wview(sub_wid, sub_chain, get_base)
            for sub_wid, sub_chain in subviews
        ]
        x = jnp.concatenate(parts, axis=int(axis))
        return apply_wview(x, chain[1:])
    return apply_wview(get_base(wid), chain)


def _weight_entry(wid):
    ent = _weight_registry().get(wid)
    if ent is None:
        raise RuntimeError(
            f"unknown static weight {wid!r} "
            "(encrypt the model with prix.nn before using it)"
        )
    if ent["share"] is not None and ent["base"].share is not ent["share"]:
        raise RuntimeError(
            f"static weight {wid!r} changed after its mask was opened; "
            "re-encrypt the model"
        )
    return ent


class TupleProvider:
    """Base class for Beaver tuple and correlated randomness providers."""

    TRACEABLE_FUNCTIONS = [
        "generate_additive_triple",
        "generate_linear_triple",
        "generate_dcf_key",
        "generate_wave_key",
        "square",
        "generate_binary_triple",
        "wrap_rng",
        "B2A_rng",
        "generate_one_hot",
        "generate_onehot_cmp",
        "egk_trunc_pr_rng",
        "generate_trig_triple",
    ]

    _CACHE_UID = os.getuid() if hasattr(os, "getuid") else "default"
    _DEFAULT_CACHE_PATH = os.path.join(
        tempfile.gettempdir(),
        f"prix_tuple_cache_{_CACHE_UID}",
    )
    CACHE_SAVE_BATCH_SIZE = 1000

    def __init__(self, device=None):
        self.tracing = False
        self.request_cache = []
        self.tuple_cache = {}
        self.device = device

    @property
    def rank(self):
        """Return the communicator rank of the current party."""
        return comm.get().get_rank()

    def _get_request_path(self, prefix=None):
        if prefix is None:
            prefix = self._DEFAULT_CACHE_PATH
        os.makedirs(prefix, mode=0o700, exist_ok=True)
        return os.path.join(prefix, f"request_cache-{self.rank}.bin")

    def _get_tuple_path(self, prefix=None):
        if prefix is None:
            prefix = self._DEFAULT_CACHE_PATH
        os.makedirs(prefix, mode=0o700, exist_ok=True)
        return os.path.join(prefix, f"tuple_cache-{self.rank}")

    def trace(self, tracing=True):
        """Enable or disable tracing of randomness requests."""
        self.tracing = tracing

    def trace_once(self):
        """Enable tracing only if no requests have been recorded yet."""
        untraced = len(self.request_cache) == 0
        self.trace(tracing=untraced)

    def _save_requests(self, filepath=None):
        if len(self.request_cache) == 0:
            return
        path = self._get_request_path(prefix=filepath)
        serialized = [_serialize_cache_obj(req) for req in self.request_cache]
        with open(path, "wb") as f:
            for part in wire.encode(serialized):
                f.write(part)
        self.request_cache = []

    def _load_requests(self, filepath=None):
        path = self._get_request_path(prefix=filepath)
        if os.path.exists(path):
            with open(path, "rb") as f:
                raw = wire.decode(bytearray(f.read()))
            self.request_cache = [
                _deserialize_cache_obj(req, device=self.device) for req in raw
            ]

    def _save_tuples(self, filepath=None):
        if len(self.tuple_cache) == 0:
            return
        dirpath = self._get_tuple_path(prefix=filepath)
        os.makedirs(dirpath, mode=0o700, exist_ok=True)
        existing_files = [
            f for f in os.listdir(dirpath) if f.startswith("tuple_batch_")
        ]
        next_index = len(existing_files)
        batch_file = os.path.join(dirpath, f"tuple_batch_{next_index}.bin")
        tensor_cache = {
            k: [_serialize_cache_obj(item) for item in v]
            for k, v in self.tuple_cache.items()
        }
        with open(batch_file, "wb") as f:
            for part in wire.encode(tensor_cache):
                f.write(part)
        self.tuple_cache.clear()

    def _load_tuples(self, filepath=None):
        dirpath = self._get_tuple_path(prefix=filepath)
        if not os.path.exists(dirpath):
            return
        batch_files = sorted(
            f for f in os.listdir(dirpath) if f.startswith("tuple_batch_")
        )
        self.tuple_cache = {}
        for batch_file in batch_files:
            batch_path = os.path.join(dirpath, batch_file)
            with open(batch_path, "rb") as f:
                batch_data = wire.decode(bytearray(f.read()))
            for key, values in batch_data.items():
                deser = [
                    _deserialize_cache_obj(item, device=self.device)
                    for item in values
                ]
                self.tuple_cache.setdefault(key, []).extend(deser)

    def load_cache(self, filepath=None):
        """Load cached requests and pre-generated tuples from disk."""
        self._load_requests(filepath=filepath)
        self._load_tuples(filepath=filepath)

    def remove_cache(self):
        """Delete cached request and tuple files from disk."""
        req_path = self._get_request_path()
        if os.path.exists(req_path):
            os.remove(req_path)
        dirpath = self._get_tuple_path()
        if os.path.exists(dirpath):
            for f in os.listdir(dirpath):
                if f.startswith("tuple_batch_"):
                    os.remove(os.path.join(dirpath, f))

    def fill_cache(self):
        """Pre-generate and save tuples for all traced requests."""
        self.remove_cache()
        batch_count = 0
        for func_name, args, kwargs in self.request_cache:
            result = object.__getattribute__(self, func_name)(*args, **kwargs)
            hashable_request = _cache_key(func_name, args, kwargs)
            # Each request gets its own fresh tuple: correlated randomness must
            # never be reused (opening x - a and x' - a would reveal x - x').
            self.tuple_cache.setdefault(hashable_request, []).append(result)
            batch_count += 1
            if batch_count >= self.CACHE_SAVE_BATCH_SIZE:
                self._save_tuples()
                batch_count = 0
        if len(self.tuple_cache) > 0:
            self._save_tuples()
        self._save_requests()

    def __getattribute__(self, func_name):
        if func_name in RANDOMNESS_METHODS:
            guarded = _simulated_dealer_blocked(self)
            if getattr(_ICPT, "stack", None):
                bound = TupleProvider._resolve(self, func_name)
                # e.g. a record() run in dealer mode would consume TFP
                # randomness
                if guarded:
                    bound = functools.partial(
                        _raise_simulated_dealer_blocked, func_name
                    )
                return functools.partial(_dispatch, self, func_name, bound)
            if guarded:
                _raise_simulated_dealer_blocked(func_name)
        return TupleProvider._resolve(self, func_name)

    @staticmethod
    def _resolve(self, func_name):
        if func_name not in TupleProvider.TRACEABLE_FUNCTIONS:
            return object.__getattribute__(self, func_name)

        if object.__getattribute__(self, "tracing"):

            def func_with_trace(*args, **kwargs):
                object.__getattribute__(self, "request_cache").append(
                    (func_name, args, kwargs)
                )
                return object.__getattribute__(self, func_name)(*args, **kwargs)

            return func_with_trace

        tuple_cache = object.__getattribute__(self, "tuple_cache")
        if len(tuple_cache) == 0:
            return object.__getattribute__(self, func_name)

        def func_from_cache(*args, **kwargs):
            request = _cache_key(func_name, args, kwargs)
            pool = tuple_cache.get(request)
            if pool:
                # Single-use: pop so the same tuple is never handed out twice.
                result = pool.pop(0)
                if not pool:
                    del tuple_cache[request]
                return result
            return object.__getattribute__(self, func_name)(*args, **kwargs)

        return func_from_cache


def _serialize_cache_obj(v):
    from prix.array import Array

    if isinstance(v, Array):
        return (
            "__prix_array__",
            np.asarray(v.share),
            v.precision,
            str(v.ptype.value),
        )
    if isinstance(v, tuple):
        return tuple(_serialize_cache_obj(x) for x in v)
    if isinstance(v, list):
        return [_serialize_cache_obj(x) for x in v]
    if isinstance(v, dict):
        return {k: _serialize_cache_obj(x) for k, x in v.items()}
    return v


def _deserialize_cache_obj(v, device=None):
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype

    if isinstance(v, tuple) and len(v) == 4 and v[0] == "__prix_array__":
        _, share_np, precision, ptype_val = v
        arr = Array(
            src=SENTINEL,
            precision=precision,
            device=device,
            ptype=Ptype(ptype_val),
        )
        arr.share = to_jax(share_np, device=device, dtype=DATATYPE)
        return arr
    if isinstance(v, tuple):
        return tuple(_deserialize_cache_obj(x, device=device) for x in v)
    if isinstance(v, list):
        return [_deserialize_cache_obj(x, device=device) for x in v]
    if isinstance(v, dict):
        return {
            k: _deserialize_cache_obj(x, device=device) for k, x in v.items()
        }
    return v


def _cache_key(func_name, args, kwargs):
    """Hashable tuple-cache key that includes kwargs."""

    def _freeze(v):
        if isinstance(v, (list, tuple)):
            return tuple(_freeze(e) for e in v)
        if isinstance(v, dict):
            return tuple(
                sorted((k, _freeze(e)) for k, e in v.items() if k != "_w_plain")
            )
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            return ("array", tuple(v.shape), str(v.dtype), id(v))
        try:
            hash(v)
            return v
        except TypeError:
            return repr(v)

    return (func_name, _freeze(args), _freeze(kwargs or {}))


def _przs_np(shape, ptype="arithmetic"):
    import prix

    g0 = prix.generators.get("prev")
    g1 = prix.generators.get("next")
    u0 = g0.next_uint64(shape)
    u1 = g1.next_uint64(shape)
    diff = (u0 ^ u1) if ptype == "binary" else (u0 - u1)
    return diff.view(np.int64)


def _get_prng_offsets(n_przs, n_loc=0):
    import prix

    g0 = prix.generators.get("prev")
    g1 = prix.generators.get("next")
    s0, c0 = g0.next_offset(n_przs)
    s1, c1 = g1.next_offset(n_przs)
    if n_loc > 0:
        g_loc = prix.generators.get("local")
        s_loc, c_loc = g_loc.next_offset(n_loc)
    else:
        s_loc, c_loc = np.zeros(2, dtype=np.uint64), np.uint64(0)
    return c_loc, c0, c1, s_loc, s0, s1


def _place_tuple(tensors, shape, device=None):
    if device is None:
        return tensors
    dev = resolve_device(device)
    if not isinstance(dev, jax.sharding.NamedSharding):
        return tuple(to_jax(t, device=dev, dtype=t.dtype) for t in tensors)
    mesh = dev.mesh
    base_sh = adapt_sharding(dev, shape)
    base_spec = tuple(base_sh.spec)
    lead_ax = base_spec[0] if len(base_spec) > 0 else None
    rep_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    out = []
    for t in tensors:
        if t.shape == shape:
            target = base_sh
        elif t.ndim == len(shape) + 1 and t.shape[1:] == shape:
            target = jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec(None, *base_spec)
            )
        elif lead_ax is not None and t.ndim >= 1:
            spec_t = (None,) * (t.ndim - 1) + (lead_ax,)
            target = adapt_sharding(
                jax.sharding.NamedSharding(
                    mesh, jax.sharding.PartitionSpec(*spec_t)
                ),
                t.shape,
            )
        else:
            target = rep_sh
        out.append(to_jax(t, device=target, dtype=t.dtype))
    return tuple(out)


def _wrap_shares(shares, ptypes, device=None, precision=0):
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype

    out = []
    is_seq = isinstance(device, (tuple, list))
    for i, (s, pt) in enumerate(zip(shares, ptypes, strict=True)):
        dev_i = device[i] if is_seq else device
        res = Array(
            src=SENTINEL, precision=precision, device=dev_i, ptype=Ptype(pt)
        )
        res.share = to_jax(s, device=dev_i, dtype=DATATYPE)
        out.append(res)
    return tuple(out)


def _share_batch_np(np_tensors, shapes, ptypes, device=None):
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype

    rank = comm.get().get_rank()
    out = []
    is_seq = isinstance(device, (tuple, list))
    for idx, (shape, ptype) in enumerate(zip(shapes, ptypes, strict=True)):
        dev_i = device[idx] if is_seq else device
        diff = _przs_np(shape, ptype)
        if rank == 0 and np_tensors[idx] is not None:
            if ptype == "binary":
                diff = diff ^ np_tensors[idx]
            else:
                diff = diff + np_tensors[idx]
        res = Array(src=SENTINEL, precision=0, device=dev_i, ptype=Ptype(ptype))
        res.share = to_jax(diff, device=dev_i, dtype=DATATYPE)
        out.append(res)
    return out


def _share_batch(tensors, shapes, ptypes, device=None, src=0):
    """Share dealer tensors from rank `src` to all parties via PRZS."""
    from prix.array import Array

    rank = comm.get().get_rank()
    out = []
    is_seq = isinstance(device, (tuple, list))
    for idx, (shape, ptype) in enumerate(zip(shapes, ptypes, strict=True)):
        dev_i = device[idx] if is_seq else device
        res = Array.PRZS(shape, device=dev_i, ptype=ptype)
        res.precision = 0
        if rank == src:
            if ptype == "binary":
                res.share = res.share ^ tensors[idx]
            else:
                res.share = res.share + tensors[idx]
        out.append(res)
    return out


# ------------------------------------------------------------------------------
# PRG security checks shared by prix.init, the TTP and the dealer
# ------------------------------------------------------------------------------


def resolved_prg_tags():
    """Return `(stream PRG tag, FSS PRG tag)` currently in effect."""
    from prix.fss import fss_prg_tag
    from prix.random import prng_tag

    return prng_tag(), fss_prg_tag()


def check_prg_security(insecure_ok=False):
    """Raise if a resolved PRG is not cryptographic, unless allowed."""
    from prix.random import INSECURE_PRNG_TAGS
    from prix.random import insecure_prng_allowed

    prng, fss = resolved_prg_tags()
    bad = [
        f"cfg.mpc.prng -> {prng!r}" for t in (prng,) if t in INSECURE_PRNG_TAGS
    ]
    bad += [f"cfg.mpc.fss_prg -> {fss!r}" for t in (fss,) if t == "splitmix64"]
    if bad and not (insecure_ok or insecure_prng_allowed()):
        raise ValueError(
            f"non-cryptographic PRG selected ({', '.join(bad)}): a party could "
            "recover the seeds from its own correlated randomness and compute "
            "the other parties' shares. Use 'auto' (AES-128 / ChaCha12), or "
            "set cfg.mpc.allow_insecure_prng = True for debugging only."
        )
    return prng, fss


def prg_handshake_profile():
    """Return PRG and config profile exchanged during the TTP handshake."""
    from prix.dealer import config_hash
    from prix.random import SEED_BITS

    prng, fss = resolved_prg_tags()
    return {
        "prng": prng,
        "fss_prg": fss,
        "seed_bits": SEED_BITS,
        "config_hash": config_hash(),
    }

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Base Dealer class, security checks, interceptors, and weight registry."""

import functools
import os
import threading

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.runtime.tls import PartyLocal
from prix.runtime.tls import ThreadLocalDict

# ==============================================================================
# Security of the correlated-randomness source.
#
#   - "online" (default): a separate, non-colluding dealer process
#     (`OnlineDealerServer`) generates every correlation on demand; each party
#     expands only the stream it shares with the dealer.
#   - "offline": non-colluding dealer process (`OfflineDealerServer`) that
#     pre-generates every bundle upfront from a trace and serves them over the
#     transport; parties replay them inside `prix.dealer.replay(bundle)`.
#   - "files": parties load pre-generated `.prixpre` bundles from disk and
#     replay them inside `prix.dealer.replay(bundle)` without a dealer process.
#   - "simulated": the SIMULATED dealer (`SimulatedDealer`). Both parties derive
#     the dealer's randomness from seeds they share (the "global" seed gives
#     both parties every FSS mask and DPF root key; party 0 draws the Beaver
#     triples in the clear), so it provides NO security against the other party.
#     Its online communication and computation equal those of a real dealer, so
#     it is kept for cost benchmarks behind an explicit opt-in:
#     `cfg.mpc.simulated_dealer = True` or `PRIX_SIMULATED_DEALER=1`.
# ==============================================================================
DEALER_MODES = ("online", "offline", "files", "simulated")


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_SESSION = ThreadLocalDict(
    lambda: {"single_party": False}
)  # prix.init(world_size=1): no other party, no dealer needed


def set_single_party_session(flag):
    """Marks whether the current session has only a single party."""
    _SESSION["single_party"] = bool(flag)


def reset_dealer_session():
    """Reset session-local dealer flags."""
    _SESSION["single_party"] = False


def canonical_dealer_mode(mode=None, *, world_size=None):
    """Return normalized dealer mode: online, offline, files, or simulated."""
    mpc = getattr(cfg, "mpc", None)
    raw = getattr(mpc, "dealer", "online") if mode is None else mode
    norm = raw.strip().lower() if isinstance(raw, str) else None
    if norm not in DEALER_MODES:
        raise ValueError(
            f"unknown cfg.mpc.dealer {raw!r} (expected one of {DEALER_MODES})"
        )
    single_party = (
        (int(world_size) == 1)
        if world_size is not None
        else _SESSION["single_party"]
    )
    if mode is None and single_party and norm in ("online", "offline"):
        # A single party has nobody to hide its randomness from.
        return "simulated"
    return norm


def uses_dealer_process(world_size=None):
    """Return True if the active dealer mode uses a dealer process."""
    if world_size is not None and int(world_size) <= 1:
        return False
    return canonical_dealer_mode(world_size=world_size) in ("online", "offline")


def simulated_dealer_opt_in():
    """Return True if the user opted into the insecure simulated dealer."""
    mpc = getattr(cfg, "mpc", None)
    return bool(getattr(mpc, "simulated_dealer", False)) or _env_flag(
        "PRIX_SIMULATED_DEALER"
    )


def simulated_dealer_active(world_size=None):
    """Return True if parties derive dealer randomness from shared seeds."""
    if canonical_dealer_mode(world_size=world_size) != "simulated":
        return False
    if world_size is None:
        world_size = comm.get().get_world_size() if comm.is_initialized() else 2
    return int(world_size) >= 2


def check_dealer_security(world_size, mode=None):
    """Validate dealer security on every MPC party during `prix.init`.

    Refuses the simulated dealer without an explicit opt-in and logs a loud
    warning when it is used with 2 or more parties.
    """
    mode = canonical_dealer_mode(mode, world_size=world_size)
    if mode == "simulated" and int(world_size) >= 2:
        if not simulated_dealer_opt_in():
            raise RuntimeError(
                "cfg.mpc.dealer = 'simulated' is the INSECURE simulated "
                "dealer: both parties derive the dealer's randomness from "
                "shared seeds, so each party learns the other's inputs. Use "
                "'online' (a separate dealer process; the default), 'offline' "
                "(offline dealer server), or 'files' (pre-generated bundles). "
                "For cost benchmarks only, opt in explicitly with "
                "cfg.mpc.simulated_dealer = True or the environment variable "
                "PRIX_SIMULATED_DEALER=1."
            )
        from prix.random import warn_once

        warn_once(
            (
                "simulated_dealer",
                comm.get().get_rank() if comm.is_initialized() else 0,
            ),
            "the SIMULATED dealer (cfg.mpc.dealer = 'simulated') is active: "
            "every party can compute the other parties' masks, triples and "
            "FSS keys, so this run provides NO privacy. Use it only to "
            "measure costs (online communication and computation equal a real "
            "dealer's).",
        )


# ==============================================================================
# Preprocessing (dealer key) size accounting.
#
# Both SimulatedDealer and OnlineDealer record the number of bits of
# non-seed-derivable material in ONE party's key via `_acct_preproc`:
#   - FSS correction words (received identically by both parties): one 64-bit
#     word per DPF level in PriX (62-bit seed + 2 control bits). `bits_l128`
#     re-counts each seed CW at lambda = 128 (16 B / level, as in SIGMA / Orca)
#     for a like-for-like comparison.
#   - Shared ring elements (Beaver triples, masks, B2A bits): with pairwise
#     dealer<->party seeds only ONE party receives each share explicitly; we
#     charge the full 64 bits (1 bit for binary masks) per shared value, i.e.
#     the worst-case party.
# ==============================================================================
_PREPROC_STATS = ThreadLocalDict(
    lambda: {"bits": 0, "bits_l128": 0, "calls": 0}
)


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
    """Return raw randomness shape for `n` FSS root seeds (128-bit, 2 lanes)."""
    return (2, n)


def _seed(raw):
    """Root seeds from raw ring randomness drawn with `_seed_shape`."""
    from prix.fss import seed_from_raw

    return (
        seed_from_raw(raw) if raw.ndim == 1 else seed_from_raw(raw[0], raw[1])
    )


def pop_fusefss_mask_slice(queue, off, c_len, total_n):
    """Return `r[off : off + c_len]` from the matching pending mask stream."""
    off_i, len_i, tot_i = int(off), int(c_len), int(total_n)
    for idx, entry in enumerate(queue):
        if entry[1] == off_i and entry[2] == tot_i:
            r_sl = entry[0][off_i : off_i + len_i]
            entry[1] = off_i + len_i
            if entry[1] == tot_i:
                del queue[idx]
            return r_sl
    raise RuntimeError(
        f"missing pending FuseFSS mask slice ({off_i}, {len_i}, {tot_i})"
    )


def _acct_fss_key(n, dpf_levels=0, dcf_levels=0, ring_elems=0, bit_elems=0):
    """Account for one party's FSS key size for `n` elements.

    - DPF: `dpf_levels` seed correction words (128 bits at lambda=128).
    - Arithmetic DCF (3-bit early-terminated leaf):
      `cw = max(0, dcf_levels - 3)` seed CWs + `cw` 64-bit value CWs + 8 final
      64-bit leaf CWs.
    - `ring_elems` 64-bit shares and `bit_elems` 1-bit shares.
    """
    dcf_cw = max(0, dcf_levels - 3) if dcf_levels > 0 else 0
    seed_bits = dpf_levels + dcf_cw
    value_bits = ((dcf_cw + 8) if dcf_levels > 0 else 0) * 64
    share_bits = ring_elems * 64 + bit_elems
    bits_l128 = n * (seed_bits * 128 + value_bits + share_bits)
    _acct_preproc(bits_l128, bits_l128)


# ------------------------------------------------------------------------------
# Correlated-randomness interceptors (bundles and prix.diagnostics.profiling)
# ------------------------------------------------------------------------------

# Every dealer method that hands out correlated randomness. The fused methods
# also compute the first input-dependent step (e.g. x - a) in the same kernel.
FUSED_RANDOMNESS_METHODS = frozenset(
    [
        "generate_mul_triple_and_pre",
        "square_and_pre",
        "prob_trunc_rng_and_pre",
        "generate_ltz_rng_and_pre",
    ]
)
BUILTIN_RANDOMNESS_METHODS = frozenset(
    [
        "generate_additive_triple",
        "generate_linear_triple",
        "generate_square_and_linear_mul",
        "generate_square_and_mul",
        "generate_bit_mul_triple",
        "square",
        "generate_binary_triple",
        "generate_spk_triples",
        "B2A_rng",
        "generate_one_hot",
        "generate_f2_embed_public",
        "generate_f2_embed_private",
        "generate_step",
        "generate_step_sum",
        "generate_step_tele",
        "generate_step_bior2r",
        "generate_step_y0_gate",
        "generate_step_y0_multi_gate",
        "generate_step_spline_f2",
        "generate_step_spline_2r",
        "generate_step_radix4_max",
        "generate_step_radix8_max",
        "prob_trunc_rng",
        "generate_trig_triple",
        "generate_dcf_key",
        "generate_radix4_max_key",
        "generate_sigma_tr_key",
        "generate_wave_key",
        "generate_wave_full_key",
        "generate_gated_wave_key",
        "generate_spline_key",
        "generate_grotto_key",
        "generate_fusefss_key",
        "generate_dpf_embed_key",
        *FUSED_RANDOMNESS_METHODS,
    ]
)
RANDOMNESS_METHODS = set(BUILTIN_RANDOMNESS_METHODS)

_ICPT = PartyLocal()
_ICPT_DEPTH = threading.local()


def _interceptors():
    stack = getattr(_ICPT, "stack", None)
    if stack is None:
        stack = _ICPT.stack = []
    return stack


def push_interceptor(icpt, outermost=False):
    """Install a correlated-randomness interceptor on the current party.

    `icpt` is an object with `.call(dealer, name, call, *args, **kwargs)`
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


def _dispatch(dealer, name, bound, *args, **kwargs):
    if getattr(_ICPT_DEPTH, "depth", 0):  # a request made from inside another
        return bound(*args, **kwargs)
    _ICPT_DEPTH.depth = 1
    try:
        call = bound
        for icpt in reversed(
            list(_interceptors())
        ):  # stack[0] ends up outermost
            call = functools.partial(icpt.call, dealer, name, call)
        return call(*args, **kwargs)
    finally:
        _ICPT_DEPTH.depth = 0


# ------------------------------------------------------------------------------
# Masked static weights: a real dealer never sees the model weights
# ------------------------------------------------------------------------------
#
# A static weight W (a private model parameter) is used with linear triples
# ([a], [a.W]): online, only x - a is opened. A real dealer cannot compute a.W
# without W, so it instead gives the parties random shares [b] of a mask per
# weight; the parties open delta = W - b once (b is uniform, so delta reveals
# nothing), and per use the dealer sends ([a], [a.view(b)]). Each party then
# computes [a.view(W)] = [a.view(b)] + [a].view(delta) locally. The online phase
# is unchanged. A parameter's uses are views of it (transpose, reshape, basic
# indexing); `_wview` = (weight id, view chain) records which view, so the
# dealer can apply the same view to b.

_WREG = (
    PartyLocal()
)  # per party: weight id -> [base Array, delta cache, share identity]


def _weight_registry():
    reg = getattr(_WREG, "reg", None)
    if reg is None:
        reg = _WREG.reg = {}
    return reg


def reset_weight_registry(*, keep_next_id: bool = False):
    """Clear the current party's static weight registry.

    Pass `keep_next_id=True` when freeing models mid-session so subsequent
    `register_weight` calls never reuse weight ids cached on an active
    `OnlineDealerServer`.
    """
    _WREG.reg = {}
    if not keep_next_id:
        _WREG.next_id = 0


def register_weight(arr):
    """Assign private parameter `arr` a deterministic weight id."""
    reg = _weight_registry()
    nid = max(int(getattr(_WREG, "next_id", 0)), len(reg))
    while f"w{nid}" in reg:
        nid += 1
    wid = f"w{nid}"
    _WREG.next_id = nid + 1
    reg[wid] = {
        "base": arr,
        "delta": None,
        "share": None,
        "xor_delta": {},
        "xor_e_share": {},
        "xor_share": None,
    }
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
            "(call make_private on the prix.nn model before using it)"
        )
    if ent["share"] is not None and ent["base"].share is not ent["share"]:
        raise RuntimeError(
            f"static weight {wid!r} changed after its mask was opened; "
            "call make_private on the model again"
        )
    if (
        ent.get("xor_share") is not None
        and ent["base"].share is not ent["xor_share"]
    ):
        raise RuntimeError(
            f"static weight {wid!r} changed after its XOR mask was opened; "
            "call make_private on the model again"
        )
    return ent


class Dealer:
    """Base class for correlated-randomness dealers."""

    NAME = "base"
    MASKED_WEIGHTS = False

    def __init__(self, device=None):
        self.device = device

    @property
    def rank(self):
        """Return the communicator rank of the current party."""
        return comm.get().get_rank()

    def __getattribute__(self, func_name):
        if func_name in RANDOMNESS_METHODS and getattr(_ICPT, "stack", None):
            bound = object.__getattribute__(self, func_name)
            return functools.partial(_dispatch, self, func_name, bound)
        return object.__getattribute__(self, func_name)


class ReplayDealer(Dealer):
    """Party-side stand-in for `offline` and `files` dealer modes.

    Parties in `"offline"` or `"files"` mode consume bundles inside
    `prix.dealer.replay(bundle)`. Requesting correlated randomness outside
    a replay raises immediately so live execution never falls back to the
    simulated dealer.
    """

    NAME = "replay"
    MASKED_WEIGHTS = True


def _make_forbidden(name):
    def _forbidden(self, *args, **kwargs):
        mode = getattr(cfg.mpc, "dealer", "offline")
        raise RuntimeError(
            f"cfg.mpc.dealer = {mode!r}: {name} was requested outside "
            "prix.dealer.replay(bundle). Run this step inside "
            "`with prix.dealer.replay(bundle):` using bundles from prix.dealer."
        )

    _forbidden.__name__ = name
    _forbidden.__doc__ = f"Reject {name} outside `prix.dealer.replay`."
    return _forbidden


for _method in sorted(RANDOMNESS_METHODS):
    setattr(ReplayDealer, _method, _make_forbidden(_method))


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
    # Pick the first sharded mesh axis in `base_spec` (not only axis 0, so
    # tensor-parallel `P(None, None, 'tp')` and `P(None, 'tp', None, None)`
    # shard flattened FSS/Step keys across `'tp'` instead of replicating).
    lead_ax = next((ax for ax in base_spec if ax is not None), None)
    n_elems = int(np.prod(shape)) if len(shape) > 0 else 1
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
            if t.shape[-1] == n_elems:
                spec_t = (None,) * (t.ndim - 1) + (lead_ax,)
            elif t.shape[0] == n_elems:
                spec_t = (lead_ax,) + (None,) * (t.ndim - 1)
            elif t.ndim == 3 and t.shape[1] == n_elems:
                spec_t = (None, lead_ax, None)
            else:
                spec_t = None
            if spec_t is not None:
                target = adapt_sharding(
                    jax.sharding.NamedSharding(
                        mesh, jax.sharding.PartitionSpec(*spec_t)
                    ),
                    t.shape,
                )
            else:
                target = rep_sh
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
# PRG security checks shared by prix.init and the dealer servers / generators
# ------------------------------------------------------------------------------


def resolved_prg_tags():
    """Return `(stream PRG tag, FSS PRG tag)` currently in effect."""
    from prix.fss import fss_prg_tag
    from prix.random import prng_tag

    return prng_tag(), fss_prg_tag()


def check_prg_security():
    """Raise unless both resolved PRG tags are on the cryptographic allowlist.

    Covers tags agreed with peers at `prix.init` as well as local settings.
    """
    from prix.random import FSS_PRG_TAGS
    from prix.random import PRNG_TAGS

    prng, fss = resolved_prg_tags()
    bad = []
    if prng not in PRNG_TAGS:
        bad.append(f"cfg.mpc.prng -> {prng!r}")
    if fss not in FSS_PRG_TAGS:
        bad.append(f"cfg.mpc.fss_prg -> {fss!r}")
    if bad:
        tags = ", ".join(bad)
        raise ValueError(
            f"non-cryptographic PRG selected ({tags}); allowed "
            f"stream PRGs: {PRNG_TAGS}, FSS PRGs: "
            f"{FSS_PRG_TAGS}. Use 'auto' (AES-128 / ChaCha12)."
        )
    return prng, fss


def prg_handshake_profile():
    """Return PRG and config profile exchanged during the dealer handshake."""
    from prix.dealer.bundle_replay import config_hash
    from prix.random import SEED_BITS

    prng, fss = resolved_prg_tags()
    return {
        "prng": prng,
        "fss_prg": fss,
        "seed_bits": SEED_BITS,
        "config_hash": config_hash(),
    }

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Correlated randomness providers (TFP and TTP)."""

import contextlib
import functools
import logging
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
from prix.encoder import replicated_device
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.random import PRNGGenerator
from prix.random import _sm64_raw
from prix.random import count_wraps
from prix.random import fresh_seed
from prix.random import generate_kbit_random_tensor
from prix.random import generate_kbit_random_tensor_np
from prix.random import generate_permutation
from prix.random import generate_random_ring_element
from prix.random import generate_random_ring_element_np
from prix.random import prng_jit
from prix.random import seed_to_key

# Largest contraction size K for which each limb-product GEMM is exact in
# float64 (every entry of A_i @ B_j must stay below 2^53):
#   22-bit limbs: K * 2^44 <= 2^53  ->  K <= 2^9
#   16-bit limbs: K * 2^32 <= 2^53  ->  K <= 2^21
# Larger contractions are split into chunks of at most _MATMUL_MAX_K_16 and the
# exact uint64 partial results are summed (wrap-around addition is exact mod
# 2^64).
_MATMUL_MAX_K_22 = 1 << 9
_MATMUL_MAX_K_16 = 1 << 21

# int8-limb path (TPU MXU: int8 x int8 -> int32). Each operand is split into 8
# balanced radix-256 digits in [-128, 127]; diagonal s = i + j (s < 8) is one
# GEMM over the K-concatenation of (s + 1) digit pairs, so its int32 entries
# are bounded by 8 * K * 2^14 <= 2^31 - 1 -> K <= 2^14 - 1 (all digits -128
# attains the bound); we use the power of two 2^13 so that we never rely on
# int32 wrap-around.
_MATMUL_MAX_K_INT8 = 1 << 13

# Ring matmul implementation: 'auto' (int8 on TPU, float64 limbs elsewhere),
# 'f64', or 'int8'.
_MATMUL_IMPL = os.environ.get("PRIX_MATMUL_IMPL", "auto").lower()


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


@jax.jit
def _int64_matmul(a, b):
    """Compute bit-exact 64-bit ring matrix multiplication mod 2^64.

    Uses limb splitting in float64:
    - For K <= 512: 3 limbs of 22 bits (6 float64 matmuls instead of CrypTen's
      9).
    - For K > 512: 4 limbs of 16 bits (10 float64 matmuls instead of CrypTen's
      16).
    - For K > 2^21: the contraction is split into chunks of at most 2^21, each
      computed exactly as above, and the partial results are summed mod 2^64.
    On GPU, limbs are stacked along axis 0 to execute a single
    cublasDgemmStridedBatched kernel. On TPU (no float64 hardware) the
    int8-limb path `_int64_matmul_int8` is used instead.
    """
    if _use_int8_matmul():
        exact_fn, max_k = _int64_matmul_int8, _MATMUL_MAX_K_INT8
    else:
        exact_fn, max_k = _int64_matmul_exact, _MATMUL_MAX_K_16
    k = a.shape[-1]
    if k <= max_k:
        return exact_fn(a, b)
    b_axis = b.ndim - 2 if b.ndim >= 2 else 0
    res = None
    for start in range(0, k, max_k):
        stop = min(start + max_k, k)
        part = exact_fn(
            jax.lax.slice_in_dim(a, start, stop, axis=a.ndim - 1),
            jax.lax.slice_in_dim(b, start, stop, axis=b_axis),
        )
        res = (
            part if res is None else res + part
        )  # int64 addition wraps mod 2^64
    return res


def _int64_matmul_exact(a, b):
    """Exact limb-split matmul for a single chunk with K <= _MATMUL_MAX_K_16."""
    ua = jax.lax.bitcast_convert_type(a, jnp.uint64)
    ub = jax.lax.bitcast_convert_type(b, jnp.uint64)
    k = a.shape[-1]
    is_gpu = jax.default_backend() == "gpu"
    if is_gpu:
        if ua.ndim > ub.ndim:
            ub = ub.reshape((1,) * (ua.ndim - ub.ndim) + ub.shape)
        elif ub.ndim > ua.ndim:
            ua = ua.reshape((1,) * (ub.ndim - ua.ndim) + ua.shape)
    if k <= _MATMUL_MAX_K_22:
        mask22 = jnp.uint64((1 << 22) - 1)
        a0 = (ua & mask22).astype(jnp.float64)
        a1 = ((ua >> 22) & mask22).astype(jnp.float64)
        a2 = (ua >> 44).astype(jnp.float64)
        b0 = (ub & mask22).astype(jnp.float64)
        b1 = ((ub >> 22) & mask22).astype(jnp.float64)
        b2 = (ub >> 44).astype(jnp.float64)

        if is_gpu:
            lhs = jnp.stack([a0, a0, a1, a0, a1, a2], axis=0)
            rhs = jnp.stack([b0, b1, b0, b2, b1, b0], axis=0)
            p = jnp.matmul(lhs, rhs).astype(jnp.uint64)
            c0 = p[0]
            c1 = p[1] + p[2]
            c2 = p[3] + p[4] + p[5]
        elif k <= 128:
            c0 = (a0 @ b0).astype(jnp.uint64)
            c1 = (a0 @ b1 + a1 @ b0).astype(jnp.float64).astype(jnp.uint64)
            c2 = (
                (a0 @ b2 + a1 @ b1 + a2 @ b0)
                .astype(jnp.float64)
                .astype(jnp.uint64)
            )
        else:
            c0 = (a0 @ b0).astype(jnp.uint64)
            c1 = (a0 @ b1).astype(jnp.uint64) + (a1 @ b0).astype(jnp.uint64)
            c2 = (
                (a0 @ b2).astype(jnp.uint64)
                + (a1 @ b1).astype(jnp.uint64)
                + (a2 @ b0).astype(jnp.uint64)
            )
        res = c0 + (c1 << jnp.uint64(22)) + (c2 << jnp.uint64(44))
        return jax.lax.bitcast_convert_type(res, DATATYPE)
    else:
        mask16 = jnp.uint64(0xFFFF)
        a0 = (ua & mask16).astype(jnp.float64)
        a1 = ((ua >> 16) & mask16).astype(jnp.float64)
        a2 = ((ua >> 32) & mask16).astype(jnp.float64)
        a3 = (ua >> 48).astype(jnp.float64)
        b0 = (ub & mask16).astype(jnp.float64)
        b1 = ((ub >> 16) & mask16).astype(jnp.float64)
        b2 = ((ub >> 32) & mask16).astype(jnp.float64)
        b3 = (ub >> 48).astype(jnp.float64)

        if is_gpu:
            lhs = jnp.stack([a0, a0, a1, a0, a1, a2, a0, a1, a2, a3], axis=0)
            rhs = jnp.stack([b0, b1, b0, b2, b1, b0, b3, b2, b1, b0], axis=0)
            p = jnp.matmul(lhs, rhs).astype(jnp.uint64)
            c0 = p[0]
            c1 = p[1] + p[2]
            c2 = p[3] + p[4] + p[5]
            c3 = p[6] + p[7] + p[8] + p[9]
        else:
            # Convert each limb product to uint64 before summing, so every
            # float64 value stays below K * 2^32 <= 2^53 (exact for K <= 2^21,
            # as on GPU).
            def u(x):
                return x.astype(jnp.uint64)

            c0 = u(a0 @ b0)
            c1 = u(a0 @ b1) + u(a1 @ b0)
            c2 = u(a0 @ b2) + u(a1 @ b1) + u(a2 @ b0)
            c3 = u(a0 @ b3) + u(a1 @ b2) + u(a2 @ b1) + u(a3 @ b0)
        res = (
            c0
            + (c1 << jnp.uint64(16))
            + (c2 << jnp.uint64(32))
            + (c3 << jnp.uint64(48))
        )
        return jax.lax.bitcast_convert_type(res, DATATYPE)


def _gpu_has_fast_fp64() -> bool:
    """Return True if the primary GPU has unthrottled datacenter FP64 cores.

    Datacenter GPUs have a 1:2 FP64:FP32 throughput ratio (e.g., NVIDIA V100,
    A100, H100, H200, B100, B200, GH200). Returns False on inference/consumer
    GPUs (e.g., Tesla T4, L4, L40, A10, RTX, GTX) where FP64 is throttled to
    1:32 or 1:64 of FP32 throughput and INT8 Tensor Cores are >10x faster.
    """
    try:
        devs = jax.devices("gpu")
        if not devs:
            return False
        kind = str(getattr(devs[0], "device_kind", "")).upper()
        return any(
            tag in kind
            for tag in (
                "V100",
                "A100",
                "A800",
                "H100",
                "H800",
                "H200",
                "GH200",
                "B100",
                "B200",
                "MI2",
                "MI3",
            )
        )
    except Exception:
        return False


def _use_int8_matmul():
    """True if ring matmuls should use int8 limbs (trace-time decision)."""
    if _MATMUL_IMPL == "int8":
        return True
    if _MATMUL_IMPL == "f64":
        return False
    backend = jax.default_backend()
    if backend == "tpu":
        return True
    if backend == "gpu":
        return not _gpu_has_fast_fp64()
    return False


def _int8_digits(x):
    """Split int64 `x` into 8 balanced radix-256 digits in [-128, 127].

    Satisfies sum_i d_i * 256^i == x (mod 2^64). The final carry out of digit
    7 vanishes mod 2^64.
    """
    u = jax.lax.bitcast_convert_type(x, jnp.uint64)
    carry = jnp.zeros(x.shape, dtype=jnp.int32)
    digits = []
    for i in range(8):
        byte = ((u >> jnp.uint64(8 * i)) & jnp.uint64(0xFF)).astype(
            jnp.int32
        ) + carry
        hi = byte >= 128
        digits.append(jnp.where(hi, byte - 256, byte).astype(jnp.int8))
        carry = hi.astype(jnp.int32)
    return digits


def _int64_matmul_int8(a, b):
    """Exact mod-2^64 matmul for a single chunk using int8 GEMMs.

    Uses only int8 x int8 -> int32 GEMMs (native on the TPU MXU; no float64
    or int64 GEMMs) for chunks with K <= _MATMUL_MAX_K_INT8.

    With a = sum_i A_i 256^i and b = sum_j B_j 256^j, only digit pairs with
    i + j < 8 survive mod 2^64. Diagonal s is computed as one GEMM by
    concatenating [A_0 .. A_s] along K against [B_s .. B_0], i.e. 8 GEMMs /
    36 digit products total.
    """
    da, db = _int8_digits(a), _int8_digits(b)
    b_axis = b.ndim - 2 if b.ndim >= 2 else 0
    res = None
    for s in range(8):
        lhs = jnp.concatenate([da[i] for i in range(s + 1)], axis=-1)
        rhs = jnp.concatenate([db[s - i] for i in range(s + 1)], axis=b_axis)
        c = jnp.matmul(lhs, rhs, preferred_element_type=jnp.int32).astype(
            DATATYPE
        )
        term = (
            c
            if s == 0
            else jax.lax.shift_left(c, jnp.asarray(8 * s, dtype=DATATYPE))
        )
        res = (
            term if res is None else res + term
        )  # int64 addition wraps mod 2^64
    return res


def _ring_conv(a, b, **conv_kwargs):
    """Exact mod-2^64 `jax.lax.conv_general_dilated` on int64 shares.

    Uses the native int64 convolution, or int8 digit convolutions (see
    `_int64_matmul_int8`) when `_use_int8_matmul()` (TPU has no 64-bit
    convolution hardware).

    On the int8 path a grouped convolution runs as one ungrouped convolution
    per group (int8 grouped convolutions were observed to be inexact on TPU),
    and the contraction K = C_in * prod(kernel spatial dims) is split over
    input channels into chunks of at most _MATMUL_MAX_K_INT8 so the int32
    accumulators cannot overflow.
    """
    if not _use_int8_matmul():
        return jax.lax.conv_general_dilated(a, b, **conv_kwargs)
    groups = conv_kwargs.get("feature_group_count", 1)
    if groups != 1:
        kw = dict(conv_kwargs, feature_group_count=1)
        cin_g, cout_g = b.shape[1], b.shape[0] // groups
        return jnp.concatenate(
            [
                _ring_conv(
                    jax.lax.slice_in_dim(a, g * cin_g, (g + 1) * cin_g, axis=1),
                    jax.lax.slice_in_dim(
                        b, g * cout_g, (g + 1) * cout_g, axis=0
                    ),
                    **kw,
                )
                for g in range(groups)
            ],
            axis=1,
        )
    spatial = int(np.prod(b.shape[2:]))
    if b.shape[1] * spatial <= _MATMUL_MAX_K_INT8:
        return _int64_conv_int8(a, b, conv_kwargs)
    # Split input channels: conv is linear in the channel sum.
    c_chunk = max(1, _MATMUL_MAX_K_INT8 // spatial)
    res = None
    for start in range(0, b.shape[1], c_chunk):
        stop = min(start + c_chunk, b.shape[1])
        part = _int64_conv_int8(
            jax.lax.slice_in_dim(a, start, stop, axis=1),
            jax.lax.slice_in_dim(b, start, stop, axis=1),
            conv_kwargs,
        )
        res = part if res is None else res + part
    return res


def _int64_conv_int8(a, b, conv_kwargs):
    """Single-chunk ungrouped int8-digit ring convolution.

    Like `_int64_matmul_int8`, diagonal s = i + j < 8 is one int8 x int8 ->
    int32 conv over the channel-concatenation of its s + 1 digit pairs (8
    convs total).
    """
    da, db = _int8_digits(a), _int8_digits(b)
    res = None
    for s in range(8):
        lhs = jnp.concatenate([da[i] for i in range(s + 1)], axis=1)
        rhs = jnp.concatenate([db[s - i] for i in range(s + 1)], axis=1)
        c = jax.lax.conv_general_dilated(
            lhs, rhs, preferred_element_type=jnp.int32, **conv_kwargs
        ).astype(DATATYPE)
        term = (
            c
            if s == 0
            else jax.lax.shift_left(c, jnp.asarray(8 * s, dtype=DATATYPE))
        )
        res = term if res is None else res + term
    return res


def _eval_ring_op(op, a, b, *args, **kwargs):
    """Evaluate a ring operation on int64 JAX arrays."""
    if op == "mul":
        return a * b
    elif op == "matmul":
        return _int64_matmul(a, b)
    elif op == "conv1d":
        stride = kwargs.get("stride", args[0] if len(args) > 0 else 1)
        padding = kwargs.get("padding", args[1] if len(args) > 1 else 0)
        dilation = kwargs.get("dilation", args[2] if len(args) > 2 else 1)
        groups = kwargs.get("groups", args[3] if len(args) > 3 else 1)
        s = (stride,) if isinstance(stride, int) else tuple(stride)
        p = (
            [(padding, padding)]
            if isinstance(padding, int)
            else [(padding[0], padding[0])]
        )
        d = (dilation,) if isinstance(dilation, int) else tuple(dilation)
        return _ring_conv(
            a,
            b,
            window_strides=s,
            padding=p,
            rhs_dilation=d,
            feature_group_count=groups,
            dimension_numbers=("NCH", "OIH", "NCH"),
        )
    elif op == "conv2d":
        stride = kwargs.get("stride", args[0] if len(args) > 0 else 1)
        padding = kwargs.get("padding", args[1] if len(args) > 1 else 0)
        dilation = kwargs.get("dilation", args[2] if len(args) > 2 else 1)
        groups = kwargs.get("groups", args[3] if len(args) > 3 else 1)
        s = (stride, stride) if isinstance(stride, int) else tuple(stride)
        if isinstance(padding, int):
            p = [(padding, padding), (padding, padding)]
        else:
            p = [(padding[0], padding[0]), (padding[1], padding[1])]
        d = (
            (dilation, dilation)
            if isinstance(dilation, int)
            else tuple(dilation)
        )
        return _ring_conv(
            a,
            b,
            window_strides=s,
            padding=p,
            rhs_dilation=d,
            feature_group_count=groups,
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )
    else:
        raise ValueError(f"Unsupported ring operation: {op}")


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


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _tfp_mul_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = a * b
        return diff_a + a, diff_b + b, diff_c + c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _tfp_matmul_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = _int64_matmul(a, b)
        return diff_a + a, diff_b + b, diff_c + c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("s0_shape", "c_shape", "is_rank0"))
def _tfp_linear_matmul_jit(
    w_plain, c_loc, c0, c1, s_loc, s0, s1, s0_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_c = diff_all[n0:].reshape(c_shape)
    if is_rank0:
        a = _sm64_raw(s_loc, c_loc, s0_shape)
        c = _int64_matmul(a, w_plain)
        return diff_a + a, diff_c + c
    return diff_a, diff_c


@prng_jit(static_argnames=("s0_shape", "c_shape", "is_rank0"))
def _tfp_linear_mul_jit(
    w_plain, c_loc, c0, c1, s_loc, s0, s1, s0_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_c = diff_all[n0:].reshape(c_shape)
    if is_rank0:
        a = _sm64_raw(s_loc, c_loc, s0_shape)
        c = a * w_plain
        return diff_a + a, diff_c + c
    return diff_a, diff_c


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_mul_triple_and_pre_jit(
    x_share, y_share, c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0
):
    diff = _sm64_raw(s0, c0, (3, *shape)) - _sm64_raw(s1, c1, (3, *shape))
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (2, *shape))
        a_sh = diff[0] + ab[0]
        b_sh = diff[1] + ab[1]
        c_sh = diff[2] + ab[0] * ab[1]
    else:
        a_sh, b_sh, c_sh = diff[0], diff[1], diff[2]
    ed_share = jnp.stack([x_share - a_sh, y_share - b_sh], axis=0)
    return ed_share, a_sh, b_sh, c_sh


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_square_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    diff = _sm64_raw(s0, c0, (2, *shape)) - _sm64_raw(s1, c1, (2, *shape))
    if is_rank0:
        r = _sm64_raw(s_loc, c_loc, shape)
        return diff[0] + r, diff[1] + (r * r)
    return diff[0], diff[1]


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_square_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0
):
    diff = _sm64_raw(s0, c0, (2, *shape)) - _sm64_raw(s1, c1, (2, *shape))
    if is_rank0:
        r = _sm64_raw(s_loc, c_loc, shape)
        r_sh = diff[0] + r
        r2_sh = diff[1] + (r * r)
    else:
        r_sh, r2_sh = diff[0], diff[1]
    return x_share - r_sh, r_sh, r2_sh


@prng_jit(static_argnames=("s0_shape", "s1_shape", "c_shape", "is_rank0"))
def _tfp_binary_triple_jit(
    c_loc, c0, c1, s_loc, s0, s1, s0_shape, s1_shape, c_shape, is_rank0
):
    n0 = int(np.prod(s0_shape)) if len(s0_shape) > 0 else 1
    n1 = int(np.prod(s1_shape)) if len(s1_shape) > 0 else 1
    n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
    tot = n0 + n1 + n2
    diff_all = _sm64_raw(s0, c0, (tot,)) ^ _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n0].reshape(s0_shape)
    diff_b = diff_all[n0 : n0 + n1].reshape(s1_shape)
    diff_c = diff_all[n0 + n1 :].reshape(c_shape)
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (n0 + n1,))
        a = ab[:n0].reshape(s0_shape)
        b = ab[n0:].reshape(s1_shape)
        c = a & b
        return diff_a ^ a, diff_b ^ b, diff_c ^ c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("shape", "k_rounds", "is_rank0"))
def _tfp_spk_triples_jit(
    c_loc, c0, c1, s_loc, s0, s1, shape, k_rounds, is_rank0
):
    a_shape = (k_rounds,) + shape
    b_shape = (k_rounds, 2) + shape
    n_a = int(np.prod(a_shape))
    n_b = int(np.prod(b_shape))
    tot = n_a + 2 * n_b
    diff_all = _sm64_raw(s0, c0, (tot,)) ^ _sm64_raw(s1, c1, (tot,))
    diff_a = diff_all[:n_a].reshape(a_shape)
    diff_b = diff_all[n_a : n_a + n_b].reshape(b_shape)
    diff_c = diff_all[n_a + n_b :].reshape(b_shape)
    if is_rank0:
        ab = _sm64_raw(s_loc, c_loc, (n_a + n_b,))
        a = ab[:n_a].reshape(a_shape)
        b = ab[n_a:].reshape(b_shape)
        c = a[:, None] & b
        return diff_a ^ a, diff_b ^ b, diff_c ^ c
    return diff_a, diff_b, diff_c


@prng_jit(static_argnames=("shape", "k_rounds", "is_rank0"))
def _tfp_ltz_rng_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, k_rounds, is_rank0
):
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    a_shape = (k_rounds,) + shape
    b_shape = (k_rounds, 2) + shape
    n_a = k_rounds * n
    n_b = k_rounds * 2 * n
    tot_bin = 3 * n + n_a + 2 * n_b
    tot_all = tot_bin + 2 * n

    u0 = _sm64_raw(s0, c0, (tot_all,))
    u1 = _sm64_raw(s1, c1, (tot_all,))
    diff_xor = u0 ^ u1
    diff_rA = (u0[tot_bin : tot_bin + n] - u1[tot_bin : tot_bin + n]).reshape(
        shape
    )
    diff_rB = diff_xor[tot_bin + n : tot_bin + 2 * n].reshape(shape)

    diff_a0 = diff_xor[:n].reshape(shape)
    diff_b0 = diff_xor[n : 2 * n].reshape(shape)
    diff_c0 = diff_xor[2 * n : 3 * n].reshape(shape)
    off = 3 * n
    diff_a = diff_xor[off : off + n_a].reshape(a_shape)
    diff_b = diff_xor[off + n_a : off + n_a + n_b].reshape(b_shape)
    diff_c = diff_xor[off + n_a + n_b : tot_bin].reshape(b_shape)

    if is_rank0:
        loc = _sm64_raw(s_loc, c_loc, (2 * n + n_a + n_b + n,))
        a0 = loc[:n].reshape(shape)
        b0 = loc[n : 2 * n].reshape(shape)
        c0 = a0 & b0
        a_spk = loc[2 * n : 2 * n + n_a].reshape(a_shape)
        b_spk = loc[2 * n + n_a : 2 * n + n_a + n_b].reshape(b_shape)
        c_spk = a_spk[:, None] & b_spk
        r_bit = loc[2 * n + n_a + n_b :].reshape(shape) & jnp.int64(1)

        a0_sh = diff_a0 ^ a0
        b0_sh = diff_b0 ^ b0
        c0_sh = diff_c0 ^ c0
        a_all = diff_a ^ a_spk
        b_all = diff_b ^ b_spk
        c_all = diff_c ^ c_spk
        rA_sh = diff_rA + r_bit
        rB_sh = diff_rB ^ r_bit
        ed_share = jnp.stack([x_share ^ a0_sh, b0_sh], axis=0)
    else:
        a0_sh, b0_sh, c0_sh = diff_a0, diff_b0, diff_c0
        a_all, b_all, c_all = diff_a, diff_b, diff_c
        rA_sh, rB_sh = diff_rA, diff_rB
        ed_share = jnp.stack([a0_sh, x_share ^ b0_sh], axis=0)

    return ed_share, a0_sh, b0_sh, c0_sh, a_all, b_all, c_all, rA_sh, rB_sh


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_b2a_rng_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    u0 = _sm64_raw(s0, c0, (2, *shape))
    u1 = _sm64_raw(s1, c1, (2, *shape))
    diff_a = u0[0] - u1[0]
    diff_b = u0[1] ^ u1[1]
    if is_rank0:
        r = _sm64_raw(s_loc, c_loc, shape) & jnp.int64(1)
        return diff_a + r, diff_b ^ r
    return diff_a, diff_b


@prng_jit(static_argnames=("shape", "is_rank0"))
def _tfp_wrap_rng_jit(c_loc, c0, c1, s_loc, s0, s1, shape, is_rank0):
    diff = _sm64_raw(s0, c0, (2, *shape)) - _sm64_raw(s1, c1, (2, *shape))
    if is_rank0:
        r_loc = _sm64_raw(s_loc, c_loc, shape)
        r0 = diff[0] + r_loc
        r1 = -diff[0]
        theta_r = ((r0 > 0) & (r1 > 0) & (r_loc < 0)).astype(DATATYPE) - (
            (r0 < 0) & (r1 < 0) & (r_loc > 0)
        ).astype(DATATYPE)
        return r0, diff[1] + theta_r
    return diff[0], diff[1]


@prng_jit(static_argnames=("t_shape", "lut_size", "is_rank0"))
def _tfp_one_hot_jit(c_loc, c0, c1, s_loc, s0, s1, t_shape, lut_size, is_rank0):
    n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
    oh_shape = (n_elem, lut_size)
    tot = n_elem + n_elem * lut_size
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_r = diff_all[:n_elem].reshape(t_shape)
    diff_oh = diff_all[n_elem:].reshape(oh_shape)
    if is_rank0:
        # The additive mask r must be (statistically) uniform over a range much
        # larger than |x| so that opening z = x - r hides x. We draw r uniformly
        # from [0, 2^61): this hides any |x| << 2^61 with statistical distance
        # |x| / 2^61, and since x - r never wraps mod 2^64, (x - r) mod lut_size
        # stays exact for every LUT size (power of two or not).
        r = _sm64_raw(s_loc, c_loc, t_shape) & jnp.int64((1 << 61) - 1)
        r_clear = r % jnp.int64(lut_size)
        r_share = diff_r + r
        oh_share = diff_oh.at[jnp.arange(n_elem), r_clear.reshape(-1)].add(1)
        return r_share, oh_share
    return diff_r, diff_oh


@prng_jit(static_argnames=("shape", "l_minus_m", "m", "is_rank0"))
def _tfp_egk_rng_jit(
    c_loc, c0, c1, s_loc, s0, s1, shape, l_minus_m, m, is_rank0
):
    diff = _sm64_raw(s0, c0, (3, *shape)) - _sm64_raw(s1, c1, (3, *shape))
    if is_rank0:
        loc = _sm64_raw(s_loc, c_loc, (3, *shape))
        r = loc[0] & jnp.int64((1 << l_minus_m) - 1)
        rp = loc[1] & jnp.int64((1 << m) - 1)
        b = loc[2] & jnp.int64(1)
        return diff[0] + r, diff[1] + rp, diff[2] + b
    return diff[0], diff[1], diff[2]


@prng_jit(static_argnames=("shape", "l_bits", "m", "is_rank0"))
def _tfp_egk_rng_and_pre_jit(
    x_share, c_loc, c0, c1, s_loc, s0, s1, shape, l_bits, m, is_rank0
):
    l_minus_m = l_bits - m
    diff = _sm64_raw(s0, c0, (3, *shape)) - _sm64_raw(s1, c1, (3, *shape))
    if is_rank0:
        loc = _sm64_raw(s_loc, c_loc, (3, *shape))
        r_sh = diff[0] + (loc[0] & jnp.int64((1 << l_minus_m) - 1))
        rp_sh = diff[1] + (loc[1] & jnp.int64((1 << m) - 1))
        b_sh = diff[2] + (loc[2] & jnp.int64(1))
        a_p = x_share + (jnp.int64(1) << (l_bits - 1))
    else:
        r_sh, rp_sh, b_sh = diff[0], diff[1], diff[2]
        a_p = x_share
    rpp = (jnp.int64(1) << m) * r_sh + rp_sh
    enc_c_share = (jnp.int64(1) << (64 - l_bits - 1)) * (
        a_p + (jnp.int64(1) << l_bits) * b_sh + rpp
    )
    return enc_c_share, r_sh, b_sh


@functools.partial(
    jax.jit,
    static_argnames=(
        "shape",
        "period_scaled",
        "period_f",
        "terms",
        "scale",
        "is_rank0",
    ),
)
def _tfp_trig_triple_jit(
    c_loc,
    c0,
    c1,
    s_loc,
    s0,
    s1,
    shape,
    period_scaled,
    period_f,
    terms,
    scale,
    is_rank0,
):
    n0 = int(np.prod(shape)) if len(shape) > 0 else 1
    uv_shape = (terms,) + shape
    n_uv = terms * n0
    tot = n0 + 2 * n_uv
    diff_all = _sm64_raw(s0, c0, (tot,)) - _sm64_raw(s1, c1, (tot,))
    diff_t = diff_all[:n0].reshape(shape)
    diff_u = diff_all[n0 : n0 + n_uv].reshape(uv_shape)
    diff_v = diff_all[n0 + n_uv :].reshape(uv_shape)
    if is_rank0:
        t = _sm64_raw(s_loc, c_loc, shape) & jnp.int64((1 << 61) - 1)
        t_mod = jnp.mod(t, jnp.int64(period_scaled)).astype(
            jnp.float32
        ) / jnp.float32(scale)
        ks = jnp.arange(1, terms + 1, dtype=jnp.float32) * jnp.float32(
            2.0 * np.pi / period_f
        )
        angles = jnp.tensordot(ks, t_mod, axes=0)
        u = jnp.round(jnp.sin(angles) * jnp.float32(scale)).astype(DATATYPE)
        v = jnp.round(jnp.cos(angles) * jnp.float32(scale)).astype(DATATYPE)
        return diff_t + t, diff_u + u, diff_v + v
    return diff_t, diff_u, diff_v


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


class TrustedFirstParty(TupleProvider):
    """Trusted First Party (party 0) provider for correlated randomness."""

    NAME = "TFP"

    def generate_additive_triple(
        self, size0, size1, op="mul", device=None, *args, **kwargs
    ):
        """Generate an arithmetic Beaver triple `(a, b, c = op(a, b))`."""
        s0, s1 = tuple(size0), tuple(size1)
        is_rank0 = self.rank == 0
        if op == "mul":
            c_shape = jnp.broadcast_shapes(s0, s1)
            _acct_preproc(
                64
                * (int(np.prod(s0)) + int(np.prod(s1)) + int(np.prod(c_shape)))
            )
            if use_fused_kernels():
                n0 = int(np.prod(s0)) if len(s0) > 0 else 1
                n1 = int(np.prod(s1)) if len(s1) > 0 else 1
                n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
                c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                    n0 + n1 + n2, n0 + n1 if is_rank0 else 0
                )
                shares = _tfp_mul_triple_jit(
                    c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
                )
                return _wrap_shares(
                    shares,
                    ("arithmetic", "arithmetic", "arithmetic"),
                    device=device,
                )
            if is_rank0:
                a_np = generate_random_ring_element_np(s0, device=device)
                b_np = generate_random_ring_element_np(s1, device=device)
                c_np = a_np * b_np
                tensors = [a_np, b_np, c_np]
            else:
                tensors = [None, None, None]
            return tuple(
                _share_batch_np(
                    tensors,
                    (s0, s1, c_shape),
                    ("arithmetic", "arithmetic", "arithmetic"),
                    device=device,
                )
            )

        if op == "matmul":
            c_shape = jnp.broadcast_shapes(s0[:-2], s1[:-2]) + (s0[-2], s1[-1])
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n1 = int(np.prod(s1)) if len(s1) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n1 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n1 + n2, n0 + n1 if is_rank0 else 0
            )
            shares = _tfp_matmul_triple_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
            )
            return _wrap_shares(
                shares,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )

        if is_rank0:
            dev_a = device[0] if isinstance(device, (tuple, list)) else device
            dev_b = device[1] if isinstance(device, (tuple, list)) else device
            a = generate_random_ring_element(s0, device=dev_a)
            b = generate_random_ring_element(s1, device=dev_b)
            c = _eval_ring_op(op, a, b, *args, **kwargs)
            tensors = [a, b, c]
            c_shape = c.shape
        else:
            tensors = [None, None, None]
            a_dummy = jnp.zeros(s0, dtype=DATATYPE)
            b_dummy = jnp.zeros(s1, dtype=DATATYPE)
            c_shape = _eval_ring_op(op, a_dummy, b_dummy, *args, **kwargs).shape
        shapes = (s0, s1, c_shape)
        _acct_preproc(64 * sum(int(np.prod(s)) for s in shapes))
        return tuple(
            _share_batch(
                tensors,
                shapes,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        )

    def square(self, size, device=None):
        """Generate a Beaver square tuple `(r, r^2)`."""
        shape = tuple(size)
        is_rank0 = self.rank == 0
        _acct_preproc(64 * 2 * int(np.prod(shape)))
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                2 * n, n if is_rank0 else 0
            )
            shares = _tfp_square_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )
        if is_rank0:
            r_np = generate_random_ring_element_np(shape, device=device)
            r2_np = r_np * r_np
            tensors = [r_np, r2_np]
        else:
            tensors = [None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (shape, shape),
                ("arithmetic", "arithmetic"),
                device=device,
            )
        )

    def generate_binary_triple(self, size0, size1, device=None):
        """Generate a binary Beaver triple `(a, b, a & b)`."""
        s0, s1 = tuple(size0), tuple(size1)
        c_shape = jnp.broadcast_shapes(s0, s1)
        is_rank0 = self.rank == 0
        _acct_preproc(
            64 * (int(np.prod(s0)) + int(np.prod(s1)) + int(np.prod(c_shape)))
        )
        if use_fused_kernels():
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n1 = int(np.prod(s1)) if len(s1) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n1 + n2, n0 + n1 if is_rank0 else 0
            )
            shares = _tfp_binary_triple_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, s0, s1, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("binary", "binary", "binary"), device=device
            )
        if is_rank0:
            a_np = generate_kbit_random_tensor_np(s0, device=device)
            b_np = generate_kbit_random_tensor_np(s1, device=device)
            c_np = a_np & b_np
            tensors = [a_np, b_np, c_np]
        else:
            tensors = [None, None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (s0, s1, c_shape),
                ("binary", "binary", "binary"),
                device=device,
            )
        )

    def generate_spk_triples(self, shape, k_rounds=6, device=None):
        """Generate batched binary triples for SPK prefix-AND evaluation."""
        s = tuple(shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(s)) if len(s) > 0 else 1
        n_a = k_rounds * n
        n_b = k_rounds * 2 * n
        _acct_preproc(64 * (n_a + 2 * n_b))
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n_a + 2 * n_b, (n_a + n_b) if is_rank0 else 0
        )
        a_sh, b_sh, c_sh = _tfp_spk_triples_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, s, k_rounds, is_rank0
        )
        return (
            to_jax(a_sh, device=device, dtype=DATATYPE),
            to_jax(b_sh, device=device, dtype=DATATYPE),
            to_jax(c_sh, device=device, dtype=DATATYPE),
        )

    def generate_ltz_rng_and_pre(self, x_share, k_rounds=6):
        """Generate LTZ preprocessing and precompute the masked input."""
        s = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(s)) if len(s) > 0 else 1
        n_a = k_rounds * n
        n_b = k_rounds * 2 * n
        tot_przs = 5 * n + n_a + 2 * n_b
        tot_loc = (3 * n + n_a + n_b) if is_rank0 else 0
        _acct_preproc(64 * tot_przs)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(tot_przs, tot_loc)
        return _tfp_ltz_rng_and_pre_jit(
            x_share, c_loc, c0, c1, s_loc, sd0, sd1, s, k_rounds, is_rank0
        )

    def generate_mul_triple_and_pre(self, x_share, y_share):
        """Generate a multiplication triple and precompute `(x - a, y - b)`."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        _acct_preproc(64 * 3 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            3 * n, 2 * n if is_rank0 else 0
        )
        return _tfp_mul_triple_and_pre_jit(
            x_share, y_share, c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
        )

    def square_and_pre(self, x_share):
        """Generate a square tuple and precompute `x - r`."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        _acct_preproc(64 * 2 * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            2 * n, n if is_rank0 else 0
        )
        return _tfp_square_and_pre_jit(
            x_share, c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
        )

    def egk_rng_and_pre(self, x_share, l_bits, m):
        """Generate EGK truncation masks and precompute the masked input."""
        shape = tuple(x_share.shape)
        is_rank0 = self.rank == 0
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        # r (l_bits - m bits), r' (m bits), b (1 bit)
        _acct_preproc((int(l_bits) + 1) * n)
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            3 * n, 3 * n if is_rank0 else 0
        )
        return _tfp_egk_rng_and_pre_jit(
            x_share,
            c_loc,
            c0,
            c1,
            s_loc,
            sd0,
            sd1,
            shape,
            int(l_bits),
            int(m),
            is_rank0,
        )

    def wrap_rng(self, size, device=None):
        """Generate a random ring element `r` and its wrap count `theta_r`."""
        from prix.array import Array

        num_parties = comm.get().get_world_size()
        if num_parties == 2:
            shape = tuple(size)
            is_rank0 = self.rank == 0
            _acct_preproc(64 * 2 * int(np.prod(shape)))
            if use_fused_kernels():
                n = int(np.prod(shape)) if len(shape) > 0 else 1
                c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                    2 * n, n if is_rank0 else 0
                )
                shares = _tfp_wrap_rng_jit(
                    c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
                )
                return _wrap_shares(
                    shares, ("arithmetic", "arithmetic"), device=device
                )
            diff_r = _przs_np(shape, "arithmetic")
            diff_theta = _przs_np(shape, "arithmetic")
            if is_rank0:
                r_loc = generate_random_ring_element_np(shape, device=device)
                r0 = diff_r + r_loc
                r1 = -diff_r
                theta_r = ((r0 > 0) & (r1 > 0) & (r_loc < 0)).astype(
                    np.int64
                ) - ((r0 < 0) & (r1 < 0) & (r_loc > 0)).astype(np.int64)
                shares = (r0, diff_theta + theta_r)
            else:
                shares = (diff_r, diff_theta)
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )

        if self.rank == 0:
            r = [
                generate_random_ring_element(size, device=device)
                for _ in range(num_parties)
            ]
            theta_r = count_wraps(r)
        else:
            r = None
            theta_r = jnp.zeros(size, dtype=DATATYPE)

        shares = comm.get().scatter(r, 0)
        r_shared = Array.from_shares(shares, precision=0, device=device)
        theta_r_shared = Array(theta_r, precision=0, src=0, device=device)
        return r_shared, theta_r_shared

    def B2A_rng(self, size, device=None):  # noqa: N802
        """Generate correlated arithmetic and binary shares of a random bit."""
        shape = tuple(size)
        is_rank0 = self.rank == 0
        _acct_preproc(65 * int(np.prod(shape)))  # 1 ring share + 1 binary share
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                2 * n, n if is_rank0 else 0
            )
            shares = _tfp_b2a_rng_jit(
                c_loc, c0, c1, s_loc, sd0, sd1, shape, is_rank0
            )
            return _wrap_shares(shares, ("arithmetic", "binary"), device=device)
        if is_rank0:
            r_np = generate_kbit_random_tensor_np(
                shape, bitlength=1, device=device
            )
            tensors = [r_np, r_np]
        else:
            tensors = [None, None]
        return tuple(
            _share_batch_np(
                tensors, (shape, shape), ("arithmetic", "binary"), device=device
            )
        )

    def generate_one_hot(self, tensor_size, lut_size, device=None):
        """Generate a random mask `r` and one-hot shares of `r mod lut_size`."""
        t_shape = tuple(tensor_size)
        n_elem = int(np.prod(t_shape)) if len(t_shape) > 0 else 1
        lut_sz = int(lut_size)
        is_rank0 = self.rank == 0
        _acct_preproc(64 * (n_elem + n_elem * lut_sz))
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n_elem + n_elem * lut_sz, n_elem if is_rank0 else 0
        )
        r_sh, oh_sh = _tfp_one_hot_jit(
            c_loc, c0, c1, s_loc, sd0, sd1, t_shape, lut_sz, is_rank0
        )
        return _wrap_shares(
            (r_sh, oh_sh),
            ("arithmetic", "arithmetic"),
            device=(device, replicated_device(device)),
        )

    def egk_trunc_pr_rng(self, size, l_bits, m, device=None):
        """Generate EGK probabilistic truncation masks `(r, r_prime, b)`."""
        shape = tuple(size)
        is_rank0 = self.rank == 0
        # r (l_bits - m bits), r' (m bits), b (1 bit)
        _acct_preproc((int(l_bits) + 1) * int(np.prod(shape)))
        if use_fused_kernels():
            n = int(np.prod(shape)) if len(shape) > 0 else 1
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                3 * n, 3 * n if is_rank0 else 0
            )
            shares = _tfp_egk_rng_jit(
                c_loc,
                c0,
                c1,
                s_loc,
                sd0,
                sd1,
                shape,
                int(l_bits - m),
                int(m),
                is_rank0,
            )
            return _wrap_shares(
                shares,
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        if is_rank0:
            r_np = generate_kbit_random_tensor_np(
                shape, bitlength=l_bits - m, device=device
            )
            rp_np = generate_kbit_random_tensor_np(
                shape, bitlength=m, device=device
            )
            b_np = generate_kbit_random_tensor_np(
                shape, bitlength=1, device=device
            )
            tensors = [r_np, rp_np, b_np]
        else:
            tensors = [None, None, None]
        return tuple(
            _share_batch_np(
                tensors,
                (shape, shape, shape),
                ("arithmetic", "arithmetic", "arithmetic"),
                device=device,
            )
        )

    def generate_permutation(self, tensor_size, device=None):
        """Generate a random permutation shared by all MPC parties."""
        # Shared by all MPC parties (via the jointly-seeded "global" generator)
        # but unknown to the TTP / Fission evaluators; fresh on every call.
        import prix

        gen = prix.generators.get("global")
        if gen is None:
            raise RuntimeError(
                "prix.init() must be called before generating permutations"
            )
        return generate_permutation(tensor_size, generator=gen, device=device)

    def generate_trig_triple(self, size, period, terms, device=None):
        """Generate trigonometric triple `(t, sin(k*t), cos(k*t))`."""
        shape = tuple(size)
        n0 = int(np.prod(shape)) if len(shape) > 0 else 1
        terms_int = int(terms)
        n_uv = terms_int * n0
        prec = int(cfg.encoder.precision_bits)
        scale = 1 << prec
        period_f = float(period)
        period_scaled = int(round(period_f * scale))
        is_rank0 = self.rank == 0
        _acct_preproc(64 * (n0 + 2 * n_uv))
        c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
            n0 + 2 * n_uv, n0 if is_rank0 else 0
        )
        shares = _tfp_trig_triple_jit(
            c_loc,
            c0,
            c1,
            s_loc,
            sd0,
            sd1,
            shape,
            period_scaled,
            period_f,
            terms_int,
            scale,
            is_rank0,
        )
        return _wrap_shares(
            shares,
            ("arithmetic", "arithmetic", "arithmetic"),
            device=device,
            precision=prec,
        )

    def generate_linear_triple(
        self,
        size0,
        size1,
        op="matmul",
        device=None,
        _w_plain=None,
        _wview=None,
        _dev_b=None,
        *args,
        _w_src=0,
        **kwargs,
    ):
        """Generate a static-weight linear correlation `(a, c = op(a, W))`.

        `W` is a model weight parameter of shape `size1`. Only `a` and `c` are
        shared; in the online phase, only `x - a` is opened (0 online bytes for
        W).

        The simulated dealer's role is played by the party that holds W in
        plaintext, rank `_w_src` (the public `src` of `.encrypt(src=...)`); it
        draws `a` locally and adds a.W to its share of `c`. Every party must
        pass the same `_w_src`.
        """
        s0, s1 = tuple(size0), tuple(size1)
        # "is_rank0" below means "plays the dealer for this weight"
        # (the plaintext holder).
        is_rank0 = self.rank == int(_w_src or 0)
        dev_a = device[0] if isinstance(device, (tuple, list)) else device
        dev_b = _dev_b if _dev_b is not None else dev_a
        if op == "matmul":
            c_shape = jnp.broadcast_shapes(s0[:-2], s1[:-2]) + (s0[-2], s1[-1])
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n2, n0 if is_rank0 else 0
            )
            w_arg = (
                _w_plain
                if (is_rank0 and _w_plain is not None)
                else to_jax(
                    jnp.zeros(s1, dtype=DATATYPE), device=dev_b, dtype=DATATYPE
                )
            )
            shares = _tfp_linear_matmul_jit(
                w_arg, c_loc, c0, c1, s_loc, sd0, sd1, s0, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )

        if op == "mul":
            c_shape = jnp.broadcast_shapes(s0, s1)
            n0 = int(np.prod(s0)) if len(s0) > 0 else 1
            n2 = int(np.prod(c_shape)) if len(c_shape) > 0 else 1
            _acct_preproc(64 * (n0 + n2))
            c_loc, c0, c1, s_loc, sd0, sd1 = _get_prng_offsets(
                n0 + n2, n0 if is_rank0 else 0
            )
            w_arg = (
                _w_plain
                if (is_rank0 and _w_plain is not None)
                else to_jax(
                    jnp.zeros(s1, dtype=DATATYPE), device=dev_b, dtype=DATATYPE
                )
            )
            shares = _tfp_linear_mul_jit(
                w_arg, c_loc, c0, c1, s_loc, sd0, sd1, s0, c_shape, is_rank0
            )
            return _wrap_shares(
                shares, ("arithmetic", "arithmetic"), device=device
            )

        if is_rank0:
            a = generate_random_ring_element(s0, device=dev_a)
            w_arg = (
                _w_plain
                if _w_plain is not None
                else to_jax(
                    jnp.zeros(s1, dtype=DATATYPE), device=dev_b, dtype=DATATYPE
                )
            )
            c = _eval_ring_op(op, a, w_arg, *args, **kwargs)
            tensors = [a, c]
            c_shape = c.shape
        else:
            tensors = [None, None]
            a_dummy = jnp.zeros(s0, dtype=DATATYPE)
            b_dummy = jnp.zeros(s1, dtype=DATATYPE)
            c_shape = _eval_ring_op(op, a_dummy, b_dummy, *args, **kwargs).shape
        return tuple(
            _share_batch(
                tensors,
                (s0, c_shape),
                ("arithmetic", "arithmetic"),
                device=device,
                src=int(_w_src or 0),
            )
        )

    def generate_dcf_key(self, size, nbits=63, mode="ltz", device=None):
        """Generate correlated FSS/DCF comparison keys and masks.

        Supports `mode` in ('ltz', 'relu', 'ltz_abs_lt').
        """
        import prix
        from prix.fss import _tfp_dcf_key_jit
        from prix.fss import fss_prg_lanes

        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        lanes = fss_prg_lanes()
        s_glob, c_glob = g_glob.next_offset((4 + 2 * (lanes - 1)) * n)
        k_przs = 4 if mode == "ltz" else (5 if mode == "relu" else 7)
        s0, c0 = g0.next_offset(k_przs * n)
        s1, c1 = g1.next_offset(k_przs * n)
        # Key: nbits-level DPF CWs + r_in share + msb(r) bit + B2A masks
        # (rA, rB) [+ w = rA * r_in].
        if mode == "ltz":
            _acct_fss_key(n, dpf_levels=int(nbits), ring_elems=2, bit_elems=2)
        elif mode == "relu":
            _acct_fss_key(n, dpf_levels=int(nbits), ring_elems=3, bit_elems=2)
        else:
            _acct_fss_key(n, dpf_levels=int(nbits), ring_elems=4, bit_elems=3)
        outs = _tfp_dcf_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(nbits),
            str(mode),
            is_rank0,
            lanes,
        )
        return _place_tuple(outs, shape, device=device)

    def generate_sigma_tr_key(self, size, j_depth, device=None, with_msb=False):
        """Generate the key for SIGMA's 1-round faithful Truncate-Reduce.

        Includes shares of the mask `r` and of `r >> j_depth`, plus a
        single-path `j_depth`-level arithmetic DCF key for the carry
        `1{x_hat_lo < r_lo}`; with `with_msb`, also shares of MSB(r) for
        SIGMA's arithmetic right shift with input gap (`fss.sigma_ars_trunc`).
        """
        import prix
        from prix.fss import _tfp_sigma_tr_key_jit
        from prix.fss import fss_prg_lanes

        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        lanes = fss_prg_lanes()
        s_glob, c_glob = g_glob.next_offset((3 + 2 * (lanes - 1)) * n)
        k = 3 if with_msb else 2
        s0, c0 = g0.next_offset(k * n)
        s1, c1 = g1.next_offset(k * n)
        _acct_fss_key(
            n, dcf_levels=int(j_depth), ring_elems=k
        )  # j-level arithmetic DCF + (r, r_hi[, msb_r]) shares
        outs = _tfp_sigma_tr_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(j_depth),
            is_rank0,
            lanes,
            bool(with_msb),
        )
        return _place_tuple(outs, shape, device=device)

    def generate_wave_key(
        self, size, J=5, j_depth=14, mode="bior", device=None
    ):
        """Generate correlated Wave FSS keys (`mode` in ('haar', 'bior')).

        - 'haar': (J + j_depth)-level DPF key + Beaver multiplication triple
          (U, IP, U*IP).
        - 'bior': (J + j_depth)-level DPF key + j_depth-level arithmetic DCF
          key + Generalized Beaver 8-tuple (U, A, B, X, A*X - B, U*X, U*A,
          U*(A*X - B)).
        """
        import prix
        from prix.fss import _tfp_wave_key_jit
        from prix.fss import fss_prg_lanes

        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        is_rank0 = self.rank == 0
        g_glob = prix.generators.get("global")
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        mode_s = str(mode)
        lanes = fss_prg_lanes()
        k_glob = 5 if mode_s == "haar" else (7 if mode_s == "bior_prob" else 9)
        k_glob += (2 if mode_s in ("haar", "bior_prob") else 4) * (lanes - 1)
        k_przs = 4 if mode_s == "haar" else (9 if mode_s == "bior_prob" else 10)
        s_glob, c_glob = g_glob.next_offset(k_glob * n)
        s0, c0 = g0.next_offset(k_przs * n)
        s1, c1 = g1.next_offset(k_przs * n)
        # Key: DPF CWs (+ DCF CWs for 'bior') + mask share(s) + Beaver tuple
        # shares.
        if mode_s == "haar":
            _acct_fss_key(n, dpf_levels=int(J) + int(j_depth), ring_elems=4)
        elif mode_s == "bior_prob":
            _acct_fss_key(n, dpf_levels=int(J), ring_elems=9)
        else:
            _acct_fss_key(
                n,
                dpf_levels=int(J) + int(j_depth),
                dcf_levels=int(j_depth),
                ring_elems=10,
            )
        outs = _tfp_wave_key_jit(
            c_glob,
            c0,
            c1,
            s_glob,
            s0,
            s1,
            shape,
            int(J),
            int(j_depth),
            mode_s,
            is_rank0,
            lanes,
        )
        return _place_tuple(outs, shape, device=device)


class TrustedThirdParty(TupleProvider):
    """Trusted Third Party provider backed by a dedicated TTPServer process."""

    NAME = "TTP"
    # Static-weight triples use masked weights (the dealer never sees W).
    MASKED_WEIGHTS = True

    def __init__(self, device=None):
        super().__init__(device=device)

    def generate_additive_triple(
        self, size0, size1, op="mul", device=None, *args, **kwargs
    ):
        """Generate an arithmetic Beaver triple via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_b = device[1] if len(device) > 1 else dev_a
            dev_c = device[2] if len(device) > 2 else dev_a
        else:
            dev_a = dev_b = dev_c = device

        generator = TTPClient.get().get_generator(device=dev_a)

        a = generate_random_ring_element(
            size0, generator=generator, device=dev_a
        )
        b = generate_random_ring_element(
            size1, generator=generator, device=dev_b
        )
        if comm.get().get_rank() == 0:
            c = TTPClient.get().ttp_request(
                "additive", dev_c, size0, size1, op, *args, **kwargs
            )
        else:
            c_shape = _eval_ring_op(op, a, b, *args, **kwargs).shape
            generator_c = (
                TTPClient.get().get_generator(device=dev_c)
                if dev_c != dev_a
                else generator
            )
            c = generate_random_ring_element(
                c_shape, generator=generator_c, device=dev_c
            )

        a = Array.from_shares(a, precision=0, device=dev_a)
        b = Array.from_shares(b, precision=0, device=dev_b)
        c = Array.from_shares(c, precision=0, device=dev_c)
        return a, b, c

    def square(self, size, device=None):
        """Generate a Beaver square tuple `(r, r^2)` via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        r = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            r2 = TTPClient.get().ttp_request("square", device, size)
        else:
            r2 = generate_random_ring_element(
                size, generator=generator, device=device
            )

        r = Array.from_shares(r, precision=0, device=device)
        r2 = Array.from_shares(r2, precision=0, device=device)
        return r, r2

    def generate_binary_triple(self, size0, size1, device=None):
        """Generate a binary Beaver triple `(a, b, a & b)` via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_b = device[1] if len(device) > 1 else dev_a
            dev_c = device[2] if len(device) > 2 else dev_a
        else:
            dev_a = dev_b = dev_c = device

        generator = TTPClient.get().get_generator(device=dev_a)

        a = generate_kbit_random_tensor(
            size0, generator=generator, device=dev_a
        )
        b = generate_kbit_random_tensor(
            size1, generator=generator, device=dev_b
        )

        if comm.get().get_rank() == 0:
            c = TTPClient.get().ttp_request("binary", dev_c, size0, size1)
        else:
            size2 = jnp.broadcast_shapes(tuple(size0), tuple(size1))
            generator_c = (
                TTPClient.get().get_generator(device=dev_c)
                if dev_c != dev_a
                else generator
            )
            c = generate_kbit_random_tensor(
                size2, generator=generator_c, device=dev_c
            )

        a = Array.from_shares(a, precision=0, device=dev_a, ptype="binary")
        b = Array.from_shares(b, precision=0, device=dev_b, ptype="binary")
        c = Array.from_shares(c, precision=0, device=dev_c, ptype="binary")
        return a, b, c

    def wrap_rng(self, size, device=None):
        """Generate a random ring element `r` and its wrap count `theta_r`."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        r = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            theta_r = TTPClient.get().ttp_request("wraps", device, size)
        else:
            theta_r = generate_random_ring_element(
                size, generator=generator, device=device
            )

        r = Array.from_shares(r, precision=0, device=device)
        theta_r = Array.from_shares(theta_r, precision=0, device=device)
        return r, theta_r

    def B2A_rng(self, size, device=None):  # noqa: N802
        """Generate correlated arithmetic and binary bit shares via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        rB = generate_kbit_random_tensor(
            size, bitlength=1, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            rA = TTPClient.get().ttp_request("b2a", device, size)
        else:
            rA = generate_random_ring_element(
                size, generator=generator, device=device
            )

        rA = Array.from_shares(
            rA, precision=0, device=device, ptype="arithmetic"
        )
        rB = Array.from_shares(rB, precision=0, device=device, ptype="binary")
        return rA, rB

    def generate_one_hot(self, tensor_size, lut_size, device=None):
        """Generate a random mask `r` and one-hot shares via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        r = generate_random_ring_element(
            tensor_size, generator=generator, device=device
        )
        n_elem = int(np.prod(tensor_size)) if len(tensor_size) > 0 else 1
        if comm.get().get_rank() == 0:
            one_hot_r = TTPClient.get().ttp_request(
                "generate_one_hot", device, tensor_size, lut_size
            )
        else:
            one_hot_r = generate_random_ring_element(
                (n_elem, int(lut_size)), generator=generator, device=device
            )

        r = Array.from_shares(r, precision=0, device=device)
        one_hot_r = Array.from_shares(one_hot_r, precision=0, device=device)
        return r, one_hot_r

    def generate_permutation(self, tensor_size, device=None):
        """Generate a random permutation shared by all MPC parties."""
        # Shared by all MPC parties (via the jointly-seeded "global" generator)
        # but unknown to the TTP / Fission evaluators; fresh on every call.
        import prix

        if device is None:
            device = self.device
        gen = prix.generators.get("global")
        if gen is None:
            raise RuntimeError(
                "prix.init() must be called before generating permutations"
            )
        return generate_permutation(tensor_size, generator=gen, device=device)

    def egk_trunc_pr_rng(self, size, l_bits, m, device=None):
        """Generate EGK probabilistic truncation masks via the TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)

        _ = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            r = TTPClient.get().ttp_request(
                "egk_trunc_pr_rng", device, size, l_bits - m
            )
        else:
            r = generate_random_ring_element(
                size, generator=generator, device=device
            )

        _ = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            r_p = TTPClient.get().ttp_request(
                "egk_trunc_pr_rng", device, size, m
            )
        else:
            r_p = generate_random_ring_element(
                size, generator=generator, device=device
            )

        _ = generate_random_ring_element(
            size, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            b = TTPClient.get().ttp_request("egk_trunc_pr_rng", device, size, 1)
        else:
            b = generate_random_ring_element(
                size, generator=generator, device=device
            )

        r = Array.from_shares(r, precision=0, device=device)
        r_p = Array.from_shares(r_p, precision=0, device=device)
        b = Array.from_shares(b, precision=0, device=device)
        return r, r_p, b

    def generate_trig_triple(self, size, period, terms, device=None):
        """Generate trigonometric triple `(t, sin(k*t), cos(k*t))` via TTP."""
        from prix.array import Array

        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        prec = int(cfg.encoder.precision_bits)
        shape = tuple(size)
        uv_shape = (int(terms),) + shape

        _ = generate_random_ring_element(
            shape, generator=generator, device=device
        )
        if comm.get().get_rank() == 0:
            t = TTPClient.get().ttp_request(
                "trig_triple_t", device, shape, float(period), int(terms), prec
            )
            u = TTPClient.get().ttp_request(
                "trig_triple_u", device, shape, float(period), int(terms), prec
            )
            v = TTPClient.get().ttp_request(
                "trig_triple_v", device, shape, float(period), int(terms), prec
            )
        else:
            t = generate_random_ring_element(
                shape, generator=generator, device=device
            )
            u = generate_random_ring_element(
                uv_shape, generator=generator, device=device
            )
            v = generate_random_ring_element(
                uv_shape, generator=generator, device=device
            )

        return (
            Array.from_shares(t, precision=prec, device=device),
            Array.from_shares(u, precision=prec, device=device),
            Array.from_shares(v, precision=prec, device=device),
        )

    def _weight_delta(self, wid, device):
        """Return `Delta = W - b` for static weight `wid`."""
        ent = _weight_entry(wid)
        if ent["delta"] is None:
            base = ent["base"]
            w_dev = (
                device
                if (
                    device is not None and not isinstance(device, (tuple, list))
                )
                else getattr(base, "device", None)
            )
            generator = TTPClient.get().get_generator(device=w_dev)
            b = generate_random_ring_element(
                tuple(base.share.shape), generator=generator, device=w_dev
            )
            if comm.get().get_rank() == 0:
                # The reply is a scalar acknowledgement: never place it on the
                # weight's (sharded) device.
                TTPClient.get().ttp_request(
                    "weight_mask", None, wid, tuple(base.share.shape)
                )
            ent["delta"] = comm.get().all_reduce(base.share - b, op="sum")
            ent["share"] = base.share
        return ent["delta"]

    def generate_linear_triple(
        self,
        size0,
        size1,
        op="matmul",
        device=None,
        _w_plain=None,
        _wview=None,
        *args,
        **kwargs,
    ):
        """Generate a masked static-weight linear triple via the TTP."""
        # Masked static weights: the dealer never sees W (see the comment above
        # register_weight).
        from prix.array import Array

        if _wview is None:
            raise RuntimeError(
                "TTP static-weight triples need a weight view (_wview); "
                "use a Beaver triple"
            )
        if device is None:
            device = self.device
        dev_b = kwargs.pop("_dev_b", None)
        kwargs.pop(
            "_w_src", None
        )  # the TTP never sees W; who holds it does not matter here
        if isinstance(device, (tuple, list)):
            dev_a = device[0] if len(device) > 0 else None
            dev_c = device[1] if len(device) > 1 else dev_a
        else:
            dev_a = dev_c = device
        wid, chain = _wview
        delta_view = resolve_wview(
            wid, chain, lambda w: self._weight_delta(w, dev_b)
        )
        generator_a = TTPClient.get().get_generator(device=dev_a)
        s0 = tuple(size0)
        a = generate_random_ring_element(
            s0, generator=generator_a, device=dev_a
        )
        if comm.get().get_rank() == 0:
            c = TTPClient.get().ttp_request(
                "masked_linear", dev_c, s0, op, wid, chain, *args, **kwargs
            )
        else:
            generator_c = (
                TTPClient.get().get_generator(device=dev_c)
                if dev_c != dev_a
                else generator_a
            )
            c_shape = _eval_ring_op(
                op,
                a,
                jnp.zeros(delta_view.shape, dtype=DATATYPE),
                *args,
                **kwargs,
            ).shape
            c = generate_random_ring_element(
                c_shape, generator=generator_c, device=dev_c
            )
        c = c + _eval_ring_op(op, a, delta_view, *args, **kwargs)
        return (
            Array.from_shares(a, precision=0, device=dev_a),
            Array.from_shares(c, precision=0, device=dev_c),
        )

    def generate_dcf_key(self, size, nbits=63, mode="ltz", device=None):
        """Generate correlated FSS/DCF comparison keys and masks via the TTP."""
        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        mode_s = str(mode)

        r_in_sh = generate_random_ring_element(
            shape, generator=generator, device=device
        )
        s_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator, device=device
        )
        s_init = _seed(s_raw)
        msb_raw = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=generator, device=device
        )
        msb_r_sh = jax.lax.bitcast_convert_type(msb_raw, jnp.uint64)
        b2a_shape = ((2,) + shape) if mode_s == "ltz_abs_lt" else shape
        rB_sh = generate_kbit_random_tensor(
            b2a_shape, bitlength=1, generator=generator, device=device
        )

        if comm.get().get_rank() == 0:
            cw_i64 = TTPClient.get().ttp_request(
                "dcf_cw", device, shape, nbits_i, mode_s
            )
            cw_all = jax.lax.bitcast_convert_type(cw_i64, jnp.uint64)
            msb_0_i64 = TTPClient.get().ttp_request("dcf_msb", device)
            msb_r_sh = jax.lax.bitcast_convert_type(msb_0_i64, jnp.uint64)
            rA_sh = TTPClient.get().ttp_request("dcf_ra", device)
            if mode_s in ("relu", "ltz_abs_lt"):
                w_sh = TTPClient.get().ttp_request("dcf_w", device)
        else:
            ttp_rank = comm.get().get_ttp_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_i64 = comm.get().recv(src=ttp_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_all = jax.lax.bitcast_convert_type(
                to_jax(cw_i64, device=device, dtype=DATATYPE), jnp.uint64
            )
            rA_sh = generate_random_ring_element(
                b2a_shape, generator=generator, device=device
            )
            if mode_s in ("relu", "ltz_abs_lt"):
                w_sh = generate_random_ring_element(
                    shape, generator=generator, device=device
                )

        if mode_s == "ltz":
            return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh
        return r_in_sh, s_init, cw_all, msb_r_sh, rA_sh, rB_sh, w_sh

    def generate_wave_key(
        self, size, J=5, j_depth=14, mode="bior", device=None
    ):
        """Generate correlated Wave FSS keys via the TTP."""
        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        J_i = int(J)
        j_i = int(j_depth)
        mode_s = str(mode)

        r_sh = generate_random_ring_element(
            (n,), generator=generator, device=device
        )
        s_dpf_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator, device=device
        )
        s_dpf = _seed(s_dpf_raw)

        if mode_s in ("haar", "bior_prob"):
            bvr_rows = 3 if mode_s == "haar" else 8
            if comm.get().get_rank() == 0:
                cw_dpf_i64 = TTPClient.get().ttp_request(
                    "wave_cw", device, shape, J_i, j_i, mode_s
                )
                cw_dpf = jax.lax.bitcast_convert_type(cw_dpf_i64, jnp.uint64)
                bvr_sh = TTPClient.get().ttp_request("wave_bvr", device)
            else:
                ttp_rank = comm.get().get_ttp_rank()
                old_v = comm.get().is_verbose()
                comm.get().set_verbosity(False)
                try:
                    cw_dpf_i64 = comm.get().recv(src=ttp_rank)
                finally:
                    comm.get().set_verbosity(old_v)
                cw_dpf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dpf_i64, device=device, dtype=DATATYPE),
                    jnp.uint64,
                )
                bvr_sh = generate_random_ring_element(
                    (bvr_rows, n), generator=generator, device=device
                )
            return r_sh, s_dpf, cw_dpf, bvr_sh
        else:
            s_dcf_raw = generate_random_ring_element(
                _seed_shape(n), generator=generator, device=device
            )
            s_dcf = _seed(s_dcf_raw)
            if comm.get().get_rank() == 0:
                cw_dpf_i64 = TTPClient.get().ttp_request(
                    "wave_cw", device, shape, J_i, j_i, mode_s
                )
                cw_dpf = jax.lax.bitcast_convert_type(cw_dpf_i64, jnp.uint64)
                r_lo_sh = TTPClient.get().ttp_request("wave_r_lo", device)
                cw_dcf_i64 = TTPClient.get().ttp_request("wave_dcf_cw", device)
                cw_dcf = jax.lax.bitcast_convert_type(cw_dcf_i64, jnp.uint64)
                v_cw_dcf = TTPClient.get().ttp_request("wave_dcf_v", device)
                g_cw_dcf = TTPClient.get().ttp_request("wave_dcf_g", device)
                bvr_sh = TTPClient.get().ttp_request("wave_bvr", device)
            else:
                ttp_rank = comm.get().get_ttp_rank()
                old_v = comm.get().is_verbose()
                comm.get().set_verbosity(False)
                try:
                    cw_dpf_i64 = comm.get().recv(src=ttp_rank)
                    cw_dcf_i64 = comm.get().recv(src=ttp_rank)
                    v_cw_dcf_np = comm.get().recv(src=ttp_rank)
                    g_cw_dcf_np = comm.get().recv(src=ttp_rank)
                finally:
                    comm.get().set_verbosity(old_v)
                cw_dpf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dpf_i64, device=device, dtype=DATATYPE),
                    jnp.uint64,
                )
                cw_dcf = jax.lax.bitcast_convert_type(
                    to_jax(cw_dcf_i64, device=device, dtype=DATATYPE),
                    jnp.uint64,
                )
                v_cw_dcf = to_jax(v_cw_dcf_np, device=device, dtype=DATATYPE)
                g_cw_dcf = to_jax(g_cw_dcf_np, device=device, dtype=DATATYPE)
                r_lo_sh = generate_random_ring_element(
                    (n,), generator=generator, device=device
                )
                bvr_sh = generate_random_ring_element(
                    (8, n), generator=generator, device=device
                )
            return (
                r_sh,
                r_lo_sh,
                s_dpf,
                cw_dpf,
                s_dcf,
                cw_dcf,
                v_cw_dcf,
                g_cw_dcf,
                bvr_sh,
            )

    def generate_sigma_tr_key(self, size, j_depth, device=None, with_msb=False):
        """Generate SIGMA faithful Truncate-Reduce key via the TTP."""
        if device is None:
            device = self.device
        generator = TTPClient.get().get_generator(device=device)
        shape = tuple(size)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(j_depth)

        r_sh = generate_random_ring_element(
            (n,), generator=generator, device=device
        )
        s_dcf_raw = generate_random_ring_element(
            _seed_shape(n), generator=generator, device=device
        )
        s_dcf = _seed(s_dcf_raw)
        if comm.get().get_rank() == 0:
            cw_dcf_i64 = TTPClient.get().ttp_request(
                "sigma_tr_cw", device, shape, j_i, bool(with_msb)
            )
            cw_dcf = jax.lax.bitcast_convert_type(cw_dcf_i64, jnp.uint64)
            v_cw_dcf = TTPClient.get().ttp_request("sigma_tr_dcf_v", device)
            g_cw_dcf = TTPClient.get().ttp_request("sigma_tr_dcf_g", device)
            r_hi_sh = TTPClient.get().ttp_request("sigma_tr_r_hi", device)
            if with_msb:
                msb_sh = TTPClient.get().ttp_request("sigma_tr_msb", device)
        else:
            ttp_rank = comm.get().get_ttp_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                cw_dcf_i64 = comm.get().recv(src=ttp_rank)
                v_cw_dcf_np = comm.get().recv(src=ttp_rank)
                g_cw_dcf_np = comm.get().recv(src=ttp_rank)
            finally:
                comm.get().set_verbosity(old_v)
            cw_dcf = jax.lax.bitcast_convert_type(
                to_jax(cw_dcf_i64, device=device, dtype=DATATYPE), jnp.uint64
            )
            v_cw_dcf = to_jax(v_cw_dcf_np, device=device, dtype=DATATYPE)
            g_cw_dcf = to_jax(g_cw_dcf_np, device=device, dtype=DATATYPE)
            r_hi_sh = generate_random_ring_element(
                (n,), generator=generator, device=device
            )
            if with_msb:
                msb_sh = generate_random_ring_element(
                    (n,), generator=generator, device=device
                )
        if with_msb:
            return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh
        return r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf

    @staticmethod
    def _init(device=None):
        TTPClient._init(device)

    @staticmethod
    def uninit():
        """Shut down the TTP client and terminate the TTP server."""
        TTPClient.uninit()


class TTPClient:
    """Client on each MPC party that communicates with TTPServer."""

    __instance = None

    class _TTPClient:
        def __init__(self, device=None):
            self.ttp_group = comm.get().ttp_group
            self.comm_group = comm.get().ttp_comm_group
            self.device = device
            self._setup_generators(device)

        def _setup_generators(self, device=None):
            ttp_rank = comm.get().get_ttp_rank()
            seed = np.asarray(comm.get().recv(src=ttp_rank))
            self.generator = PRNGGenerator(
                seed=seed_to_key(seed), device=device
            )
            # Cross-check the resolved PRGs (and configuration) with the dealer:
            # it must expand exactly the streams this party expands.
            comm.get().send_obj(prg_handshake_profile(), ttp_rank)
            ack = comm.get().recv_obj(ttp_rank)
            if ack != "ok":
                raise RuntimeError(f"TTP dealer rejected this session: {ack}")

        def get_generator(self, device=None):
            return self.generator

        def get_permutation_generator(self, device=None):
            import prix

            gen = prix.generators.get("global")
            if gen is None:
                raise RuntimeError(
                    "prix.init() must be called before generating permutations"
                )
            return gen

        def ttp_request(self, func_name, device, *args, **kwargs):
            assert comm.get().get_rank() == 0, (
                "Only party 0 communicates with the TTPServer"
            )
            if func_name not in TTPServer._ALLOWED_RPC_METHODS:
                raise ValueError(f"Disallowed TTP RPC method: {func_name!r}")
            message = {
                "function": func_name,
                "device": str(device) if device is not None else None,
                "args": args,
                "kwargs": kwargs,
            }
            ttp_rank = comm.get().get_ttp_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                comm.get().send_obj(message, ttp_rank, self.ttp_group)
                result = comm.get().recv(src=ttp_rank)
            finally:
                comm.get().set_verbosity(old_v)
            req_dev = (
                device[0]
                if isinstance(device, (tuple, list)) and len(device) > 0
                else device
            )
            dev = resolve_device(req_dev)
            if dev is not None:
                from prix.encoder import adapt_sharding

                # Replies (keys, correction words, acks) need not have the
                # request's rank: adapt a NamedSharding to each array's shape.
                result = jax.tree_util.tree_map(
                    lambda a: (
                        jax.device_put(a, adapt_sharding(dev, np.shape(a)))
                        if hasattr(a, "shape")
                        else a
                    ),
                    result,
                )
            return result

    @staticmethod
    def _init(device=None):
        if TTPClient.__instance is None:
            TTPClient.__instance = TTPClient._TTPClient(device)

    @staticmethod
    def uninit():
        """Terminate the singleton TTP client and notify the TTP server."""
        if TTPClient.__instance is not None and comm.is_initialized():
            if comm.get().get_rank() == 0:
                try:
                    comm.get().send_obj("terminate", comm.get().get_ttp_rank())
                except Exception:
                    pass
        TTPClient.__instance = None

    @staticmethod
    def get():
        """Return the active singleton `_TTPClient` instance."""
        if TTPClient.__instance is None:
            raise RuntimeError("TTPClient is not initialized")
        return TTPClient.__instance


class TTPServer:
    """Trusted Third Party server process."""

    _ALLOWED_RPC_METHODS = frozenset(
        {
            "additive",
            "weight_mask",
            "masked_linear",
            "dcf_cw",
            "dcf_msb",
            "dcf_ra",
            "dcf_w",
            "wave_cw",
            "wave_r_lo",
            "wave_dcf_cw",
            "wave_dcf_v",
            "wave_dcf_g",
            "wave_bvr",
            "sigma_tr_cw",
            "sigma_tr_dcf_v",
            "sigma_tr_dcf_g",
            "sigma_tr_r_hi",
            "sigma_tr_msb",
            "square",
            "binary",
            "wraps",
            "b2a",
            "generate_one_hot",
            "egk_trunc_pr_rng",
            "trig_triple_t",
            "trig_triple_u",
            "trig_triple_v",
        }
    )

    def __init__(self):
        self.ttp_group = comm.get().ttp_group
        self.comm_group = comm.get().ttp_comm_group
        self.device = "cpu"
        self._pending_trig_u = None
        self._pending_trig_v = None
        # weight id -> b (the dealer never receives the weights)
        self._weight_masks = {}
        self._setup_generators()
        logging.info("TTPServer Initialized")

        try:
            while True:
                message = comm.get().recv_obj(0, self.ttp_group)
                if message == "terminate":
                    logging.info("TTPServer shutting down.")
                    return

                function = message["function"]
                if function not in self._ALLOWED_RPC_METHODS:
                    raise ValueError(f"Disallowed TTP RPC method: {function!r}")
                args = message["args"]
                kwargs = message["kwargs"]

                result = getattr(self, function)(*args, **kwargs)
                comm.get().send(result, 0)
        except Exception as err:
            logging.error(f"Encountered error. TTPServer shutting down: {err}")
            raise

    def _setup_generators(self):
        ws = comm.get().get_world_size()
        self.generators = []
        for i in range(ws):
            key = seed_to_key(
                fresh_seed()
            )  # 128-bit seed shared only with party i
            comm.get().send(jnp.asarray(key.view(np.int64)), i)
            self.generators.append(PRNGGenerator(seed=key))
        self._prg_handshake(ws)

    def _prg_handshake(self, ws):
        """Adopt parties' resolved PRG tags and refuse insecure PRGs."""
        from prix import random as _rnd
        from prix.fss import resolve_fss_prg_tag

        profiles = [comm.get().recv_obj(i) for i in range(ws)]
        err = None
        ref = profiles[0]
        if any(
            p.get("prng") != ref.get("prng")
            or p.get("fss_prg") != ref.get("fss_prg")
            for p in profiles
        ):
            err = f"parties resolved different PRGs: {profiles}"
        else:
            try:
                for kind, resolve, raw in (
                    (
                        "prng",
                        _rnd.resolve_prng_tag,
                        getattr(cfg.mpc, "prng", "auto"),
                    ),
                    (
                        "fss_prg",
                        resolve_fss_prg_tag,
                        getattr(cfg.mpc, "fss_prg", "auto"),
                    ),
                ):
                    if str(raw).strip().lower() == "auto":
                        _rnd.set_agreed_tag(kind, ref[kind])
                    mine = resolve()
                    if mine != ref[kind]:
                        raise RuntimeError(
                            f"cfg.mpc.{kind}: the dealer resolved {mine!r}, "
                            f"the parties {ref[kind]!r}"
                        )
                check_prg_security()
                _rnd.sync_prng_mode()
                from prix.dealer import config_hash

                if ref.get("config_hash") != config_hash():
                    logging.warning(
                        "TTPServer: the parties' configuration hash differs "
                        "from the dealer's"
                    )
            except (
                Exception
            ) as e:  # report to the parties instead of leaving them blocked
                err = str(e)
        for i in range(ws):
            comm.get().send_obj("ok" if err is None else err, i)
        if err is not None:
            raise RuntimeError(f"TTPServer: {err}")

    def _get_additive_prss(self, size, remove_rank=False):
        gens = self.generators[1:] if remove_rank else self.generators
        result = None
        for idx, g in enumerate(gens):
            elem = generate_random_ring_element(size, generator=g)
            result = elem if idx == 0 else result + elem
        return result

    def _get_binary_prss(self, size, bitlength=None, remove_rank=False):
        gens = self.generators[1:] if remove_rank else self.generators
        result = None
        for idx, g in enumerate(gens):
            elem = generate_kbit_random_tensor(
                size, bitlength=bitlength, generator=g
            )
            result = elem if idx == 0 else result ^ elem
        return result

    def additive(self, size0, size1, op, *args, **kwargs):
        """Generate party 0's share of an arithmetic Beaver triple."""
        a = self._get_additive_prss(size0)
        b = self._get_additive_prss(size1)
        c = _eval_ring_op(op, a, b, *args, **kwargs)
        c0 = c - self._get_additive_prss(c.shape, remove_rank=True)
        return c0

    def square(self, size):
        """Generate party 0's share of a Beaver square tuple."""
        r = self._get_additive_prss(size)
        r2 = r * r
        return r2 - self._get_additive_prss(size, remove_rank=True)

    def binary(self, size0, size1):
        """Generate party 0's share of a binary Beaver triple."""
        a = self._get_binary_prss(size0)
        b = self._get_binary_prss(size1)
        c = a & b
        return c ^ self._get_binary_prss(c.shape, remove_rank=True)

    def wraps(self, size):
        """Generate party 0's share of the wrap count `theta_r`."""
        r = [
            generate_random_ring_element(size, generator=g)
            for g in self.generators
        ]
        theta_r = count_wraps(r)
        return theta_r - self._get_additive_prss(size, remove_rank=True)

    def b2a(self, size):
        """Generate party 0's arithmetic share for B2A conversion."""
        rB = self._get_binary_prss(size, bitlength=1)
        return rB - self._get_additive_prss(size, remove_rank=True)

    def generate_one_hot(self, tensor_size, lut_size):
        """Generate party 0's share of one-hot encoded `r mod lut_size`."""
        r = self._get_additive_prss(tensor_size)
        r_clear = r % int(lut_size)
        classes = jnp.arange(int(lut_size), dtype=DATATYPE)
        one_hot = (r_clear.reshape(-1, 1) == classes[None, :]).astype(DATATYPE)
        return one_hot - self._get_additive_prss(
            one_hot.shape, remove_rank=True
        )

    def egk_trunc_pr_rng(self, size, exp):
        """Generate party 0's share of an `exp`-bit EGK truncation mask."""
        raw = self._get_additive_prss(size)
        if exp <= 0:
            r = jnp.zeros_like(raw)
        elif exp >= 64:
            r = raw
        else:
            r = (raw.view(jnp.uint64) & jnp.uint64((1 << int(exp)) - 1)).astype(
                DATATYPE
            )
        return r - self._get_additive_prss(size, remove_rank=True)

    def trig_triple_t(self, size, period, terms, prec):
        """Generate party 0's share of `t` and cache `u` and `v` shares."""
        scale = 1 << int(prec)
        period_scaled = int(round(float(period) * scale))
        raw = self._get_additive_prss(size)
        t = (raw.view(jnp.uint64) & jnp.uint64((1 << 61) - 1)).astype(DATATYPE)
        t_mod = jnp.mod(t, jnp.int64(period_scaled)).astype(
            jnp.float32
        ) / jnp.float32(scale)
        ks = jnp.arange(1, int(terms) + 1, dtype=jnp.float32) * jnp.float32(
            2.0 * np.pi / float(period)
        )
        angles = jnp.tensordot(ks, t_mod, axes=0)
        self._pending_trig_u = jnp.round(
            jnp.sin(angles) * jnp.float32(scale)
        ).astype(DATATYPE)
        self._pending_trig_v = jnp.round(
            jnp.cos(angles) * jnp.float32(scale)
        ).astype(DATATYPE)
        return t - self._get_additive_prss(size, remove_rank=True)

    def trig_triple_u(self, size, period, terms, prec):
        """Return party 0's share of cached trigonometric `u`."""
        u = self._pending_trig_u
        self._pending_trig_u = None
        uv_shape = (int(terms),) + tuple(size)
        return u - self._get_additive_prss(uv_shape, remove_rank=True)

    def trig_triple_v(self, size, period, terms, prec):
        """Return party 0's share of cached trigonometric `v`."""
        v = self._pending_trig_v
        self._pending_trig_v = None
        uv_shape = (int(terms),) + tuple(size)
        return v - self._get_additive_prss(uv_shape, remove_rank=True)

    def weight_mask(self, wid, shape):
        """Record the sum of parties' mask shares for static weight `wid`."""
        # Every party draws its share of b from its own stream; the dealer knows
        # their sum.
        self._weight_masks[str(wid)] = self._get_additive_prss(tuple(shape))
        return jnp.zeros((), dtype=DATATYPE)

    def masked_linear(self, size0, op, wid, chain, *args, **kwargs):
        """Generate party 0's share of `op(a, view(b))` for weight `wid`."""
        a = self._get_additive_prss(tuple(size0))
        b = resolve_wview(wid, chain, lambda w: self._weight_masks[str(w)])
        c = _eval_ring_op(op, a, b, *args, **kwargs)
        return c - self._get_additive_prss(c.shape, remove_rank=True)

    def dcf_cw(self, shape, nbits, mode):
        """Generate DPF correction words and cache auxiliary DCF shares."""
        from prix.fss import dpf_gen_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        nbits_i = int(nbits)
        mode_s = str(mode)

        r_in = self._get_additive_prss(shape)
        s0_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0_0 = _seed(s0_raw)
        k1_0 = _seed(s1_raw)

        neg_r_u = jax.lax.bitcast_convert_type(-r_in.reshape(-1), jnp.uint64)
        low_mask = (
            (jnp.uint64(1) << jnp.uint64(nbits_i)) - jnp.uint64(1)
            if nbits_i < 64
            else ~jnp.uint64(0)
        )
        alpha = neg_r_u & low_mask
        msb_r = ((neg_r_u >> jnp.uint64(nbits_i)) & jnp.uint64(1)).astype(
            DATATYPE
        )
        _ = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=self.generators[0]
        )
        msb_1 = generate_kbit_random_tensor(
            (n,), bitlength=1, generator=self.generators[1]
        )
        self._pending_dcf_msb = msb_r ^ msb_1

        cw_all = dpf_gen_jit(alpha, k0_0, k1_0, nbits_i)
        cw_i64 = jax.lax.bitcast_convert_type(cw_all, DATATYPE)
        comm.get().send(cw_i64, 1)

        b2a_shape = ((2,) + shape) if mode_s == "ltz_abs_lt" else shape
        rB = self._get_binary_prss(b2a_shape, bitlength=1)
        self._pending_dcf_rA = rB - self._get_additive_prss(
            b2a_shape, remove_rank=True
        )
        if mode_s in ("relu", "ltz_abs_lt"):
            r0 = rB[0] if mode_s == "ltz_abs_lt" else rB
            w = r0 * r_in
            self._pending_dcf_w = w - self._get_additive_prss(
                shape, remove_rank=True
            )
        return cw_i64

    def dcf_msb(self):
        """Return and clear party 0's pending DCF `msb(r)` share."""
        res = self._pending_dcf_msb
        self._pending_dcf_msb = None
        return res

    def dcf_ra(self):
        """Return and clear party 0's pending DCF B2A arithmetic share."""
        res = self._pending_dcf_rA
        self._pending_dcf_rA = None
        return res

    def dcf_w(self):
        """Return and clear party 0's pending DCF `rA * r_in` share."""
        res = self._pending_dcf_w
        self._pending_dcf_w = None
        return res

    def wave_cw(self, shape, J, j_depth, mode):
        """Generate Wave DPF/DCF keys and cache Beaver tuple shares."""
        from prix.fss import dcf_gen_arith_jit
        from prix.fss import dpf_gen_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        J_i = int(J)
        j_i = int(j_depth)
        mode_s = str(mode)

        r_in = self._get_additive_prss((n,))
        r_u = jax.lax.bitcast_convert_type(r_in, jnp.uint64)
        s0_dpf_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_dpf_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0_dpf = _seed(s0_dpf_raw)
        k1_dpf = _seed(s1_dpf_raw)

        two_J_mask = jnp.uint64((1 << J_i) - 1)
        two_j_mask = jnp.uint64((1 << j_i) - 1) if j_i > 0 else jnp.uint64(0)
        r_J = (r_u >> jnp.uint64(j_i)) & two_J_mask
        if j_i > 0:
            r_lo = r_u & two_j_mask
            alpha_lo = two_j_mask - r_lo
            alpha_full = (r_J << jnp.uint64(j_i)) | alpha_lo
        else:
            r_lo = jnp.zeros_like(r_u)
            alpha_lo = jnp.zeros_like(r_u)
            alpha_full = r_J

        cw_dpf = dpf_gen_jit(alpha_full, k0_dpf, k1_dpf, J_i + j_i)
        cw_dpf_i64 = jax.lax.bitcast_convert_type(cw_dpf, DATATYPE)
        comm.get().send(cw_dpf_i64, 1)

        if mode_s == "haar":
            U = generate_random_ring_element((n,))
            IP = generate_random_ring_element((n,))
            C = U * IP
            bvr_plain = jnp.stack([U, IP, C], axis=0)
            self._pending_wave_bvr = bvr_plain - self._get_additive_prss(
                (3, n), remove_rank=True
            )
        elif mode_s == "bior_prob":
            U = generate_random_ring_element((n,))
            A = generate_random_ring_element((n,))
            B = generate_random_ring_element((n,))
            X = generate_random_ring_element((n,))
            AXmB = A * X - B
            UX = U * X
            UA = U * A
            UAXmB = U * AXmB
            bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
            self._pending_wave_bvr = bvr_plain - self._get_additive_prss(
                (8, n), remove_rank=True
            )
        else:
            s0_dcf_raw = generate_random_ring_element(
                _seed_shape(n), generator=self.generators[0]
            )
            s1_dcf_raw = generate_random_ring_element(
                _seed_shape(n), generator=self.generators[1]
            )
            k0_dcf = _seed(s0_dcf_raw)
            k1_dcf = _seed(s1_dcf_raw)
            cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(
                alpha_lo, k0_dcf, k1_dcf, j_i
            )
            cw_dcf_i64 = jax.lax.bitcast_convert_type(cw_dcf, DATATYPE)
            comm.get().send(cw_dcf_i64, 1)
            comm.get().send(v_cw_dcf, 1)
            comm.get().send(g_cw_dcf, 1)
            self._pending_wave_dcf_cw = cw_dcf_i64
            self._pending_wave_dcf_v = v_cw_dcf
            self._pending_wave_dcf_g = g_cw_dcf
            r_lo_i64 = jax.lax.bitcast_convert_type(r_lo, DATATYPE)
            self._pending_wave_r_lo = r_lo_i64 - self._get_additive_prss(
                (n,), remove_rank=True
            )

            U = generate_random_ring_element((n,))
            A = generate_random_ring_element((n,))
            B = generate_random_ring_element((n,))
            X = generate_random_ring_element((n,))
            AXmB = A * X - B
            UX = U * X
            UA = U * A
            UAXmB = U * AXmB
            bvr_plain = jnp.stack([U, A, B, X, AXmB, UX, UA, UAXmB], axis=0)
            self._pending_wave_bvr = bvr_plain - self._get_additive_prss(
                (8, n), remove_rank=True
            )
        return cw_dpf_i64

    def sigma_tr_cw(self, shape, j_depth, with_msb=False):
        """Generate SIGMA Truncate-Reduce DCF keys on the dealer side."""
        from prix.fss import dcf_gen_arith_jit

        shape = tuple(shape)
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        j_i = int(j_depth)
        r_in = self._get_additive_prss(
            (n,)
        )  # parties hold r_sh from their TTP generators
        r_u = jax.lax.bitcast_convert_type(r_in, jnp.uint64)
        s0_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[0]
        )
        s1_raw = generate_random_ring_element(
            _seed_shape(n), generator=self.generators[1]
        )
        k0 = _seed(s0_raw)
        k1 = _seed(s1_raw)
        two_j_mask = jnp.uint64((1 << j_i) - 1)
        r_lo = r_u & two_j_mask
        r_hi_i64 = jax.lax.bitcast_convert_type(
            r_u >> jnp.uint64(j_i), DATATYPE
        )
        cw_dcf, v_cw_dcf, g_cw_dcf = dcf_gen_arith_jit(r_lo, k0, k1, j_i)
        cw_dcf_i64 = jax.lax.bitcast_convert_type(cw_dcf, DATATYPE)
        comm.get().send(cw_dcf_i64, 1)
        comm.get().send(v_cw_dcf, 1)
        comm.get().send(g_cw_dcf, 1)
        self._pending_sigma_tr_dcf_v = v_cw_dcf
        self._pending_sigma_tr_dcf_g = g_cw_dcf
        self._pending_sigma_tr_r_hi = r_hi_i64 - self._get_additive_prss(
            (n,), remove_rank=True
        )
        # Party 1 draws its msb share from its TTP generator after r_hi
        # (same order as the client).
        if with_msb:
            msb_i64 = jax.lax.bitcast_convert_type(
                r_u >> jnp.uint64(63), DATATYPE
            )
            self._pending_sigma_tr_msb = msb_i64 - self._get_additive_prss(
                (n,), remove_rank=True
            )
        return cw_dcf_i64

    def sigma_tr_dcf_v(self):
        """Return and clear pending SIGMA Truncate-Reduce `v` CW."""
        res = self._pending_sigma_tr_dcf_v
        self._pending_sigma_tr_dcf_v = None
        return res

    def sigma_tr_dcf_g(self):
        """Return and clear pending SIGMA Truncate-Reduce `g` CW."""
        res = self._pending_sigma_tr_dcf_g
        self._pending_sigma_tr_dcf_g = None
        return res

    def sigma_tr_msb(self):
        """Return and clear party 0's pending SIGMA `msb(r)` share."""
        res = self._pending_sigma_tr_msb
        self._pending_sigma_tr_msb = None
        return res

    def sigma_tr_r_hi(self):
        """Return and clear party 0's pending SIGMA `r_hi` share."""
        res = self._pending_sigma_tr_r_hi
        self._pending_sigma_tr_r_hi = None
        return res

    def wave_r_lo(self):
        """Return and clear party 0's pending Wave `r_lo` share."""
        res = self._pending_wave_r_lo
        self._pending_wave_r_lo = None
        return res

    def wave_dcf_cw(self):
        """Return and clear pending Wave arithmetic DCF CWs."""
        res = self._pending_wave_dcf_cw
        self._pending_wave_dcf_cw = None
        return res

    def wave_dcf_v(self):
        """Return and clear pending Wave arithmetic DCF `v` CW."""
        res = self._pending_wave_dcf_v
        self._pending_wave_dcf_v = None
        return res

    def wave_dcf_g(self):
        """Return and clear pending Wave arithmetic DCF `g` CW."""
        res = self._pending_wave_dcf_g
        self._pending_wave_dcf_g = None
        return res

    def wave_bvr(self):
        """Return and clear party 0's pending Wave Beaver tuple share."""
        res = self._pending_wave_bvr
        self._pending_wave_bvr = None
        return res


_PROVIDER_INSTANCES = {}


def get_default_provider(device=None):
    """Return the singleton default `TupleProvider` for the active mode."""
    provider_name = canonical_provider_name()
    if provider_name not in _PROVIDER_INSTANCES:
        if provider_name == "TFP":
            _PROVIDER_INSTANCES[provider_name] = TrustedFirstParty(
                device=device
            )
        elif provider_name == "TTP":
            _PROVIDER_INSTANCES[provider_name] = TrustedThirdParty(
                device=device
            )
        else:
            raise ValueError(f"Unknown MPC provider: {provider_name}")
    return _PROVIDER_INSTANCES[provider_name]


def set_default_provider(provider):
    """Set the default MPC provider by name, instance, or class."""
    if isinstance(provider, str):
        cfg.mpc.provider = provider.upper()
    elif isinstance(provider, TupleProvider):
        name = provider.NAME
        cfg.mpc.provider = name
        _PROVIDER_INSTANCES[name] = provider
    elif isinstance(provider, type) and issubclass(provider, TupleProvider):
        cfg.mpc.provider = provider.NAME
    else:
        raise ValueError(f"Invalid provider: {provider}")


def ttp_required():
    """Return True if the canonical provider is 'TTP'."""
    return canonical_provider_name() == "TTP"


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

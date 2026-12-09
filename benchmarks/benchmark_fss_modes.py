#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""FSS / wavelet-LUT mode benchmark for PriX on CPU or GPU.

Runs with 2 parties and a simulated dealer, comparing on identical inputs:
  wave          mode="wave"
                2-rd bior2.2 (pywt) LUT, (J+j)-level Grotto DPF + j-level DCF
  sigma         mode="sigma"
                SIGMA (PoPETs'24) 0th-order Haar LUT protocols
  fusefss       mode="fusefss" (SIGMA + FuseFSS DMPF gates)
  grotto        mode="grotto"
                Grotto (CCS'23) one-DPF spline gates over 64-bit inputs
  step          mode="step"
                PriX N-party Step comparisons/ARS + bior(5,3) one-hot LUTs
  curl          mode="curl"
                Curl 4-rd bior2.2 (pywt) LUTs (one-hot + prob trunc)
  shaft         mode="shaft"
                SHAFT Fourier activations + ODE softmax
  poly          mode="poly"
                PUMA / BOLT / Nimbus-style piecewise polynomials
  spline        mode="spline"
                2-round full-precision single-DCF spline gates for GeLU, SiLU,
                erf, sigmoid, tanh and softmax exp + Wave-indexed spline LUTs
                + SIGMA ARS, 48-bit FSS comparisons
Any key of benchmarks/variants_ablation.py (e.g. table_lutonly, sigma_paper)
is accepted too.

For every benchmark we report (medians over --repeats timed runs after one
untimed warm-up, with the per-repeat samples, IQR and p10/p90 stored next to
them):
  rounds              online communication rounds
  online_bytes_1p     online bytes sent by ONE party
  key_bytes_1p        preprocessing (dealer key) bytes ONE party would have to
                      receive (PriX's key format; see
                      prix.dealer._acct_preproc)
  key_bytes_1p_l128   the same key re-counted with lambda = 128 seed correction
                      words (16 B / DPF level, as in SIGMA / Orca) for a
                      like-for-like comparison
  time_ms / time_s    wall-clock on the local device (with --online-only: the
                      online phase only)
  mae / max_err       accuracy vs. float64: the error of EVERY repeat is
                      recorded (mae_all) and mae is its median (mae_p10 /
                      mae_p90 alongside); --sessions S pools S independent
                      party sessions, each with fresh OS-entropy MPC seeds
With --online-only also:
  time_offline_s          generation and staging of the stored randomness
                          during the record run (`Bundle.offline_ms`; the
                          record run's live pass is excluded), so
                          time_offline_s + time_s is one whole run; models
                          also get total_time_offline_s[_extrapolated] over
                          the layers
  preproc_held_bytes_1p   correlated randomness ONE party holds for the online
                          phase
Models: one block is measured and 12/24-layer totals are named *_extrapolated
(x n_layers); a `<model>_full` key (e.g. bert_base_full) runs every layer and
its totals are measured. `bert_base` uses L = 128 tokens, `bert_base_16` L = 16.
key_transfer_s* estimates the time a real dealer needs to ship one party's
keys over 10 Gbit/s / 1 Gbit/s / 100 Mbit/s links (NOT in time_s),
latency_floor_s* = rounds x RTT on the emulated LAN (1 ms) / WAN (40 ms)
profiles.

IMPORTANT: the dealer is simulated; no key material is transferred (both
parties expand the same seeds), so these runs measure cost, they are NOT
secure executions (recorded per variant as `_env.simulated_dealer`). The key
sizes above are what a real dealer would send. Without --online-only, dealer
`Gen` runs inline, so time_s includes randomness generation; with
--online-only, each run's randomness is recorded first and time_s measures
only its replay.

Provenance: every variant result carries `_env` (benchmarks/provenance.py): git
describe + diff hash, the fully resolved config and its hash, the EFFECTIVE PRGs
(FSS kernel tag and Beaver PRNG), CPU model, load average, core affinity /
PRIX_PIN_CORES, timestamp. The run aborts when the 1-min load average exceeds
--max-load (default 2) unless --ignore-load. Core pinning: PRIX_PIN_CORES=1
(implemented by prix.runtime.launcher).

Usage:
  # CPU, all variants:
  python benchmarks/benchmark_fss_modes.py --fss-prg aes128 --prng aes128
  # GPU (AES -> ChaCha):
  python benchmarks/benchmark_fss_modes.py --device cuda --fss-prg auto
  # Subset of modes and models:
  python benchmarks/benchmark_fss_modes.py --modes wave,sigma \
      --models bert_base,bert_base_16 --repeats 10
  # Full measured model:
  python benchmarks/benchmark_fss_modes.py --modes spline \
      --models bert_base_full --skip-primitives --skip-sublayers
  # Two hosts (TCP, optional mutual TLS; certificates via
  # examples/multi_party_tcp.py --generate-certs DIR):
  hostA$ python benchmarks/benchmark_fss_modes.py --rank 0 \
      --peers hostA:29500,hostB:29501 --tls-dir DIR ...
  hostB$ python benchmarks/benchmark_fss_modes.py --rank 1 \
      --peers hostA:29500,hostB:29501 --tls-dir DIR ...
"""

import argparse
import contextlib
import copy
import ctypes
import gc
import json
import os
import sys
import time
import zlib

import numpy as np
from scipy.special import erf

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
import prix  # noqa: E402
from prix.communicator import tcp_communicator  # noqa: E402
from prix.config import cfg  # noqa: E402
from prix.dealer import get_preproc_stats  # noqa: E402
from prix.dealer import reset_preproc_stats  # noqa: E402
import prix.nn as nn  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import provenance  # noqa: E402

MAIN_VARIANTS = (
    "spline",
    "wave",
    "sigma",
    "fusefss",
    "grotto",
    "step",
    "curl",
    "shaft",
    "poly",
    "crypten",
)
VARIANTS = {
    # key: (mode, lut_indexing, truncation, title)
    "wave": ("wave", None, None, 'Wave (mode="wave": 2-rd Grotto DPF+DCF)'),
    "sigma": ("sigma", None, None, 'SIGMA (mode="sigma")'),
    "fusefss": (
        "fusefss",
        None,
        None,
        'FuseFSS (mode="fusefss": SIGMA + DMPF piecewise-polynomial gates)',
    ),
    "grotto": (
        "grotto",
        None,
        None,
        'Grotto (mode="grotto": one-DPF prefix-parity spline gates)',
    ),
    "step": (
        "step",
        None,
        None,
        'PriX step (mode="step": Step comparisons/ARS + bior LUTs)',
    ),
    "curl": ("curl", None, None, 'Curl (mode="curl")'),
    "shaft": ("shaft", None, None, 'SHAFT (mode="shaft")'),
    "poly": ("poly", None, None, 'Piecewise poly (mode="poly")'),
    "crypten": (
        "crypten",
        None,
        None,
        'CrypTen approximations (mode="crypten")',
    ),
    "spline": (
        "spline",
        None,
        None,
        'PriX spline (mode="spline": single-DCF spline gates + '
        "Wave-indexed spline LUTs + ARS, fss_bits=48)",
    ),
}
EXTRA_OVERRIDES = {}

# Ablation variants live in
# benchmarks/variants_ablation.py, owned by the numerics work package. Accepted
# formats per key: (mode, lut_indexing, truncation, title) or {"mode": ...,
# "lut_indexing": ..., "truncation": ..., "overrides": {...}, "title": ...};
# the module may also define EXTRA_OVERRIDES. Absent module -> no variants.
try:  # noqa: SIM105
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import variants_ablation as _va  # noqa: E402

    NUMERICS_ABLATION = dict(getattr(_va, "ABLATION_VARIANTS", {}))
    _NUMERICS_OVERRIDES = dict(getattr(_va, "EXTRA_OVERRIDES", {}))
except Exception:  # noqa: BLE001
    NUMERICS_ABLATION, _NUMERICS_OVERRIDES = {}, {}
# Resolution sweeps for the Pareto curves (benchmarks/variants_sweep.py):
# "<preset>@<level>" keys with the same (mode, overrides, title) format.
import variants_sweep as _vs  # noqa: E402

SWEEP_VARIANTS = dict(_vs.SWEEP_VARIANTS)
for _k, _v in NUMERICS_ABLATION.items():
    if isinstance(_v, dict):
        _NUMERICS_OVERRIDES.setdefault(_k, dict(_v.get("overrides", {})))
        _v = (
            _v["mode"],
            _v.get("lut_indexing"),
            _v.get("truncation"),
            _v.get("title", _k),
        )
    elif len(_v) == 3 and isinstance(_v[1], dict):
        _NUMERICS_OVERRIDES.setdefault(_k, dict(_v[1]))
        _v = (_v[0], None, None, _v[2])
    if _k not in VARIANTS:
        VARIANTS[_k] = tuple(_v) if len(_v) == 4 else (*_v[:3], _k)
for _k, _v in _NUMERICS_OVERRIDES.items():
    if _k not in EXTRA_OVERRIDES:
        EXTRA_OVERRIDES[_k] = dict(_v)
for _k, (_mode, _ov, _title) in SWEEP_VARIANTS.items():
    VARIANTS.setdefault(_k, (_mode, None, None, _title))
    EXTRA_OVERRIDES.setdefault(_k, dict(_ov))

# Variants that are presets without extra knobs (GLUE / real-weight drivers).
PRESET_VARIANTS = {
    "poly": ("poly", None, None, 'Piecewise polynomials (mode="poly")'),
    "crypten": (
        "crypten",
        None,
        None,
        'CrypTen approximations (mode="crypten")',
    ),
}


def variant_spec(key):
    """Return (mode, lut_indexing, truncation, title) for any variant key."""
    return {**PRESET_VARIANTS, **VARIANTS}[key]


def all_variant_keys():
    """Return all known variant keys across main, ablation, and preset maps."""
    return list({**VARIANTS, **PRESET_VARIANTS})


def apply_variant(
    key, extra=None, fss_prg=None, fss_prg_rounds=None, prng=None
):
    """Load the variant's preset and apply its knobs + `extra` overrides.

    Must be called inside a party process. PRG overrides are applied last and
    `prix.runtime.sync_prng_mode()` is called so compiled kernels follow
    `cfg.mpc.prng`. Returns the variant title.
    """
    mode, lut_trunc, prod_trunc, title = variant_spec(key)
    extra_ov = dict(EXTRA_OVERRIDES.get(key, {}))
    if extra:
        extra_ov.update(extra)
    prix.set_mode(mode, overrides=extra_ov or None)
    if lut_trunc is not None:
        cfg.encoder.lut_indexing = lut_trunc
    if prod_trunc is not None:
        cfg.encoder.truncation = prod_trunc
    if prng is not None:
        cfg.mpc.prng = prng
    if fss_prg is not None:
        cfg.mpc.fss_prg = _resolve_fss_prg(fss_prg)
    if fss_prg_rounds is not None:
        cfg.mpc.fss_prg_rounds = int(fss_prg_rounds)
    from prix.runtime.jit import sync_prng_mode

    sync_prng_mode()
    return title


def _resolve_fss_prg(name):
    """Resolve 'auto' to aes128 on CPU/Apple Silicon with AES, else chacha."""
    if name != "auto":
        return name
    import jax

    try:
        from prix.runtime.csrc_loader import _get_aes_lib

        if jax.default_backend() == "cpu" and _get_aes_lib():
            return "aes128"
    except Exception:  # noqa: BLE001
        pass
    return "chacha"


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model_registry as _reg  # noqa: E402
from model_registry import MODERN_BLOCKS  # noqa: E402

_LAYER_PLAN = _reg.LAYER_PLAN

MODELS = {
    # name: (d_model, heads, ffn, seq_len, n_layers)
    "bert_base": (768, 12, 3072, 128, 12),  # L = 128 tokens
    "bert_base_16": (
        768,
        12,
        3072,
        16,
        12,
    ),  # L = 16 tokens (CrypTen comparison setting)
    "bert_large": (1024, 16, 4096, 128, 24),
    "gpt2_64": (768, 12, 3072, 64, 12),
    "gpt2_128": (768, 12, 3072, 128, 12),
}


class TransformerBlock(nn.Module):
    """Standard Transformer encoder block (MHA + LN + FFN + LN)."""

    def __init__(self, embed_dim, num_heads, ffn_dim, eps=1e-5):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.ln1 = nn.LayerNorm(embed_dim, eps=eps)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim, eps=eps)

    def forward(self, x):
        """Run the Transformer block forward pass."""
        h = self.attn(x, x, x)
        x = self.ln1(x + h)
        f = self.fc2(self.act(self.fc1(x)))
        x = self.ln2(x + f)
        return x


def _block_until_ready(arr):
    import jax

    jax.block_until_ready(arr.share)


# --online-only: time a replay of recorded randomness (prix.dealer).
ONLINE_ONLY = False

# Links used for the "key transfer at link speed" estimate:
# simulated dealer never ships keys, so transfer time is reported separately.
KEY_LINKS_GBPS = {"lan_10gbps": 10.0, "lan_1gbps": 1.0, "wan_100mbps": 0.1}
# Round-trip times of emulated profiles in prix/communicator/tcp_communicator.py
# ("lan" = 0.1 ms one-way / 10 Gbit/s, "wan" = 20 ms one-way / 100 Mbit/s).
RTT_S = {"lan": 2e-4, "wan": 40e-3}
# Notes stored with model results whose layer count needs qualification.
MODEL_NOTES = {
    "moonlight_moe": (
        "Moonlight-16B-A3B has 27 layers (1 dense + 26 MoE); the block is one "
        "MoE layer and the *_extrapolated totals cover the 26 MoE layers "
        "(the dense layer 0 is not included); moonlight_moe_full measures all "
        "27 layers"
    ),
    **_reg.MODEL_NOTES,
}


def _summary(xs, prefix):
    xs = np.asarray(xs, dtype=np.float64)
    if xs.size == 0:
        return {}
    p10, p25, p50, p75, p90 = np.percentile(xs, [10, 25, 50, 75, 90])
    return {
        f"{prefix}": float(p50),
        f"{prefix}_p25": float(p25),
        f"{prefix}_p75": float(p75),
        f"{prefix}_iqr": float(p75 - p25),
        f"{prefix}_p10": float(p10),
        f"{prefix}_p90": float(p90),
        f"{prefix}_min": float(xs.min()),
        f"{prefix}_max": float(xs.max()),
    }


def summarize(st):
    """Recompute medians, IQR, and percentiles from per-repeat samples."""
    st.update(_summary(st["time_samples"], "time_s"))
    for k in ("rounds", "online_bytes_1p", "key_bytes_1p", "key_bytes_1p_l128"):
        st[k] = (
            float(np.median(st[f"{k}_samples"]))
            if st.get(f"{k}_samples")
            else st.get(k)
        )
    st["rounds"] = int(st["rounds"])
    if st.get("mae_all"):
        mae = _summary(st["mae_all"], "mae")
        st.update(
            {
                "mae": mae["mae"],
                "mae_p10": mae["mae_p10"],
                "mae_p90": mae["mae_p90"],
                "mae_p25": mae["mae_p25"],
                "mae_p75": mae["mae_p75"],
            }
        )
        st["max_err"] = float(np.max(st["max_err_all"]))
    if st.get("p99_abs_err_all"):
        st["p99_abs_err"] = float(np.median(st["p99_abs_err_all"]))
    if st.get("nmae_all"):
        nmae = _summary(st["nmae_all"], "nmae")
        st.update(
            {
                "nmae": nmae["nmae"],
                "nmae_p10": nmae["nmae_p10"],
                "nmae_p90": nmae["nmae_p90"],
                "nmae_p25": nmae["nmae_p25"],
                "nmae_p75": nmae["nmae_p75"],
            }
        )
    if st.get("time_offline_samples"):
        st.update(_summary(st["time_offline_samples"], "time_offline_s"))
        st["preproc_held_bytes_1p"] = float(
            np.median(st["preproc_held_samples"])
        )
    st["n_samples"] = len(st["time_samples"])
    return st


def _aligned_start(c):
    """Start every party's timed region at the same instant.

    The all-to-all barrier releases each party when the other parties'
    barrier messages arrive, so parties that enter at different times leave
    up to one emulated link delay apart. That skew lands in the timed region
    and distorts latency by round parity (a 1-round protocol then measures
    like a 2-round one). Under network emulation, which requires every party
    on one host and compares time.monotonic() across processes, the parties
    exchange monotonic stamps and sleep until a common start time. Without
    emulation the skew is negligible and this is a no-op. Call it before
    resetting the communication statistics: its messages are not part of
    the measured protocol.
    """
    net = getattr(c, "_net", None)
    if net is None:
        return
    latency = float(net[0] or 0.0)
    rank, world = c.get_rank(), c.get_world_size()
    now = time.monotonic()
    for dst in range(world):
        if dst != rank:
            c.send_obj(now, dst)
    stamps = [now] + [c.recv_obj(src) for src in range(world) if src != rank]
    # Every party has every stamp by max(stamps) + latency (plus the
    # transfer time of a few bytes); 2 * latency + 20 ms leaves ample slack.
    delay = max(stamps) + 2.0 * latency + 0.02 - time.monotonic()
    if delay > 0:
        time.sleep(delay)


def _timed(fn, repeats, c, ref=None):
    """Run `fn` once untimed (JIT warm-up), then `repeats` timed runs.

    Every repeat consumes fresh correlated randomness (PRG streams advance),
    and when `ref` is given the output of EVERY repeat is reconstructed
    (outside the timed region) and its error recorded, so MAE is reported as a
    distribution (median, p10, p90), not a single draw. All
    per-repeat samples are stored.

    With --online-only, each repeat first records `fn`'s correlated randomness
    (offline; the time to generate and stage the stored material is reported
    as `time_offline_s`, and key bytes come from this run because replay calls
    no generator) and then times `fn` under replay (`time_s` = online only).
    """
    import prix.dealer as dealer

    out = fn()
    _block_until_ready(out)  # warm-up (JIT compile)
    del out
    if ONLINE_ONLY:  # warm up the replay path too
        pre = dealer.record(fn)
        pre.result = None
        with dealer.replay(pre):
            w_out = fn()
            _block_until_ready(w_out)
        del w_out, pre
        gc.collect()
    st = {
        k: []
        for k in (
            "time_samples",
            "rounds_samples",
            "online_bytes_1p_samples",
            "key_bytes_1p_samples",
            "key_bytes_1p_l128_samples",
            "mae_all",
            "nmae_all",
            "p99_abs_err_all",
            "max_err_all",
        )
    }
    if ONLINE_ONLY:
        st["time_offline_samples"], st["preproc_held_samples"] = [], []
    n_rep = max(1, int(repeats))
    out = None
    for idx in range(n_rep):
        pre = None
        if ONLINE_ONLY:
            c.barrier()
            reset_preproc_stats()
            pre = dealer.record(fn)
            st["time_offline_samples"].append(pre.offline_ms / 1e3)
            st["preproc_held_samples"].append(pre.nbytes)
            ks = get_preproc_stats()
            pre.result = None
        c.barrier()
        if pre is None:
            reset_preproc_stats()
        # Under replay, the timer starts inside the context: entering it runs
        # the bundle-pairing check (an input-independent exchange that belongs
        # to the offline phase), which must not count as online latency.
        replay_ctx = (
            contextlib.nullcontext() if pre is None else dealer.replay(pre)
        )
        with replay_ctx:
            _aligned_start(c)
            c.reset_communication_stats()
            t0 = time.perf_counter()
            out = fn()
            _block_until_ready(out)
            st["time_samples"].append(time.perf_counter() - t0)
        pre = None
        if ONLINE_ONLY:
            gc.collect()
        st["rounds_samples"].append(int(c.comm_rounds))
        st["online_bytes_1p_samples"].append(int(c.comm_bytes))
        if not ONLINE_ONLY:
            ks = get_preproc_stats()
        st["key_bytes_1p_samples"].append(ks["bytes"])
        st["key_bytes_1p_l128_samples"].append(ks["bytes_l128"])
        if ref is not None:
            e = _err(out.reconstruct(), ref)
            st["mae_all"].append(e["mae"])
            st["nmae_all"].append(e["nmae"])
            st["p99_abs_err_all"].append(e["p99_abs_err"])
            st["max_err_all"].append(e["max_err"])
        if idx + 1 < n_rep:
            out = None
    return out, summarize(st)


def _err(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = np.abs(got - ref)
    mae = float(np.mean(diff))
    ref_mean = float(np.mean(np.abs(ref)))
    return {
        "mae": mae,
        "nmae": mae / ref_mean if ref_mean > 0.0 else mae,
        "p99_abs_err": float(np.percentile(diff, 99)),
        "max_err": float(np.max(diff)),
    }


def model_input_seed(mname):
    """Per-model input seed, independent of which sections ran."""
    base = mname[: -len("_full")] if mname.endswith("_full") else mname
    return 1000 + zlib.crc32(base.encode()) % 1000


def _build_model(mname):
    """Return (module, d, L, n_layers_in_model, measured_layers or None)."""
    full = mname.endswith("_full")
    base = mname[: -len("_full")] if full else mname
    np.random.seed(123)  # weights
    if base in MODERN_BLOCKS:
        factory, d, L, n_layers, _ = MODERN_BLOCKS[base]
        if full:
            return factory(n_layers), d, L, n_layers, n_layers
        # Extrapolate one block over layers of its kind (Moonlight: 26 MoE).
        n_extrap = _LAYER_PLAN.get(base, {}).get("n_moe_layers", n_layers)
        return factory(1), d, L, n_extrap, None
    d, h, ffn, L, n_layers = MODELS[base]
    # Use Pre-LN causal GPTBlock for gpt2_* and bidirectional Post-LN
    # TransformerBlock for bert_*. Stack n_layers times for *_full.
    if base.startswith("gpt2"):
        from prix.models.gpt import GPTBlock

        def make_blk():
            return GPTBlock(d, h, approximate_gelu=True)
    else:
        eps = 1e-12 if base.startswith("bert") else 1e-5

        def make_blk():
            return TransformerBlock(d, h, ffn, eps=eps)

    if full:
        return (
            nn.Sequential(*[make_blk() for _ in range(n_layers)]),
            d,
            L,
            n_layers,
            n_layers,
        )
    return make_blk(), d, L, n_layers, None


def _load_model_workload(mname):
    """Build model, load real HF checkpoint if registered, and return inputs."""
    if _reg.has_benchmark_checkpoint(mname):
        ckpt = _reg.load_benchmark_checkpoint(mname)
        meta = dict(ckpt["meta"])
        if meta.get("kind") == "modern":
            _, d, L, n_layers, _ = MODERN_BLOCKS[mname]
            n_layers = _LAYER_PLAN.get(mname, {}).get("n_moe_layers", n_layers)
            measured = None
            blk = _reg.build_block(mname, meta)
        else:
            blk, d, L, n_layers, measured = _build_model(mname)
        _reg.apply_checkpoint_weights(blk, ckpt)
        x_np = np.asarray(ckpt["x"], dtype=np.float32)
        x_cal = np.asarray(ckpt["x_cal"], dtype=np.float32)
        return blk, d, L, n_layers, measured, x_np, x_cal, ckpt["y_ref"], meta
    blk, d, L, n_layers, measured = _build_model(mname)
    x_np = (
        np.random.RandomState(model_input_seed(mname))
        .normal(0.0, 0.5, size=(1, L, d))
        .astype(np.float32)
    )
    return blk, d, L, n_layers, measured, x_np, None, None, None


def _fmt_primitive(name, st):
    """Format one primitive benchmark summary line."""
    return (
        f"  {name:10s}: {st['rounds']:2d} rds | "
        f"{st['online_bytes_per_elem']:6.1f} B | "
        f"key {st['key_bytes_per_elem']:7.1f} B "
        f"({st['key_bytes_per_elem_l128']:7.1f} B @l128) | "
        f"{st['time_ms']:8.2f} ms (IQR {st['time_s_iqr'] * 1e3:.2f}) | "
        f"MAE {st['mae']:.2e}"
    )


def _fmt_sublayer(name, st):
    """Format one sublayer benchmark summary line."""
    err = f"NMAE {st['nmae']:.2e}" if "nmae" in st else f"MAE {st['mae']:.2e}"
    return (
        f"  {name:18s}: {st['rounds']:3d} rds | "
        f"{st['online_bytes_1p'] / 1e6:7.2f} MB | "
        f"key {st['key_bytes_1p'] / 1e9:6.3f} GB "
        f"({st['key_bytes_1p_l128'] / 1e9:6.3f} GB @l128) | "
        f"{st['time_s']:7.3f} s | {err}"
    )


def _fmt_model(name, st):
    """Format one model benchmark summary line."""
    sfx = "" if st["measured"] else "_extrapolated"
    tag_m = " (extrapolated)" if sfx else " (measured)"
    metric = "nmae" if "nmae" in st else "mae"
    return (
        f"  {name:14s}: {st['total_rounds' + sfx]:5d} rds | "
        f"online {st['total_online_gb_1p' + sfx]:6.3f} GB 1P | "
        f"key {st['total_key_gb_1p' + sfx]:7.3f} GB 1P | "
        f"{st['total_time_s' + sfx]:7.2f} s{tag_m} "
        f"({st['block_time_s']:.2f} s/blk, "
        f"IQR {st['time_s_iqr']:.2f}) | "
        f"{metric.upper()} {st[metric]:.2e} "
        f"[p10 {st[f'{metric}_p10']:.2e}, p90 {st[f'{metric}_p90']:.2e}]"
    )


def run_variant(
    key,
    n_prim,
    repeats,
    models,
    skip_primitives,
    skip_sublayers,
    fss_prg=None,
    fss_prg_rounds=None,
    prng=None,
    primitives=None,
):
    """Benchmark primitives, sublayers, and models for one protocol variant."""
    title = apply_variant(
        key, fss_prg=fss_prg, fss_prg_rounds=fss_prg_rounds, prng=prng
    )
    mode = variant_spec(key)[0]
    c = prix.comm.get()
    c.set_verbosity(True)
    is_rank0 = c.get_rank() == 0
    res = {
        "title": title,
        "mode": mode,
        "config": {
            "truncation": cfg.encoder.truncation,
            "lut_indexing": cfg.encoder.lut_indexing,
            "fss_prg": str(cfg.mpc.get("fss_prg", "auto")),
            "prng": str(cfg.mpc.get("prng", "auto")),
            "fss_prg_rounds": int(cfg.mpc.get("fss_prg_rounds", 12)),
        },
        "primitives": {},
        "sublayers": {},
        "models": {},
    }
    # Provenance of THIS variant (after preset + overrides), recorded before
    # running so a crash still leaves a record of what was attempted.
    res["_env"] = provenance.variant_env(
        extra={"variant": key, "online_only": ONLINE_ONLY}
    )
    if is_rank0:
        prg = res["_env"]["prg"]
        prgs = f"prng {prg.get('prng_effective')}"
        # DPF/DCF trees (and their PRG) appear only under protocol "fss" or
        # SIGMA's ARS truncation; one-hot presets use the stream PRG alone.
        if getattr(cfg.mpc, "protocol", "beaver") == "fss" or getattr(
            cfg.encoder, "truncation", "prob"
        ) in ("sigma_ars", "sigma_ars_floor"):
            prgs += f", fss_prg {prg.get('fss_prg_effective')}"
        print(f"=== {title} [{prgs}] ===", flush=True)

    if not skip_primitives:
        prim_inputs = {
            "gelu": (
                np.linspace(-3.8, 3.8, n_prim),
                lambda x: 0.5 * x * (1.0 + erf(x / np.sqrt(2.0))),
            ),
            "silu": (
                np.linspace(-7.5, 7.5, n_prim),
                lambda x: x / (1.0 + np.exp(-x)),
            ),
            "sigmoid": (
                np.linspace(-7.5, 7.5, n_prim),
                lambda x: 1.0 / (1.0 + np.exp(-x)),
            ),
            "tanh": (np.linspace(-4.5, 4.5, n_prim), np.tanh),
            "erf": (np.linspace(-3.5, 3.5, n_prim), erf),
            "exp": (np.linspace(-15.0, -0.01, n_prim), np.exp),
            "reciprocal": (np.linspace(1.0, 30.0, n_prim), lambda x: 1.0 / x),
            "inv_sqrt": (
                np.linspace(0.1, 15.0, n_prim),
                lambda x: 1.0 / np.sqrt(x),
            ),
        }
        for name, (x_np, ref_fn) in prim_inputs.items():
            if primitives and name not in primitives:
                continue
            x_np = x_np.astype(np.float32)
            x = prix.array(x_np, src=0)
            _, st = _timed(
                lambda x=x, name=name: getattr(x, name)(),
                repeats,
                c,
                ref=ref_fn(x_np.astype(np.float64)),
            )
            del x, x_np
            st["time_ms"] = st["time_s"] * 1000.0
            st["online_bytes_per_elem"] = st["online_bytes_1p"] / n_prim
            st["key_bytes_per_elem"] = st["key_bytes_1p"] / n_prim
            st["key_bytes_per_elem_l128"] = st["key_bytes_1p_l128"] / n_prim
            res["primitives"][name] = st
            if is_rank0:
                print(_fmt_primitive(name, st), flush=True)
        gc.collect()

    if not skip_sublayers:  # real Layer-6 BERT-base activations
        import jax
        import jax.numpy as jnp

        ckpt_sub = _reg.load_benchmark_checkpoint("bert_base")
        sub_meta = ckpt_sub["meta"]
        subs = ckpt_sub["sublayers"]

        g_np = np.asarray(subs["sub_gelu_in"], dtype=np.float32)
        g = prix.array(g_np, src=0)
        g_64 = g_np.astype(np.float64)
        g_ref = 0.5 * g_64 * (1.0 + erf(g_64 / np.sqrt(2.0)))
        _, res["sublayers"]["gelu_128x3072"] = _timed(
            lambda: g.gelu(), repeats, c, ref=g_ref
        )
        res["sublayers"]["gelu_128x3072"]["checkpoint"] = sub_meta["repo"]
        res["sublayers"]["gelu_128x3072"]["checkpoint_layer"] = int(
            sub_meta["layer_start"]
        )
        del g, g_np, g_64, g_ref
        if is_rank0:
            print(
                _fmt_sublayer(
                    "gelu_128x3072", res["sublayers"]["gelu_128x3072"]
                ),
                flush=True,
            )

        s_np = np.asarray(subs["sub_softmax_in"], dtype=np.float32)
        s = prix.array(s_np, src=0)
        s_64 = s_np.astype(np.float64)
        e = np.exp(s_64 - s_64.max(axis=-1, keepdims=True))
        _, res["sublayers"]["softmax_12x128x128"] = _timed(
            lambda: s.softmax(axis=-1),
            repeats,
            c,
            ref=e / e.sum(axis=-1, keepdims=True),
        )
        res["sublayers"]["softmax_12x128x128"]["checkpoint"] = sub_meta["repo"]
        res["sublayers"]["softmax_12x128x128"]["checkpoint_layer"] = int(
            sub_meta["layer_start"]
        )
        del s, s_np, s_64, e
        if is_rank0:
            print(
                _fmt_sublayer(
                    "softmax_12x128x128",
                    res["sublayers"]["softmax_12x128x128"],
                ),
                flush=True,
            )

        l_np = np.asarray(subs["sub_ln_in"], dtype=np.float32)
        l_cal = np.asarray(subs["sub_ln_cal"], dtype=np.float32)
        ln_eps = float(sub_meta["eps"])
        ln_w = np.asarray(subs["sub_ln_w"], dtype=np.float32)
        ln_b = np.asarray(subs["sub_ln_b"], dtype=np.float32)
        ln = nn.LayerNorm(768, eps=ln_eps)
        ln.set_parameter("weight", jnp.asarray(ln_w, dtype=jnp.float32))
        ln.set_parameter("bias", jnp.asarray(ln_b, dtype=jnp.float32))
        with jax.default_device(jax.devices("cpu")[0]):
            ln_prescale = {
                k: int(v[1])
                for k, v in nn.calibrate_norm_prescale(ln, l_cal).items()
                if v[1] > 0
            }
        ln.make_private()
        lx = prix.array(l_np, src=0)
        l_64 = l_np.astype(np.float64)
        mu = l_64.mean(-1, keepdims=True)
        var = l_64.var(-1, keepdims=True)
        ln_ref = (l_64 - mu) / np.sqrt(var + ln_eps) * ln_w.astype(
            np.float64
        ) + ln_b.astype(np.float64)
        _, res["sublayers"]["layernorm_128x768"] = _timed(
            lambda: ln(lx), repeats, c, ref=ln_ref
        )
        res["sublayers"]["layernorm_128x768"]["checkpoint"] = sub_meta["repo"]
        res["sublayers"]["layernorm_128x768"]["checkpoint_layer"] = int(
            sub_meta["layer_start"]
        )
        res["sublayers"]["layernorm_128x768"]["prescale"] = ln_prescale
        del ln, lx, l_np, l_cal, l_64, mu, var, ln_w, ln_b, ln_ref
        if is_rank0:
            print(
                _fmt_sublayer(
                    "layernorm_128x768",
                    res["sublayers"]["layernorm_128x768"],
                ),
                flush=True,
            )
        gc.collect()

    for mname in models:
        blk, d, L, n_layers, measured, x_np, x_cal, y_ref, ckpt_meta = (
            _load_model_workload(mname)
        )
        # Plaintext reference on CPU so TPU BF16 / GPU TF32 never skew MAE.
        import jax

        with jax.default_device(jax.devices("cpu")[0]):
            blk_ref = np.asarray(blk(x_np), dtype=np.float64)
            if y_ref is not None:
                y_ref_64 = np.asarray(y_ref, dtype=np.float64)
                parity_rel = float(
                    np.abs(blk_ref - y_ref_64).max()
                    / max(float(np.abs(y_ref_64).max()), 1e-12)
                )
                assert parity_rel < 2e-5, (
                    f"{mname} plaintext relative parity drift "
                    f"{parity_rel:.3e} >= 2e-5"
                )
            prescale = (
                {
                    k: int(v[1])
                    for k, v in nn.calibrate_norm_prescale(blk, x_cal).items()
                    if v[1] > 0
                }
                if x_cal is not None
                else {}
            )
        blk.make_private()
        x = prix.array(x_np, src=0)
        _, st = _timed(lambda blk=blk, x=x: blk(x), repeats, c, ref=blk_ref)
        del blk, x, x_np, x_cal, y_ref, blk_ref
        jax.clear_caches()
        gc.collect()
        st.update(
            {
                "seq_len": L,
                "d_model": d,
                "n_layers": n_layers,
                "input_seed": (
                    None if ckpt_meta is not None else model_input_seed(mname)
                ),
            }
        )
        if ckpt_meta is not None:
            st["checkpoint"] = ckpt_meta["repo"]
            st["checkpoint_layer"] = int(ckpt_meta["layer_start"])
            if int(ckpt_meta["layer_end"]) - int(ckpt_meta["layer_start"]) > 1:
                st["checkpoint_layers"] = [
                    int(ckpt_meta["layer_start"]),
                    int(ckpt_meta["layer_end"]),
                ]
            st["prescale"] = prescale
        if mname.removesuffix("_full") in MODEL_NOTES:
            st["note"] = MODEL_NOTES[mname.removesuffix("_full")]
        if mname.removesuffix("_full") in _LAYER_PLAN:
            st.update(
                {
                    f"model_{k}": v
                    for k, v in _LAYER_PLAN[mname.removesuffix("_full")].items()
                }
            )
        res["models"][mname] = add_totals(st, n_layers, measured)
        if is_rank0:
            print(_fmt_model(mname, res["models"][mname]), flush=True)

    return res


def add_totals(st, n_layers, measured):
    """Compute whole-model totals from block or full-model measurements.

    One measured block -> totals named *_extrapolated (x n_layers; embeddings,
    pooler and inter-layer effects ignored). *_full models: the timed run
    already covers every layer, totals are measured and per-block values are
    averages.
    """
    st = dict(st)
    st["measured"] = bool(measured)
    if measured:
        st.update(
            {
                "measured_layers": int(measured),
                "block_rounds": st["rounds"] / measured,
                "block_time_s": st["time_s"] / measured,
                "total_rounds": st["rounds"],
                "total_online_gb_1p": st["online_bytes_1p"] / 1e9,
                "total_online_gb_2p": 2 * st["online_bytes_1p"] / 1e9,
                "total_key_gb_1p": st["key_bytes_1p"] / 1e9,
                "total_key_gb_1p_l128": st["key_bytes_1p_l128"] / 1e9,
                "total_time_s": st["time_s"],
            }
        )
        if "time_offline_s" in st:
            st["total_time_offline_s"] = st["time_offline_s"]
        key_total = st["key_bytes_1p_l128"]
        sfx = ""
    else:
        sfx = "_extrapolated"
        st.update(
            {
                "block_rounds": st["rounds"],
                "block_time_s": st["time_s"],
                "total_rounds" + sfx: st["rounds"] * n_layers,
                "total_online_gb_1p" + sfx: st["online_bytes_1p"]
                * n_layers
                / 1e9,
                "total_online_gb_2p" + sfx: 2
                * st["online_bytes_1p"]
                * n_layers
                / 1e9,
                "total_key_gb_1p" + sfx: st["key_bytes_1p"] * n_layers / 1e9,
                "total_key_gb_1p_l128" + sfx: st["key_bytes_1p_l128"]
                * n_layers
                / 1e9,
                "total_time_s" + sfx: st["time_s"] * n_layers,
            }
        )
        if "time_offline_s" in st:
            st["total_time_offline_s" + sfx] = st["time_offline_s"] * n_layers
        key_total = st["key_bytes_1p_l128"] * n_layers
    # What a real dealer would need to ship one party's keys (not in time_s).
    st["key_transfer_s" + sfx] = {
        k: key_total * 8 / (g * 1e9) for k, g in KEY_LINKS_GBPS.items()
    }
    st["block_key_transfer_s"] = {
        k: st["key_bytes_1p_l128"] / (measured or 1) * 8 / (g * 1e9)
        for k, g in KEY_LINKS_GBPS.items()
    }
    # Pure propagation latency of sequential rounds on emulated profiles.
    st["latency_floor_s" + sfx] = {
        k: st["total_rounds" + sfx] * rtt for k, rtt in RTT_S.items()
    }
    return st


def session_variant_order(variants, session_idx, n_sessions):
    """Return variant execution order for `session_idx` of `n_sessions`.

    Session 0 runs in the requested order. Later sessions cyclically shift the
    order by `(session_idx * len(variants)) // n_sessions` so each variant runs
    at maximally separated points across a multi-session study, keeping a
    transient load spike from hitting the same variants in a majority of
    sessions.
    """
    ordered = list(variants)
    if n_sessions <= 1 or len(ordered) <= 1 or session_idx <= 0:
        return ordered
    shift = (int(session_idx) * len(ordered)) // int(n_sessions)
    return ordered[shift:] + ordered[:shift]


def _session_load_wait_s(session_idx):
    """Return load-settle wait budget (s) before starting `session_idx`."""
    env_wait = float(os.environ.get("PRIX_LOAD_WAIT_S", "0") or 0)
    if session_idx <= 0:
        return env_wait
    return max(env_wait, 180.0)


def _trim_heap():
    """Return freed glibc heap pages to the OS between variants on Linux."""
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


def merge_sessions(results):
    """Merge per-variant outputs across independent MPC sessions."""
    if len(results) == 1:
        return results[0]
    out = json.loads(json.dumps(results[0]))
    if isinstance(out.get("_env"), dict):
        out["_env"]["sessions"] = len(results)
        for field, dest in (
            ("loadavg_start", "session_loadavg_starts"),
            ("loadavg", "session_loadavgs"),
            ("timestamp", "session_timestamps"),
            ("variants", "session_variant_orders"),
        ):
            vals = [(r.get("_env") or {}).get(field) for r in results]
            if any(v is not None for v in vals):
                out["_env"][dest] = vals
    spreads = []
    for key, var in out.items():
        if key.startswith("_") or not isinstance(var, dict):
            continue
        var["_env"]["sessions"] = len(results)
        var["_env"]["session_cfg_hashes"] = [
            r[key]["_env"]["cfg_hash"] for r in results
        ]
        for field, dest in (
            ("loadavg", "session_loadavgs"),
            ("timestamp", "session_timestamps"),
        ):
            vals = [r[key]["_env"].get(field) for r in results]
            if any(v is not None for v in vals):
                var["_env"][dest] = vals
        for sec in ("primitives", "sublayers", "models"):
            for name, st in var.get(sec, {}).items():
                sess_times = [
                    float(np.median(r[key][sec][name]["time_samples"]))
                    for r in results
                    if r[key][sec][name].get("time_samples")
                ]
                for r in results[1:]:
                    other = r[key][sec][name]
                    for k, v in other.items():
                        if isinstance(v, list) and (
                            k.endswith("_samples")
                            or k in ("mae_all", "nmae_all", "max_err_all")
                        ):
                            st[k] = list(st.get(k, [])) + list(v)
                summarize(st)
                if sess_times:
                    st["session_time_s"] = sess_times
                    lo, hi = min(sess_times), max(sess_times)
                    if lo > 0 and hi / lo > 1.15:
                        spreads.append((key, name, hi / lo, sess_times))
                if sec == "primitives":
                    st["time_ms"] = st["time_s"] * 1000.0
                if sec == "models":
                    var[sec][name] = add_totals(
                        st, st["n_layers"], st.get("measured_layers")
                    )
    for key, name, ratio, sess_times in spreads:
        fmt = ", ".join(f"{t:.2f}s" for t in sess_times)
        print(
            f"WARNING: {key}/{name} cross-session median spread "
            f"{ratio:.2f}x [{fmt}]",
            flush=True,
        )
    return out


def _party_main(args):
    import jax

    global ONLINE_ONLY
    ONLINE_ONLY = bool(getattr(args, "online_only", False))
    moe_ovr = {
        k: v
        for k, v in (
            ("routing", getattr(args, "moe_routing", None)),
            ("topk_method", getattr(args, "topk_method", None)),
        )
        if v
    }
    _reg.BENCH_OVERRIDES.update(moe_ovr)
    out = {}
    for key in args.variants:
        out[key] = run_variant(
            key,
            args.n_prim,
            args.repeats,
            args.models,
            args.skip_primitives,
            args.skip_sublayers,
            args.fss_prg,
            args.fss_prg_rounds,
            getattr(args, "prng", None),
            getattr(args, "primitives", None),
        )
        jax.clear_caches()
        gc.collect()
        _trim_heap()
    out["_env"] = {
        **provenance.host_info(),
        "git": provenance.git_info(),
        "argv": sys.argv[1:],
        "repeats": args.repeats,
        "n_prim": args.n_prim,
        "variants": list(args.variants),
        "models": list(args.models),
        "fss_prg_requested": args.fss_prg,
        "prng_requested": getattr(args, "prng", None),
        "fss_prg_rounds": args.fss_prg_rounds,
        "online_only": ONLINE_ONLY,
        "moe_overrides": dict(_reg.BENCH_OVERRIDES),
        "devices": [str(d) for d in jax.devices()],
        "loadavg_start": getattr(args, "loadavg_start", None),
        "ignore_load": bool(getattr(args, "ignore_load", False)),
        "multihost": bool(getattr(args, "peers", None)),
        "peers": getattr(args, "peers", None),
        "simulated_dealer": provenance.simulated_dealer(),
    }
    gpu_name = provenance.gpu_model(
        prefer=args.device
        if str(args.device).startswith(("cuda", "rocm"))
        else None
    )
    if gpu_name:
        out["_env"]["gpu"] = gpu_name
    return out


def _tls_for(tls_dir, rank, no_tls=False):
    if no_tls:
        return False
    if not tls_dir:
        return None
    return {
        "certfile": os.path.join(tls_dir, f"party{rank}.pem"),
        "keyfile": os.path.join(tls_dir, f"party{rank}.key"),
        "cafile": os.path.join(tls_dir, "ca.pem"),
    }


def _run_multihost(args):
    """Run one party of a multi-host TCP benchmark session."""
    peers = [p.strip() for p in args.peers.split(",") if p.strip()]
    if len(peers) != 2:
        raise SystemExit(
            "--peers needs exactly 2 host:port entries "
            f"(2 MPC parties, simulated dealer); got {peers}"
        )
    all_loopback = all(
        tcp_communicator.is_local_host(h)
        for h, _ in tcp_communicator.parse_peers(peers)
    )
    if not all_loopback:
        os.environ.setdefault("PRIX_BIND_HOST", "0.0.0.0")
    prix.init(
        rank=args.rank,
        world_size=2,
        transport="tcp",
        peers=peers,
        tls=_tls_for(args.tls_dir, args.rank, args.no_tls),
        device=args.device,
    )
    try:
        return _party_main(args)
    finally:
        prix.uninit()


def default_out(device, stem):
    """Return default output JSON path for a device and benchmark stem."""
    dev = device.replace(":", "")
    tag = provenance.cpu_slug() if dev == "cpu" else dev
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "results",
        f"{stem}_{dev}_{tag}.json",
    )


def parse_args(argv=None):
    """Parse CLI arguments for the FSS modes benchmark."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--device", default="cpu", help="'cpu', 'cuda', 'rocm', or 'tpu'"
    )
    p.add_argument(
        "--modes",
        default=None,
        help=(
            f"comma-separated subset of {all_variant_keys()} "
            "(default: all main variants)"
        ),
    )
    p.add_argument(
        "--models",
        default="bert_base,bert_base_16,bert_large,gpt2_64",
        help=(
            f"comma-separated subset of {list(MODELS) + list(MODERN_BLOCKS)} "
            "(or ''); append _full to run every layer (measured, not "
            "extrapolated), e.g. bert_base_full"
        ),
    )
    p.add_argument(
        "--n-prim",
        type=int,
        default=1000,
        help="elements per primitive benchmark",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=10,
        help=(
            "timed repeats per benchmark "
            "(all used; each also yields one MAE sample)"
        ),
    )
    p.add_argument(
        "--sessions",
        type=int,
        default=1,
        help=(
            "independent party sessions (fresh OS-entropy MPC seeds each); "
            "samples are pooled"
        ),
    )
    p.add_argument("--skip-primitives", action="store_true")
    p.add_argument(
        "--primitives",
        default=None,
        help="comma-separated subset of primitives (default: all 8)",
    )
    p.add_argument("--skip-sublayers", action="store_true")
    p.add_argument(
        "--fss-prg",
        default=None,
        choices=["chacha", "aes128", "auto"],
        help=(
            "PRG for DPF/DCF trees (default: the preset's). auto = aes128 if "
            "the AES-NI kernel loads on this CPU backend, else chacha. The "
            "EFFECTIVE PRG is recorded per variant."
        ),
    )
    p.add_argument(
        "--fss-prg-rounds",
        type=int,
        default=None,
        help="ChaCha rounds (12 or 20) when the FSS PRG is chacha",
    )
    p.add_argument(
        "--prng",
        default=None,
        choices=["auto", "aes128", "chacha12", "siphash24"],
        help="PRG for Beaver triples / masks (cfg.mpc.prng; default: preset's)",
    )
    p.add_argument(
        "--moe-routing",
        default=None,
        choices=["oblivious", "revealed"],
        help=(
            "MoE blocks: secret routing (default) or the insecure "
            "revealed-routing baseline"
        ),
    )
    p.add_argument(
        "--topk-method",
        default=None,
        choices=["pairwise", "argmax"],
        help="MoE blocks: secure top-k method (default pairwise)",
    )
    p.add_argument(
        "--online-only",
        action="store_true",
        help=(
            "time only the online phase: record each run's correlated "
            "randomness first (prix.dealer), then time its replay"
        ),
    )
    p.add_argument(
        "--network",
        default=None,
        help=(
            "emulated network for the local TCP transport: "
            "lan | wan | <latency_ms>,<bandwidth_mbps>"
        ),
    )
    p.add_argument(
        "--max-load",
        type=float,
        default=2.0,
        help="abort if the 1-minute load average exceeds this at start",
    )
    p.add_argument(
        "--ignore-load",
        action="store_true",
        help="run even if the machine is loaded (recorded in the result)",
    )
    p.add_argument(
        "--rank",
        type=int,
        default=None,
        help="multi-host: this process's party rank (0 or 1); requires --peers",
    )
    p.add_argument(
        "--peers",
        default=None,
        help=(
            "multi-host: host:port of party 0 and party 1, comma-separated "
            "(TCP transport)"
        ),
    )
    p.add_argument(
        "--tls-dir",
        default=None,
        help=(
            "multi-host: directory with ca.pem, party<rank>.pem, "
            "party<rank>.key (mutual TLS)"
        ),
    )
    p.add_argument(
        "--no-tls",
        action="store_true",
        help=(
            "multi-host: plaintext TCP on a trusted isolated network (cost "
            "measurement; recorded as plaintext_transport)"
        ),
    )
    p.add_argument(
        "--out",
        default=None,
        help=(
            "JSON output path "
            "(default: benchmarks/results/fss_modes_<device>_<cpu>.json)"
        ),
    )
    args = p.parse_args(argv)
    if args.modes:
        args.variants = [v for v in args.modes.split(",") if v]
    else:
        args.variants = list(MAIN_VARIANTS)
    args.models = [m for m in args.models.split(",") if m]
    args.primitives = (
        [v for v in args.primitives.split(",") if v]
        if args.primitives
        else None
    )
    for v in args.variants:
        assert v in all_variant_keys(), f"unknown variant {v!r}"
    for m in args.models:
        base = m.removesuffix("_full")
        assert base in MODELS or base in MODERN_BLOCKS, f"unknown model {m!r}"
    if (args.rank is None) != (args.peers is None):
        p.error("--rank and --peers go together")
    return args


def main(argv=None):
    """Run the FSS modes benchmark CLI."""
    args = parse_args(argv)
    # Cost benchmark: explicit opt-in to the simulated dealer.
    provenance.use_simulated_dealer()
    ckpt_models = list(args.models)
    if not args.skip_sublayers and "bert_base" not in ckpt_models:
        ckpt_models.append("bert_base")
    _reg.ensure_benchmark_checkpoints(ckpt_models)
    out = args.out or default_out(args.device, "fss_modes")
    if args.peers:
        if args.sessions != 1:
            raise SystemExit(
                "--sessions is not supported with --peers; "
                "rerun the command instead"
            )
        args.loadavg_start = provenance.check_load(
            args.max_load, args.ignore_load, what="FSS benchmark"
        )
        results = _run_multihost(args)
        if args.rank != 0:
            return
    else:
        net = None
        if args.network:
            net = (
                args.network
                if args.network in ("lan", "wan")
                else tuple(float(v) for v in args.network.split(","))
            )
        n_sessions = max(1, args.sessions)
        sess_results = []
        for s in range(n_sessions):
            what = (
                "FSS benchmark"
                if n_sessions == 1
                else f"FSS benchmark session {s + 1}/{n_sessions}"
            )
            sess_args = copy.copy(args)
            sess_args.variants = session_variant_order(
                args.variants, s, n_sessions
            )
            sess_args.loadavg_start = provenance.check_load(
                args.max_load,
                args.ignore_load,
                what=what,
                wait_s=_session_load_wait_s(s),
            )
            sess_results.append(
                prix.run(
                    _party_main,
                    sess_args,
                    world_size=2,
                    device=args.device,
                    network=net,
                )
            )
        results = merge_sessions(sess_results)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Head-to-head benchmark: PyTorch CrypTen/Curl/SHAFT vs PriX non-FSS presets.

Compares all four non-FSS protocol families (`curl`, `shaft`, `poly`,
`crypten`) in PriX (2-round Pi_Cmp comparisons by default) against their
PyTorch CrypTen counterparts (8-round GMW comparisons). Each key names the
compared pair; PriX runs that preset's `<key>_prob` variant
(`benchmarks/variants_ablation.py`: interactive 1-round [EGK+20] TruncPr
products and LUT indices — matching PyTorch `curl`/`poly` and replacing the
0-round local CrypTen truncation used by PyTorch `shaft`/`crypten`, which
PriX refuses unconditionally), and records the variant in each result's
`_env`:
  - `curl`: official jimouris/curl (`configs/default.yaml`: bior2.2 wavelet
    one-hot LUTs + [EGK+20] TruncPr)
  - `shaft`: official andeskyl/SHAFT (`shaft.yaml`: Fourier activations + ODE
    softmax, 0-round local CrypTen truncation)
  - `poly`: PUMA/Nimbus piecewise polynomials installed via an in-memory shim
    on jimouris/curl (`_install_poly_into_curl`, inheriting `default.yaml`'s
    [EGK+20] TruncPr)
  - `crypten`: jimouris/curl's shipped `configs/approximations.yaml`
    (CrypTen polynomial/NR/limit approximations, 0-round local CrypTen
    truncation: `trunc_method.prod: "crypten"`)

For pure compiler/implementation isolation at identical protocol math against
official Curl, PriX also exposes `curl_gmw` (`curl_prob` with
`mpc.cmp: "gmw"`, 8-round GMW carry-lookahead comparisons). `spline` runs the
preset itself.

Both frameworks simulate the dealer locally (`mpc.dealer: simulated` with the
explicit `mpc.simulated_dealer: true` opt-in for PriX; `mpc.provider: TFP` for
PyTorch CrypTen/Curl/SHAFT), so these are cost measurements, NOT secure
executions. Following standard MPC evaluation practice, both frameworks default
to timing the **online phase** alone: PriX (`prix_online`) runs
`prix.dealer.record` untimed before `prix.dealer.replay`, and PyTorch
CrypTen/Curl/SHAFT traces/fills `TupleProvider` once per workload and replays
from the cached tuples with per-hit share cloning. Pass `--prix-inline` to time
PriX with inline simulated-dealer randomness generation under `'prix'`, and pass
`--crypten-inline` to time PyTorch CrypTen/Curl/SHAFT with inline `TFP` triple
generation.
"""

import argparse
import contextlib
import datetime
import gc
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

# Allow multi-process GPU runs without preallocating 75% VRAM per process.
# Avoid `cuda_async` on AMD ROCm hosts (where XLA uses `"default"`).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if os.path.exists("/dev/kfd") and not os.path.exists("/dev/nvidia0"):
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "default")
else:
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")

MODES = [
    # (key, title, config file (CrypTen-fork name))
    ("spline", "PriX spline", "spline.yaml"),
    ("crypten", "CrypTen approximations", "approximations.yaml"),
    ("poly", "PUMA/Nimbus piecewise poly", "poly.yaml"),
    ("shaft", "SHAFT (Fourier + ODE)", "shaft.yaml"),
    ("curl", "Curl wavelet LUTs", "curl.yaml"),
    ("curl_gmw", "Curl wavelet LUTs (GMW)", "curl.yaml"),
]
# PriX side of each compared pair: a benchmarks/variants_ablation.py variant
# whose base preset is the key's config file. Keys not listed run the preset.
PRIX_VARIANTS = {
    "crypten": "crypten_prob",
    "poly": "poly_prob",
    "shaft": "shaft_prob",
    "curl": "curl_prob",
    "curl_gmw": "curl_gmw",
}
MODE_KEYS = [m[0] for m in MODES]
CRYPTEN_MODES = ("curl", "shaft", "poly", "crypten")
BASELINE_MODES = ("curl", "shaft", "poly", "crypten")
_LLM_LABELS = (
    "BertTiny (2-Block, seq=16)",
    "BertBase (1-Block, seq=16)",
    "GPT2 (1-Block, seq=16)",
    "Llama (1-Block, d=768, seq=16)",
    "ModernBert (1-Block, seq=16)",
)
_LLM_CHECKPOINTS = {
    "BertTiny (2-Block, seq=16)": "bert_tiny_16",
    "BertBase (1-Block, seq=16)": "bert_base_16",
    "GPT2 (1-Block, seq=16)": "gpt2_16",
}
SHAFT_BASELINE_LABEL = (
    "SHAFT baseline runs against official upstream andeskyl/SHAFT repository "
    "(NDSS 2025); TFP simulated dealer"
)

FRAMEWORK_LABELS = {
    "crypten": "CrypTen (PyTorch)",
    "prix": "PriX (JAX)",  # default TCP transport
    "prix_shm": "PriX (JAX, shared-memory transport)",
    "prix_gloo": "PriX (JAX, gloo transport)",
    "prix_online": "PriX (JAX, online phase only)",
    "prix_shm_online": "PriX (JAX, shared-memory transport, online phase only)",
    "prix_gloo_online": "PriX (JAX, gloo transport, online phase only)",
}


class AttrDict(dict):
    """Dictionary with attribute-style item access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as err:
            raise AttributeError(key) from err

    def __setattr__(self, key, value):
        self[key] = value


def _bench_fn(
    fn,
    warmup,
    repeats,
    sync_fn=None,
    barrier=None,
    comm_get=None,
    return_samples=False,
    prepare=None,
    return_last_out=False,
    key_reset=None,
    key_stats=None,
):
    """Return median wall time (ms) over `repeats` runs.

    If `comm_get` is given, also returns the median per-run communication
    statistics recorded by the communicator: time spent inside communication
    calls (ms, includes waiting for the peer), rounds, and bytes sent.

    `prepare`, if given, is called untimed before every run and returns a
    context manager that the run executes in (PriX online-only: record the
    randomness, then replay it). If `return_last_out` is True, appends the
    output of the final `fn()` call to the returned tuple without running `fn`
    an extra time.

    `key_reset`, if given, is called before each run's `prepare`, and
    `key_stats` after the run; it returns that run's correlated-randomness
    sizes (`bytes`, `bytes_l128`) or None, and the medians join the
    communication statistics.
    """
    import contextlib

    prepare = prepare or contextlib.nullcontext
    last_out = None
    for _ in range(warmup):
        with prepare():
            out = fn()
            if sync_fn is not None:
                sync_fn(out)
            del out
    times, comm, ks_list = [], [], []
    n_rep = int(repeats)
    for idx in range(n_rep):
        if barrier is not None:
            barrier()
        if key_reset is not None:
            key_reset()
        ctx = prepare()
        if barrier is not None:
            barrier()
        if comm_get is not None:
            comm_get().reset_communication_stats()
        t0 = time.perf_counter()
        with ctx:
            out = fn()
            if sync_fn is not None:
                sync_fn(out)
        ctx = None
        times.append((time.perf_counter() - t0) * 1000.0)  # ms
        ks = key_stats() if key_stats is not None else None
        if ks is not None:
            ks_list.append(ks)
        if return_last_out and idx + 1 == n_rep:
            last_out = out
        else:
            del out
        if comm_get is not None:
            c = comm_get()
            comm.append((c.comm_time * 1000.0, c.comm_rounds, c.comm_bytes))
    median_ms = float(np.median(times))
    samples = [round(float(t), 4) for t in times]
    if comm_get is None:
        if return_last_out:
            return (
                (median_ms, samples, last_out)
                if return_samples
                else (median_ms, last_out)
            )
        return (median_ms, samples) if return_samples else median_ms
    arr = np.array(comm, dtype=np.float64)
    stats = {
        "comm_ms": float(np.median(arr[:, 0])),
        "rounds": float(np.median(arr[:, 1])),
        "bytes": float(np.median(arr[:, 2])),
    }
    if ks_list:
        stats["key_bytes_1p"] = float(np.median([k["bytes"] for k in ks_list]))
        stats["key_bytes_1p_l128"] = float(
            np.median([k["bytes_l128"] for k in ks_list])
        )
    if return_last_out:
        return (
            (median_ms, stats, samples, last_out)
            if return_samples
            else (median_ms, stats, last_out)
        )
    return (median_ms, stats, samples) if return_samples else (median_ms, stats)


def _git_head(repo_dir):
    if not repo_dir or not os.path.isdir(repo_dir):
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _git_clean(repo_dir):
    if not repo_dir or not os.path.isdir(repo_dir):
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", repo_dir, "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out == ""
    except Exception:
        return None


def _cpu_model():
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _gpu_model(prefer=None):
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import provenance

        return provenance.gpu_model(prefer=prefer)
    except Exception:
        return None


def _collect_metadata(args):
    req_modes = [
        m.strip()
        for m in getattr(args, "modes", ",".join(CRYPTEN_MODES)).split(",")
        if m.strip()
    ]
    meta = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": _cpu_model(),
        "gpu_model": _gpu_model(
            prefer=args.device
            if str(args.device).startswith(("cuda", "rocm"))
            else None
        ),
        "device": args.device,
        "prix_commit": _git_head(args.prix_root),
        "crypten_commit": _git_head(args.crypten_root),
        "crypten_tree_clean": _git_clean(args.crypten_root),
        "shaft_commit": (
            _git_head(args.shaft_root)
            if getattr(args, "shaft_root", None)
            else None
        ),
        "shaft_tree_clean": (
            _git_clean(args.shaft_root)
            if getattr(args, "shaft_root", None)
            else None
        ),
        "loadavg_1m_at_start": (
            os.getloadavg()[0] if hasattr(os, "getloadavg") else None
        ),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "llm_warmup": args.llm_warmup,
        "llm_repeats": args.llm_repeats,
        "crypten_online_only": not getattr(args, "crypten_inline", False),
        "simulated_dealer": True,
        "notes": (
            {"shaft/crypten": SHAFT_BASELINE_LABEL}
            if "shaft" in req_modes
            else {}
        ),
    }
    for pkg, meta_key in (("jax", "jax_version"), ("torch", "torch_version")):
        try:
            meta[meta_key] = importlib.metadata.version(pkg)
        except Exception:
            pass
    return meta


def _save_part(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def _load_part(path):
    if not os.path.exists(path):
        raise RuntimeError(
            f"benchmark run produced no results ({path}); "
            "see the worker errors above"
        )
    with open(path) as f:
        return json.load(f)


def _fresh_part(path):
    """Remove leftover part files so crashed runs aren't seen as valid."""
    if os.path.exists(path):
        os.remove(path)
    return path


def _deep_merge(base, override):
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _shared_keys(src, ref):
    """The part of nested dict `src` whose keys also exist in `ref`."""
    out = {}
    for k, v in src.items():
        if k in ref:
            out[k] = (
                _shared_keys(v, ref[k])
                if isinstance(v, dict) and isinstance(ref[k], dict)
                else v
            )
    return out


def _config_dir(root):
    """Return preset config directory (prix/config or configs)."""
    pkg = os.path.join(root, "prix", "config")
    return pkg if os.path.isdir(pkg) else os.path.join(root, "configs")


# The CrypTen fork's config file and PriX's copy of it have different names;
# both sides are looked up by the fork's file name.
_PRIX_CFG_NAMES = {"approximations.yaml": "crypten.yaml"}


def _cfg_path(root, cfg_name):
    """Returns `cfg_name` in `root`'s config dir, or PriX's copy of it."""
    cdir = _config_dir(root)
    if os.path.basename(cdir) == "configs" and cfg_name == "curl.yaml":
        return os.path.join(cdir, "default.yaml")
    path = os.path.join(cdir, cfg_name)
    if not os.path.exists(path) and cfg_name in _PRIX_CFG_NAMES:
        path = os.path.join(cdir, _PRIX_CFG_NAMES[cfg_name])
    return path


def _prix_variant(key, cfg_name):
    """(variant name or None, dotted overrides) for the PriX side of `key`."""
    variant = PRIX_VARIANTS.get(key)
    if variant is None:
        return None, {}
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from variants_ablation import ABLATION_VARIANTS

    base, overrides, _ = ABLATION_VARIANTS[variant]
    preset = os.path.splitext(_PRIX_CFG_NAMES.get(cfg_name, cfg_name))[0]
    if base != preset:
        raise ValueError(
            f"PRIX_VARIANTS[{key!r}] = {variant!r} is based on {base!r}, "
            f"but {key!r} loads {cfg_name!r}"
        )
    return variant, dict(overrides)


def _merged_config(
    root,
    cfg_name,
    tmp_dir,
    tag,
    fallback_root=None,
    prix_mpc=None,
    mode_key=None,
    prix_overrides=None,
):
    """default.yaml <- mode yaml, simulated dealer on; written to tmp_dir.

    `prix_mpc` holds `mpc` settings for the PriX side only (the PRGs asked
    for on the command line); `prix_overrides` holds the dotted overrides of
    the PriX side's variant (`_prix_variant`), applied before `prix_mpc`.
    """
    import yaml

    with open(os.path.join(_config_dir(root), "default.yaml")) as f:
        base = yaml.safe_load(f)
    mode_cfg_path = _cfg_path(root, cfg_name)
    from_prix = False
    if not os.path.exists(mode_cfg_path) and fallback_root is not None:
        mode_cfg_path = _cfg_path(fallback_root, cfg_name)
        from_prix = True
    with open(mode_cfg_path) as f:
        mode = yaml.safe_load(f)
    if from_prix:
        # CrypTen side on PriX's yaml (`poly`): CrypTen truncates by
        # `encoder.trunc_method`, so PriX's truncation keys do not apply.
        for k in ("truncation", "lut_indexing"):
            mode.get("encoder", {}).pop(k, None)
    merged = _deep_merge(base, mode)
    if fallback_root is not None:
        # CrypTen side: use PriX's value for every setting both merged configs
        # define, so both frameworks run with identical parameters (config
        # only; no code changes).
        with open(
            os.path.join(_config_dir(fallback_root), "default.yaml")
        ) as f:
            prix_merged = yaml.safe_load(f)
        prix_mode_path = _cfg_path(fallback_root, cfg_name)
        if os.path.exists(prix_mode_path):
            with open(prix_mode_path) as f:
                prix_merged = _deep_merge(prix_merged, yaml.safe_load(f))
        merged = _deep_merge(merged, _shared_keys(prix_merged, merged))
        # Same algorithm, different names: PriX calls CrypTen's softmax
        # "approximation" (max-subtract, exp, reciprocal) "composite".
        for fn in ("softmax", "log_softmax"):
            f_cfg = merged.get("functions", {}).get(fn, {})
            if f_cfg.get("method") == "composite":
                f_cfg["method"] = "approximation"
        fn_map = {
            "max_method": ("max", "method"),
            "exp_method": ("exp", "method"),
            "exp_iterations": ("exp", "iterations"),
            "reciprocal_method": ("reciprocal", "method"),
            "reciprocal_nr_iters": ("reciprocal", "nr_iters"),
            "reciprocal_all_pos": ("reciprocal", "all_pos"),
            "reciprocal_initial": ("reciprocal", "initial"),
            "sqrt_method": ("inv_sqrt", "method"),
            "sqrt_nr_iters": ("inv_sqrt", "nr_iters"),
            "sqrt_nr_initial": ("inv_sqrt", "nr_initial"),
            "sigmoid_tanh_method": ("sigmoid_tanh", "method"),
            "sigmoid_fs_terms": ("sigmoid_tanh", "sigmoid_fs_terms"),
            "tanh_fs_terms": ("sigmoid_tanh", "tanh_fs_terms"),
            "softmax_method": ("softmax", "method"),
            "softmax_ode_clip": ("softmax", "ode_clip"),
            "softmax_ode_iter_num": ("softmax", "ode_iter_num"),
            "softmax_ode_ub": ("softmax", "ode_ub"),
            "softmax_ode_lb": ("softmax", "ode_lb"),
            "erf_method": ("erf", "method"),
            "erf_fs_period": ("erf", "fs_period"),
            "erf_fs_terms": ("erf", "fs_terms"),
            "gelu_method": ("gelu", "method"),
            "gelu_fs_period": ("gelu", "fs_period"),
            "gelu_fs_terms": ("gelu", "fs_terms"),
            "silu_method": ("silu", "method"),
            "silu_fs_period": ("silu", "fs_period"),
            "silu_fs_terms": ("silu", "fs_terms"),
        }
        if "sqrt_nr_iters" in merged.get("functions", {}):
            prix_fns = prix_merged.get("functions", {})
            for shaft_k, (p_grp, p_k) in fn_map.items():
                if p_grp in prix_fns and p_k in prix_fns[p_grp]:
                    merged["functions"][shaft_k] = prix_fns[p_grp][p_k]
    if fallback_root is not None:
        merged.setdefault("mpc", {})["provider"] = "TFP"
        if isinstance(merged.get("cost"), dict):
            merged["cost"]["estimate_cost"] = False
    else:  # PriX side: the simulated dealer needs an explicit opt-in
        merged.setdefault("mpc", {})["dealer"] = "simulated"
        merged["mpc"]["simulated_dealer"] = True
        for dotted, val in (prix_overrides or {}).items():
            *grps, leaf = dotted.split(".")
            node = merged
            for g in grps:
                node = node.setdefault(g, {})
            node[leaf] = val
        merged["mpc"].update(prix_mpc or {})
    merged.setdefault("functions", {}).setdefault("exp", {}).setdefault(
        "all_neg", False
    )
    key_tag = f"_{mode_key}" if mode_key else ""
    path = os.path.join(tmp_dir, f"_{tag}{key_tag}_{cfg_name}")
    with open(path, "w") as f:
        yaml.safe_dump(merged, f)
    return path


def _make_hashable(obj):
    """Recursively convert mutable containers into hashable tuples."""
    if isinstance(obj, list):
        return tuple(_make_hashable(x) for x in obj)
    if isinstance(obj, tuple):
        return tuple(_make_hashable(x) for x in obj)
    if isinstance(obj, dict):
        return tuple(
            sorted(
                (
                    (_make_hashable(k), _make_hashable(v))
                    for k, v in obj.items()
                ),
                key=lambda kv: repr(kv[0]),
            )
        )
    if isinstance(obj, (set, frozenset)):
        items = [_make_hashable(x) for x in obj]
        try:
            return tuple(sorted(items))
        except TypeError:
            return tuple(sorted(items, key=repr))
    if isinstance(obj, np.ndarray):
        return ("ndarray", obj.shape, str(obj.dtype), obj.tobytes())
    if type(obj).__name__ == "Tensor" and hasattr(obj, "detach"):
        arr = obj.detach().cpu().numpy()
        return (
            "tensor",
            arr.shape,
            str(obj.dtype),
            str(obj.device),
            arr.tobytes(),
        )
    return obj


def _tuple_cache_key(func_name, args, kwargs):
    """Build a hashable TupleProvider lookup key from call inputs."""
    kw = tuple(
        sorted(
            ((k, _make_hashable(v)) for k, v in (kwargs or {}).items()),
            key=lambda kv: kv[0],
        )
    )
    return (func_name, _make_hashable(args), kw)


def _tuple_bytes(obj):
    """Return total tensor share bytes in a TupleProvider return value."""
    import torch

    if isinstance(obj, (tuple, list)):
        return sum(_tuple_bytes(x) for x in obj)
    cur = obj
    while not isinstance(cur, torch.Tensor):
        if hasattr(cur, "_tensor"):
            cur = cur._tensor
        elif hasattr(cur, "share"):
            cur = cur.share
        else:
            return 0
    return int(cur.numel() * cur.element_size())


def _clone_tuple(obj, device=None):
    """Clone cached TupleProvider outputs so in-place ops never mutate cache."""
    import torch

    if isinstance(obj, list):
        return [_clone_tuple(x, device=device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tuple(x, device=device) for x in obj)
    if isinstance(obj, dict):
        return {k: _clone_tuple(v, device=device) for k, v in obj.items()}
    cloned = obj.clone() if hasattr(obj, "clone") else obj
    if device is not None and hasattr(cloned, "to"):
        dev_obj = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        cur_dev = getattr(cloned, "device", None)
        if cur_dev is not None:
            cur_obj = (
                cur_dev
                if isinstance(cur_dev, torch.device)
                else torch.device(cur_dev)
            )
            if cur_obj.type != dev_obj.type or (
                dev_obj.index is not None and cur_obj.index != dev_obj.index
            ):
                cloned = cloned.to(dev_obj)
    return cloned


def trace_and_fill_tuple_cache(
    provider, fn, *, barrier=None, sync=None, cache_dir=None
):
    """Trace one pass of `fn`, then time full-pass offline tuple generation.

    Both parties iterate over every traced request in order so PRZS counters
    stay synchronized, while retaining only one cloned template per unique
    request key to bound memory and avoid upstream's in-place mutation /
    empty-pop bugs.
    """
    if cache_dir is not None:
        provider._DEFAULT_CACHE_PATH = cache_dir
    provider.request_cache = []
    provider.tuple_cache = {}

    if barrier is not None:
        barrier()
    provider.trace(True)
    try:
        out = fn()
        if sync is not None:
            sync(out)
        del out
    finally:
        provider.trace(False)
    reqs = list(provider.request_cache)
    provider.request_cache = []

    if barrier is not None:
        barrier()
    t0 = time.perf_counter()
    cached_tuples = {}
    key_bytes_1p = 0
    unique_bytes_1p = 0
    for fn_name, a_args, a_kw in reqs:
        res = object.__getattribute__(provider, fn_name)(*a_args, **a_kw)
        nb = _tuple_bytes(res)
        key_bytes_1p += nb
        k = _tuple_cache_key(fn_name, a_args, a_kw)
        if k not in cached_tuples:
            cached_tuples[k] = res
            unique_bytes_1p += nb
    if sync is not None:
        sync(None)
    if barrier is not None:
        barrier()
    offline_s = time.perf_counter() - t0
    return {
        "tuples": cached_tuples,
        "offline_s": float(offline_s),
        "key_bytes_1p": int(key_bytes_1p),
        "unique_bytes_1p": int(unique_bytes_1p),
        "n_requests": len(reqs),
        "n_unique_keys": len(cached_tuples),
    }


@contextlib.contextmanager
def cached_provider_context(
    provider, cached_tuples, *, require_zero_misses=True
):
    """Temporarily serve TupleProvider requests via cloned cache hits."""
    stats = {"hits": 0, "misses": 0}
    provider_cls = type(provider)
    orig_getattribute = provider_cls.__getattribute__
    traceable = set(provider_cls.TRACEABLE_FUNCTIONS)

    def _patched_getattribute(self, name):
        if self is provider and name in traceable:

            def _from_cache(*args, **kwargs):
                k = _tuple_cache_key(name, args, kwargs)
                if k in cached_tuples:
                    stats["hits"] += 1
                    return _clone_tuple(
                        cached_tuples[k], device=kwargs.get("device")
                    )
                stats["misses"] += 1
                return orig_getattribute(self, name)(*args, **kwargs)

            return _from_cache
        return orig_getattribute(self, name)

    provider_cls.__getattribute__ = _patched_getattribute
    clean_exit = False
    try:
        yield stats
        clean_exit = True
    finally:
        provider_cls.__getattribute__ = orig_getattribute
    if clean_exit and require_zero_misses and stats["misses"] > 0:
        raise RuntimeError(
            f"CrypTen tuple cache missed {stats['misses']} request(s) "
            f"(hits={stats['hits']})"
        )


def _apply_baseline_runtime_shims(backend="curl"):
    """In-memory compatibility shims for PyTorch 2.6+, NumPy 2.x, and JAX."""
    import types

    import numpy as np
    import torch

    # 1. NumPy 2.x np.bool compatibility
    if not hasattr(np, "bool"):
        np.bool = getattr(np, "bool_", bool)

    # 2. PyTorch ONNX stubs
    if "torch.onnx._internal.registration" not in sys.modules:
        m = types.ModuleType("torch.onnx._internal.registration")
        m.registry = None
        sys.modules["torch.onnx._internal.registration"] = m
    if "torch.onnx.symbolic_registry" not in sys.modules:
        sys.modules["torch.onnx.symbolic_registry"] = types.ModuleType(
            "torch.onnx.symbolic_registry"
        )

    # 3. JAX xla_bridge
    try:
        import jax._src.xla_bridge as xb
        import jax.lib

        jax.lib.xla_bridge = xb
        sys.modules["jax.lib.xla_bridge"] = xb
    except Exception:
        pass

    if backend == "shaft":
        import crypten
        from crypten.nn import Module

        orig_reg = crypten.nn.Module.register_parameter

        def safe_reg(self, name, param, *args, **kwargs):
            if isinstance(param, torch.Tensor) and not param.is_leaf:
                param = param.detach()
            return orig_reg(self, name, param, *args, **kwargs)

        crypten.nn.Module.register_parameter = safe_reg

        if not hasattr(crypten.mpc.mpc.MPCTensor, "dtype"):
            crypten.mpc.mpc.MPCTensor.dtype = property(
                lambda self: torch.float32
            )
        if not hasattr(crypten.CrypTensor, "dtype"):
            crypten.CrypTensor.dtype = property(lambda self: torch.float32)

        if not hasattr(crypten.nn, "LayerNorm"):

            class LayerNorm(Module):
                def __init__(self, shape, eps=1e-5, bias=True):
                    super().__init__()
                    if isinstance(shape, int):
                        shape = (shape,)
                    self.shape = tuple(shape)
                    self.eps = eps
                    self.register_parameter("weight", torch.ones(shape))
                    if bias:
                        self.register_parameter("bias", torch.zeros(shape))
                    else:
                        self.bias = None

                def forward(self, input):
                    mean = input.mean(dim=-1, keepdim=True)
                    diff = input - mean
                    var = diff.square().mean(dim=-1, keepdim=True)
                    inv_sd = (var + self.eps).inv_sqrt()
                    out = diff * inv_sd
                    if self.weight is not None:
                        out = out * self.weight
                    if self.bias is not None:
                        out = out + self.bias
                    return out

            crypten.nn.LayerNorm = LayerNorm

        if not hasattr(crypten.nn, "GELU"):

            class GELU(Module):
                def forward(self, input):
                    return input.gelu()

            crypten.nn.GELU = GELU

        if not hasattr(crypten.nn, "SiLU"):

            class SiLU(Module):
                def forward(self, input):
                    return input.silu()

            crypten.nn.SiLU = SiLU

        if not hasattr(crypten.nn, "Identity"):

            class Identity(Module):
                def forward(self, input):
                    return input

            crypten.nn.Identity = Identity

        def crypten_layernorm(self, weight=1, bias=0, eps=1e-5, **kwargs):
            mean = self.mean(dim=-1, keepdim=True)
            diff = self - mean
            var = diff.square().mean(dim=-1, keepdim=True)
            inv_sd = (var + eps).inv_sqrt()
            out = diff * inv_sd
            if weight is not None and not (
                isinstance(weight, (int, float)) and weight == 1
            ):
                out = out * weight
            if bias is not None and not (
                isinstance(bias, (int, float)) and bias == 0
            ):
                out = out + bias
            return out

        crypten.mpc.mpc.MPCTensor.layernorm = crypten_layernorm
        crypten.CrypTensor.layernorm = crypten_layernorm

        import crypten.communicator.communicator as c_comm

        if not hasattr(c_comm.Communicator, "set_verbosity"):
            from crypten.config import cfg as c_cfg

            @classmethod
            def set_verbosity(cls, verbose):
                c_cfg.communicator.verbose = bool(verbose)

            c_comm.Communicator.set_verbosity = set_verbosity

    elif backend == "curl":
        import curl.communicator.communicator as c_comm
        import curl.nn as c_nn

        if not getattr(c_nn.Module.register_parameter, "_prix_safe_reg", False):
            orig_reg = c_nn.Module.register_parameter

            def safe_reg(self, name, param, *args, **kwargs):
                if isinstance(param, torch.Tensor) and not param.is_leaf:
                    param = param.detach()
                return orig_reg(self, name, param, *args, **kwargs)

            safe_reg._prix_safe_reg = True
            c_nn.Module.register_parameter = safe_reg

        if not getattr(
            c_comm.Communicator._log_communication, "_prix_safe_log", False
        ):
            orig_log = c_comm.Communicator._log_communication

            def safe_log(self, nbytes, *args, **kwargs):
                return orig_log(self, nbytes)

            safe_log._prix_safe_log = True
            c_comm.Communicator._log_communication = safe_log


# ============================================================================
# Shared workload definitions (identical inputs/shapes for both frameworks)
# ============================================================================
# Each nonlinearity's inputs lie inside every compared mode's table domain
# (docs/modes_and_configuration.md): exp tables assume x <= 0 (`all_neg`);
# curl's 2^7-entry reciprocal is off near its pole for x < 1.6; curl's
# inv_sqrt table covers [0, 2) and an index rounded up past its end wraps;
# CrypTen's Newton-Raphson inv_sqrt is off below about 0.15.
def _micro_inputs():
    rng = np.random.RandomState(42)
    return dict(
        a=rng.uniform(-2.0, 2.0, size=(128, 128)).astype(np.float32),
        b=rng.uniform(-2.0, 2.0, size=(128, 128)).astype(np.float32),
        neg=rng.uniform(-4.0, 0.0, size=(32, 64)).astype(np.float32),
        rec=rng.uniform(2.0, 16.0, size=(32, 64)).astype(np.float32),
        isq=rng.uniform(0.25, 1.75, size=(32, 64)).astype(np.float32),
        act=rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float32),
        attn=rng.uniform(-2.0, 2.0, size=(4, 32, 32)).astype(np.float32),
        ln=rng.uniform(-2.0, 2.0, size=(4, 32, 64)).astype(np.float32),
    )


def _micro_ops(t):
    return [
        ("Private MatMul (128x128)", lambda: t["a"] @ t["b"]),
        ("Private Mul (128x128)", lambda: t["a"] * t["b"]),
        ("Comparison / ReLU (32x64)", lambda: t["act"].relu()),
        ("Exp (32x64)", lambda: t["neg"].exp()),
        ("Reciprocal (32x64)", lambda: t["rec"].reciprocal()),
        ("InvSqrt (32x64)", lambda: t["isq"].inv_sqrt()),
        ("GeLU (32x64)", lambda: t["act"].gelu()),
        ("SiLU (32x64)", lambda: t["act"].silu()),
        ("Softmax (4x32x32)", lambda: t["attn"].softmax(dim=-1)),
        ("LayerNorm (4x32x64)", lambda: t["ln"].layernorm(1, 0)),
    ]


def _share_model(m, src=0):
    """Secret-shares a PriX or CrypTen/Curl model."""
    if hasattr(m, "make_private"):
        return m.make_private(src=src)
    return m.encrypt(src=src)


def _micro_refs(plain):
    """Exact FP64 ground truth for micro-ops evaluated on `plain` tensors."""
    import scipy.special

    a = plain["a"].astype(np.float64)
    b = plain["b"].astype(np.float64)
    neg = plain["neg"].astype(np.float64)
    rec = plain["rec"].astype(np.float64)
    isq = plain["isq"].astype(np.float64)
    act = plain["act"].astype(np.float64)
    attn = plain["attn"].astype(np.float64)
    ln = plain["ln"].astype(np.float64)

    def _sm(x):
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def _ln(x):
        m = x.mean(axis=-1, keepdims=True)
        v = x.var(axis=-1, keepdims=True)
        return (x - m) / np.sqrt(v + 1e-5)

    return {
        "Private MatMul (128x128)": lambda: a @ b,
        "Private Mul (128x128)": lambda: a * b,
        "Comparison / ReLU (32x64)": lambda: np.maximum(act, 0.0),
        "Exp (32x64)": lambda: np.exp(neg),
        "Reciprocal (32x64)": lambda: 1.0 / rec,
        "InvSqrt (32x64)": lambda: 1.0 / np.sqrt(isq),
        "GeLU (32x64)": lambda: (
            0.5 * act * (1.0 + scipy.special.erf(act / math.sqrt(2.0)))
        ),
        "SiLU (32x64)": lambda: act / (1.0 + np.exp(-act)),
        "Softmax (4x32x32)": lambda: _sm(attn),
        "LayerNorm (4x32x64)": lambda: _ln(ln),
    }


# Number of entries in _llm_specs(); the parent uses it to launch one process
# per model without importing the model zoo (and JAX) itself.
N_LLM_SPECS = 5


def _llm_specs(is_prix=True):
    if is_prix:
        from prix.models.bert import BertModel
        from prix.models.bert import BertTiny
        from prix.models.gpt import GPT
        from prix.models.llama import Llama
        from prix.models.modern_bert import ModernBertModel

        llama_head_kw = {"n_heads": 12}
        gpt_kw = {"approximate_gelu": True}
    else:
        from examples.llms.models.bert import BertModel
        from examples.llms.models.bert import BertTiny
        from examples.llms.models.gpt2 import GPT
        from examples.llms.models.llama import Llama
        from examples.llms.models.modern_bert import ModernBertModel

        llama_head_kw = {"head_dim": 12}
        gpt_kw = {}

    specs = [
        (
            "BertTiny (2-Block, seq=16)",
            lambda: BertTiny(seq_len=16, full=False),
            (1, 16, 128),
        ),
        (
            "BertBase (1-Block, seq=16)",
            lambda: BertModel(
                vocab_size=30522,
                emb_size=768,
                seq_len=16,
                n_heads=12,
                n_layers=1,
                full=False,
            ),
            (1, 16, 768),
        ),
        (
            "GPT2 (1-Block, seq=16)",
            lambda: GPT(
                embed_dim=768,
                num_heads=12,
                num_blocks=1,
                vocab_size=50257,
                seq_len=16,
                full=False,
                **gpt_kw,
            ),
            (1, 16, 768),
        ),
        (
            "Llama (1-Block, d=768, seq=16)",
            lambda: Llama(
                embed_dim=768,
                **llama_head_kw,
                n_layers=1,
                n_kv_heads=4,
                vocab_size=32000,
                multiple_of=256,
                ffn_dim_multiplier=1.0,
                seq_len=16,
                full=False,
                cache=False,
            ),
            (1, 16, 768),
        ),
        (
            "ModernBert (1-Block, seq=16)",
            lambda: ModernBertModel(
                vocab_size=50368,
                hidden_size=768,
                intermediate_size=1152,
                seq_len=16,
                n_heads=12,
                n_layers=1,
                full=False,
            ),
            (1, 16, 768),
        ),
    ]
    assert len(specs) == N_LLM_SPECS
    return specs


def _pytorch_plain_ref(raw_m, x_t):
    """Plaintext float output of a baseline BERT encoder stack on `x_t`.

    The baselines' `crypten.nn` modules do not run on plain tensors, so this
    evaluates the same layers with `torch.nn.functional` on the module's
    weights. tests/test_benchmarks.py checks it against the PriX model's own
    plaintext forward on shared weights.
    """
    import torch
    import torch.nn.functional as fn

    if getattr(raw_m, "full", True) or not hasattr(raw_m, "encoder"):
        raise NotImplementedError(
            f"no plaintext reference for {type(raw_m).__name__}"
        )
    x = x_t
    for layer in raw_m.encoder.layer:
        sa = layer.attention.self
        B, T, C = x.shape
        nh, hd = sa.n_heads, sa.head_size
        q = (
            fn.linear(x, sa.query.weight, sa.query.bias)
            .view(B, T, nh, hd)
            .transpose(1, 2)
        )
        k = (
            fn.linear(x, sa.key.weight, sa.key.bias)
            .view(B, T, nh, hd)
            .transpose(1, 2)
        )
        v = (
            fn.linear(x, sa.value.weight, sa.value.bias)
            .view(B, T, nh, hd)
            .transpose(1, 2)
        )
        w = torch.softmax((q @ k.transpose(-2, -1)) * (hd**-0.5), dim=-1)
        ctx = (w @ v).transpose(1, 2).reshape(B, T, C)
        ao = layer.attention.output
        x = fn.linear(ctx, ao.dense.weight, ao.dense.bias) + x
        ln1 = ao.LayerNorm
        x = fn.layer_norm(
            x,
            (C,),
            getattr(ln1, "weight", None),
            getattr(ln1, "bias", None),
            getattr(ln1, "eps", 1e-5),
        )
        im = layer.intermediate
        h = fn.gelu(fn.linear(x, im.dense.weight, im.dense.bias))
        oo = layer.output
        x = fn.linear(h, oo.dense.weight, oo.dense.bias) + x
        ln2 = oo.LayerNorm
        x = fn.layer_norm(
            x,
            (C,),
            getattr(ln2, "weight", None),
            getattr(ln2, "bias", None),
            getattr(ln2, "eps", 1e-5),
        )
    return x


def _run_workload(
    a,
    fw,
    mod,
    comm,
    to_private,
    sync,
    no_grad,
    prepare_for=None,
    key_reset=None,
    key_stats=None,
    offline_stats=None,
):
    """Run micro + LLM benchmarks inside one MPC party."""
    rank = comm.get().get_rank()
    barrier = comm.get().barrier
    tag = f"[{FRAMEWORK_LABELS[fw]} | {a['mode']} | {a['device']}]"
    out = {"micro": {}, "llm": {}, "samples": {"micro": {}, "llm": {}}}

    comm_get = None
    if a.get("comm_stats"):
        type(comm.get()).set_verbosity(True)
        comm_get = comm.get
        out["comm"] = {"micro": {}, "llm": {}}

    def bench(section, name, fn, warmup, repeats):
        prepare = prepare_for(fn) if prepare_for is not None else None
        res = _bench_fn(
            fn,
            warmup,
            repeats,
            sync,
            barrier,
            comm_get,
            return_samples=True,
            prepare=prepare,
            return_last_out=True,
            key_reset=key_reset,
            key_stats=key_stats,
        )
        ms, stats, samples, last_out = (
            res if comm_get is not None else (res[0], None, res[1], res[2])
        )
        off_ms = offline_stats() if offline_stats is not None else None
        if rank == 0:
            extra = ""
            if stats is not None:
                out["comm"][section][name] = stats
                extra = (
                    f"  [comm {stats['comm_ms']:.2f} ms, "
                    f"{stats['rounds']:.0f} rounds, "
                    f"{stats['bytes'] / 1e6:.2f} MB]"
                )
            if off_ms is not None:
                out.setdefault("offline", {"micro": {}, "llm": {}})[section][
                    name
                ] = float(off_ms)
                extra += f"  [offline {off_ms:.2f} ms]"
            print(f"{tag} {name}: {ms:.2f} ms{extra}", flush=True)
            out[section][name] = ms
            out["samples"][section][name] = samples
        return last_out

    def _reveal_np(res):
        if type(res).__module__.startswith("prix."):
            val = res.reconstruct()
        elif hasattr(res, "get_plain_text"):
            val = res.get_plain_text()
        elif hasattr(res, "reveal"):
            val = res.reveal()
        else:
            val = res
        if hasattr(val, "cpu"):
            return val.cpu().numpy()
        return np.asarray(val)

    with no_grad():
        try:
            mod_luts = getattr(mod, "LookupTables", None) or getattr(
                getattr(getattr(mod, "common", None), "functions", None),
                "approximations",
                None,
            )
            if mod_luts and hasattr(mod_luts, "LookupTables"):
                mod_luts = mod_luts.LookupTables
            if callable(mod_luts):
                mod_luts(device=a["device"])
        except (AttributeError, TypeError):
            pass

        # "part" limits a run to the micro ops or one LLM (index into
        # _llm_specs()), so each runs in a fresh process.
        part = a.get("part")
        out["accuracy"] = {"micro": {}, "llm": {}}
        if part in (None, "micro"):
            plain_inputs = _micro_inputs()
            refs = _micro_refs(plain_inputs) if rank == 0 else None
            t = {k: to_private(v) for k, v in plain_inputs.items()}
            for name, fn in _micro_ops(t):
                last_out = bench("micro", name, fn, a["warmup"], a["repeats"])
                try:
                    val_np = _reveal_np(last_out)
                    if rank == 0:
                        ref_np = refs[name]()
                        err = np.abs(val_np.astype(np.float64) - ref_np)
                        out["accuracy"]["micro"][name] = {
                            "mae": float(np.mean(err)),
                            "max_abs_err": float(np.max(err)),
                        }
                except Exception as e:
                    if rank == 0:
                        out["accuracy"]["micro"][name] = {"error": str(e)}
                del last_out

        llm_specs = _llm_specs(is_prix=fw.startswith("prix"))
        if part not in (None, "micro"):
            llm_specs = [llm_specs[part]]
        if part != "micro" and a.get("llm_repeats", 0) > 0:
            for label, builder, shape in llm_specs:
                raw_m = builder().to(a["device"])
                raw_m.eval()
                ckpt = None
                ckpt_meta = None
                if label in _LLM_CHECKPOINTS:
                    bench_dir = os.path.dirname(os.path.abspath(__file__))
                    prix_root = a.get("prix_root") or os.path.dirname(bench_dir)
                    for p in (prix_root, bench_dir):
                        if p not in sys.path:
                            sys.path.insert(0, p)
                    import model_registry as _reg

                    ckpt = _reg.load_benchmark_checkpoint(
                        _LLM_CHECKPOINTS[label]
                    )
                    ckpt_meta = dict(ckpt["meta"])
                    if fw.startswith("prix"):
                        _reg.apply_checkpoint_weights(raw_m, ckpt)
                    else:
                        _reg.apply_checkpoint_weights_pytorch(raw_m, ckpt)
                    x_np = np.asarray(ckpt["x"], dtype=np.float32)
                else:
                    x_np = (
                        np.random.RandomState(123)
                        .uniform(-1.0, 1.0, size=shape)
                        .astype(np.float32)
                    )
                ref_np, ref_err = None, None
                try:
                    if fw.startswith("prix"):
                        import jax
                        import jax.numpy as jnp

                        with jax.default_device(jax.devices("cpu")[0]):
                            ref_x = raw_m(jnp.asarray(x_np))
                            jax.block_until_ready(ref_x)
                            ref_np = np.asarray(ref_x, dtype=np.float64)
                            del ref_x
                    elif ckpt is not None and not hasattr(raw_m, "encoder"):
                        ref_np = np.asarray(ckpt["y_ref"], dtype=np.float64)
                    else:
                        import torch

                        with torch.no_grad():
                            ref_x = _pytorch_plain_ref(
                                raw_m, torch.from_numpy(x_np).to(a["device"])
                            )
                            ref_np = (
                                ref_x.detach().cpu().numpy().astype(np.float64)
                            )
                            del ref_x
                    if ckpt is not None and (
                        fw.startswith("prix") or hasattr(raw_m, "encoder")
                    ):
                        y_ref_64 = np.asarray(ckpt["y_ref"], dtype=np.float64)
                        rel = float(
                            np.abs(ref_np - y_ref_64).max()
                            / max(float(np.abs(y_ref_64).max()), 1e-12)
                        )
                        assert rel < 2e-5, (
                            f"{label} plaintext relative parity drift "
                            f"{rel:.3e} >= 2e-5"
                        )
                except Exception as e:
                    ref_err = f"plaintext reference failed: {e!r}"
                    if rank == 0:
                        print(f"{tag} {label}: {ref_err}", flush=True)
                        out["accuracy"]["llm"][label] = {"error": ref_err}
                m = _share_model(raw_m)
                m.eval()
                x = to_private(x_np)
                last_out = bench(
                    "llm",
                    label,
                    lambda m=m, x=x: m(x),
                    a["llm_warmup"],
                    a["llm_repeats"],
                )
                if last_out is not None and ref_np is not None:
                    try:
                        val_np = _reveal_np(last_out)
                        if rank == 0:
                            err = np.abs(val_np.astype(np.float64) - ref_np)
                            mae = float(np.mean(err))
                            ref_mean = float(np.mean(np.abs(ref_np)))
                            acc_rec = {
                                "mae": mae,
                                "nmae": (
                                    mae / ref_mean if ref_mean > 0.0 else mae
                                ),
                                "max_abs_err": float(np.max(err)),
                            }
                            if ckpt_meta is not None:
                                acc_rec["checkpoint"] = ckpt_meta["repo"]
                                acc_rec["checkpoint_layer"] = int(
                                    ckpt_meta["layer_start"]
                                )
                                if (
                                    int(ckpt_meta["layer_end"])
                                    - int(ckpt_meta["layer_start"])
                                    > 1
                                ):
                                    acc_rec["checkpoint_layers"] = [
                                        int(ckpt_meta["layer_start"]),
                                        int(ckpt_meta["layer_end"]),
                                    ]
                            out["accuracy"]["llm"][label] = acc_rec
                    except Exception as e:
                        if rank == 0:
                            out["accuracy"]["llm"][label] = {"error": str(e)}
                del last_out
                del m
                del raw_m
                del x
                gc.collect()
                if not fw.startswith("prix") and str(a["device"]).startswith(
                    ("cuda", "rocm")
                ):
                    import torch

                    torch.cuda.empty_cache()

    if rank == 0:
        if fw.startswith("prix"):
            here = os.path.dirname(os.path.abspath(__file__))
            if here not in sys.path:
                sys.path.insert(0, here)
            import provenance

            out["_env"] = provenance.variant_env(
                extra={
                    "framework": fw,
                    "mode": a["mode"],
                    "variant": a.get("variant"),
                    "device": a["device"],
                    "online_only": bool(a.get("online_only")),
                }
            )
        _save_part(a["out_path"], out)


# ============================================================================
# PriX
# ============================================================================
def _install_gloo_transport(rendezvous):
    """Route PriX 2-party all_reduce through torch.distributed/gloo.

    Uses loopback TCP (the transport CrypTen uses) instead of the shared-memory
    ring buffer. Everything else in PriX (compiled kernels, batching, host
    staging) is unchanged.
    """
    import torch
    import torch.distributed as dist

    import prix.communicator as pcomm
    from prix.communicator.communicator import _logging
    from prix.communicator.process_communicator import InProcessCommunicator

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=pcomm.get().get_rank(),
        world_size=2,
    )
    raw_all_reduce = InProcessCommunicator.all_reduce.__wrapped__
    ops = {
        "sum": dist.ReduceOp.SUM,
        "xor": dist.ReduceOp.BXOR,
        "bxor": dist.ReduceOp.BXOR,
    }

    @_logging
    def all_reduce(self, array, op="sum", batched=False, async_op=False):
        if op not in ops or async_op:
            return raw_all_reduce(
                self, array, op=op, batched=batched, async_op=async_op
            )
        payload = (
            self._to_transport_batch(array)
            if batched
            else self._to_transport(array)
        )
        items = payload if batched else [payload]
        if not all(
            isinstance(p, np.ndarray) and p.dtype == np.int64 for p in items
        ):
            return raw_all_reduce(
                self, array, op=op, batched=batched, async_op=async_op
            )
        flat = np.concatenate(
            [p.reshape(-1) for p in items]
        )  # always a fresh, writable copy
        tensor = torch.from_numpy(flat)
        dist.all_reduce(tensor, op=ops[op])
        res = tensor.numpy()
        if not batched:
            return self._from_transport(
                res.reshape(payload.shape), device=self._get_device(array)
            )
        dev = self._get_device(array[0]) if len(array) > 0 else None
        out, offset = [], 0
        for p in payload:
            out.append(
                self._from_transport(
                    res[offset : offset + p.size].reshape(p.shape), device=dev
                )
            )
            offset += p.size
        return out

    InProcessCommunicator.all_reduce = all_reduce


def _prix_worker(a):
    import prix
    import prix.communicator as comm

    prix.cfg.load_config(a["config_path"])
    if a.get("transport") == "gloo":
        _install_gloo_transport(a["gloo_rendezvous"])
    device = a["device"]

    def sync(x):
        x = x[0] if isinstance(x, tuple) else x
        if hasattr(x, "share"):
            x.share.block_until_ready()

    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats

    last_ks = [None]
    prepare_for = None
    if a.get("online_only"):
        import prix.dealer as dealer

        def prepare_for(fn):
            def _prep():
                reset_preproc_stats()
                pre = dealer.record(fn)
                pre.result = None
                last_ks[0] = get_preproc_stats()
                return dealer.replay(pre)

            return _prep

        key_reset = None

        def key_stats():
            return last_ks[0]

    else:
        key_reset, key_stats = reset_preproc_stats, get_preproc_stats

    _run_workload(
        a,
        {"gloo": "prix_gloo", "shm": "prix_shm"}.get(a.get("transport"), "prix")
        + ("_online" if a.get("online_only") else ""),
        prix,
        comm,
        to_private=lambda v: prix.array(v, device=device),
        sync=sync,
        no_grad=prix.no_grad,
        prepare_for=prepare_for,
        key_reset=key_reset,
        key_stats=key_stats,
    )


def run_prix(
    prix_root,
    device,
    tmp_dir,
    modes,
    bench_args,
    transport="tcp",
    online_only=False,
):
    """Run PriX benchmark modes in 2-party multiprocess mode."""
    sys.path.insert(0, prix_root)
    from prix.runtime.launcher import MultiProcessLauncher

    results = {}
    for key, _title, cfg_name in MODES:
        if key not in modes:
            continue
        variant, overrides = _prix_variant(key, cfg_name)
        cfg_path = _merged_config(
            prix_root,
            cfg_name,
            tmp_dir,
            "prix",
            prix_mpc=dict(bench_args.get("prix_mpc") or {}),
            mode_key=key,
            prix_overrides=overrides,
        )
        suffix = "_online" if online_only else ""
        # One process pair per part (micro ops, then each LLM): compiled
        # kernels and dealer state accumulate in a process, and FSS modes on
        # GPU outgrow a 12 GB Colab host when everything shares one process.
        parts = [] if bench_args.get("skip_micro") else ["micro"]
        if bench_args.get("llm_repeats", 0) > 0:
            llm_idxs = bench_args.get("llm_indices")
            parts += (
                list(range(N_LLM_SPECS)) if llm_idxs is None else list(llm_idxs)
            )
        merged = {}
        for p in parts:
            part = _fresh_part(
                os.path.join(
                    tmp_dir, f"_prix_{transport}{suffix}_{key}_{p}.json"
                )
            )
            args = AttrDict(
                config_path=cfg_path,
                out_path=part,
                device=device,
                mode=key,
                variant=variant,
                part=p,
                transport=transport,
                online_only=online_only,
                gloo_rendezvous=os.path.join(
                    tmp_dir,
                    f"_prix_gloo_{key}_{p}_{os.getpid()}_{time.time_ns()}",
                ),
                **bench_args,
            )
            launcher = MultiProcessLauncher(
                2,
                _prix_worker,
                args,
                cfg_file=cfg_path,
                # 'gloo' patches the shared-memory all_reduce (ablation only).
                transport="tcp" if transport == "tcp" else "shm",
                device=device,
            )
            launcher.start()
            try:
                launcher.join()
                merged = _deep_merge(merged, _load_part(part))
            except RuntimeError as e:
                # Keep the other parts; exit -9 is usually the host OOM killer.
                print(f"[PriX | {key}] part {p} FAILED: {e}", flush=True)
                merged.setdefault("errors", {})[str(p)] = str(e)
            finally:
                launcher.terminate()
        results[key] = merged
    return results


# ============================================================================
# Baselines: CrypTen (PyTorch, jimouris/curl) & SHAFT (andeskyl/SHAFT)
# ============================================================================
def _install_poly_into_curl():
    """Register PUMA / Nimbus piecewise polynomials on Curl for 'poly' mode."""
    import curl
    from curl.common.functions import approximations as approx_mod
    from curl.config import cfg
    from curl.cryptensor import CrypTensor

    if getattr(approx_mod, "_poly_installed", False):
        return

    orig_exp = approx_mod.exp
    orig_gelu = approx_mod.gelu
    orig_silu = approx_mod.silu
    orig_tanh = approx_mod.tanh
    orig_sigmoid = approx_mod.sigmoid
    orig_erf = approx_mod.erf

    def poly_exp(self):
        if cfg.functions.exp.method == "poly":
            neg_coeffs = [0.90939454, 0.35179902, 0.06433797, 0.00451738]
            neg_c0 = 0.98636898
            if cfg.functions.exp.all_neg:
                do_poly = (-5.0 - self)._ltz()
                poly_neg = self.polynomial(neg_coeffs) + neg_c0
                return do_poly * poly_neg
            pos_coeffs = [0.87648823, 0.82507053, -0.14632820, 0.15607787]
            pos_c0 = 1.01072671
            ltz_pair = curl.stack([self, -5.0 - self])._ltz()
            is_neg, gt_neg5 = ltz_pair[0], ltz_pair[1]
            in_pos = 1 - is_neg
            in_neg = is_neg + gt_neg5 - 1
            x2 = self.square()
            x34 = curl.stack([self, x2]) * x2
            powers = [self, x2, x34[0], x34[1]]
            poly_pos = pos_c0 + sum(
                p * c for p, c in zip(powers, pos_coeffs, strict=True)
            )
            poly_neg = neg_c0 + sum(
                p * c for p, c in zip(powers, neg_coeffs, strict=True)
            )
            both = curl.stack([in_pos, in_neg]) * curl.stack(
                [poly_pos, poly_neg]
            )
            return both[0] + both[1]
        return orig_exp(self)

    def poly_gelu(self):
        if cfg.functions.gelu.method == "poly":
            ltz_all = curl.stack([self, self - 3.0, -self - 3.0])._ltz()
            ltz, do_poly = ltz_all[0], ltz_all[1] + ltz_all[2] - 1
            neg_part = self * ltz
            abs_x = self - 2 * neg_part
            relu_x = self - neg_part
            poly_x = (
                abs_x.polynomial(
                    [-0.55386347, 0.5658561, -0.19719836, 0.02328962]
                )
                + 0.00410626
            )
            return relu_x + do_poly * poly_x
        return orig_gelu(self)

    def poly_silu(self):
        if cfg.functions.silu.method == "poly":
            ltz_all = curl.stack([self, self - 6.0, -self - 6.0])._ltz()
            ltz, do_poly = ltz_all[0], ltz_all[1] + ltz_all[2] - 1
            neg_part = self * ltz
            abs_x = self - 2 * neg_part
            relu_x = self - neg_part
            poly_x = (
                abs_x.polynomial(
                    [-0.47465521, 0.27018027, -0.05269808, 0.00348313]
                )
                - 0.00951912
            )
            return relu_x + do_poly * poly_x
        return orig_silu(self)

    def poly_tanh(self):
        if cfg.functions.sigmoid_tanh.method == "poly":
            ltz_all = curl.stack([self, self - 2.95, -self - 2.95])._ltz()
            ltz, do_poly = ltz_all[0], ltz_all[1] + ltz_all[2] - 1
            sgn = 1 - 2 * ltz
            abs_x = sgn * self
            poly_x = (
                abs_x.polynomial(
                    [1.1950192, -0.49313435, 0.0737858, -0.00147019]
                )
                - 0.01758266
            )
            return sgn * (do_poly * (poly_x - 1) + 1)
        return orig_tanh(self)

    def poly_sigmoid(self):
        if cfg.functions.sigmoid_tanh.method == "poly":
            return poly_tanh(self.div(2)).div(2) + 0.5
        return orig_sigmoid(self)

    def poly_erf(self):
        if cfg.functions.erf.method == "poly":
            ltz_all = curl.stack([self, self - 2.5, -self - 2.5])._ltz()
            ltz, do_poly = ltz_all[0], ltz_all[1] + ltz_all[2] - 1
            sgn = 1 - 2 * ltz
            abs_x = sgn * self
            poly_x = (
                abs_x.polynomial(
                    [1.30561301, -0.45803194, -0.01699669, 0.02278162]
                )
                - 0.01501806
            )
            return sgn * (do_poly * (poly_x - 1) + 1)
        return orig_erf(self)

    approx_mod.exp = CrypTensor.exp = poly_exp
    approx_mod.gelu = CrypTensor.gelu = poly_gelu
    approx_mod.silu = CrypTensor.silu = poly_silu
    approx_mod.tanh = CrypTensor.tanh = poly_tanh
    approx_mod.sigmoid = CrypTensor.sigmoid = poly_sigmoid
    approx_mod.erf = CrypTensor.erf = poly_erf
    approx_mod._poly_installed = True


def _shim_baseline_llama():
    """Patch Curl's Llama.__init__ in memory to honor `embed_dim`/`head_dim`."""
    from examples.llms.models import llama as llama_mod

    Llama = llama_mod.Llama
    if getattr(Llama, "_prix_shimmed", False):
        return

    def _llama_init(
        self,
        embed_dim,
        head_dim,
        n_layers,
        n_kv_heads,
        vocab_size,
        multiple_of,
        ffn_dim_multiplier,
        seq_len,
        full=False,
        cache=False,
    ):
        super(Llama, self).__init__()
        self.full = full
        self.embed_dim, self.head_dim = embed_dim, head_dim
        self.config = llama_mod.LlamaConfig(
            self.embed_dim,
            n_layers,
            self.head_dim,
            n_kv_heads,
            vocab_size,
            multiple_of,
            ffn_dim_multiplier,
            1e-05,
            500000.0,
            self.embed_dim // self.head_dim,
            seq_len,
            True,
        )
        self.layers = llama_mod.nn.ModuleList(
            [
                llama_mod.Transformer(self.config, cache)
                for _ in range(self.config.n_layers)
            ]
        )
        if full:
            self.embedding = llama_mod.nn.Embedding(
                self.config.vocab_size, self.config.dim
            )
            self.output = llama_mod.nn.Linear(
                self.config.dim, self.config.vocab_size, bias=False
            )

    Llama.__init__ = _llama_init
    Llama._prix_shimmed = True


def _baseline_cache_hooks(a, fw, comm, sync_fn):
    """Return `(prepare_for, key_stats, offline_stats)` for cached CrypTen."""
    if a.get("crypten_inline", False):
        return None, None, None
    provider = fw.mpc.get_default_provider()
    last_ks = [None]
    last_off_ms = [None]

    def prepare_for(fn):
        state = {"tuples": None}
        last_ks[0] = None
        last_off_ms[0] = None

        def _prep():
            if state["tuples"] is None:
                info = trace_and_fill_tuple_cache(
                    provider,
                    fn,
                    barrier=comm.get().barrier,
                    sync=sync_fn,
                    cache_dir=a.get("cache_dir"),
                )
                state["tuples"] = info["tuples"]
                last_ks[0] = {
                    "bytes": float(info["key_bytes_1p"]),
                    "bytes_l128": float(info["key_bytes_1p"]),
                }
                last_off_ms[0] = float(info["offline_s"] * 1000.0)
            return cached_provider_context(
                provider, state["tuples"], require_zero_misses=True
            )

        return _prep

    return prepare_for, (lambda: last_ks[0]), (lambda: last_off_ms[0])


def _run_baseline_worker(a):
    backend = a.get("backend", "curl")
    _apply_baseline_runtime_shims(backend)
    device = a["device"]
    cuda = str(device).startswith(("cuda", "rocm"))
    torch_device = (
        ("cuda" + str(device)[4:]) if str(device).startswith("rocm") else device
    )
    import torch

    sync_fn = (lambda _: torch.cuda.synchronize()) if cuda else None

    if backend == "shaft":
        import crypten
        import crypten.communicator as comm
        from crypten.config import cfg

        cfg.load_config(a["config_path"])
        crypten.init()
        if cuda and hasattr(crypten, "generators"):
            for gen_map in crypten.generators.values():
                gen = gen_map.get(torch.device(torch_device)) or gen_map.get(
                    torch.device("cuda", 0)
                )
                if gen is not None:
                    gen_map[torch.device("cuda")] = gen
                    gen_map[torch.device("cuda", 0)] = gen
        from crypten.mpc import MPCTensor

        if not hasattr(MPCTensor, "chunk"):
            # ModernBERT's gated MLP calls chunk(); SHAFT's CrypTen lacks it.
            # A local split, so no communication or protocol change.
            def _chunk(self, chunks, dim=0):
                n = self.size(dim)
                return self.split((n + chunks - 1) // chunks, dim=dim)

            MPCTensor.chunk = _chunk
        sys.modules["curl"] = crypten
        sys.modules["curl.nn"] = crypten.nn
        _shim_baseline_llama()

        prepare_for, key_stats, offline_stats = _baseline_cache_hooks(
            a, crypten, comm, sync_fn
        )
        _run_workload(
            a,
            "crypten",
            crypten,
            comm,
            to_private=lambda v: crypten.cryptensor(
                torch.from_numpy(v).to(torch_device), device=torch_device
            ),
            sync=sync_fn,
            no_grad=crypten.no_grad,
            prepare_for=prepare_for,
            key_stats=key_stats,
            offline_stats=offline_stats,
        )
    else:
        import curl
        import curl.communicator as comm
        from curl.config import cfg

        if a["mode"] == "poly":
            _install_poly_into_curl()
        cfg.load_config(a["config_path"])
        if not comm.is_initialized():
            curl.init(
                config_file=None,
                party_name=str(os.environ.get("RANK", "0")),
                device=torch.device(torch_device),
            )
        if cuda:
            for gen_map in curl.generators.values():
                gen = gen_map.get(torch.device(torch_device))
                if gen is not None:
                    gen_map[torch.device("cuda")] = gen
                    gen_map[torch.device("cuda", 0)] = gen
        _shim_baseline_llama()
        prepare_for, key_stats, offline_stats = _baseline_cache_hooks(
            a, curl, comm, sync_fn
        )
        _run_workload(
            a,
            "crypten",
            curl,
            comm,
            to_private=lambda v: curl.cryptensor(
                torch.from_numpy(v).to(torch_device), device=torch_device
            ),
            sync=sync_fn,
            no_grad=curl.no_grad,
            prepare_for=prepare_for,
            key_stats=key_stats,
            offline_stats=offline_stats,
        )


def _run_baseline_process(
    rank, world_size, env, worker_fn, fn_args, root_dir, extra_path=None
):
    os.environ.update(env)
    os.environ["RANK"] = str(rank)
    if extra_path and os.path.isdir(extra_path) and extra_path not in sys.path:
        sys.path.insert(0, extra_path)
    if root_dir and os.path.isdir(root_dir) and root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    worker_fn(fn_args)


def _launch_baseline_mp(
    world_size, worker_fn, fn_args, root_dir, extra_path=None
):
    import uuid

    ctx = mp.get_context("spawn")
    env = os.environ.copy()
    env["WORLD_SIZE"] = str(world_size)
    env["RENDEZVOUS"] = f"file:///tmp/crypten-rendezvous-{uuid.uuid1()}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    processes = []
    for rank in range(world_size):
        p = ctx.Process(
            target=_run_baseline_process,
            args=(
                rank,
                world_size,
                env,
                worker_fn,
                fn_args,
                root_dir,
                extra_path,
            ),
        )
        processes.append(p)
        p.start()
    for p in processes:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(
                f"Baseline process {p.pid} exited with code {p.exitcode}"
            )


def run_baseline(
    crypten_root,
    device,
    tmp_dir,
    modes,
    bench_args,
    prix_root=None,
    shaft_root=None,
):
    """Run baseline benchmark modes (SHAFT or CrypTen/Curl)."""
    results = {}
    for key, _title, cfg_name in MODES:
        if key not in modes or key not in BASELINE_MODES:
            continue
        is_shaft = key.startswith("shaft")
        if is_shaft:
            if not shaft_root or not os.path.isdir(shaft_root):
                raise RuntimeError(
                    f"Mode {key} requires an andeskyl/SHAFT checkout; "
                    f"pass --shaft-root or clone to baselines/third_party/shaft"
                )
            backend = "shaft"
            root_dir = shaft_root
            extra_path = crypten_root
        else:
            backend = "curl"
            root_dir = crypten_root
            extra_path = None
        cfg_path = _merged_config(
            root_dir,
            cfg_name,
            tmp_dir,
            "crypten",
            fallback_root=prix_root,
        )

        # One process pair per part (micro ops, then each LLM) so freed
        # GPU/host allocations cannot starve later models on Colab T4/12 GB.
        parts = [] if bench_args.get("skip_micro") else ["micro"]
        if bench_args.get("llm_repeats", 0) > 0:
            llm_idxs = bench_args.get("llm_indices")
            parts += (
                list(range(N_LLM_SPECS)) if llm_idxs is None else list(llm_idxs)
            )
        merged = {}
        for p in parts:
            part = _fresh_part(
                os.path.join(tmp_dir, f"_crypten_{key}_{p}.json")
            )
            args = AttrDict(
                config_path=cfg_path,
                out_path=part,
                device=device,
                mode=key,
                part=p,
                backend=backend,
                multi_gpu=False,
                cache_dir=os.path.join(tmp_dir, f"_tcache_{key}_{p}"),
                **bench_args,
            )
            try:
                _launch_baseline_mp(
                    2,
                    _run_baseline_worker,
                    args,
                    root_dir=root_dir,
                    extra_path=extra_path,
                )
                merged = _deep_merge(merged, _load_part(part))
            except RuntimeError as e:
                print(f"[CrypTen | {key}] part {p} FAILED: {e}", flush=True)
                merged.setdefault("errors", {})[str(p)] = str(e)
        results[key] = merged
    return results


# ============================================================================
# Report
# ============================================================================
def _fmt(v):
    return "n/a" if v is None or v != v else f"{v:.2f}"


def _fmt_err(v):
    return "n/a" if v is None or v != v else f"{v:.4e}"


def print_report(data):
    """Print markdown comparison tables from benchmark results."""
    c_all = data.get("crypten", {})
    p_key = "prix_online" if "prix_online" in data else "prix"
    p_all = data.get(p_key, {})
    p_tag = "PriX (online)" if p_key == "prix_online" else "PriX"
    active_modes = [m for m in MODES if m[0] in p_all or m[0] in c_all]
    active_keys = [m[0] for m in active_modes]

    print("\n### Private LLM inference: all modes (ms)")
    hdr = ["Model"]
    for _key, title, _ in active_modes:
        hdr += [f"CrypTen · {title}", f"{p_tag} · {title}"]
    print("| " + " | ".join(hdr) + " |")
    print("|---|" + "---:|" * (len(hdr) - 1))
    labels = []
    for key in active_keys:
        for k in list(p_all.get(key, {}).get("llm", {})) + list(
            c_all.get(key, {}).get("llm", {})
        ):
            if k not in labels:
                labels.append(k)
    for k in labels:
        row = [k]
        for key in active_keys:
            row += [
                _fmt(c_all.get(key, {}).get("llm", {}).get(k)),
                _fmt(p_all.get(key, {}).get("llm", {}).get(k)),
            ]
        print("| " + " | ".join(row) + " |")

    for key, title, _ in active_modes:
        for section, sec_title in [
            ("llm", "Private LLM inference"),
            ("micro", "MPC primitives & nonlinearities"),
        ]:
            c_sec = c_all.get(key, {}).get(section, {})
            p_sec = p_all.get(key, {}).get(section, {})
            if not c_sec and not p_sec:
                continue
            print(f"\n### {sec_title}: {title} (ms)")
            print(
                f"| Benchmark | CrypTen (PyTorch, ms) | {p_tag} (JAX, ms) "
                f"| Speedup (CrypTen / {p_tag}) |"
            )
            print("|---|---:|---:|---:|")
            for k in dict.fromkeys(list(p_sec) + list(c_sec)):
                c_val, p_val = c_sec.get(k), p_sec.get(k)
                speedup = (
                    f"**{c_val / p_val:.2f}x**" if c_val and p_val else "n/a"
                )
                print(f"| {k} | {_fmt(c_val)} | {_fmt(p_val)} | {speedup} |")

    has_micro_acc = any(
        "accuracy" in c_all.get(k, {}) or "accuracy" in p_all.get(k, {})
        for k in active_keys
    )
    if has_micro_acc:
        print("\n### Accuracy: Micro-ops vs FP64 reference")
        for key, title, _ in active_modes:
            c_acc = c_all.get(key, {}).get("accuracy", {}).get("micro", {})
            p_acc = p_all.get(key, {}).get("accuracy", {}).get("micro", {})
            if not c_acc and not p_acc:
                continue
            print(f"\n#### Accuracy: {title}")
            print(
                f"| Operation | Baseline MAE | {p_tag} MAE | Baseline MaxAE |"
                f" {p_tag} MaxAE |"
            )
            print("|---|---:|---:|---:|---:|")
            for k in dict.fromkeys(list(p_acc) + list(c_acc)):
                c_m = (
                    c_acc.get(k, {}).get("mae")
                    if isinstance(c_acc.get(k), dict)
                    else None
                )
                p_m = (
                    p_acc.get(k, {}).get("mae")
                    if isinstance(p_acc.get(k), dict)
                    else None
                )
                c_mx = (
                    c_acc.get(k, {}).get("max_abs_err")
                    if isinstance(c_acc.get(k), dict)
                    else None
                )
                p_mx = (
                    p_acc.get(k, {}).get("max_abs_err")
                    if isinstance(p_acc.get(k), dict)
                    else None
                )
                print(
                    f"| {k} | {_fmt_err(c_m)} | {_fmt_err(p_m)} | "
                    f"{_fmt_err(c_mx)} | {_fmt_err(p_mx)} |"
                )

        has_llm_acc = any(
            bool(c_all.get(k, {}).get("accuracy", {}).get("llm"))
            or bool(p_all.get(k, {}).get("accuracy", {}).get("llm"))
            for k in active_keys
        )
        if has_llm_acc:
            print("\n### Accuracy: LLM inference vs Plaintext model")
            for key, title, _ in active_modes:
                c_acc = c_all.get(key, {}).get("accuracy", {}).get("llm", {})
                p_acc = p_all.get(key, {}).get("accuracy", {}).get("llm", {})
                if not c_acc and not p_acc:
                    continue
                print(f"\n#### Accuracy: {title}")
                print(
                    f"| Model | Baseline MAE | {p_tag} MAE | Baseline MaxAE |"
                    f" {p_tag} MaxAE |"
                )
                print("|---|---:|---:|---:|---:|")
                for k in dict.fromkeys(list(p_acc) + list(c_acc)):
                    c_m = (
                        c_acc.get(k, {}).get("mae")
                        if isinstance(c_acc.get(k), dict)
                        else None
                    )
                    p_m = (
                        p_acc.get(k, {}).get("mae")
                        if isinstance(p_acc.get(k), dict)
                        else None
                    )
                    c_mx = (
                        c_acc.get(k, {}).get("max_abs_err")
                        if isinstance(c_acc.get(k), dict)
                        else None
                    )
                    p_mx = (
                        p_acc.get(k, {}).get("max_abs_err")
                        if isinstance(p_acc.get(k), dict)
                        else None
                    )
                    print(
                        f"| {k} | {_fmt_err(c_m)} | {_fmt_err(p_m)} | "
                        f"{_fmt_err(c_mx)} | {_fmt_err(p_mx)} |"
                    )


def _parse_llm_indices(spec):
    if not spec:
        return None
    wanted = [s.strip().lower() for s in spec.split(",") if s.strip()]
    idxs = [
        i
        for i, lab in enumerate(_LLM_LABELS)
        if any(w in lab.lower() for w in wanted)
    ]
    if not idxs:
        raise SystemExit(f"--llm-models={spec!r} matched none of {_LLM_LABELS}")
    return idxs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark PriX (JAX) vs CrypTen (PyTorch)"
    )
    parser.add_argument(
        "--framework",
        choices=["all", "rotate", "prix", "crypten", "report"],
        default="all",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to run on: 'cpu', 'cuda', or 'rocm'",
    )
    parser.add_argument(
        "--modes",
        default=",".join(CRYPTEN_MODES),
        help=(
            f"Comma-separated subset of {MODE_KEYS} "
            f"(default: {','.join(CRYPTEN_MODES)})"
        ),
    )
    parser.add_argument(
        "--prix-root",
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
    )
    parser.add_argument(
        "--crypten-root",
        dest="crypten_root",
        default="curl",
        help="Path to a jimouris/curl checkout (CrypTen PyTorch baseline)",
    )
    parser.add_argument(
        "--shaft-root",
        default=None,
        help="Path to an andeskyl/SHAFT checkout (CrypTen PyTorch baseline)",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--llm-warmup", type=int, default=1)
    parser.add_argument("--llm-repeats", type=int, default=3)
    parser.add_argument("--skip-micro", action="store_true")
    parser.add_argument(
        "--max-load",
        type=float,
        default=2.0,
        help="Abort when the 1-minute load average is above this at the start",
    )
    parser.add_argument("--ignore-load", action="store_true")
    parser.add_argument(
        "--prng",
        default=None,
        help="PriX mpc.prng (default: the preset's)",
    )
    parser.add_argument(
        "--fss-prg",
        default=None,
        help="PriX mpc.fss_prg (default: the preset's)",
    )
    parser.add_argument(
        "--llm-models",
        default=None,
        help="Comma-separated LLM substrings to benchmark (default: all 5)",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(
            tempfile.gettempdir(), "prix_vs_crypten_bench.json"
        ),
    )
    parser.add_argument(
        "--comm-stats",
        action="store_true",
        help="Record per-run communication time, rounds, and bytes",
    )
    parser.add_argument(
        "--prix-transport",
        choices=["tcp", "shm", "gloo"],
        default="tcp",
        help="PriX transport: 'tcp' (default peer-to-peer TCP under 'prix'), "
        "'shm' (shared memory; 'prix_shm'), or 'gloo' (ablation: PriX 2-party "
        "all_reduce over torch.distributed/gloo like CrypTen; 'prix_gloo')",
    )
    parser.add_argument(
        "--prix-online-only",
        action="store_true",
        help="Time PriX online phase only (record randomness untimed, time "
        "replay) under 'prix_online' (this is the default)",
    )
    parser.add_argument(
        "--prix-inline",
        action="store_true",
        help="Time PriX with inline simulated-dealer randomness generation "
        "under 'prix' (default: online phase only under 'prix_online')",
    )
    parser.add_argument(
        "--crypten-inline",
        action="store_true",
        help="Time PyTorch CrypTen/Curl/SHAFT with inline TFP triple "
        "generation instead of cached TupleProvider online-only replay",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Start with fresh output JSON instead of merging into --out",
    )
    args = parser.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = set(modes) - set(MODE_KEYS)
    if unknown:
        parser.error(
            f"unknown modes {sorted(unknown)}; choose from {MODE_KEYS}"
        )
    llm_indices = _parse_llm_indices(args.llm_models)
    if args.framework != "report":
        # Launchers check once; the runs they start raise the load themselves.
        _bench_dir = os.path.dirname(os.path.abspath(__file__))
        if _bench_dir not in sys.path:
            sys.path.insert(0, _bench_dir)
        import provenance

        provenance.check_load(
            args.max_load, args.ignore_load, what="PyTorch baseline benchmark"
        )
    if not args.shaft_root and "shaft" in modes:
        for cand in [
            os.path.join(args.prix_root, "baselines", "third_party", "shaft"),
            os.environ.get("SHAFT_ROOT"),
            os.path.abspath(os.path.join(args.prix_root, "..", "SHAFT")),
            os.path.abspath(os.path.join(args.prix_root, "..", "shaft")),
        ]:
            if cand and os.path.isdir(cand):
                args.shaft_root = os.path.abspath(cand)
                break
    if not os.path.isdir(args.crypten_root):
        for cand in [
            os.path.join(args.prix_root, "baselines", "third_party", "curl"),
            os.environ.get("CRYPTEN_ROOT"),
            os.path.abspath(
                os.path.join(args.prix_root, "..", args.crypten_root)
            ),
        ]:
            if cand and os.path.isdir(cand):
                args.crypten_root = os.path.abspath(cand)
                break

    if str(args.device).startswith(("cuda", "rocm")) and args.framework in (
        "all",
        "prix",
        "rotate",
    ):
        probe_env = os.environ.copy()
        if str(args.device).startswith("rocm"):
            probe_env.setdefault("JAX_PLATFORMS", "rocm,cpu")
            if probe_env.get("XLA_PYTHON_CLIENT_ALLOCATOR") in (
                None,
                "",
                "cuda_async",
            ):
                probe_env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "default"
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import jax; print(jax.default_backend()); "
                "print(jax.devices())",
            ],
            capture_output=True,
            text=True,
            env=probe_env,
        )
        lines = probe.stdout.strip().splitlines()
        backend = lines[0] if lines else ""
        devs = lines[1] if len(lines) > 1 else probe.stderr.strip()
        if probe.returncode != 0 or backend != "gpu":
            pkg = (
                "jax[rocm]"
                if str(args.device).startswith("rocm")
                else "jax[cuda12]"
            )
            sys.exit(
                f"--device {args.device} requested but this Python's JAX only "
                f"sees {devs}. Install the GPU build *after* the "
                f'CrypTen/torch dependencies (pip install -U "{pkg}") or '
                "use --device cpu."
            )

    def _rotate_part_done(out_path, target_key, mode, llm_repeats):
        if not os.path.exists(out_path):
            return False
        try:
            with open(out_path) as f:
                existing = json.load(f)
        except (OSError, ValueError):
            return False
        entry = existing.get(target_key, {}).get(mode)
        if not isinstance(entry, dict):
            return False
        if entry.get("errors") or (
            not args.skip_micro and not entry.get("micro")
        ):
            return False
        if llm_repeats > 0:
            if llm_indices is not None:
                if not all(
                    _LLM_LABELS[i] in entry.get("llm", {}) for i in llm_indices
                ):
                    return False
            elif len(entry.get("llm", {})) != N_LLM_SPECS:
                return False
        return True

    if args.framework != "report" and args.llm_repeats > 0:
        idxs = (
            list(range(N_LLM_SPECS))
            if llm_indices is None
            else list(llm_indices)
        )
        ckpts = [
            _LLM_CHECKPOINTS[_LLM_LABELS[i]]
            for i in idxs
            if _LLM_LABELS[i] in _LLM_CHECKPOINTS
        ]
        if ckpts:
            bench_dir = os.path.dirname(os.path.abspath(__file__))
            env = os.environ.copy()
            env.setdefault("JAX_PLATFORMS", "cpu")
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; "
                        f"sys.path.insert(0, {args.prix_root!r}); "
                        f"sys.path.insert(0, {bench_dir!r}); "
                        "import model_registry as mr; "
                        "mr.ensure_benchmark_checkpoints(sys.argv[1:])"
                    ),
                    *ckpts,
                ],
                check=True,
                env=env,
            )

    if args.framework == "rotate":
        # Controlled session: for each mode, run PriX and CrypTen back to back,
        # rotating order across modes so slow host load drift does not favour
        # one framework (paper methodology).
        if args.overwrite and os.path.exists(args.out):
            os.remove(args.out)
        cmd_base = [
            sys.executable,
            os.path.abspath(__file__),
            "--device",
            args.device,
            "--prix-root",
            args.prix_root,
            "--crypten-root",
            args.crypten_root,
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
            "--llm-warmup",
            str(args.llm_warmup),
            "--llm-repeats",
            str(args.llm_repeats),
            "--out",
            args.out,
        ] + (["--comm-stats"] if args.comm_stats else [])
        cmd_base.append("--ignore-load")
        for flag, val in (("--prng", args.prng), ("--fss-prg", args.fss_prg)):
            if val:
                cmd_base.extend([flag, val])
        if args.skip_micro:
            cmd_base.append("--skip-micro")
        if args.llm_models:
            cmd_base.extend(["--llm-models", args.llm_models])
        if args.shaft_root:
            cmd_base.extend(["--shaft-root", args.shaft_root])
        if args.crypten_inline:
            cmd_base.append("--crypten-inline")
        if args.prix_inline and args.prix_online_only:
            runs = [
                ["--framework", "prix", "--prix-inline"],
                ["--framework", "crypten"],
                ["--framework", "prix", "--prix-online-only"],
            ]
        elif args.prix_inline:
            runs = [
                ["--framework", "prix", "--prix-inline"],
                ["--framework", "crypten"],
            ]
        else:
            runs = [
                ["--framework", "prix", "--prix-online-only"],
                ["--framework", "crypten"],
            ]
        order_log, failed_runs = [], []
        for i, m in enumerate(modes):
            order = runs[i % len(runs) :] + runs[: i % len(runs)]
            for r in order:
                if "crypten" in r and m not in BASELINE_MODES:
                    continue
                target_key = (
                    "crypten"
                    if "crypten" in r
                    else ("prix" if "--prix-inline" in r else "prix_online")
                )
                if not args.overwrite and _rotate_part_done(
                    args.out, target_key, m, args.llm_repeats
                ):
                    print(
                        f"[rotate] {m}: {' '.join(r[1:])} — already done, "
                        "skipping",
                        flush=True,
                    )
                    continue
                load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
                order_log.append(
                    {"mode": m, "run": " ".join(r[1:]), "loadavg_1m": load}
                )
                print(
                    f"[rotate] {m}: {' '.join(r[1:])} (load {load})", flush=True
                )
                # A failed run must not stop the session, nor pass for done.
                rc = subprocess.run(cmd_base + ["--modes", m] + r).returncode
                if rc != 0:
                    failed_runs.append(f"{m}: {' '.join(r[1:])}")
        with open(args.out) as f:
            data = json.load(f)
        meta = data.setdefault("metadata", {})
        prev_order = meta.get("session_order") or []
        meta["session_order"] = prev_order + order_log
        meta["session_note"] = (
            "rotated per mode: "
            + " / ".join(" ".join(r[1:]) for r in runs)
            + ", order shifted by one per mode"
        )
        with open(args.out, "w") as f:
            json.dump(data, f, indent=2)
        subprocess.run(
            cmd_base[:2] + ["--framework", "report", "--out", args.out],
            check=True,
        )
        if failed_runs:
            raise SystemExit(
                "[rotate] FAILED runs (their entries hold `errors`): "
                + "; ".join(failed_runs)
            )
        sys.exit(0)

    if args.framework == "all":
        if args.overwrite and os.path.exists(args.out):
            os.remove(args.out)
        cmd_base = [
            sys.executable,
            os.path.abspath(__file__),
            "--device",
            args.device,
            "--modes",
            ",".join(modes),
            "--prix-root",
            args.prix_root,
            "--crypten-root",
            args.crypten_root,
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
            "--llm-warmup",
            str(args.llm_warmup),
            "--llm-repeats",
            str(args.llm_repeats),
            "--out",
            args.out,
        ]
        if args.shaft_root:
            cmd_base.extend(["--shaft-root", args.shaft_root])
        cmd_base.append("--ignore-load")
        for flag, val in (("--prng", args.prng), ("--fss-prg", args.fss_prg)):
            if val:
                cmd_base.extend([flag, val])
        if args.skip_micro:
            cmd_base.append("--skip-micro")
        if args.llm_models:
            cmd_base.extend(["--llm-models", args.llm_models])
        if args.comm_stats:
            cmd_base.append("--comm-stats")
        if args.crypten_inline:
            cmd_base.append("--crypten-inline")
        if args.prix_inline and args.prix_online_only:
            subprocess.run(
                cmd_base
                + [
                    "--framework",
                    "prix",
                    "--prix-transport",
                    args.prix_transport,
                    "--prix-inline",
                ],
                check=True,
            )
            subprocess.run(cmd_base + ["--framework", "crypten"], check=True)
            subprocess.run(
                cmd_base
                + [
                    "--framework",
                    "prix",
                    "--prix-transport",
                    args.prix_transport,
                    "--prix-online-only",
                ],
                check=True,
            )
        elif args.prix_inline:
            subprocess.run(
                cmd_base
                + [
                    "--framework",
                    "prix",
                    "--prix-transport",
                    args.prix_transport,
                    "--prix-inline",
                ],
                check=True,
            )
            subprocess.run(cmd_base + ["--framework", "crypten"], check=True)
        else:
            subprocess.run(
                cmd_base
                + [
                    "--framework",
                    "prix",
                    "--prix-transport",
                    args.prix_transport,
                    "--prix-online-only",
                ],
                check=True,
            )
            subprocess.run(cmd_base + ["--framework", "crypten"], check=True)
        subprocess.run(cmd_base + ["--framework", "report"], check=True)
        sys.exit(0)

    tmp_dir = os.path.dirname(os.path.abspath(args.out))
    data = {}
    if os.path.exists(args.out) and not args.overwrite:
        with open(args.out) as f:
            data = json.load(f)
    bench_args = dict(
        warmup=args.warmup,
        repeats=args.repeats,
        llm_warmup=args.llm_warmup,
        llm_repeats=args.llm_repeats,
        comm_stats=args.comm_stats,
        skip_micro=args.skip_micro,
        llm_indices=llm_indices,
        crypten_inline=args.crypten_inline,
        prix_mpc={
            k: v
            for k, v in (("prng", args.prng), ("fss_prg", args.fss_prg))
            if v
        },
    )

    if args.framework in ("prix", "crypten"):
        online_only = not args.prix_inline or args.prix_online_only
        new_meta = _collect_metadata(args)
        old_meta = data.get("metadata")
        if isinstance(old_meta, dict):
            for k in ("device", "cpu_model", "gpu_model"):
                if (
                    old_meta.get(k)
                    and new_meta.get(k)
                    and old_meta.get(k) != new_meta.get(k)
                ):
                    raise RuntimeError(
                        f"Refusing to merge benchmark results with mismatched "
                        f"{k} ({old_meta.get(k)!r} vs {new_meta.get(k)!r}) "
                        f"into {args.out}; pass --overwrite or a different "
                        f"--out path."
                    )
        data["metadata"] = new_meta
        if args.framework == "prix":
            res = run_prix(
                args.prix_root,
                args.device,
                tmp_dir,
                modes,
                bench_args,
                transport=args.prix_transport,
                online_only=online_only,
            )
        else:
            res = run_baseline(
                args.crypten_root,
                args.device,
                tmp_dir,
                modes,
                bench_args,
                prix_root=args.prix_root,
                shaft_root=args.shaft_root,
            )
        key = args.framework
        if args.framework == "prix" and args.prix_transport != "tcp":
            key = f"prix_{args.prix_transport}"
        if args.framework == "prix" and online_only:
            key += "_online"
        data.setdefault(key, {}).update(res)
        with open(args.out, "w") as f:
            json.dump(data, f, indent=2)
        failed = {
            m: sorted(r["errors"])
            for m, r in res.items()
            if isinstance(r, dict) and r.get("errors")
        }
        if failed:
            raise SystemExit(f"[{key}] FAILED parts per mode: {failed}")
    elif args.framework == "report":
        print_report(data)

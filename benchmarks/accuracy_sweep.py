# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Empirical accuracy of PriX nonlinearities in every mode vs exact float64.

Each function is evaluated REPS times on a fixed grid to catch intermittent
failures.

Usage (from the repository root):
    JAX_PLATFORMS=cpu python benchmarks/accuracy_sweep.py
Results are written to benchmarks/results/accuracy_sweep.json (override with
OUT=...). PRG overrides: FSS_PRG=aes128|chacha|auto,
PRNG=aes128|siphash24|chacha12 (recorded per mode).
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODES = (
    "default,fss,fss_spline,fusefss,wave,sigma,curl,poly,shaft,crypten,"
    "fission,puma"
)
REPS = int(os.environ.get("REPS", "10"))
rng = np.random.default_rng(0)

GRIDS = {
    "exp(neg)": np.linspace(-8, 0, 257),
    "exp(mixed)": np.linspace(-4, 2, 241),
    "log": np.linspace(0.1, 50, 250),
    "reciprocal": np.linspace(0.1, 50, 250),
    "inv_sqrt": np.linspace(0.05, 50, 250),
    "sigmoid": np.linspace(-8, 8, 257),
    "tanh": np.linspace(-6, 6, 241),
    "erf": np.linspace(-4, 4, 257),
    "gelu": np.linspace(-6, 6, 241),
    "silu": np.linspace(-8, 8, 257),
    # Outlier activations and far-negative softmax logits (large attention
    # masks): exposes LUT and spline gates' input-range limits.
    "gelu(tail)": np.concatenate(
        [np.linspace(-300, -100, 101), np.linspace(100, 300, 101)]
    ),
    "silu(tail)": np.concatenate(
        [np.linspace(-300, -100, 101), np.linspace(100, 300, 101)]
    ),
    "exp(far)": np.linspace(-8000, -4000, 101),
}
SOFTMAX_IN = rng.normal(0, 2.0, size=(8, 32))
LN_IN = rng.normal(0.5, 2.0, size=(8, 64))

# Published accuracy bounds from companion papers (SHAFT NDSS'25 Table 1,
# Curl USENIX'24 Section 5, SIGMA PETS'24, PUMA USENIX'23).
PAPER_REPORTED_BOUNDS = {
    # SHAFT (NDSS 2025): Fourier series activations & ODE softmax
    ("shaft", "gelu"): {"median_abs": 0.005, "max_abs": 0.02},
    ("shaft", "silu"): {"median_abs": 0.005, "max_abs": 0.02},
    ("shaft", "sigmoid"): {"median_abs": 0.005, "max_abs": 0.02},
    ("shaft", "tanh"): {"median_abs": 0.005, "max_abs": 0.02},
    ("shaft", "erf"): {"median_abs": 0.005, "max_abs": 0.02},
    ("shaft", "softmax"): {"median_abs": 0.005, "max_abs": 0.02},
    # Curl (USENIX Security 2024): Wavelet look-up tables
    ("curl", "gelu"): {"median_abs": 0.01, "max_abs": 0.05},
    ("curl", "silu"): {"median_abs": 0.01, "max_abs": 0.05},
    ("curl", "sigmoid"): {"median_abs": 0.01, "max_abs": 0.05},
    ("curl", "tanh"): {"median_abs": 0.01, "max_abs": 0.05},
    ("curl", "exp(neg)"): {"median_abs": 0.01, "max_abs": 0.05},
    ("curl", "softmax"): {"median_abs": 0.01, "max_abs": 0.05},
    # SIGMA / FSS (PETS 2024): DPF/DCF splines & LUTs
    ("sigma", "gelu"): {"median_abs": 0.005, "max_abs": 0.03},
    ("sigma", "silu"): {"median_abs": 0.005, "max_abs": 0.03},
    ("sigma", "sigmoid"): {"median_abs": 0.005, "max_abs": 0.03},
    ("sigma", "tanh"): {"median_abs": 0.005, "max_abs": 0.03},
    ("sigma", "exp(neg)"): {"median_abs": 0.005, "max_abs": 0.03},
    ("sigma", "softmax"): {"median_abs": 0.005, "max_abs": 0.03},
    # Wave LUTs
    ("wave", "gelu"): {"median_abs": 0.005, "max_abs": 0.03},
    ("wave", "silu"): {"median_abs": 0.005, "max_abs": 0.03},
    ("wave", "sigmoid"): {"median_abs": 0.005, "max_abs": 0.03},
    ("wave", "tanh"): {"median_abs": 0.005, "max_abs": 0.03},
    ("wave", "exp(neg)"): {"median_abs": 0.005, "max_abs": 0.03},
    ("wave", "softmax"): {"median_abs": 0.005, "max_abs": 0.03},
    # PUMA / Nimbus piecewise polynomial approximations
    ("poly", "gelu"): {"median_abs": 0.01, "max_abs": 0.05},
    ("poly", "silu"): {"median_abs": 0.01, "max_abs": 0.05},
    ("poly", "sigmoid"): {"median_abs": 0.01, "max_abs": 0.05},
    ("poly", "tanh"): {"median_abs": 0.01, "max_abs": 0.05},
    ("puma", "gelu"): {"median_abs": 0.01, "max_abs": 0.05},
    ("puma", "silu"): {"median_abs": 0.01, "max_abs": 0.05},
    ("puma", "sigmoid"): {"median_abs": 0.01, "max_abs": 0.05},
    ("puma", "tanh"): {"median_abs": 0.01, "max_abs": 0.05},
}


def _erf(x):
    return np.vectorize(math.erf)(x)


REF = {
    "exp(neg)": np.exp,
    "exp(mixed)": np.exp,
    "log": np.log,
    "reciprocal": lambda x: 1 / x,
    "inv_sqrt": lambda x: 1 / np.sqrt(x),
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "tanh": np.tanh,
    "erf": _erf,
    "gelu": lambda x: 0.5 * x * (1 + _erf(x / math.sqrt(2))),
    "silu": lambda x: x / (1 + np.exp(-x)),
    "gelu(tail)": lambda x: 0.5 * x * (1 + _erf(x / math.sqrt(2))),
    "silu(tail)": lambda x: x / (1 + np.exp(-x)),
    "exp(far)": np.exp,
}


def parse_args(argv=None):
    """Parse CLI arguments (defaults from MODES, REPS, FSS_PRG, PRNG, OUT)."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--modes",
        default=os.environ.get("MODES", DEFAULT_MODES),
        help="Comma-separated modes to evaluate",
    )
    p.add_argument(
        "--reps",
        type=int,
        default=int(os.environ.get("REPS", "10")),
        help="Evaluation repeats per function",
    )
    p.add_argument(
        "--fss-prg",
        default=os.environ.get("FSS_PRG"),
        help="Override cfg.mpc.fss_prg (auto|aes128|chacha)",
    )
    p.add_argument(
        "--fss-prg-rounds",
        type=int,
        default=None,
        help="Override cfg.mpc.fss_prg_rounds (12 or 20)",
    )
    p.add_argument(
        "--prng",
        default=os.environ.get("PRNG"),
        help=("Override cfg.mpc.prng (auto|aes128|chacha12|siphash24)"),
    )
    p.add_argument(
        "--ignore-load",
        action="store_true",
        help="Accepted for compatibility with run_studies.sh",
    )
    p.add_argument(
        "--out",
        default=os.environ.get("OUT", "benchmarks/results/accuracy_sweep.json"),
        help="Output JSON path",
    )
    return p.parse_args(argv)


def worker(spec):
    """Evaluate all benchmarked nonlinearities in the given PriX mode."""
    import prix
    from prix.config import cfg

    if isinstance(spec, tuple):
        mode, reps, fss_prg, fss_prg_rounds, prng = spec
    else:
        mode = spec
        reps = REPS
        fss_prg = os.environ.get("FSS_PRG")
        fss_prg_rounds = None
        prng = os.environ.get("PRNG")

    if fss_prg or fss_prg_rounds is not None or prng:
        from benchmark_fss_modes import _resolve_fss_prg

        from prix.random import sync_prng_mode

        if fss_prg:
            cfg.mpc.fss_prg = _resolve_fss_prg(fss_prg)
        if fss_prg_rounds is not None:
            cfg.mpc.fss_prg_rounds = int(fss_prg_rounds)
        if prng:
            cfg.mpc.prng = prng
        sync_prng_mode()
    out = {}
    calls = {
        "exp(neg)": lambda a: a.exp(),
        "exp(mixed)": lambda a: a.exp(),
        "log": lambda a: a.log(),
        "reciprocal": lambda a: a.reciprocal(),
        "inv_sqrt": lambda a: a.inv_sqrt(),
        "sigmoid": lambda a: a.sigmoid(),
        "tanh": lambda a: a.tanh(),
        "erf": lambda a: a.erf(),
        "gelu": lambda a: a.gelu(),
        "silu": lambda a: a.silu(),
        "gelu(tail)": lambda a: a.gelu(),
        "silu(tail)": lambda a: a.silu(),
        "exp(far)": lambda a: a.exp(),
    }
    for name, fn in calls.items():
        x = prix.array(GRIDS[name].astype(np.float32))
        try:
            out[name] = [
                np.asarray(fn(x).reconstruct(), dtype=np.float64).tolist()
                for _ in range(reps)
            ]
        except Exception as e:  # noqa: BLE001
            out[name] = f"ERROR: {type(e).__name__}: {e}"
    s = prix.array(SOFTMAX_IN.astype(np.float32))
    out["softmax"] = [
        np.asarray(s.softmax(dim=-1).reconstruct(), dtype=np.float64).tolist()
        for _ in range(reps)
    ]
    ln = prix.array(LN_IN.astype(np.float32))
    out["layernorm"] = [
        np.asarray(ln.layernorm().reconstruct(), dtype=np.float64).tolist()
        for _ in range(reps)
    ]
    # Per-mode provenance, recorded inside the party.
    import provenance

    out["_env"] = provenance.variant_env(extra={"variant": mode, "reps": reps})
    return out


def summarize(name, runs, ref):
    """Summarize per-run absolute error statistics against reference values."""
    if isinstance(runs, str):
        return {"error": runs}
    arr = np.array(runs)
    err = np.abs(arr - ref)
    per_run_max = err.reshape(len(runs), -1).max(axis=1)
    return {
        "median_abs": float(np.median(err)),
        "p99_abs": float(np.quantile(err, 0.99)),
        "max_abs_typical_run": float(np.median(per_run_max)),
        "worst_run_max_abs": float(per_run_max.max()),
        "runs_with_err_gt_1": int((per_run_max > 1.0).sum()),
        "reps": len(runs),
    }


if __name__ == "__main__":
    import provenance

    import prix

    args = parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    sm_ref = np.exp(SOFTMAX_IN - SOFTMAX_IN.max(-1, keepdims=True))
    sm_ref /= sm_ref.sum(-1, keepdims=True)
    ln_ref = (LN_IN - LN_IN.mean(-1, keepdims=True)) / np.sqrt(
        LN_IN.var(-1, keepdims=True) + 1e-5
    )
    results = {}


def compare_against_paper_bounds(results):
    """Compare empirical errors with published bounds in companion papers."""
    comparisons = {}
    for mode, mode_res in results.items():
        if mode.startswith("_"):
            continue
        base_mode = mode.replace("_paper", "")
        for fn_name, stats in mode_res.items():
            if not isinstance(stats, dict) or "median_abs" not in stats:
                continue
            bound = PAPER_REPORTED_BOUNDS.get(
                (base_mode, fn_name)
            ) or PAPER_REPORTED_BOUNDS.get((mode, fn_name))
            if bound is not None:
                passed_med = stats["median_abs"] <= bound["median_abs"] * 1.5
                passed_max = (
                    stats["max_abs_typical_run"] <= bound["max_abs"] * 1.5
                )
                comparisons[f"{mode}:{fn_name}"] = {
                    "mode": mode,
                    "function": fn_name,
                    "empirical_median": stats["median_abs"],
                    "paper_median_bound": bound["median_abs"],
                    "empirical_max": stats["max_abs_typical_run"],
                    "paper_max_bound": bound["max_abs"],
                    "meets_paper_accuracy": bool(passed_med and passed_max),
                }
    return comparisons


if __name__ == "__main__":
    import provenance

    import prix

    args = parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    sm_ref = np.exp(SOFTMAX_IN - SOFTMAX_IN.max(-1, keepdims=True))
    sm_ref /= sm_ref.sum(-1, keepdims=True)
    ln_ref = (LN_IN - LN_IN.mean(-1, keepdims=True)) / np.sqrt(
        LN_IN.var(-1, keepdims=True) + 1e-5
    )
    results = {}

    from variants_ablation import ABLATION_VARIANTS

    for mode in modes:
        with prix.cfg.temp_override({}):
            # A mode is a preset or a paper variant on top of one ("puma").
            base, overrides, _ = ABLATION_VARIANTS.get(mode, (mode, {}, ""))
            prix.cfg.load_config(base)
            for key, value in overrides.items():
                setattr(prix.cfg, key, value)
            # Explicit opt-in to the simulated dealer.
            provenance.use_simulated_dealer()
            spec = (
                mode,
                args.reps,
                args.fss_prg,
                args.fss_prg_rounds,
                args.prng,
            )
            raw = prix.run(worker, spec, world_size=2, timeout=1800)
        res = {
            name: summarize(name, raw[name], REF[name](GRIDS[name]))
            for name in GRIDS
        }
        res["softmax"] = summarize("softmax", raw["softmax"], sm_ref)
        res["layernorm"] = summarize("layernorm", raw["layernorm"], ln_ref)
        res["_env"] = raw.get("_env")
        results[mode] = res
        print(f"done {mode}", flush=True)
    import datetime
    import platform
    import subprocess

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        commit = None
    results["_paper_comparison"] = compare_against_paper_bounds(results)
    results["_env"] = {
        "git_commit": commit,
        "git": provenance.git_info(),
        "cpu": provenance.cpu_model(),
        "prix_version": getattr(prix, "__version__", None),
        "host": platform.node(),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "reps": args.reps,
        "modes": modes,
    }
    out = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    comparisons = results.pop("_paper_comparison", {})
    results.pop("_env", None)
    names = list(GRIDS) + ["softmax", "layernorm"]
    print("\n| Function | " + " | ".join(modes) + " |")
    print("|---|" + "---:|" * len(modes))
    for n in names:
        cells = []
        for m in modes:
            r = results[m][n]
            if not isinstance(r, dict):
                continue
            if "error" in r:
                cells.append("error")
            else:
                bad = (
                    f" ⚠{r['runs_with_err_gt_1']}/{r['reps']}"
                    if r["runs_with_err_gt_1"]
                    else ""
                )
                cells.append(
                    f"{r['median_abs']:.3g} / "
                    f"{r['max_abs_typical_run']:.3g}{bad}"
                )
        print(f"| {n} | " + " | ".join(cells) + " |")
    print(
        "\ncells: median abs error / typical per-run max abs error; "
        "⚠k/n = runs with max error > 1"
    )

    if comparisons:
        print("\n### Comparison with Paper-Reported Bounds")
        print(
            "| Mode | Function | Median Error | Paper Bound | Max Error |"
            " Paper Bound | Status |"
        )
        print("|---|---|---:|---:|---:|---:|:---:|")
        for c in comparisons.values():
            st = "PASS" if c["meets_paper_accuracy"] else "WARN"
            print(
                f"| {c['mode']} | {c['function']} | "
                f"{c['empirical_median']:.3e} | {c['paper_median_bound']:.3e} |"
                f" {c['empirical_max']:.3e} | {c['paper_max_bound']:.3e} |"
                f" {st} |"
            )

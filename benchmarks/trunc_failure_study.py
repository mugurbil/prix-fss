#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Truncation wrap-around failure study (audit study design 6).

Measures how often PriX's probabilistic truncations actually fail on real
checkpoints, and whether theory predicts the failure rate.

Every truncation is instrumented with the empirical detector
`prix.ringprobe.record_trunc_outcome` (built into prix at every truncation
site; active only when the ring probe is enabled):

  trunc_local      Array.div_ by an integer on 2-party shares with local
                   SecureML/CrypTen-style share division (`encoder.int_div` =
                   local, the default of the crypten/shaft presets: every
                   product and every `.div(int)`, e.g. means). Presets with
                   secure truncation divide by public integers with TruncPr
                   (recorded as trunc_egk). Theory: fails w.p. |x|/2^64 per
                   element.
  trunc_egk        prix.array._egk_trunc_pr, [EGK+20] TruncPr with l = 62.
                   Theory: never fails for |x| < 2^61, always fails outside.
  trunc_sigma      the same call under `trunc_pr: sigma_ars` (SIGMA's ARS with
                   a 2^62 gap).
  trunc_lut_shift  the final local share shift `y_raw >> j` of the Wave bior
                   LUT (prix.fss._wave_bior_r2_jit; audit numerics finding 17).
                   Theory: |y_raw|/2^64.

The detector reconstructs input and output (extra openings: NEVER take timings
from these runs) and counts elements with |y - x/d| >= 2 (every correct path
is within < 2 ulp, a wrap-around is off by ~2^64/d). Per (model, layer, preset,
site) we report elements, observed failures, Clopper-Pearson 95% CI, the
predicted count (exact |x|/2^64 model, the 2x bound |x|/2^63, and the paper's
2^(bitlen+1-64) model) and whether each prediction's rate lies inside the CI,
plus the k-bit simulated-ring PREDICTIONS for every k in --ring-bits. A
synthetic stress mode drives |x| towards 2^63 through the same hooked code
paths, where failures MUST be observed and match theory.

Usage (from the repository root):
    JAX_PLATFORMS=cpu python benchmarks/trunc_failure_study.py \
        --models smollm2_135m --layers 6 --presets crypten_paper,default \
        --trials 2 --seq 16 --stress
    JAX_PLATFORMS=cpu python benchmarks/trunc_failure_study.py \
        --stress-only --trials 2
Writes benchmarks/results/trunc_failure_<cpu_slug>.json (override with --out).
"""

import os
import sys


def _pre_ring_bits(argv, default="16,24,32,40,48,64"):
    for i, a in enumerate(argv):
        if a == "--ring-bits" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--ring-bits="):
            return a.split("=", 1)[1]
    return os.environ.get("PRIX_RING_BITS", default)


# Must be set before prix is imported (here and, via fork/env, in parties).
os.environ["PRIX_RING_PROBE"] = "1"
os.environ["PRIX_RING_BITS"] = _pre_ring_bits(sys.argv)
if "64" not in os.environ["PRIX_RING_BITS"].split(","):
    os.environ["PRIX_RING_BITS"] += ",64"

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import secrets  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import prix  # noqa: E402
from prix import ringprobe  # noqa: E402
from prix.config import cfg  # noqa: E402

MODELS = ("qwen3_06b", "smollm2_135m", "vit_b16", "gemma3_270m", "gemma2_2b")
N_LAYERS = {
    "qwen3_06b": 28,
    "smollm2_135m": 30,
    "vit_b16": 12,
    "gemma3_270m": 18,
    "gemma2_2b": 26,
}
LOCAL_PRESETS = (
    "crypten_paper",
    "shaft_paper",
)  # truncation: crypten (local share division)
EGK_PRESETS = (
    "default",
    "curl",
    "sigma",
)  # truncation: egk (curl) / trunc_pr: sigma_ars (sigma)
DEFAULT_PRESETS = (
    "crypten_paper",
    "shaft_paper",
    "poly",
    "curl",
    "default",
    "sigma",
)
F_BITS = 16

# --------------------------------------------------------- statistics helpers


def clopper_pearson(k, n, alpha=0.05):
    """Exact Clopper-Pearson two-sided 1-alpha CI for k/n."""
    from scipy.stats import beta

    k, n = int(k), int(n)
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def site_report(s, alpha=0.05):
    """Add CI and prediction checks to accumulated detector record `s`."""
    n, k = int(s.get("n", 0)), int(s.get("failures", 0))
    lo, hi = clopper_pearson(k, n, alpha)
    s["observed_rate"] = k / n if n else None
    s["ci95"] = [lo, hi]
    s["ci95_upper_rate_k64"] = (
        hi  # per-element upper bound on the true 64-bit failure rate
    )
    s["rule_of_three_rate"] = (3.0 / n) if (n and k == 0) else None
    for key, name in (
        ("pred_fail", "exact"),
        ("pred_fail_bound", "bound"),
        ("pred_fail_paper", "paper"),
    ):
        if key in s and n:
            r = s[key] / n
            s[f"predicted_rate_{name}"] = r
            s[f"predicted_in_ci_{name}"] = bool(lo <= r <= hi)
    s["predicted_failures"] = s.get("pred_fail")
    s["predicted_rate"] = s.get("predicted_rate_exact")
    s["predicted_in_ci"] = s.get("predicted_in_ci_exact")
    var = s.get("pred_var", 0.0)
    if var and var > 0:
        s["z_exact"] = (k - s["pred_fail"]) / math.sqrt(
            var
        )  # Poisson-binomial normal approximation
    if s.get("kind") == "local":
        s["simulated_ring_predictions"] = {
            f"k{kk}": {
                "pred_fail_exact": s[f"pred_fail_exact_k{kk}"],
                "pred_fail_bound": s[f"pred_fail_bound_k{kk}"],
                "pred_rate_exact": s[f"pred_fail_exact_k{kk}"] / n
                if n
                else None,
            }
            for kk in ringprobe.RING_BITS
            if f"pred_fail_exact_k{kk}" in s
        }
    else:
        s["simulated_ring_predictions"] = {
            f"k{kk}": {
                "viol": s[f"viol_k{kk}"],
                "viol_rate": s[f"viol_k{kk}"] / n if n else None,
                "pred_fail_exact": s.get(f"pred_fail_exact_k{kk}"),
            }
            for kk in ringprobe.RING_BITS
            if f"viol_k{kk}" in s
        }
    s["max_abs_x_log2"] = (
        math.log2(s["max_abs_x"]) if s.get("max_abs_x", 0) > 0 else None
    )
    return s


_MAX_KEYS = ("max_abs_err", "max_abs_err_ok", "max_abs_x")
_KEEP_KEYS = ("kind", "tol")
_DROP_KEYS = (
    "observed_rate",
    "predicted_rate",
    "l",
    "l_values",
    "fail_bitlen_hist",
)


def merge_sites(acc, sites):
    """Accumulate per-trial `ringprobe.trunc_outcomes()` dicts across trials."""
    for tag, s in sites.items():
        a = acc.setdefault(tag, {"fail_bitlen_hist": {}, "l_values": []})
        for kk, v in s.items():
            if kk in _MAX_KEYS:
                a[kk] = max(a.get(kk, 0.0), v)
            elif kk in _KEEP_KEYS:
                a[kk] = v
            elif kk in _DROP_KEYS:
                continue
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                a[kk] = a.get(kk, 0) + v
        for b, c in s.get("fail_bitlen_hist", {}).items():
            a["fail_bitlen_hist"][b] = a["fail_bitlen_hist"].get(b, 0) + c
        a["l_values"] = sorted(set(a["l_values"]) | set(s.get("l_values", [])))
    return acc


def merge_magnitude(acc, st):
    """Accumulate per-trial `ringprobe.stats()` magnitude probe data."""
    for tag, s in st.items():
        a = acc.setdefault(tag, {"log2_hist": {}})
        for kk, v in s.items():
            if kk == "max_abs_log2":
                if v is not None:
                    a[kk] = max(a.get(kk) if a.get(kk) is not None else -1e9, v)
            elif kk == "log2_hist":
                for b, c in v.items():
                    a["log2_hist"][b] = a["log2_hist"].get(b, 0) + c
            elif isinstance(v, (int, float)):
                a[kk] = a.get(kk, 0) + v
    return acc


# --------------------------------------------------------- hooks (party side)

# Stress mode appends "@bucket" to hook tags via `prix.ringprobe.TAG_SUFFIX`.


def local_divisor(y):
    """Return integer divisor if `Array.div_(y)` uses local share division."""
    from prix.array import Array

    if isinstance(y, Array) or isinstance(y, bool):
        return None
    if isinstance(y, float):
        return int(y) if int(y) == y else None
    if isinstance(y, (int, np.integer)):
        return int(y)
    if hasattr(y, "dtype"):
        arr = np.asarray(y)
        if np.issubdtype(arr.dtype, np.integer):
            return arr.astype(np.int64)
        if np.issubdtype(arr.dtype, np.floating) and bool(
            np.all(np.mod(arr, 1.0) == 0)
        ):
            return arr.astype(np.int64)
    return None


def install_hooks():
    """Verify that built-in truncation-outcome hooks are present in `prix`.

    `ringprobe.record_trunc_outcome` is built into `Array.div_`,
    `prix.array._egk_trunc_pr`, `prix.pipeline._finalize_trunc_and_bias`, and
    `prix.fss._bior_final_shift`; nothing is monkeypatched. Kept for callers.
    """
    import importlib

    pa = importlib.import_module("prix.array")
    assert hasattr(pa, "_egk_trunc_pr_impl"), (
        "this prix has no built-in truncation hooks"
    )


def _set_suffix(suffix):
    ringprobe.TAG_SUFFIX = suffix


def _party_setup(variant):
    from benchmark_fss_modes import apply_variant

    install_hooks()
    ringprobe.enable(True)
    title = apply_variant(variant)
    from prix.pipeline import get_active_pipeline

    assert get_active_pipeline() is None, (
        "MicroBatchPipeline's async TruncPr path is not hooked"
    )
    ringprobe.reset()
    return title


def _finish(res, variant, title, extra=None):
    from provenance import variant_env

    res["title"] = title
    res["sites"] = ringprobe.trunc_outcomes()
    res["first_failure"] = ringprobe.trunc_first_failure()
    res["magnitude_probe"] = ringprobe.stats()
    res["_env"] = variant_env(
        extra={
            "variant": variant,
            "ring_probe": True,
            "ring_bits": list(ringprobe.RING_BITS),
            **(extra or {}),
        }
    )
    return res


def model_worker(args):
    """Run one checkpoint-layer truncation-failure trial in a party."""
    name, variant, weights, x, y, meta = args
    from examples.llms.models.hf_weights import build_block
    from examples.llms.models.hf_weights import set_weights
    import prix.nn as nn

    title = _party_setup(variant)
    blk = set_weights(build_block(name, meta), weights)
    plain_rel = float(
        np.abs(np.asarray(blk(x), np.float64) - y).max() / np.abs(y).max()
    )
    prescale = {
        k: v[1]
        for k, v in nn.calibrate_norm_prescale(blk, x).items()
        if v[1] > 0
    }
    blk.encrypt()
    ringprobe.reset()
    res = {"plaintext_rel_err": plain_rel, "norm_prescale_bits": prescale}
    try:
        out = np.asarray(blk(prix.array(x, src=0)).reconstruct(), np.float64)
        res["mae"] = float(np.mean(np.abs(out - y)))
        res["max_err"] = float(np.max(np.abs(out - y)))
    # A wrapped value can make a protocol raise.
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    return _finish(
        res, variant, title, {"model": name, "layer": meta.get("layer")}
    )


# Stress buckets: |x| in [2^e, 2^(e+1)) (raw ring values, random signs). Local
# truncation fails w.p. |x|/2^64; EGK (l=62) fails iff |x| >= 2^61; SIGMA ARS
# fails iff |x| >= 2^62.
STRESS_LOCAL_E = (40, 52, 56, 59, 61, 62)
STRESS_EGK_E = (58, 59, 60, 61, 62)


def _stress_values(rng, e, n):
    mag = np.ldexp(rng.uniform(1.0, 1.999, size=n), e)  # < 2^63 for e = 62
    v = np.floor(mag).astype(np.int64)
    return np.where(rng.random(n) < 0.5, -v, v)


def stress_worker(args):
    """Drive hooked truncation paths with magnitudes up to 2^63."""
    variant, seed, n_per = args
    from prix import communicator as comm
    from prix.array import Array

    title = _party_setup(variant)
    rank = comm.get().get_rank()
    rng = np.random.default_rng(seed)

    def shares(x):
        r = rng.integers(
            np.iinfo(np.int64).min,
            np.iinfo(np.int64).max,
            size=x.shape,
            dtype=np.int64,
            endpoint=True,
        )
        with np.errstate(over="ignore"):
            s0 = x - r
        return Array.from_shares(s0 if rank == 0 else r, precision=F_BITS)

    # Local share division (Array.div_ with encoder.int_div=local, as in the
    # crypten_paper/shaft_paper presets): by 2^f and by a non-power of two.
    with cfg.temp_override(
        {"encoder.int_div": "local", "mpc.allow_insecure_truncation": True}
    ):
        for e in STRESS_LOCAL_E:
            for d in (1 << F_BITS, 768):
                _set_suffix(f"@e{e}_d{d}")
                shares(_stress_values(rng, e, n_per)).div_(d)
    for e in STRESS_EGK_E:  # TruncPr / SIGMA ARS (whichever the preset selects)
        _set_suffix(f"@e{e}")
        shares(_stress_values(rng, e, n_per)).egk_trunc_pr(62, F_BITS)
    _set_suffix("")
    return _finish({}, variant, title, {"stress": True, "n_per_bucket": n_per})


# --------------------------------------------------------------------- driver


def hf_cached(name):
    """Return True if Hugging Face model `name` is present in local cache."""
    from examples.llms.models.hf_weights import REPOS

    d = os.path.join(
        os.path.expanduser(
            os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub")
        ),
        "models--" + REPOS[name].replace("/", "--"),
        "snapshots",
    )
    return os.path.isdir(d) and bool(os.listdir(d))


def run_trials(fn, args_of_trial, trials, timeout):
    """Run `trials` fresh prix.run sessions and aggregate detector output."""
    sites, mag, per_trial, env = {}, {}, [], None
    t0 = time.perf_counter()
    for t in range(trials):
        try:
            r = prix.run(fn, args_of_trial(t), world_size=2, timeout=timeout)
        except Exception as e:  # noqa: BLE001
            per_trial.append(
                {"trial": t, "error": f"{type(e).__name__}: {e}"[:300]}
            )
            continue
        merge_sites(sites, r.get("sites", {}))
        merge_magnitude(mag, r.get("magnitude_probe", {}))
        env = env or r.get("_env")
        per_trial.append(
            {
                "trial": t,
                **{
                    k: r.get(k)
                    for k in ("mae", "max_err", "error", "plaintext_rel_err")
                    if k in r
                },
                "failures": {
                    tag: s["failures"] for tag, s in r.get("sites", {}).items()
                },
                "first_failure": r.get("first_failure"),
                "cfg_hash": (r.get("_env") or {}).get("cfg_hash"),
            }
        )
    out = {
        "trials": trials,
        "sites": {tag: site_report(s) for tag, s in sorted(sites.items())},
        "magnitude_probe": mag,
        "per_trial": per_trial,
        "wall_s_probe_mode_not_a_timing": time.perf_counter() - t0,
        "_env": env,
    }
    ff = [t["first_failure"] for t in per_trial if t.get("first_failure")]
    out["trials_with_failure"] = len(ff)
    out["first_failure_summary"] = (
        None
        if not ff
        else {
            "tags": sorted({f["tag"] for f in ff}),
            "min_call": min(f["call"] for f in ff),
            "max_abs_x_log2_at_first": max(
                (f["max_abs_x_log2"] or 0.0) for f in ff
            ),
            "max_abs_x_log2_before_first": max(
                (
                    math.log2(f["max_abs_x_before"])
                    if f["max_abs_x_before"] > 0
                    else 0.0
                )
                for f in ff
            ),
            "note": (
                "site counts after the first failing call include the cascade "
                "of garbage values"
            ),
        }
    )
    if env:
        out["title"] = env.get("variant")
    return out


def _summary_line(label, sites, first=None):
    parts = []
    for tag, s in sites.items():
        if "@" in tag:
            continue
        parts.append(
            f"{tag}: {s['failures']}/{s['n']} pred {s['pred_fail']:.3g} "
            f"CI95 [{s['ci95'][0]:.2g},{s['ci95'][1]:.2g}] "
            f"in={s.get('predicted_in_ci')}"
        )
    print(
        f"    {label}: "
        + ("; ".join(parts) if parts else "(no truncation sites)"),
        flush=True,
    )
    if first:
        print(f"      first failure: {first}", flush=True)


def _save(res, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(
            res,
            f,
            indent=1,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        )
    os.replace(tmp, path)


def main():
    """Run the truncation wrap-around failure study CLI."""
    from provenance import cpu_slug

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--layers", default="2,6,12")
    p.add_argument("--presets", default=",".join(DEFAULT_PRESETS))
    p.add_argument(
        "--trials",
        type=int,
        default=20,
        help="fresh-MPC-seed runs (a new prix.run each)",
    )
    p.add_argument(
        "--seq",
        type=int,
        default=64,
        help="decoder sequence length (ViT always uses 197 tokens)",
    )
    p.add_argument(
        "--ring-bits",
        default=os.environ["PRIX_RING_BITS"],
        help=(
            "simulated ring widths k for predictions "
            "(sets PRIX_RING_BITS; 64 always added)"
        ),
    )
    p.add_argument(
        "--stress",
        action="store_true",
        help="also run the synthetic stress mode",
    )
    p.add_argument("--stress-only", action="store_true")
    p.add_argument("--stress-presets", default="default,sigma,crypten_paper")
    p.add_argument(
        "--stress-n",
        type=int,
        default=20000,
        help="elements per stress bucket and trial",
    )
    p.add_argument("--timeout", type=int, default=7200)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    from provenance import use_simulated_dealer

    # Accuracy study on public checkpoints: explicit simulated-dealer opt-in.
    use_simulated_dealer()
    out = a.out or os.path.join(
        HERE, "results", f"trunc_failure_{cpu_slug()}.json"
    )
    res = json.load(open(out)) if os.path.exists(out) else {}
    res["_meta"] = {
        "script": "benchmarks/trunc_failure_study.py",
        "argv": sys.argv[1:],
        "ring_bits": list(ringprobe.RING_BITS),
        "tol_ulp": ringprobe.TRUNC_TOL,
        "egk_l": ringprobe.EGK_L,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Probe mode (extra openings): timings are NOT meaningful. "
            "'predicted_*' at k<64 are simulated-ring PREDICTIONS from "
            "magnitudes, not observations. CIs are Clopper-Pearson 95% on "
            "the pooled per-element rate (elements of one run are not "
            "identically distributed; the CI is for the average rate)."
        ),
    }
    presets = [v for v in a.presets.split(",") if v]
    if not a.stress_only:
        from examples.llms.models.hf_weights import load_layer

        for name in [m for m in a.models.split(",") if m]:
            if not hf_cached(name):
                print(f"!!! {name}: not in the HF cache, skipped", flush=True)
                res.setdefault("skipped", {})[name] = (
                    "not cached in ~/.cache/huggingface/hub"
                )
                continue
            for layer in [int(v) for v in a.layers.split(",") if v]:
                if layer >= N_LAYERS.get(name, 10**9):
                    print(
                        f"!!! {name}: layer {layer} out of range "
                        f"(< {N_LAYERS[name]}), skipped",
                        flush=True,
                    )
                    res.setdefault("skipped", {})[f"{name}/{layer}"] = (
                        "layer out of range"
                    )
                    continue
                try:
                    weights, x, y, meta = load_layer(name, layer, a.seq)
                # e.g. gated checkpoint without access
                except Exception as e:  # noqa: BLE001
                    print(
                        f"!!! {name} layer {layer}: cannot load "
                        f"({type(e).__name__}: {str(e)[:120]})",
                        flush=True,
                    )
                    res.setdefault("skipped", {})[f"{name}/{layer}"] = (
                        f"load failed: {type(e).__name__}"
                    )
                    continue
                for v in presets:
                    print(
                        f"--- {name} layer {layer} {v} x{a.trials}", flush=True
                    )
                    worker_args = (name, v, weights, x, y, meta)
                    r = run_trials(
                        model_worker,
                        lambda _t, args=worker_args: args,
                        a.trials,
                        a.timeout,
                    )
                    r.update(
                        {
                            "meta": meta,
                            "seq": int(x.shape[-2]) if x.ndim >= 2 else None,
                            "x_max_abs": float(np.abs(x).max()),
                            "y_max_abs": float(np.abs(y).max()),
                        }
                    )
                    res.setdefault("models", {}).setdefault(
                        name, {}
                    ).setdefault(str(layer), {})[v] = r
                    _summary_line(
                        f"{name}/{layer}/{v}",
                        r["sites"],
                        r["first_failure_summary"],
                    )
                    _save(res, out)
    if a.stress or a.stress_only:
        for v in [s for s in a.stress_presets.split(",") if s]:
            print(
                f"--- stress {v} x{a.trials} ({a.stress_n} elements/bucket)",
                flush=True,
            )
            r = run_trials(
                stress_worker,
                lambda _t, v=v: (v, secrets.randbits(63), a.stress_n),
                a.trials,
                a.timeout,
            )
            res.setdefault("stress", {})[v] = r
            for tag, s in r["sites"].items():
                print(
                    f"    {tag:24s} fail {s['failures']:7d}/{s['n']:<8d} "
                    f"pred exact {s['pred_fail']:10.1f} "
                    f"bound {s['pred_fail_bound']:10.1f} "
                    f"in_ci exact={s.get('predicted_in_ci_exact')} "
                    f"bound={s.get('predicted_in_ci_bound')} "
                    f"max_err_ok {s['max_abs_err_ok']:.2f}",
                    flush=True,
                )
            _save(res, out)
    _save(res, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

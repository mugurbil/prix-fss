# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Renderers for the range, LLM-fidelity, baseline and audit results.

Pure functions over the results JSON (no I/O): each returns LaTeX table
rows and a dict of macro values, and `make_tables.py` writes them.
"""

import math

import numpy as np

PRESET_LABELS = {
    "fss": "PriX FSS",
    "fusefss": "FuseFSS",
    "sigma": "SIGMA",
    "wave": "Wave",
    "curl": "Curl",
    "shaft": "SHAFT",
    "poly": "Poly",
    "crypten": "CrypTen",
    "puma": "PUMA",
    "sigma_mid": "SIGMA, midpoint tables",
    "sigma_egk": "SIGMA, TruncPr",
    "sigma_big": r"SIGMA, $8\times$ tables",
    "fss_ars": r"PriX FSS, $\Pi^{\text{ARS}}$",
    "fss_nofold": "PriX FSS, no folding",
    "fss_narrow": r"PriX FSS, gates to $2^7$",
}
MODEL_LABELS = {
    "bert_base_sst2": "BERT-base (SST-2)",
    "qwen3_06b": "Qwen3-0.6B",
    "smollm2_135m": "SmolLM2-135M",
    "gemma3_270m": "Gemma-3-270M",
    "gemma2_2b": "Gemma-2-2B",
    "vit_b16": "ViT-B/16",
}
RANGE_FUNCTIONS = (
    ("inv_sqrt", r"$x^{-1/2}$"),
    ("reciprocal", r"$1/x$"),
    ("exp", r"$e^{-x}$"),
    ("gelu", r"GeLU"),
    ("silu", r"SiLU"),
)
RANGE_TOL = 0.01


def _dw(s):
    words = "Zero One Two Three Four Five Six Seven Eight Nine".split()
    return "".join(words[int(c)] if c.isdigit() else c for c in str(s))


# Short macro keys for models (macro names take letters only).
MODEL_KEYS = {
    "bert_base_sst2": "Bert",
    "qwen3_06b": "Qwen",
    "smollm2_135m": "Smol",
    "gemma3_270m": "GemmaThree",
    "gemma2_2b": "GemmaTwo",
    "vit_b16": "Vit",
}


def _key(s):
    if s in MODEL_KEYS:
        return MODEL_KEYS[s]
    return "".join(p.capitalize() for p in _dw(s).replace("-", "_").split("_"))


def texsci(x):
    """Format `x` for LaTeX math: plain in [0.01, 10^4), else m x 10^e."""
    if x is None or not math.isfinite(x):
        return r"\infty"
    if x == 0:
        return "0"
    if 1e-2 <= abs(x) < 1e4:
        t = f"{x:.3g}"
        return f"{x:.0f}" if "e" in t else t
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10**e:.1f}\\times10^{{{e}}}"


def accurate_interval(x, rel_err, tol=RANGE_TOL):
    """Largest contiguous magnitude interval where `rel_err` < `tol`.

    `x` may hold both signs (activations): a magnitude counts only if every
    input of that magnitude is accurate. Returns (lo, hi) or None.
    """
    x, e = np.asarray(x, np.float64), np.asarray(rel_err, np.float64)
    mags = np.unique(np.abs(x))
    ok = np.array([bool(np.all(e[np.abs(x) == m] < tol)) for m in mags])
    best, start = None, None
    for i, good in enumerate(list(ok) + [False]):
        if good and start is None:
            start = i
        elif not good and start is not None:
            if best is None or i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    if best is None:
        return None
    return float(mags[best[0]]), float(mags[best[1] - 1])


def _pow2(v):
    k = math.log2(v)
    return f"2^{{{round(k)}}}" if abs(k - round(k)) < 1e-9 else f"2^{{{k:.2f}}}"


def _interval_tex(iv):
    return "--" if iv is None else f"$[{_pow2(iv[0])}, {_pow2(iv[1])}]$"


def coverage(hist, iv):
    """Fraction of a log2 histogram's mass inside interval `iv`."""
    if iv is None:
        return 0.0
    edges = np.asarray(hist["log2_edges"], np.float64)
    counts = np.asarray(hist["counts"], np.float64)
    lo, hi = math.log2(iv[0]), math.log2(iv[1])
    # bin [e_k, e_k+1) counts if it lies inside [lo, hi]; partial bins are
    # weighted by overlap
    left, right = edges[:-1], edges[1:]
    overlap = np.clip(np.minimum(right, hi) - np.maximum(left, lo), 0, None)
    frac = overlap / (right - left)
    total = counts.sum() + 0.0
    return float((counts * frac).sum() / total) if total else 0.0


def _pct(frac):
    """Format a fraction as a percentage; small nonzero values keep 1 digit."""
    if frac is None:
        return "--"
    v = 100.0 * frac
    if v == 0:
        return "0"
    return f"{v:.1f}" if v >= 0.1 else f"${texsci(float(f'{v:.1g}'))}$"


def growth_exponent(values):
    """Least-squares slope of log(value) against log(layer index).

    0.5 is the growth of independent zero-mean errors, 1 of a bias that
    points the same way in every layer. None with fewer than 4 layers or
    non-positive values.
    """
    v = np.asarray(values, np.float64)
    if v.size < 4 or not np.all(np.isfinite(v)) or np.any(v <= 0):
        return None
    x = np.log(np.arange(1, v.size + 1))
    return float(np.polyfit(x, np.log(v), 1)[0])


def range_tables(d):
    """Return (domain rows, stats rows, macros) from range_study results."""
    macros = {}
    stats = d.get("stats", {})
    stat_rows = []
    spans = []
    for m, s in stats.items():
        q = s["norm_input"]["quantiles"]
        spans.append(math.log10(q["max"] / q["min"]))
        a = s.get("act_input") or {}
        aq = a.get("quantiles", {})
        fd = s.get("fss_domain") or {}
        stat_rows.append(
            f"{MODEL_LABELS.get(m, m)} & ${texsci(q['min'])}$ & "
            f"${texsci(q['p50'])}$ & ${texsci(q['max'])}$ & "
            + (
                f"${texsci(aq['p99.9'])}$ & ${texsci(aq['max'])}$"
                if aq
                else "-- & --"
            )
            + f" & {_pct(fd.get('act_frac_ge_2p9'))}"
            + f" & {_pct(fd.get('norm_frac_ge_2p16'))}"
            + f" & {_pct(fd.get('norm_frac_ge_2p16_prescaled'))}"
            + r" \\"
        )
        k = _key(m)
        if fd:
            macros[f"RangeAct{k}OverPct"] = _pct(fd.get("act_frac_ge_2p9"))
            macros[f"RangeNorm{k}OverPct"] = _pct(fd.get("norm_frac_ge_2p16"))
            macros[f"RangeNorm{k}OverPrescaledPct"] = _pct(
                fd.get("norm_frac_ge_2p16_prescaled")
            )
        macros[f"RangeNorm{k}Min"] = texsci(q["min"])
        macros[f"RangeNorm{k}Max"] = texsci(q["max"])
        if aq:
            macros[f"RangeAct{k}Max"] = texsci(aq["max"])
    if spans:
        macros["RangeNormOrders"] = f"{max(spans):.0f}"
    dom_rows = []
    for v, r in d.get("sweep", {}).items():
        cells = []
        for fn, _ in RANGE_FUNCTIONS:
            f = r.get("functions", {}).get(fn, {})
            iv = (
                accurate_interval(f["x"], f["rel_err"])
                if "rel_err" in f
                else None
            )
            cells.append(_interval_tex(iv))
            if fn == "inv_sqrt" and iv is not None and stats:
                cov = min(coverage(s["norm_input"], iv) for s in stats.values())
                macros[f"RangeCover{_key(v)}"] = f"{100 * cov:.1f}"
                cells.append(f"{100 * cov:.1f}")
            elif fn == "inv_sqrt":
                cells.append("--")
        sm = r.get("softmax", {})
        long = max(
            (int(k.split("_")[1]) for k in sm if k.startswith("peaked_")),
            default=None,
        )
        for kind in ("peaked", "flat"):
            e = sm.get(f"{kind}_{long}", {})
            cells.append(
                f"${texsci(e['prob_max_err_xL'])}$"
                if "prob_max_err_xL" in e
                else "--"
            )
        if long:
            macros["RangeSoftmaxL"] = str(long)
        label = PRESET_LABELS.get(v, v)
        dom_rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    return dom_rows, stat_rows, macros


def llm_tables(d):
    """Return (rows, macros) from llm_fidelity results."""
    rows, macros = [], {}
    for m, e in d.items():
        if m.startswith("_") or not isinstance(e, dict):
            continue
        for v, r in e.get("variants", {}).items():
            k = f"Llm{_key(m)}{_key(v)}"
            if "error" in r:
                rows.append(
                    f"{MODEL_LABELS.get(m, m)} & {PRESET_LABELS.get(v, v)} & "
                    r"\multicolumn{6}{c}{failed} \\"
                )
                continue
            agree = 100 * r["top1_agree"]
            last = r["layers"][-1]["nmae"]
            slope = growth_exponent([x["nmae"] for x in r["layers"]])
            share = r["layers"][-1].get("bias_share")
            slope_s = "--" if slope is None else f"{slope:.2f}"
            share_s = "--" if share is None else f"{100 * share:.0f}"
            rows.append(
                f"{MODEL_LABELS.get(m, m)} & {PRESET_LABELS.get(v, v)} & "
                f"{agree:.1f} & ${texsci(r['kl_mean'])}$ & "
                f"{r['ppl_mpc']:.2f} / {r['ppl_plain']:.2f} & "
                f"${texsci(last)}$ & {slope_s} & {share_s} \\\\"
            )
            if slope is not None:
                macros[f"{k}Growth"] = slope_s
            if share is not None:
                macros[f"{k}BiasShare"] = share_s
            macros[f"{k}Agree"] = f"{agree:.1f}"
            macros[f"{k}Kl"] = texsci(r["kl_mean"])
            macros[f"{k}Ppl"] = f"{r['ppl_mpc']:.2f}"
            macros[f"Llm{_key(m)}PplPlain"] = f"{r['ppl_plain']:.2f}"
            macros[f"{k}LastNmae"] = texsci(last)
        macros[f"Llm{_key(m)}Layers"] = str(e.get("n_layers", "?"))
        macros[f"Llm{_key(m)}Windows"] = str(e.get("n_seq", "?"))
    return rows, macros


def layer_curves(d):
    """Return {model: {variant: [nmae per layer]}} from llm_fidelity."""
    out = {}
    for m, e in d.items():
        if m.startswith("_") or not isinstance(e, dict):
            continue
        for v, r in e.get("variants", {}).items():
            if "layers" in r:
                out.setdefault(m, {})[v] = [x["nmae"] for x in r["layers"]]
    return out


BASELINE_SYSTEMS = (
    ("shaft_tfp_acc", "SHAFT artifact (official)"),
    ("shaft", r"SHAFT in PriX (\texttt{shaft})"),
    ("puma_puma_sim", "PUMA artifact (official, 3PC)"),
    ("puma", r"PUMA in PriX (\texttt{puma})"),
    ("fss", r"PriX FSS (\texttt{fss})"),
)


def baseline_rows(prix_glue, official):
    """Rows comparing official artifacts with PriX on identical subsets.

    `prix_glue`: merged benchmark_glue results; `official`: list of
    baseline result files (baselines/ schema). Rows keyed by GLUE run tag.
    """
    runs = {}
    for doc in [prix_glue, *official]:
        for tag, run in (doc or {}).get("runs", {}).items():
            runs.setdefault(tag, {}).update(run.get("variants", {}))
    rows, macros = [], {}
    for tag in sorted(runs):
        task = tag.split("_")[2].upper()
        for key, label in BASELINE_SYSTEMS:
            r = runs[tag].get(key)
            if not r:
                continue
            fin = r.get("finite_frac", 1.0)
            rows.append(
                f"{task} & {label} & {r['n_samples']} & "
                f"{100 * r['task_acc']:.1f} & {100 * r['agreement']:.1f} & "
                f"${texsci(r.get('logit_mae'))}$ & {100 * fin:.0f} \\\\"
            )
            macros[f"Base{_key(task)}{_key(key)}Agree"] = (
                f"{100 * r['agreement']:.1f}"
            )
    return rows, macros


def audit_macros(fusefss, shaft):
    """Return macros for the two artifact audits (trials per config)."""
    m = {}
    if fusefss:
        leaking = [r for r in fusefss["results"] if r.get("dcf_path")]
        m["AuditFusefssTrials"] = f"{fusefss['trials']:,}"
        m["AuditFusefssConfigs"] = str(len(leaking))
        m["AuditFusefssAllRecovered"] = (
            "every"
            if all(r["r_recovered"] == r["dcf_path"] for r in leaking)
            else "not every"
        )
        m["AuditFusefssMinBits"] = str(min(r["in_bits"] for r in leaking))
    if shaft:
        fns = shaft["functions"]
        m["AuditShaftTrials"] = f"{shaft['n_per_function']:,}"
        m["AuditShaftFunctions"] = str(len(fns))
        m["AuditShaftAllRecovered"] = (
            "every"
            if all(f["tfp_exact_recovered"] == f["n"] for f in fns.values())
            else "not every"
        )
    return m


def trunc_failure_macros(d):
    """Total secure-truncation calls and wrap failures on real checkpoints.

    Sums the `trunc_egk` site over every model, layer count and preset of
    trunc_failure_study's real-checkpoint runs (stress runs excluded).
    """
    n = k = 0
    for layers in (d or {}).get("models", {}).values():
        for presets in layers.values():
            for r in presets.values():
                s = r.get("sites", {}).get("trunc_egk")
                if s:
                    n += int(s["n"])
                    k += int(s["failures"])
    if not n:
        return {}
    e = int(math.floor(math.log10(n)))
    return {
        "TruncCalls": f"{n / 10**e:.2f}\\times10^{{{e}}}",
        "TruncFailures": f"{k:,}",
    }

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""LaTeX table bodies for the merged GLUE results.

Consumes `merge_glue_shards.py` output.

  render(results, variants=None, label_map=None)
      -> str
      one row per (task, preset): n, accuracy [Wilson 95% CI], agreement [CI],
      exact McNemar p, final-layer hidden-state NMAE (layer_nmae_all[-1], else
      the first-batch layer_nmae[-1]); plus a plaintext fp32 row per task.
  layer_drift(results, variants=None)
      -> {tag: {variant: {layer_nmae_all, layer_bias_all, layer_cls_mae, ...}}}
      per-layer drift series for a figure (e.g. plot_paper.fig_layer_drift).
  render_layer_drift(results, layers=None, ...) -> str
      LaTeX table body: NMAE (and signed bias) per preset at selected layers.

Both renderers call provenance.assert_consistent over the per-variant `_env`s:
one code version per table, one cfg hash per preset, and a cryptographic PRG.
`results` is a path to the merged JSON or the
loaded dict. make_tables.py imports this module.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import provenance  # noqa: E402

TASK_LABELS = {
    "bert_tiny_sst2": "SST-2 (tiny)",
    "bert_base_sst2": "SST-2",
    "bert_base_mrpc": "MRPC",
    "bert_base_rte": "RTE",
    "bert_base_mnli": "MNLI-m",
    "vit_b16": "ViT-B/16",
}
VARIANT_LABELS = {
    "spline": "SplineX",
    "table": "SplineX (LUT-only)",
    "fusefss": "FuseFSS",
    "wave": "Wave",
    "grotto": "Grotto",
    "sigma": "SIGMA",
    "step": "PriX Step",
    "curl": "Curl",
    "shaft": "SHAFT",
    "poly": "Poly",
    "crypten": "CrypTen",
    "sigma_paper": "SIGMA (paper)",
    "puma": "PUMA (paper)",
    "sigma_mid": "SIGMA (midpoint tables)",
    "sigma_prob": "SIGMA (TruncPr)",
    "sigma_big": "SIGMA (8x tables)",
    "spline_prob": "SplineX (TruncPr)",
    "spline_narrow": "SplineX (gates to 2^7)",
    "spline_deg2": "SplineX (degree-2 gates)",
    "spline_grotto": "SplineX (Grotto selection)",
    "wave_prob": "Wave (TruncPr)",
    "fusefss_prob": "FuseFSS (TruncPr)",
    "grotto_prob": "Grotto (TruncPr)",
}

# GLUE accuracy numbers reported in original published papers for
# BERT-base / RoBERTa-base:
# SHAFT (NDSS'25 Table 3), Curl (USENIX Security'24 Table 3),
# SIGMA (PETS'24), PUMA (USENIX Security'23).
PAPER_REPORTED_GLUE = {
    # (task, preset): (paper_task_acc, max_tolerated_plaintext_drop)
    ("bert_base_sst2", "shaft"): (92.4, 1.0),
    ("bert_base_sst2", "curl"): (92.3, 1.0),
    ("bert_base_sst2", "sigma"): (92.5, 1.0),
    ("bert_base_sst2", "sigma_paper"): (92.5, 1.0),
    ("bert_base_sst2", "poly"): (92.3, 1.0),
    ("bert_base_sst2", "puma"): (92.3, 1.0),
    ("bert_base_mrpc", "shaft"): (88.0, 2.0),
    ("bert_base_mrpc", "curl"): (87.5, 2.0),
    ("bert_base_mrpc", "sigma"): (87.8, 2.0),
    ("bert_base_mrpc", "poly"): (87.0, 2.0),
    ("bert_base_mnli", "shaft"): (84.3, 1.5),
    ("bert_base_mnli", "curl"): (84.1, 1.5),
}


def compare_with_paper_glue(results):
    """Compare measured GLUE accuracy and drop against paper numbers."""
    doc = _load(results)
    comparisons = {}
    for _tag, run in doc.get("runs", {}).items():
        model = run.get("model", "")
        for v, data in run.get("variants", {}).items():
            base_v = v.split("#")[0]
            ref = PAPER_REPORTED_GLUE.get((model, base_v))
            if ref is not None:
                paper_acc, max_drop = ref
                task_acc = data.get("task_acc")
                pt_acc = data.get("plaintext_acc")
                drop = (
                    (pt_acc - task_acc)
                    if (pt_acc is not None and task_acc is not None)
                    else None
                )
                comparisons[f"{model}:{base_v}"] = {
                    "model": model,
                    "variant": base_v,
                    "measured_acc": task_acc,
                    "paper_acc": paper_acc,
                    "measured_drop": drop,
                    "max_tolerated_drop": max_drop,
                    "meets_paper_target": bool(
                        drop is not None and drop <= max_drop
                    ),
                }
    return comparisons


def _load(results):
    if isinstance(results, (str, os.PathLike)):
        with open(results) as f:
            return json.load(f)
    return results


def _envs(doc, variants=None):
    for tag, e in doc.get("runs", {}).items():
        for v, r in e.get("variants", {}).items():
            if variants and v.split("#")[0] not in variants:
                continue
            if "error" in r:
                continue
            yield tag, v, r


def check_provenance(doc, table, variants=None):
    """Assert provenance consistency across presets in a GLUE result doc."""
    entries = [
        (v.split("#")[0], r.get("_env") or {})
        for _, v, r in _envs(doc, variants)
    ]
    return provenance.assert_consistent(entries, table)


def _pct(x):
    return (
        "--"
        if x is None or (isinstance(x, float) and math.isnan(x))
        else f"{100 * x:.1f}"
    )


def _ci(ci):
    if not ci or any(
        c is None or (isinstance(c, float) and math.isnan(c)) for c in ci
    ):
        return ""
    return f" {{\\scriptsize[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]}}"


def _p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def _sci(x):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "--"
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    return f"${x / 10**e:.1f}\\times10^{{{e}}}$"


def final_nmae(r):
    """Return the final-layer normalized MAE from a variant result dict."""
    for k in ("layer_nmae_all", "layer_nmae"):
        if r.get(k):
            return r[k][-1]
    return None


def render(
    results,
    variants=None,
    label_map=None,
    task_labels=None,
):
    r"""Render LaTeX table body (rows end with \\; no tabular environment)."""
    doc = _load(results)
    check_provenance(doc, "glue", variants=variants)
    vl = {**VARIANT_LABELS, **(label_map or {})}
    tl = {**TASK_LABELS, **(task_labels or {})}
    lines = []
    for tag in sorted(
        doc.get("runs", {}),
        key=lambda t: (
            list(TASK_LABELS).index(doc["runs"][t]["model"])
            if doc["runs"][t]["model"] in TASK_LABELS
            else 99,
            t,
        ),
    ):
        e = doc["runs"][tag]
        task = tl.get(e["model"], e["model"])
        n = e.get("n_samples")
        sub = (
            "" if e.get("sample_tag") == "full" else f" ({e.get('sample_tag')})"
        )
        pt = e.get("plaintext") or {}
        if e.get("kind") != "vit":
            lines.append(
                f"{task}{sub} & FP32 plaintext & {n} & "
                f"{_pct(pt.get('acc'))}{_ci(pt.get('acc_ci95'))} & "
                f"100.0 & -- & -- \\\\"
            )
        order = [
            v for v in (variants or list(e["variants"])) if v in e["variants"]
        ]
        for v in order:
            r = e["variants"][v]
            if "error" in r:
                lines.append(
                    f"{task}{sub} & {vl.get(v, v)} & {n} & "
                    f"\\multicolumn{{4}}{{c}}{{error}} \\\\"
                )
                continue
            acc = r.get("task_acc")
            acc_ci = _ci(r.get("task_acc_ci95")) if acc is not None else ""
            agr_ci = _ci(r.get("agreement_ci95"))
            lines.append(
                f"{task}{sub} & {vl.get(v.split('#')[0], v)} & "
                f"{r.get('n_samples', n)} & "
                f"{_pct(acc)}{acc_ci} & "
                f"{_pct(r.get('agreement'))}{agr_ci} & "
                f"{_p(r.get('mcnemar_p'))} & "
                f"{_sci(final_nmae(r))} \\\\"
            )
        lines.append("\\midrule")
    if lines and lines[-1] == "\\midrule":
        lines.pop()
    return "\n".join(lines) + "\n"


def layer_drift(results, variants=None, check=False):
    """Extract per-layer drift series by tag and variant."""
    doc = _load(results)
    if check:
        check_provenance(doc, "glue_layer_drift", variants=variants)
    out = {}
    for tag, v, r in _envs(doc, variants):
        if not r.get("layer_nmae_all"):
            continue
        out.setdefault(tag, {})[v] = {
            k: r.get(k)
            for k in (
                "layer_nmae_all",
                "layer_bias_all",
                "layer_mae_all",
                "layer_cls_mae",
                "layer_cls_nmae",
                "layer_nonfinite_frac",
            )
        }
    return out


def render_layer_drift(
    results,
    layers=None,
    variants=None,
    label_map=None,
    show_bias=True,
):
    """Render LaTeX body of per-layer NMAE and bias per (task, preset)."""
    doc = _load(results)
    check_provenance(doc, "glue_layer_drift", variants=variants)
    vl = {**VARIANT_LABELS, **(label_map or {})}
    drift = layer_drift(doc, variants)
    lines = []
    for tag in sorted(drift):
        e = doc["runs"][tag]
        task = TASK_LABELS.get(e["model"], e["model"])
        for v, d in drift[tag].items():
            nm = d["layer_nmae_all"]
            ls = layers or sorted({1, max(1, len(nm) // 2), len(nm)})
            cells = []
            for li in ls:
                c = _sci(nm[li - 1])
                if show_bias and d.get("layer_bias_all"):
                    c += f" ({_sci(d['layer_bias_all'][li - 1])})"
                cells.append(c)
            lines.append(
                f"{task} & {vl.get(v.split('#')[0], v)} & "
                + " & ".join(cells)
                + " \\\\"
            )
    return "\n".join(lines) + "\n"


TASK_MACRO_KEYS = {
    "bert_tiny_sst2": "TinySsttwo",
    "bert_base_sst2": "Ssttwo",
    "bert_base_mrpc": "Mrpc",
    "bert_base_rte": "Rte",
    "bert_base_mnli": "Mnli",
    "vit_b16": "Vit",
}


def _macro_word(s: str) -> str:
    words = "Zero One Two Three Four Five Six Seven Eight Nine".split()
    s_alpha = "".join(words[int(c)] if c.isdigit() else c for c in str(s))
    return "".join(
        p.capitalize() for p in s_alpha.replace("-", "_").split("_") if p
    )


def macros(results) -> dict:
    """Return letters-only LaTeX macro dict for merged `glue_full` results."""
    doc = _load(results)
    out = {}
    total_n = 0
    for _tag, e in sorted(doc.get("runs", {}).items()):
        t_key = TASK_MACRO_KEYS.get(
            e.get("model", ""), _macro_word(e.get("model", ""))
        )
        total_n += int(e.get("n_samples") or 0)
        pt = e.get("plaintext") or {}
        if pt.get("acc") is not None:
            out[f"Glue{t_key}PlainAcc"] = _pct(pt["acc"])
        for v, r in (e.get("variants") or {}).items():
            if not isinstance(r, dict) or "error" in r:
                continue
            v_key = _macro_word(v.split("#")[0])
            prefix = f"Glue{t_key}{v_key}"
            if r.get("task_acc") is not None:
                out[f"{prefix}Acc"] = _pct(r["task_acc"])
            if r.get("agreement") is not None:
                out[f"{prefix}Agree"] = _pct(r["agreement"])
    if total_n > 0:
        out["GlueFullTotalSamples"] = f"{total_n:,}"
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--drift", action="store_true")
    a = ap.parse_args()
    print(render(a.results))
    if a.drift:
        print(render_layer_drift(a.results))

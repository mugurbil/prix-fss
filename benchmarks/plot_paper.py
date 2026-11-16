#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Render the paper's vector PDF figures from benchmarks/results/*.json.

Every figure is drawn only from results files; a figure whose inputs are
missing is skipped (and removed, so no stale figure survives), and the paper
shows a placeholder for it.

Figures produced (paper/figures/):
- fig_sys_tradeoff.pdf: block error vs rounds on BERT-base across published
  presets, marker area = key size (benchmark_fss_modes)
- fig3_crypten_speedup.pdf: PriX vs PyTorch Curl per-block speedup
  (benchmark_prix_vs_crypten)
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIGS, exist_ok=True)

# Visual styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.color": "#e0e0e0",
        "grid.linewidth": 0.6,
    }
)

# Categorical hues in fixed order (validated reference palette), one per
# preset; markers and line styles give a second, print-safe encoding.
PRESETS = [
    ("fusefss", "FuseFSS", "#eb6834", "s", "--"),
    ("sigma", "SIGMA", "#1baf7a", "^", "-."),
    ("wave", "Wave", "#eda100", "v", ":"),
    ("curl", "Curl", "#e87ba4", "D", "--"),
    ("shaft", "SHAFT", "#008300", "P", "-."),
    ("poly", "Poly", "#6250d6", "X", ":"),
    ("crypten", "CrypTen", "#e34948", "*", "--"),
]
PALETTE = {k: c for k, _, c, _, _ in PRESETS}
PALETTE["baseline"] = "#444444"
INK = "#333333"
MUTED = "#888888"


def load_json(filename):
    """Load a benchmark result JSON file from `RESULTS`, or return None."""
    p = os.path.join(RESULTS, filename)
    if not os.path.exists(p):
        import make_tables

        p = make_tables.resolve(filename)
    if not p or not os.path.exists(p):
        print(
            f"Warning: {os.path.join(RESULTS, filename)} not found",
            file=sys.stderr,
        )
        return None
    with open(p) as f:
        return json.load(f)


def _load_cpu_crypten():
    """Load CPU Curl/CrypTen benchmark results (prefer Xeon, fallback EPYC)."""
    modes = ("curl",)
    for fname, label in (
        ("cpu_intel_xeon.json", "CPU (Intel Xeon @ 2.20 GHz)"),
        ("cpu_amd_epyc_7b12.json", "CPU (AMD EPYC)"),
    ):
        d = load_json(fname)
        if d is not None:
            px_d = d.get("prix_online") or d.get("prix", {})
            if all(m in d.get("crypten", {}) and m in px_d for m in modes):
                return d, label
    return None, "CPU"


def plot_fig3_crypten_speedup():
    """Fig 3: Grouped speedup bars per Transformer block x mode."""
    cpu, cpu_label = _load_cpu_crypten()
    t4 = load_json("gpu_tesla_t4.json")
    a100 = load_json("gpu_nvidia_a100-sxm4-40gb.json")

    models = [
        ("BertTiny (2-Block, seq=16)", "BERT-tiny"),
        ("BertBase (1-Block, seq=16)", "BERT-base"),
        ("GPT2 (1-Block, seq=16)", "GPT-2"),
        ("Llama (1-Block, d=768, seq=16)", "Llama-768"),
        ("ModernBert (1-Block, seq=16)", "ModernBERT"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True, dpi=300)
    datasets = [(cpu, cpu_label), (t4, "T4 GPU"), (a100, "A100 GPU")]
    modes = [("curl", "Curl (PriX online vs. PyTorch)")]
    mode_colors = [PALETTE["curl"]]

    for ax_idx, (d, title) in enumerate(datasets):
        ax = axes[ax_idx]
        x = np.arange(len(models))
        w = 0.45
        all_speedups = []

        px_d = d.get("prix_online") or d.get("prix", {})
        for m_idx, (m, label) in enumerate(modes):
            sp = []
            for b_key, _ in models:
                c_val = d["crypten"][m]["llm"][b_key]
                p_val = px_d[m]["llm"][b_key]
                c_s = c_val["total_s"] if isinstance(c_val, dict) else c_val
                p_s = p_val["total_s"] if isinstance(p_val, dict) else p_val
                ratio = c_s / p_s
                sp.append(ratio)
                all_speedups.append(ratio)
            offset = (m_idx - 0.5 * (len(modes) - 1)) * w
            ax.bar(
                x + offset,
                sp,
                width=w,
                label=label if ax_idx == 0 else "",
                color=mode_colors[m_idx],
                edgecolor="#333333",
                linewidth=0.5,
            )

        geomean = float(np.exp(np.mean(np.log(all_speedups))))
        ax.axhline(
            geomean,
            color="#d62728",
            linestyle="--",
            linewidth=1.2,
            label="Geomean" if ax_idx == 0 else "",
        )
        ax.axhline(1.0, color="#888888", linestyle=":", linewidth=0.8)

        ax.set_title(
            f"{title} ({geomean:.1f}x geomean)", fontweight="bold", pad=8
        )
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in models], fontsize=8)
        ax.grid(axis="y", linestyle=":", alpha=0.7)
        if ax_idx == 0:
            ax.set_ylabel("Speedup over PyTorch Curl (x)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e0e0e0",
        fontsize=8.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(os.path.join(FIGS, "fig3_crypten_speedup.pdf"))
    plt.close(fig)
    print("Generated paper/figures/fig3_crypten_speedup.pdf")


def _save(fig, name):
    path = os.path.join(FIGS, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"Generated paper/figures/{name}")


def _style(ax):
    ax.grid(True, which="major", linestyle=":", alpha=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _plot_tradeoff_presets(presets, filename):
    """Block MAE vs rounds on BERT-base; marker area proportional to key."""
    d = load_json("fss_modes_cpu.json")
    if not d:
        return False
    pts = []
    for k, lab, col, mk, _ in presets:
        m = d.get(k, {}).get("models", {}).get("bert_base")
        rds = (
            m.get("block_rounds")
            or m.get("total_rounds")
            or m.get("total_rounds_extrapolated")
            if m
            else None
        )
        if m and m.get("mae") and rds:
            pts.append((k, lab, col, mk, m, rds))
    if not pts:
        return False
    keys = np.asarray(
        [
            p[4].get("key_bytes_1p_l128")
            or p[4].get("total_key_gb_1p_l128")
            or p[4].get("total_key_gb_1p_l128_extrapolated", 1.0)
            for p in pts
        ],
        dtype=float,
    )
    area = 30 + 300 * keys / keys.max()
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=300)
    for (_, lab, col, mk, m, rds), a in zip(pts, area, strict=True):
        ax.scatter(
            rds,
            m["mae"],
            s=a,
            color=col,
            marker=mk,
            edgecolor="white",
            linewidth=1.0,
            label=lab,
            zorder=3,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Rounds per block")
    ax.set_ylabel("Block MAE")
    ax.legend(fontsize=6.5, frameon=False, ncol=2, markerscale=0.5)
    _style(ax)
    fig.tight_layout()
    _save(fig, filename)
    return True


def plot_fig_sys_tradeoff():
    """Block MAE vs rounds on BERT-base across published presets."""
    return _plot_tradeoff_presets(PRESETS, "fig_sys_tradeoff.pdf")


FIGURES = {
    "fig_sys_tradeoff.pdf": plot_fig_sys_tradeoff,
    "fig3_crypten_speedup.pdf": lambda: _guarded(plot_fig3_crypten_speedup),
}


def _guarded(fn):
    """Run an older figure function; False if its inputs are missing."""
    try:
        fn()
        return True
    except (TypeError, KeyError, AttributeError, ValueError) as e:
        print(f"skip {fn.__name__}: {type(e).__name__}: {e}", file=sys.stderr)
        plt.close("all")
        return False


def main():
    """Render every figure; remove figures whose inputs are missing."""
    for path in sorted(glob.glob(os.path.join(FIGS, "*.pdf"))):
        if os.path.basename(path) not in FIGURES:
            os.remove(path)
    for name, fn in FIGURES.items():
        if not fn():
            path = os.path.join(FIGS, name)
            if os.path.exists(path):
                os.remove(path)
            print(f"skipped {name} (no current results)")


if __name__ == "__main__":
    main()

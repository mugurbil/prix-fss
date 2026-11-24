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
- fig_range.pdf: norm-input distributions of real checkpoints against each
  preset's accurate inv_sqrt domain (range_study)
- fig_sweep.pdf: error vs input magnitude for inv_sqrt and GeLU per preset
  (range_study)
- fig_depth.pdf: per-layer hidden-state error of whole decoder LMs
  (llm_fidelity)
- fig_tradeoff.pdf: block error vs rounds on BERT-base, marker area = key
  size (benchmark_fss_modes)
- fig3_crypten_speedup.pdf: PriX vs CrypTen per-block speedup (appendix)
- fig6_real_weights.pdf: real-checkpoint layer error heatmap (real_weights)
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import LogNorm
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
    ("spline", "PriX spline", "#2a78d6", "o", "-"),
    ("fusefss", "FuseFSS", "#eb6834", "s", "--"),
    ("sigma", "SIGMA", "#1baf7a", "^", "-."),
    ("wave", "Wave", "#eda100", "v", ":"),
    ("grotto", "Grotto", "#8c564b", "h", "-."),
    ("curl", "Curl", "#e87ba4", "D", "--"),
    ("shaft", "SHAFT", "#008300", "P", "-."),
    ("poly", "Poly", "#6250d6", "X", ":"),
    ("crypten", "CrypTen", "#e34948", "*", "--"),
]
# Controls drawn in the depth figure only, in their base preset's colour.
DEPTH_CONTROLS = [
    ("sigma_mid", "SIGMA, midpoint tables", "#1baf7a", "^", ":"),
    ("sigma_big", r"SIGMA, $8\times$ tables", "#1baf7a", "^", "--"),
    ("spline_prob", r"PriX spline, $\mathsf{TruncPr}$", "#2a78d6", "o", ":"),
]
PALETTE = {k: c for k, _, c, _, _ in PRESETS}
PALETTE["baseline"] = "#444444"
INK = "#333333"
MUTED = "#888888"


def load_json(filename):
    """Load a benchmark result JSON file from `RESULTS`, or return None."""
    import make_tables

    p = os.path.join(RESULTS, filename)
    if not os.path.exists(p):
        p = make_tables.resolve(filename)
    if not p or not os.path.exists(p):
        print(
            f"Warning: {os.path.join(RESULTS, filename)} not found",
            file=sys.stderr,
        )
        return None
    with open(p) as f:
        return make_tables._alias_extrapolated(json.load(f))


def _load_cpu_crypten():
    """Load the newest CPU Curl/CrypTen benchmark results and CPU label."""
    import make_tables

    modes = ("curl", "shaft", "poly", "crypten")
    paths = glob.glob(os.path.join(RESULTS, "cpu_*.json"))
    default_cpu = os.path.join(RESULTS, "cpu.json")
    if os.path.exists(default_cpu):
        paths.append(default_cpu)
    for path in sorted(paths, key=make_tables._cand_rank, reverse=True):
        d = load_json(os.path.basename(path))
        if d is None:
            continue
        px_d = d.get("prix_online") or d.get("prix", {})
        if not all(m in d.get("crypten", {}) and m in px_d for m in modes):
            continue
        env = d.get("metadata") or d.get("_env") or {}
        raw = str(env.get("cpu_model") or env.get("cpu") or "").strip()
        raw = raw.replace("(R)", "").replace("(TM)", "")
        raw = " ".join(raw.replace(" CPU ", " ").split())
        return d, f"CPU ({raw})" if raw else "CPU"
    return None, "CPU"


def _load_gpu_crypten():
    """Load the newest GPU Curl/CrypTen results and a label naming the GPU."""
    import make_tables

    modes = ("curl", "shaft", "poly", "crypten")
    paths = sorted(
        glob.glob(os.path.join(RESULTS, "gpu_*.json")),
        key=make_tables._cand_rank,
        reverse=True,
    )
    for path in paths:
        d = load_json(os.path.basename(path))
        if d is None:
            continue
        px_d = d.get("prix_online") or d.get("prix", {})
        if not all(m in d.get("crypten", {}) and m in px_d for m in modes):
            continue
        env = d.get("metadata") or d.get("_env") or {}
        name = str(env.get("gpu_model") or "").strip()
        for prefix in ("NVIDIA ", "Tesla "):
            name = name.removeprefix(prefix)
        return d, f"{name or 'GPU'} GPU"
    return None, "GPU"


def plot_fig3_crypten_speedup():
    """Fig 3: Grouped speedup bars per Transformer block x mode."""
    cpu, cpu_label = _load_cpu_crypten()
    gpu, gpu_label = _load_gpu_crypten()

    models = [
        ("BertTiny (2-Block, seq=16)", "BERT-tiny"),
        ("BertBase (1-Block, seq=16)", "BERT-base"),
        ("GPT2 (1-Block, seq=16)", "GPT-2"),
        ("Llama (1-Block, d=768, seq=16)", "Llama-768"),
        ("ModernBert (1-Block, seq=16)", "ModernBERT"),
    ]

    datasets = [
        (d, label)
        for d, label in ((cpu, cpu_label), (gpu, gpu_label))
        if d is not None
    ]
    if not datasets:
        return
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(4.0 * len(datasets) + 0.5, 3.4),
        sharey=True,
        dpi=300,
        squeeze=False,
    )
    axes = axes[0]
    modes = [
        ("curl", "Curl"),
        ("shaft", "SHAFT"),
        ("poly", "Poly*"),
        ("crypten", "CrypTen"),
    ]
    mode_colors = [PALETTE[m] for m, _ in modes]

    for ax_idx, (d, title) in enumerate(datasets):
        ax = axes[ax_idx]
        x = np.arange(len(models))
        w = 0.20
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
            ax.set_ylabel("Speedup over PyTorch CrypTen (x)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e0e0e0",
        fontsize=8.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(os.path.join(FIGS, "fig3_crypten_speedup.pdf"))
    plt.close(fig)
    print("Generated paper/figures/fig3_crypten_speedup.pdf")


def plot_fig6_real_weights():
    """Fig 6: Accuracy heatmap across Hugging Face checkpoints and presets."""
    rw = load_json("real_weights_cpu.json")

    models = [
        ("qwen3_06b", "Qwen3-0.6B"),
        ("smollm2_135m", "SmolLM2-135M"),
        ("gemma3_270m", "Gemma 3-270M"),
        ("gemma2_2b", "Gemma 2-2B"),
        ("vit_b16", "ViT-B/16"),
    ]

    presets = [
        ("spline", "PriX spline"),
        ("fusefss", "FuseFSS"),
        ("wave", "Wave"),
        ("grotto", "Grotto"),
        ("sigma", "SIGMA"),
        ("curl", "Curl"),
        ("shaft", "SHAFT"),
        ("poly", "Poly"),
        ("crypten", "CrypTen"),
    ]

    matrix_nmae = np.zeros((len(models), len(presets)))
    matrix_text = []

    for m_idx, (m_key, _m_name) in enumerate(models):
        row_text = []
        for p_idx, (p_key, _) in enumerate(presets):
            val = None
            if (
                rw
                and m_key in rw
                and "6" in rw[m_key]
                and "variants" in rw[m_key]["6"]
            ):
                entry = rw[m_key]["6"]["variants"].get(p_key)
                if entry:
                    val = entry.get("nmae")
                    if val is None:
                        val = entry.get("mae")

            if val is None:
                matrix_nmae[m_idx, p_idx] = np.nan
                row_text.append("--")
            else:
                matrix_nmae[m_idx, p_idx] = min(val, 100.0)
                if val < 0.1:
                    row_text.append(f"{val:.3f}")
                elif val < 1.0:
                    row_text.append(f"{val:.2f}")
                elif val < 100:
                    row_text.append(f"{val:.1f}")
                else:
                    row_text.append(f"{val:.0e}")
        matrix_text.append(row_text)

    # Custom colormap: 0.0 -> deep green, 0.05 -> yellow, 1.0+ -> red
    colors = [
        "#238443",
        "#78c679",
        "#d9f0a3",
        "#fed976",
        "#fd8d3c",
        "#e31a1c",
        "#800026",
    ]
    cmap = LinearSegmentedColormap.from_list("acc_cmap", colors)

    fig, ax = plt.subplots(figsize=(8.4, 3.3), dpi=300)
    # Clip for visual contrast: 1e-4 to 10
    display_matrix = np.clip(matrix_nmae, 1e-4, 10.0)
    im = ax.imshow(
        display_matrix,
        cmap=cmap,
        norm=LogNorm(vmin=1e-3, vmax=10.0),
        aspect="auto",
    )

    ax.set_xticks(np.arange(len(presets)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels([p[1] for p in presets], fontweight="bold")
    ax.set_yticklabels([m[1] for m in models], fontweight="bold")

    # Add text labels in cells
    for i in range(len(models)):
        for j in range(len(presets)):
            txt = matrix_text[i][j]
            val = matrix_nmae[i, j]
            color = "white" if (val < 0.005 or val > 5.0) else "black"
            fontweight = "bold" if val < 0.02 else "normal"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                color=color,
                fontsize=8,
                fontweight=fontweight,
            )

    ax.set_title(
        "Layer-6 Normalized Output Error across Checkpoints "
        "(NMAE = MAE / mean|y|; bold < 0.02)",
        fontweight="bold",
        fontsize=9.5,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.ax.axhline(0.05, color="#111111", linestyle="--", linewidth=1.1)
    cbar.set_ticks([1e-3, 1e-2, 5e-2, 1.0, 10.0])
    cbar.set_ticklabels(
        ["0.001 (0.1%)", "0.01 (1%)", "0.05 (5% fail)", "1.0 (100%)", "≥10"]
    )
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("NMAE (normalized error)", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig6_real_weights.pdf"))
    plt.close(fig)
    print("Generated paper/figures/fig6_real_weights.pdf")


def _save(fig, name):
    path = os.path.join(FIGS, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"Generated paper/figures/{name}")


def _style(ax):
    ax.grid(True, which="major", linestyle=":", alpha=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _domain(x, rel_err, tol=0.01):
    import tables_fidelity as tf

    return tf.accurate_interval(x, rel_err, tol)


def plot_fig_range():
    """Norm-input histograms per model vs each preset's inv_sqrt domain."""
    d = load_json("range_study_cpu.json")
    if not d or not d.get("stats") or not d.get("sweep"):
        return False
    import tables_fidelity as tf

    stats, sweep = d["stats"], d["sweep"]
    presets = [p for p in PRESETS if p[0] in sweep]
    fig, (ax, axd) = plt.subplots(
        2,
        1,
        figsize=(6.6, 3.9),
        dpi=300,
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 0.25 * len(presets) + 0.4]},
    )
    greys = ["#222222", "#555555", "#777777", "#999999", "#444444", "#666666"]
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1))]
    for i, (m, s) in enumerate(stats.items()):
        h = s["norm_input"]
        edges = np.asarray(h["log2_edges"], float)
        cnt = np.asarray(h["counts"], float)
        frac = cnt / max(cnt.sum(), 1)
        ax.step(
            edges[:-1],
            frac,
            where="post",
            color=greys[i % len(greys)],
            linestyle=styles[i % len(styles)],
            linewidth=1.4,
            label=tf.MODEL_LABELS.get(m, m),
        )
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-5)
    ax.set_ylabel("Fraction of norm rows")
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
    _style(ax)
    for j, (k, _lab, col, _, _) in enumerate(presets):
        f = sweep[k]["functions"].get("inv_sqrt", {})
        iv = _domain(f["x"], f["rel_err"]) if "rel_err" in f else None
        if iv:
            axd.barh(
                j,
                np.log2(iv[1]) - np.log2(iv[0]),
                left=np.log2(iv[0]),
                height=0.6,
                color=col,
            )
    axd.set_yticks(range(len(presets)))
    axd.set_yticklabels([p[1] for p in presets], fontsize=7)
    axd.invert_yaxis()
    axd.set_xlabel(r"Row variance / mean square of the norm input ($\log_2$)")
    axd.set_title(
        r"Inputs where each preset's $x^{-1/2}$ is within 1%", fontsize=8
    )
    for side in ("top", "right"):
        axd.spines[side].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig_range.pdf")
    return True


def plot_fig_sweep():
    """Relative error vs input magnitude: inv_sqrt and GeLU per preset."""
    d = load_json("range_study_cpu.json")
    if not d or not d.get("sweep"):
        return False
    sweep = d["sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=300, sharey=True)
    for ax, (fn, title) in zip(
        axes,
        (("inv_sqrt", r"$x^{-1/2}$"), ("gelu", "GeLU (both signs)")),
        strict=False,
    ):
        for k, lab, col, mk, ls in PRESETS:
            f = sweep.get(k, {}).get("functions", {}).get(fn, {})
            if "rel_err" not in f:
                continue
            x, e = np.abs(np.asarray(f["x"])), np.asarray(f["rel_err"])
            mags = np.unique(x)
            worst = np.array([e[x == m].max() for m in mags])
            ax.plot(
                np.log2(mags),
                np.clip(worst, 1e-7, 1e3),
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=3,
                markevery=8,
                linewidth=1.2,
                label=lab,
            )
        ax.set_yscale("log")
        ax.axhline(0.01, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"$\log_2 |x|$")
        _style(ax)
    axes[0].set_ylabel("Relative error (worst per magnitude)")
    axes[1].legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig_sweep.pdf")
    return True


def plot_fig_depth():
    """Per-layer NMAE of the hidden state for whole decoder LMs."""
    d = load_json("llm_fidelity_cpu.json")
    if not d:
        return False
    import tables_fidelity as tf

    curves = tf.layer_curves(d)
    if not curves:
        return False
    fig, axes = plt.subplots(
        1, len(curves), figsize=(3.5 * len(curves), 2.8), dpi=300, squeeze=False
    )
    for ax, (m, per) in zip(axes[0], curves.items(), strict=True):
        for k, lab, col, mk, ls in PRESETS + DEPTH_CONTROLS:
            if k not in per:
                continue
            y = np.clip(np.asarray(per[k], float), 1e-7, 1e3)
            ax.plot(
                np.arange(1, len(y) + 1),
                y,
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=3,
                linewidth=1.2,
                label=lab,
            )
        ax.set_yscale("log")
        ax.set_title(tf.MODEL_LABELS.get(m, m), fontsize=9)
        ax.set_xlabel("Layer")
        _style(ax)
    axes[0][0].set_ylabel("Hidden-state NMAE")
    axes[0][-1].legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    _save(fig, "fig_depth.pdf")
    return True


def _plot_tradeoff_presets(presets, filename):
    """Block MAE vs rounds on BERT-base; marker area proportional to key."""
    d = load_json("fss_modes_cpu.json")
    if not d:
        return False
    # Every coordinate is per block: rounds, MAE and key size of the same run.
    # A preset missing any of them is left out rather than drawn at a default.
    need = ("block_rounds", "mae", "key_bytes_1p_l128")
    pts = []
    for k, lab, col, mk, _ in presets:
        m = d.get(k, {}).get("models", {}).get("bert_base")
        if m and all(m.get(f) for f in need):
            pts.append((k, lab, col, mk, m))
        elif m:
            missing = [f for f in need if not m.get(f)]
            print(f"fig_tradeoff: skipping {k} (missing {missing})")
    if not pts:
        return False
    keys = np.asarray([p[4]["key_bytes_1p_l128"] for p in pts], dtype=float)
    area = 30 + 300 * keys / keys.max()
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=300)
    for (_, lab, col, mk, m), a in zip(pts, area, strict=True):
        ax.scatter(
            m["block_rounds"],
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


def plot_fig_tradeoff():
    """Block MAE vs rounds on BERT-base across all presets."""
    return _plot_tradeoff_presets(PRESETS, "fig_tradeoff.pdf")


def plot_fig_sys_tradeoff():
    """Block MAE vs rounds on BERT-base across existing published presets."""
    existing = [p for p in PRESETS if p[0] != "spline"]
    return _plot_tradeoff_presets(existing, "fig_sys_tradeoff.pdf")


FIGURES = {
    "fig_range.pdf": plot_fig_range,
    "fig_sweep.pdf": plot_fig_sweep,
    "fig_depth.pdf": plot_fig_depth,
    "fig_tradeoff.pdf": plot_fig_tradeoff,
    "fig_sys_tradeoff.pdf": plot_fig_sys_tradeoff,
    "fig3_crypten_speedup.pdf": lambda: _guarded(plot_fig3_crypten_speedup),
    "fig6_real_weights.pdf": lambda: (
        load_json("real_weights_cpu.json") is not None
        and _guarded(plot_fig6_real_weights)
    ),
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
    for name, fn in FIGURES.items():
        if not fn():
            path = os.path.join(FIGS, name)
            if os.path.exists(path):
                os.remove(path)
            print(f"skipped {name} (no current results)")


if __name__ == "__main__":
    main()

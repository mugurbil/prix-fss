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
- fig_step_range.pdf: PriX 9-protocol counterpart (without SplineX) of
  fig_range.pdf
- fig_sweep.pdf: error vs input magnitude for inv_sqrt and GeLU per preset
  (range_study)
- fig_depth.pdf: per-layer hidden-state error of whole decoder LMs
  (llm_fidelity)
- fig_tradeoff.pdf: block error vs rounds and online link latency on
  BERT-base (benchmark_fss_modes)
- fig_prix_tradeoff.pdf: 9-preset counterpart (without SplineX) for PriX
- fig_tradeoff_prob.pdf: block error vs rounds, key size, and online link
  latency under cutoff-revealing TruncPr (*_prob) on BERT-base
- fig_pareto.pdf: 10-preset (incl. SplineX) resolution sweeps on real
  checkpoints (BERT-base layer 6 vs Qwen3-0.6B layer 6)
- fig_trunc_prob.pdf: standard vs cutoff-revealing TruncPr (*_prob) dumbbell
  comparison (key size, rounds, online LAN/WAN latency) on BERT-base
- fig_prix_trunc_prob.pdf: 9-preset counterpart (without SplineX) for PriX
- fig3_crypten_speedup.pdf: PriX vs CrypTen per-block speedup (appendix)
- fig6_real_weights.pdf: real-checkpoint layer error heatmap (real_weights)
"""

import glob
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import LogNorm
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.transforms import ScaledTranslation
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
    ("spline", "SplineX", "#2a78d6", "o", "-"),
    ("fusefss", "FuseFSS", "#eb6834", "s", "--"),
    ("sigma", "SIGMA", "#1baf7a", "^", "-."),
    ("wave", "Wave", "#eda100", "v", ":"),
    ("grotto", "Grotto", "#8c564b", "h", "-."),
    # Dark gold: passes every palette check within the non-FSS panels
    # (spline, step, curl); elsewhere its marker and direct label carry it.
    ("step", "PriX Step", "#b8860b", "d", "-"),
    ("curl", "Curl", "#e87ba4", "D", "--"),
    ("shaft", "SHAFT", "#008300", "P", "-."),
    ("poly", "Poly", "#6250d6", "X", ":"),
    ("crypten", "CrypTen", "#e34948", "*", "--"),
]
PRESETS_NO_SPLINE = [p for p in PRESETS if p[0] != "spline"]
PROB_PRESETS = [
    (f"{k}_prob", lab, col, mk, ls) for k, lab, col, mk, ls in PRESETS
]
# Controls drawn in the depth figure only, in their base preset's colour.
DEPTH_CONTROLS = [
    ("sigma_mid", "SIGMA, midpoint tables", "#1baf7a", "^", ":"),
    ("sigma_big", r"SIGMA, $8\times$ tables", "#1baf7a", "^", "--"),
    ("spline_prob", r"SplineX, $\mathsf{TruncPr}$", "#2a78d6", "o", ":"),
]
# High-contrast styling for the zoomed bias/resolution control panel (Fig. 3c).
DEPTH_ABLATION_SPECS = [
    ("sigma", "SIGMA (left, 1x)", "#d95f02", "^", "-"),
    ("sigma_mid", "SIGMA (midpoint)", "#7570b3", "s", "--"),
    ("sigma_big", r"SIGMA ($8\times$ tables)", "#1b9e77", "D", "-."),
    ("spline_prob", r"SplineX ($\mathsf{TruncPr}$)", "#e69f00", "v", ":"),
    ("spline", "SplineX (ours)", "#2a78d6", "o", "-"),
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
    """Fig 3: Speedup bars per Transformer block + elementary operator dots."""
    cpu, cpu_label = _load_cpu_crypten()
    gpu, gpu_label = _load_gpu_crypten()

    models = [
        ("BertTiny (2-Block, seq=16)", "BERT-\ntiny"),
        ("BertBase (1-Block, seq=16)", "BERT-\nbase"),
        ("GPT2 (1-Block, seq=16)", "GPT-2"),
        ("Llama (1-Block, d=768, seq=16)", "Llama-\n768"),
        ("ModernBert (1-Block, seq=16)", "Modern-\nBERT"),
    ]
    ops = [
        ("Private MatMul (128x128)", "MatMul"),
        ("Private Mul (128x128)", "Mul"),
        ("Comparison / ReLU (32x64)", "Cmp/ReLU"),
        ("Exp (32x64)", "Exp"),
        ("Reciprocal (32x64)", "Recip"),
        ("InvSqrt (32x64)", "InvSqrt"),
        ("GeLU (32x64)", "GeLU"),
        ("SiLU (32x64)", "SiLU"),
        ("Softmax (4x32x32)", "Softmax"),
        ("LayerNorm (4x32x64)", "LayerNorm"),
    ]

    datasets = [
        (d, label)
        for d, label in ((cpu, cpu_label), (gpu, gpu_label))
        if d is not None
    ]
    if not datasets:
        return
    modes = [
        ("curl", "Curl"),
        ("shaft", "SHAFT†"),
        ("poly", "Poly*"),
        ("crypten", "CrypTen†"),
    ]
    mode_colors = [PALETTE[m] for m, _ in modes]
    mode_markers = {k: mk for k, _, _, mk, _ in PRESETS}

    def _has_micro(d):
        px_d = d.get("prix_online") or d.get("prix", {})
        return all(
            all(
                k in (d["crypten"].get(m, {}).get("micro") or {})
                and k in (px_d.get(m, {}).get("micro") or {})
                for k, _ in ops
            )
            for m, _ in modes
        )

    show_ops = len(datasets) == 1 and _has_micro(datasets[0][0])
    two_ds = len(datasets) > 1
    if show_ops:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(7.2, 2.75),
            dpi=300,
            gridspec_kw={"width_ratios": [1.15, 1.0]},
            squeeze=False,
        )
    else:
        fig, axes = plt.subplots(
            1,
            len(datasets),
            figsize=(7.0, 2.8) if two_ds else (4.8, 2.7),
            sharey=True,
            dpi=300,
            squeeze=False,
        )
    axes = axes[0]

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

        hdr = (
            f"(a) Transformer blocks ({geomean:.1f}x geomean)"
            if show_ops
            else f"{title} ({geomean:.1f}x geomean)"
        )
        ax.set_title(hdr, fontweight="bold", fontsize=8.8, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in models], fontsize=7.2)
        _style(ax)
        if ax_idx == 0:
            ax.set_ylabel("Speedup over PyTorch (x)", fontsize=8.5)

    if show_ops:
        ax_op = axes[1]
        d = datasets[0][0]
        px_d = d.get("prix_online") or d.get("prix", {})
        all_op_sp = []
        y_pos = np.arange(len(ops))
        per_op_vals = {i: [] for i in range(len(ops))}
        for m, _label in modes:
            for i, (op_key, _) in enumerate(ops):
                c_val = d["crypten"][m]["micro"][op_key]
                p_val = px_d[m]["micro"][op_key]
                c_s = c_val["total_s"] if isinstance(c_val, dict) else c_val
                p_s = p_val["total_s"] if isinstance(p_val, dict) else p_val
                ratio = float(c_s / p_s)
                per_op_vals[i].append((m, ratio))
                all_op_sp.append(ratio)

        for i in range(len(ops)):
            vals = [v for _, v in per_op_vals[i]]
            ax_op.plot(
                [min(vals), max(vals)],
                [i, i],
                color="#cccccc",
                linewidth=1.8,
                zorder=1,
            )
            for m, v in per_op_vals[i]:
                mk = mode_markers.get(m, "o")
                ax_op.scatter(
                    v,
                    i,
                    color=PALETTE[m],
                    marker=mk,
                    s=46 if mk == "*" else 30,
                    edgecolor="white",
                    linewidth=0.35 if mk == "*" else 0.55,
                    zorder=3,
                )

        op_gm = float(np.exp(np.mean(np.log(all_op_sp))))
        matched_sp = [
            v
            for i in range(len(ops))
            for m, v in per_op_vals[i]
            if m in ("curl", "poly")
        ]
        matched_gm = float(np.exp(np.mean(np.log(matched_sp))))
        ax_op.axvspan(0.32, 1.0, color="#f4e6e6", alpha=0.45, zorder=0)
        ax_op.axvline(1.0, color="#888888", linestyle=":", linewidth=0.9)
        ax_op.axvline(op_gm, color="#d62728", linestyle="--", linewidth=1.2)
        ax_op.text(
            0.565,
            0.15,
            "†TruncPr upgrade\n(2–2.4× rounds)",
            ha="center",
            va="center",
            fontsize=5.6,
            color="#7a3333",
            style="italic",
            zorder=4,
        )
        ax_op.set_xscale("log")
        ax_op.set_xlim(0.32, 9.0)
        ticks = [0.5, 1, 2, 4, 8]
        ax_op.set_xticks(ticks)
        ax_op.set_xticklabels([f"{t:g}x" for t in ticks], fontsize=7.6)
        ax_op.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax_op.set_yticks(y_pos)
        ax_op.set_yticklabels([lbl for _, lbl in ops], fontsize=7.6)
        ax_op.invert_yaxis()
        _style(ax_op)
        ax_op.grid(False, axis="y")
        ax_op.set_xlabel("Speedup over PyTorch (x, log)", fontsize=8.5)
        ax_op.set_title(
            f"(b) Elementary ops ({op_gm:.1f}x; {matched_gm:.1f}x matched)",
            fontweight="bold",
            fontsize=8.5,
            pad=6,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=False,
        fontsize=8.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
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
        ("spline", "SplineX"),
        ("fusefss", "FuseFSS"),
        ("wave", "Wave"),
        ("grotto", "Grotto"),
        ("sigma", "SIGMA"),
        ("step", "PriX Step"),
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

    fig, ax = plt.subplots(figsize=(6.8, 2.40), dpi=300)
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
    xlabels = [
        lab.replace(" ", "\n", 1) if k in ("spline", "step") else lab
        for k, lab in presets
    ]
    ax.set_xticklabels(xlabels, fontsize=7.5, fontweight="bold")
    tick0 = ax.get_xticklabels()[0]
    tick0.set_transform(
        tick0.get_transform()
        + ScaledTranslation(-4.5 / 72.0, 0.0, fig.dpi_scale_trans)
    )
    ax.set_yticklabels([m[1] for m in models], fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, len(presets), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)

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
                fontsize=7.8,
                fontweight=fontweight,
            )

    ax.set_title(
        "Layer-6 Normalized Output Error across Checkpoints "
        "(NMAE = MAE / mean|y|; bold < 0.02)",
        fontweight="bold",
        fontsize=9.0,
        pad=6,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.025)
    cbar.ax.axhline(0.05, color="#111111", linestyle="--", linewidth=1.1)
    cbar.set_ticks([1e-3, 1e-2, 5e-2, 1.0, 10.0])
    cbar.set_ticklabels(["0.001", "0.01", "0.05 (fail)", "1.0", ">=10"])
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("NMAE", fontsize=8.5)

    fig.tight_layout()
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


def _octave_worst(x, rel_err):
    """Return `(log2_octave, worst_rel_err)` clipped to `[1e-6, 1e2]`."""
    ax_abs = np.abs(np.asarray(x, dtype=float))
    err = np.asarray(rel_err, dtype=float)
    valid = ax_abs > 0
    ax_abs, err = ax_abs[valid], err[valid]
    bins = np.floor(np.log2(ax_abs) + 0.5).astype(int)
    uniq = np.unique(bins)
    worst = np.array([err[bins == b].max() for b in uniq])
    return uniq.astype(float), np.clip(worst, 1e-6, 1e2)


def _plot_fig_range_impl(
    preset_specs,
    filename,
    *,
    divider_y,
    panel_b_title,
    label_map=None,
):
    """Shared implementation for norm-input range vs inv_sqrt domain plots."""
    d = load_json("range_study_cpu.json")
    if not d or not d.get("stats") or not d.get("sweep"):
        return False
    import tables_fidelity as tf

    stats, sweep = d["stats"], d["sweep"]
    m_order = (
        "gemma3_270m",
        "smollm2_135m",
        "qwen3_06b",
        "gemma2_2b",
        "vit_b16",
        "bert_base_sst2",
    )
    models = [m for m in m_order if m in stats] + [
        m for m in stats if m not in m_order
    ]
    presets = [p for p in preset_specs if p[0] in sweep]
    fig, (ax, axd) = plt.subplots(
        1,
        2,
        figsize=(7.2, 2.55),
        dpi=300,
    )
    model_cols = {
        "gemma3_270m": "#7b3294",
        "smollm2_135m": "#2ca02c",
        "qwen3_06b": "#e66101",
        "gemma2_2b": "#e7298a",
        "vit_b16": "#8c564b",
        "bert_base_sst2": "#1f77b4",
    }
    fallback_cols = ["#1f77b4", "#e66101", "#2ca02c", "#7b3294"]
    for i, m in enumerate(models):
        s = stats[m]
        col = model_cols.get(m, fallback_cols[i % len(fallback_cols)])
        h = s["norm_input"]
        edges = np.asarray(h["log2_edges"], float)
        cnt = np.asarray(h["counts"], float)
        frac = cnt / max(cnt.sum(), 1.0)
        yb = i + 0.30
        rh = np.where(
            cnt > 0,
            0.58 * np.clip((np.log10(np.maximum(frac, 1e-5)) + 5) / 4.2, 0, 1),
            0.0,
        )
        rh_ext = np.append(rh, 0.0)
        has_dens = (rh_ext > 0) | np.concatenate(([False], rh_ext[:-1] > 0))
        y_step = np.where(has_dens, yb - rh_ext, np.nan)
        ax.axhline(yb, color="#e6e6e6", linewidth=0.5, zorder=1)
        ax.fill_between(
            edges,
            yb,
            yb - rh_ext,
            step="post",
            color=col,
            alpha=0.22,
            linewidth=0,
            zorder=2,
        )
        ax.step(
            edges,
            y_step,
            where="post",
            color=col,
            linewidth=0.85,
            zorder=3,
        )
        q = h.get("quantiles") or {}
        if (q.get("min") or 0) > 0 and (q.get("max") or 0) > 0:
            x_lo, x_hi = np.log2(q["min"]), np.log2(q["max"])
            ax.plot([x_lo, x_hi], [yb, yb], color=col, linewidth=1.1, zorder=4)
            ax.plot(
                [x_lo, x_lo],
                [yb - 0.08, yb + 0.08],
                color=col,
                linewidth=1.0,
                zorder=4,
            )
            ax.plot(
                [x_hi, x_hi],
                [yb - 0.08, yb + 0.08],
                color=col,
                linewidth=1.0,
                zorder=4,
            )
        if (q.get("p1") or 0) > 0 and (q.get("p99") or 0) > 0:
            ax.plot(
                [np.log2(q["p1"]), np.log2(q["p99"])],
                [yb, yb],
                color=col,
                linewidth=3.0,
                solid_capstyle="butt",
                zorder=4,
            )
        if (q.get("p50") or 0) > 0:
            ax.scatter(
                [np.log2(q["p50"])],
                [yb],
                s=16,
                color="white",
                edgecolor=col,
                linewidth=1.2,
                zorder=5,
            )

    ax.axvline(16.0, color="#2a78d6", linestyle="--", linewidth=1.0, alpha=0.85)
    ax.text(
        16.6,
        min(3.1, max(0.0, len(models) - 0.85)),
        r"$2^{16}$",
        fontsize=7.3,
        color="#2a78d6",
        ha="left",
        va="center",
        fontweight="bold",
    )
    ax.set_yticks([i + 0.14 for i in range(len(models))])
    ax.set_yticklabels(
        [tf.MODEL_LABELS.get(m, m) for m in models], fontsize=7.6
    )
    ax.set_ylim(len(models) - 0.45, -0.58)
    ax.set_title(
        "(a) Checkpoints: distribution & span",
        fontsize=8.0,
        fontweight="bold",
        pad=4,
    )
    _style(ax)
    ax.grid(True, axis="x", linestyle=":", alpha=0.7)
    ax.grid(False, axis="y")

    for j, (k, _lab, col, _, _) in enumerate(presets):
        f = sweep[k]["functions"].get("inv_sqrt", {})
        iv = _domain(f["x"], f["rel_err"]) if "rel_err" in f else None
        if iv:
            axd.barh(
                j,
                np.log2(iv[1]) - np.log2(iv[0]),
                left=np.log2(iv[0]),
                height=0.64,
                color=col,
                edgecolor="#333333",
                linewidth=0.35,
            )
    if len(presets) > divider_y + 0.5:
        axd.axhline(divider_y, color="#cccccc", linestyle="--", linewidth=0.7)
    axd.axvline(16.0, color="#2a78d6", ls="--", lw=1.0, alpha=0.85)
    if len(presets) >= 7:
        axd.text(
            16.6,
            len(presets) - 2.5,
            r"$2^{16}$",
            fontsize=7.3,
            color="#2a78d6",
            ha="left",
            va="center",
            fontweight="bold",
        )
    axd.set_yticks(range(len(presets)))
    axd.set_yticklabels(
        [(label_map or {}).get(p[0], p[1]) for p in presets],
        fontsize=7.6,
    )
    axd.invert_yaxis()
    xticks = [-24, -16, -8, 0, 8, 16, 24]
    xtick_labels = [
        r"$2^{-24}$",
        r"$2^{-16}$",
        r"$2^{-8}$",
        r"$1$",
        r"$2^{8}$",
        r"$2^{16}$",
        r"$2^{24}$",
    ]
    for panel in (ax, axd):
        panel.set_xlim(-28.5, 26.5)
        panel.set_xticks(xticks)
        panel.set_xticklabels(xtick_labels, fontsize=7.4)
        panel.set_xlabel("Norm-input variance / mean square", fontsize=8.0)
    axd.set_title(
        panel_b_title,
        fontsize=8.0,
        fontweight="bold",
        pad=4,
    )
    axd.grid(True, axis="x", linestyle=":", alpha=0.7)
    for side in ("top", "right"):
        axd.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.2)
    _save(fig, filename)
    return True


def plot_fig_range():
    """Norm-input distribution/span per model vs preset inv_sqrt domains."""
    return _plot_fig_range_impl(
        PRESETS,
        "fig_range.pdf",
        divider_y=4.5,
        panel_b_title=r"(b) Presets: $<1\%$ accurate $x^{-1/2}$ domain",
    )


def plot_fig_step_range():
    """Norm-input distribution/span per model vs PriX 9-protocol domains."""
    return _plot_fig_range_impl(
        PRESETS_NO_SPLINE,
        "fig_step_range.pdf",
        divider_y=3.5,
        panel_b_title=r"(b) Protocols: $<1\%$ accurate $x^{-1/2}$ domain",
        label_map={"step": "PriX"},
    )


def plot_fig_sweep():
    """Worst per-octave relative error vs magnitude (FSS vs non-FSS)."""
    d = load_json("range_study_cpu.json")
    if not d or not d.get("sweep"):
        return False
    sweep = d["sweep"]
    fig, axes = plt.subplots(
        2, 2, figsize=(7.1, 3.55), dpi=300, sharex="col", sharey="row"
    )
    fss_set = {"spline", "fusefss", "sigma", "wave", "grotto"}
    fss_specs = [p for p in PRESETS if p[0] in fss_set and p[0] != "spline"] + [
        p for p in PRESETS if p[0] == "spline"
    ]
    nonfss_set = {"step", "curl", "shaft", "poly", "crypten"}
    nonfss_specs = [p for p in PRESETS if p[0] in nonfss_set] + [
        p for p in PRESETS if p[0] == "spline"
    ]
    cols = (
        (
            "inv_sqrt",
            r"$x^{-1/2}$",
            [-16, -8, 0, 8, 16, 24],
            [
                r"$2^{-16}$",
                r"$2^{-8}$",
                r"$1$",
                r"$2^{8}$",
                r"$2^{16}$",
                r"$2^{24}$",
            ],
            (-17.0, 25.0),
        ),
        (
            "gelu",
            "GeLU (both signs)",
            [-4, 0, 4, 8, 12],
            [r"$2^{-4}$", r"$1$", r"$2^{4}$", r"$2^{8}$", r"$2^{12}$"],
            (-4.6, 14.6),
        ),
    )
    rows = (
        ("FSS presets", fss_specs, ("(a)", "(b)")),
        ("Non-FSS (+ SplineX)", nonfss_specs, ("(c)", "(d)")),
    )
    seen_handles = {}
    for r_idx, (row_tag, specs, panel_tags) in enumerate(rows):
        for c_idx, (fn, fn_lbl, xticks, xtlabs, xlim) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.axhspan(8e-7, 0.01, color="#eef7f1", zorder=0)
            ax.axhline(
                0.01, color="#666666", linewidth=0.9, linestyle="--", zorder=2
            )
            for k, lab, col, mk, ls in specs:
                f = sweep.get(k, {}).get("functions", {}).get(fn, {})
                if "rel_err" not in f:
                    continue
                x_oct, y_plot = _octave_worst(f["x"], f["rel_err"])
                is_spline = k == "spline"
                is_grotto = k == "grotto"
                mev = (
                    (2, 4)
                    if is_grotto
                    else (
                        (1, 3)
                        if k == "crypten"
                        else ((0, 3) if k == "poly" else (0, 4))
                    )
                )
                (line,) = ax.plot(
                    x_oct,
                    y_plot,
                    color=col,
                    linestyle=ls,
                    marker=mk,
                    ms=4.4 if is_grotto else (3.6 if is_spline else 3.2),
                    markerfacecolor="none" if is_grotto else col,
                    markeredgewidth=1.1 if is_grotto else 0.7,
                    markevery=mev,
                    linewidth=2.0 if is_spline else 1.35,
                    zorder=9 if is_grotto else (8 if is_spline else 4),
                    label=lab,
                )
                if lab not in seen_handles:
                    seen_handles[lab] = line
            ax.set_yscale("log")
            ax.set_ylim(7e-7, 1.8e2)
            ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0, 1e2])
            ax.set_xlim(*xlim)
            ax.set_xticks(xticks)
            ax.set_xticklabels(xtlabs, fontsize=7.8)
            ax.tick_params(labelsize=7.8)
            ax.set_title(
                f"{panel_tags[c_idx]} {fn_lbl} — {row_tag}",
                fontsize=8.5,
                fontweight="bold",
                pad=4,
            )
            if r_idx == 1:
                ax.set_xlabel(r"Input magnitude $|x|$", fontsize=8.3)
            if c_idx == 0:
                ax.set_ylabel("Worst rel. error", fontsize=8.3)
            _style(ax)

    ord_labs = [lab for _, lab, _, _, _ in PRESETS if lab in seen_handles]
    fig.legend(
        [seen_handles[lab] for lab in ord_labs],
        ord_labs,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.1,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    _save(fig, "fig_sweep.pdf")
    return True


def plot_fig_depth():
    """Per-layer NMAE across presets plus zoomed bias/resolution controls."""
    d = load_json("llm_fidelity_cpu.json")
    if not d:
        return False
    import tables_fidelity as tf

    curves = tf.layer_curves(d)
    if not curves:
        return False
    pref = {"smollm2_135m": 0, "qwen3_06b": 1}
    model_items = sorted(
        curves.items(), key=lambda kv: (pref.get(kv[0], 99), kv[0])
    )
    ctrl_m, ctrl_per = next(
        ((m, p) for m, p in model_items if m == "smollm2_135m"),
        model_items[0],
    )
    has_controls = any(
        k in ctrl_per for k in ("sigma_mid", "sigma_big", "spline_prob")
    )
    n_panels = len(model_items) + (1 if has_controls else 0)
    draw_presets = [p for p in PRESETS if p[0] != "spline"] + [
        p for p in PRESETS if p[0] == "spline"
    ]
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(7.2 if n_panels >= 3 else 5.2, 2.85),
        dpi=300,
        squeeze=False,
    )
    axes_row = axes[0]
    tags = ("(a)", "(b)", "(c)", "(d)")
    seen_preset = {}
    for ax_idx, (m, per) in enumerate(model_items):
        ax = axes_row[ax_idx]
        ax.axhspan(0.05, 25.0, color="#fdf0f0", zorder=0)
        ax.axhline(
            0.05, color="#888888", linewidth=0.9, linestyle="--", zorder=2
        )
        for k, lab, col, mk, ls in draw_presets:
            if k not in per:
                continue
            y = np.clip(np.asarray(per[k], float), 4e-4, 20.0)
            is_spline = k == "spline"
            is_grotto = k == "grotto"
            mev = (
                (3, 6)
                if is_grotto or k == "crypten"
                else (0, max(1, len(y) // 6))
            )
            (line,) = ax.plot(
                np.arange(1, len(y) + 1),
                y,
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=4.4 if is_grotto else (3.5 if is_spline else 3.0),
                markerfacecolor="none" if is_grotto else col,
                markeredgewidth=1.1 if is_grotto else 0.7,
                markevery=mev,
                linewidth=2.0 if is_spline else 1.25,
                zorder=11 if is_grotto else (10 if is_spline else 4),
                label=lab,
            )
            if lab not in seen_preset:
                seen_preset[lab] = line
        ax.set_yscale("log")
        ax.set_ylim(4e-4, 20.0)
        if ax_idx > 0:
            ax.set_yticklabels([])
        ax.set_title(
            f"{tags[ax_idx]} {tf.MODEL_LABELS.get(m, m)}",
            fontsize=8.5,
            fontweight="bold",
            pad=4,
        )
        ax.set_xlabel("Layer", fontsize=8.3)
        ax.tick_params(labelsize=7.8)
        _style(ax)
    axes_row[0].set_ylabel("Hidden-state NMAE", fontsize=8.3)

    ctrl_handles = []
    ctrl_labels = []
    if has_controls:
        ax_c = axes_row[-1]
        for k, lab, col, mk, ls in DEPTH_ABLATION_SPECS:
            if k not in ctrl_per:
                continue
            y = np.clip(np.asarray(ctrl_per[k], float), 6e-4, 4.0e-2)
            is_spline = k == "spline"
            (line,) = ax_c.plot(
                np.arange(1, len(y) + 1),
                y,
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=3.6 if is_spline else 3.4,
                markevery=4,
                linewidth=2.0 if is_spline else 1.45,
                zorder=10 if is_spline else 4,
                label=lab,
            )
            ctrl_handles.append(line)
            ctrl_labels.append(lab)
        ax_c.set_yscale("log")
        ax_c.set_ylim(6e-4, 3.8e-2)
        ax_c.set_yticks([1e-3, 3e-3, 1e-2, 3e-2])
        ax_c.set_yticklabels(["0.001", "0.003", "0.01", "0.03"], fontsize=7.6)
        ax_c.set_title(
            f"{tags[len(model_items)]} Bias vs. resolution",
            fontsize=8.5,
            fontweight="bold",
            pad=4,
        )
        ax_c.set_xlabel(
            f"Layer ({tf.MODEL_LABELS.get(ctrl_m, ctrl_m)})", fontsize=8.3
        )
        ax_c.tick_params(axis="x", labelsize=7.8)
        _style(ax_c)

    ord_labs = [lab for _, lab, _, _, _ in PRESETS if lab in seen_preset]
    if has_controls:
        fig.legend(
            [seen_preset[lab] for lab in ord_labs],
            ord_labs,
            loc="upper center",
            bbox_to_anchor=(0.31, 0.995),
            ncol=5,
            frameon=False,
            fontsize=7.0,
            columnspacing=0.75,
            handletextpad=0.3,
        )
        fig.legend(
            ctrl_handles,
            ctrl_labels,
            loc="upper center",
            bbox_to_anchor=(0.795, 0.995),
            ncol=2,
            frameon=False,
            fontsize=6.8,
            columnspacing=0.55,
            handletextpad=0.3,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.80], w_pad=0.8)
    else:
        fig.legend(
            [seen_preset[lab] for lab in ord_labs],
            ord_labs,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=5,
            frameon=False,
            fontsize=7.3,
            columnspacing=1.0,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.83])
    _save(fig, "fig_depth.pdf")
    return True


def _load_net_pair(pts, dev_tag):
    """Load `(lan, wan)` network benchmark docs for `dev_tag` if complete."""
    docs = {p: load_json(f"fss_net_{p}_{dev_tag}.json") for p in ("lan", "wan")}
    if not all(docs.values()):
        return None
    n_ok = sum(
        1
        for k, *_ in pts
        if all(
            docs[p].get(k, {}).get("models", {}).get("bert_base")
            for p in ("lan", "wan")
        )
    )
    return docs if n_ok >= 3 else None


def _fmt_nmae_cap(val):
    """Short annotation tag for capped/divergent error points in plots."""
    v = float(val)
    if not math.isfinite(v) or v >= 1e9:
        return "div."
    if v >= 1e4:
        return f"{v:.0e}".replace("e+0", "e").replace("e+", "e")
    if v >= 100.0:
        return f"{v:.0f}"
    return f"{v:.1f}"


def _draw_tradeoff_scatter(
    ax, pts, x_fn, label_offsets, xticks_cand, xlabel, title=None
):
    """Draw a log-log Block error (NMAE when available, else MAE) scatter."""
    use_nmae = bool(pts) and all(
        m.get("nmae") is not None for _, _, _, _, m in pts
    )
    err_key = "nmae" if use_nmae else "mae"
    y_cap = 5.0 if use_nmae else None
    valid = []
    for k, lab, col, mk, m in pts:
        xv = x_fn(m)
        ev = m.get(err_key)
        if not xv or xv <= 0 or ev is None:
            continue
        raw_y = float(ev)
        if not math.isfinite(raw_y) and not use_nmae:
            continue
        capped = y_cap is not None and (
            not math.isfinite(raw_y) or raw_y > y_cap
        )
        plot_y = y_cap if capped else raw_y
        if plot_y <= 0:
            continue
        valid.append((k, lab, col, mk, float(xv), raw_y, plot_y, capped))
    if not valid:
        return
    x_min = min(v[4] for v in valid)
    x_max = max(v[4] for v in valid)
    x_mid = math.sqrt(x_min * x_max)
    capped_items = sorted(
        (v for v in valid if v[7]),
        key=lambda v: v[4],
    )
    cap_tier_offsets_l = [(-4, 6), (-4, 14), (-4, -12), (-4, 22)]
    cap_tier_offsets_r = [(4, 6), (4, 14), (4, -12), (4, 22)]
    cap_offsets = {
        v[0]: (
            (cap_tier_offsets_r if v[4] > x_mid else cap_tier_offsets_l)[i % 4],
            "right" if v[4] > x_mid else "left",
        )
        for i, v in enumerate(capped_items)
    }
    for k, lab, col, mk, rx, raw_y, py, capped in valid:
        is_spline = k in ("spline", "spline_prob")
        is_wave = k in ("wave", "wave_prob")
        sz = 64 if mk == "*" else 44
        ax.scatter(
            rx,
            py,
            s=sz,
            color=col,
            marker=mk,
            edgecolor="white",
            linewidth=0.3 if mk == "*" else 0.8,
            zorder=4 if is_spline else 3,
        )
        if capped:
            (dx, dy), ha = cap_offsets[k]
            ann_txt = f"{lab} ({_fmt_nmae_cap(raw_y)})"
        else:
            dx, dy = label_offsets.get(k, (5, 3))
            ha = "left"
            ann_txt = lab
        ax.annotate(
            ann_txt,
            (rx, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=6.5 if capped else 6.8,
            fontweight="bold" if is_spline else "normal",
            color=col if not is_wave else "#9c6800",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ymin = min(v[6] for v in valid) * 0.52
    ymax = max(v[6] for v in valid) * (3.4 if capped_items else 1.6)
    if use_nmae:
        ymin = min(ymin, 1.5e-4)
        ymax = max(ymax, 0.15)
        ax.axhspan(0.05, ymax, color="#fdf0f0", zorder=0)
        ax.axhline(
            0.05, color="#c0392b", linestyle="--", linewidth=0.95, zorder=2
        )
        ax.text(
            0.98,
            0.056,
            "0.05 (fail)",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=6.3,
            color="#c0392b",
        )
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(x_min * 0.76, x_max * 1.48 if capped_items else x_max * 1.38)
    xticks = [t for t in xticks_cand if 0.8 * x_min <= t <= 1.25 * x_max]
    if len(xticks) >= 2:
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:g}" for t in xticks], fontsize=7.4)
    else:
        ax.tick_params(axis="x", labelsize=7.4)
    ax.minorticks_off()
    ax.tick_params(axis="y", labelsize=7.4)
    ax.set_xlabel(xlabel, fontsize=8.2)
    ax.set_ylabel("Block NMAE" if use_nmae else "Block MAE", fontsize=8.2)
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="bold")
    _style(ax)


def _draw_latency_bars(ax, pts, doc, title):
    """Draw horizontal block-time bars ordered fastest-first."""
    link_pts = [
        (doc[k]["models"]["bert_base"]["block_time_s"], k, lab, col)
        for k, lab, col, _, _ in pts
        if doc.get(k, {}).get("models", {}).get("bert_base")
    ]
    link_pts.sort(key=lambda it: it[0])
    y = np.arange(len(link_pts))
    vals = [it[0] for it in link_pts]
    cols = [it[3] for it in link_pts]
    # Break a single extreme outlier bar (e.g. SSD-spilled FuseFSS keys on
    # 16 GB unified memory) so the remaining linear bars stay legible.
    outlier_cap = (
        vals[-2] * 1.45
        if len(vals) >= 3 and vals[-2] > 0 and vals[-1] > 4.0 * vals[-2]
        else None
    )
    plot_vals = (
        [min(v, outlier_cap) for v in vals] if outlier_cap is not None else vals
    )
    bars = ax.barh(
        y,
        plot_vals,
        height=0.64,
        color=cols,
        edgecolor="white",
        linewidth=0.4,
    )
    max_v = max(plot_vals)
    for bar, pv, (val, k, _lab, _col) in zip(
        bars, plot_vals, link_pts, strict=True
    ):
        is_spline = k in ("spline", "spline_prob")
        by = bar.get_y()
        bh = bar.get_height()
        if outlier_cap is not None and val > outlier_cap:
            bx = pv * 0.84
            dx = max_v * 0.032
            for off in (-dx * 0.65, dx * 0.65):
                ax.plot(
                    [bx + off - dx * 0.5, bx + off + dx * 0.5],
                    [by - bh * 0.08, by + bh * 1.08],
                    color="white",
                    linewidth=2.2,
                    zorder=5,
                )
                ax.plot(
                    [bx + off - dx * 0.5, bx + off + dx * 0.5],
                    [by - bh * 0.08, by + bh * 1.08],
                    color=INK,
                    linewidth=0.8,
                    zorder=6,
                )
        ax.text(
            pv + max_v * 0.03,
            by + bh / 2,
            f"{val:.2f}s",
            va="center",
            ha="left",
            fontsize=6.4,
            color=INK,
            fontweight="bold" if is_spline else "normal",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([it[2] for it in link_pts], fontsize=7.0)
    for tick, (_, k, _, _) in zip(ax.get_yticklabels(), link_pts, strict=True):
        if k in ("spline", "spline_prob"):
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max_v * (1.44 if outlier_cap is not None else 1.36))
    ax.xaxis.set_major_locator(
        matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
    )
    ax.tick_params(axis="x", labelsize=7.4)
    ax.set_xlabel("Block time (s)", fontsize=8.2)
    ax.set_title(
        title,
        fontsize=7.9 if len(title) > 22 else 8.5,
        fontweight="bold",
    )
    _style(ax)
    ax.grid(False, axis="y")


def _net_hw_label(dev_tag, default_lbl, pair):
    """Short subplot title label for a network benchmark backend."""
    if dev_tag == "metal":
        env = (pair.get("lan") or {}).get("_env") or {}
        cpu = str(env.get("cpu") or "").strip()
        if cpu:
            chip = cpu.removeprefix("Apple ").strip()
            if chip:
                return f"{chip} Metal"
    return default_lbl


def _plot_tradeoff_presets(
    presets,
    filename,
    source_json="fss_modes_cpu.json",
    include_net=None,
    require_net=False,
    rounds_offsets=None,
    key_offsets=None,
):
    """Block NMAE/MAE vs rounds, key size, and LAN/WAN latency on BERT-base."""
    d = load_json(source_json)
    if not d:
        return False
    # Every coordinate is per block: rounds and error of the same run.
    # A preset missing either is left out rather than drawn at a default.
    tag = os.path.splitext(filename)[0]
    pts = []
    for k, lab, col, mk, _ in presets:
        m = d.get(k, {}).get("models", {}).get("bert_base")
        if (
            m
            and m.get("block_rounds")
            and (m.get("nmae") is not None or m.get("mae") is not None)
        ):
            pts.append((k, lab, col, mk, m))
        elif m:
            print(f"{tag}: skipping {k} (missing block_rounds or mae/nmae)")
    if not pts:
        return False

    if include_net is None:
        include_net = filename in (
            "fig_tradeoff.pdf",
            "fig_tradeoff_prob.pdf",
            "fig_prix_tradeoff.pdf",
        )

    net_backends = []
    if include_net:
        for dev_tag, hw_lbl in (
            ("cpu", "CPU"),
            ("gpu", "GPU"),
            ("tpu", "TPU"),
            ("metal", "Metal"),
        ):
            pair = _load_net_pair(pts, dev_tag)
            if pair is not None:
                net_backends.append(
                    (_net_hw_label(dev_tag, hw_lbl, pair), pair)
                )
    if require_net and not net_backends:
        return False

    if rounds_offsets is None:
        rounds_offsets = {
            "spline": (-14, 14),
            "grotto": (7, -3),
            "fusefss": (8, -2),
            "wave": (6, -3),
            "sigma": (6, 1),
            "step": (7, -3),
            "curl": (6, -3),
            "shaft": (-32, -2),
            "poly": (-26, -7),
            "crypten": (-18, 8),
        }
    if key_offsets is None:
        key_offsets = {
            "spline": (-28, 9),
            "grotto": (7, -3),
            "fusefss": (-38, -2),
            "wave": (6, -4),
            "sigma": (6, 2),
            "step": (-16, -12),
            "curl": (-6, -12),
            "shaft": (6, -2),
            "poly": (-22, -2),
            "crypten": (7, -2),
        }

    key_xticks = (0.25, 0.5, 1, 2, 4, 8, 16)
    if len(net_backends) >= 3:
        fig = plt.figure(figsize=(7.2, 6.2), dpi=300)
        gs = fig.add_gridspec(6, 3, width_ratios=[1.35, 1.0, 1.0])
        ax_rds = fig.add_subplot(gs[0:3, 0])
        ax_key = fig.add_subplot(gs[3:6, 0])
        _draw_tradeoff_scatter(
            ax_rds,
            pts,
            lambda m: m["block_rounds"],
            rounds_offsets,
            (20, 40, 60, 80, 120, 200),
            "Rounds per block (log)",
            "(a) Error vs. rounds",
        )
        _draw_tradeoff_scatter(
            ax_key,
            pts,
            lambda m: (m.get("key_bytes_1p_l128") or 0) / 1e9,
            key_offsets,
            key_xticks,
            "Key / party per block (GB, log)",
            "(b) Error vs. key size",
        )
        panel_letters = ("(c)", "(d)", "(e)", "(f)", "(g)", "(h)")
        for idx, (hw, net_d) in enumerate(net_backends[:3]):
            r0, r1 = 2 * idx, 2 * idx + 2
            ax_lan = fig.add_subplot(gs[r0:r1, 1])
            ax_wan = fig.add_subplot(gs[r0:r1, 2])
            _draw_latency_bars(
                ax_lan,
                pts,
                net_d["lan"],
                f"{panel_letters[2 * idx]} Online LAN ({hw})",
            )
            _draw_latency_bars(
                ax_wan,
                pts,
                net_d["wan"],
                f"{panel_letters[2 * idx + 1]} Online WAN ({hw})",
            )
        fig.tight_layout(w_pad=0.9, h_pad=0.85, rect=[0.0, 0.0, 0.99, 1.0])
    elif len(net_backends) == 2:
        (hw0, net0), (hw1, net1) = net_backends[0], net_backends[1]
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(7.2, 4.65),
            dpi=300,
            gridspec_kw={"width_ratios": [1.25, 1.05, 1.05]},
        )
        _draw_tradeoff_scatter(
            axes[0, 0],
            pts,
            lambda m: m["block_rounds"],
            rounds_offsets,
            (20, 40, 60, 80, 120, 200),
            "Rounds per block (log)",
            "(a) Error vs. rounds",
        )
        _draw_latency_bars(
            axes[0, 1], pts, net0["lan"], f"(b) Online LAN ({hw0})"
        )
        _draw_latency_bars(
            axes[0, 2], pts, net0["wan"], f"(c) Online WAN ({hw0})"
        )
        _draw_tradeoff_scatter(
            axes[1, 0],
            pts,
            lambda m: (m.get("key_bytes_1p_l128") or 0) / 1e9,
            key_offsets,
            key_xticks,
            "Key / party per block (GB, log)",
            "(d) Error vs. key size",
        )
        _draw_latency_bars(
            axes[1, 1], pts, net1["lan"], f"(e) Online LAN ({hw1})"
        )
        _draw_latency_bars(
            axes[1, 2], pts, net1["wan"], f"(f) Online WAN ({hw1})"
        )
        fig.tight_layout(w_pad=0.9, h_pad=1.0, rect=[0.0, 0.0, 0.99, 1.0])
    elif len(net_backends) == 1:
        hw0, net0 = net_backends[0]
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(7.1, 4.45),
            dpi=300,
            gridspec_kw={"width_ratios": [1.15, 1.0]},
        )
        _draw_tradeoff_scatter(
            axes[0, 0],
            pts,
            lambda m: m["block_rounds"],
            rounds_offsets,
            (20, 40, 60, 80, 120, 200),
            "Rounds per block (log)",
            "(a) Error vs. rounds",
        )
        _draw_latency_bars(
            axes[0, 1], pts, net0["lan"], f"(b) Online LAN ({hw0})"
        )
        _draw_tradeoff_scatter(
            axes[1, 0],
            pts,
            lambda m: (m.get("key_bytes_1p_l128") or 0) / 1e9,
            key_offsets,
            key_xticks,
            "Key / party per block (GB, log)",
            "(c) Error vs. key size",
        )
        _draw_latency_bars(
            axes[1, 1], pts, net0["wan"], f"(d) Online WAN ({hw0})"
        )
        fig.tight_layout(w_pad=1.1, h_pad=1.0)
    else:
        fig, ax = plt.subplots(figsize=(4.4, 3.0), dpi=300)
        _draw_tradeoff_scatter(
            ax,
            pts,
            lambda m: m["block_rounds"],
            rounds_offsets,
            (20, 40, 60, 80, 120, 200),
            "Rounds per block (log)",
        )
        fig.tight_layout()

    _save(fig, filename)
    return True


def plot_fig_tradeoff():
    """Block MAE vs rounds on BERT-base across all presets (incl. SplineX)."""
    return _plot_tradeoff_presets(PRESETS, "fig_tradeoff.pdf")


def plot_fig_prix_tradeoff():
    """Block MAE vs rounds on BERT-base across PriX's 9 built-in presets."""
    return _plot_tradeoff_presets(PRESETS_NO_SPLINE, "fig_prix_tradeoff.pdf")


_PROB_ROUNDS_OFFSETS = {
    "spline_prob": (-15, 5),
    "fusefss_prob": (7, -2),
    "grotto_prob": (7, -3),
    "wave_prob": (-4, 10),
    "step_prob": (7, -3),
    "sigma_prob": (7, -3),
    "curl_prob": (7, -3),
    "poly_prob": (-26, -7),
    "shaft_prob": (-32, -2),
    "crypten_prob": (-26, 7),
}
_PROB_KEY_OFFSETS = {
    "spline_prob": (-18, 10),
    "grotto_prob": (7, -3),
    "fusefss_prob": (-42, -2),
    "step_prob": (7, -5),
    "wave_prob": (7, -4),
    "sigma_prob": (7, 1),
    "curl_prob": (7, -3),
    "poly_prob": (-24, -2),
    "shaft_prob": (7, -3),
    "crypten_prob": (-14, 7),
}


def plot_fig_tradeoff_prob():
    """Block MAE vs rounds, key size, and online LAN/WAN for *_prob."""
    return _plot_tradeoff_presets(
        PROB_PRESETS,
        "fig_tradeoff_prob.pdf",
        source_json="fss_ablation_cpu.json",
        include_net=True,
        require_net=True,
        rounds_offsets=_PROB_ROUNDS_OFFSETS,
        key_offsets=_PROB_KEY_OFFSETS,
    )


_EXT128_STYLES = [
    # (key, label, color, marker, is_ours, is_standard_trunc)
    ("plaintext_pytorch", "Plaintext (PyTorch)", "#555555", "x", False, True),
    ("plaintext_jax", "Plaintext (JAX)", "#7f7f7f", "+", False, True),
    ("spline", "SplineX", "#2a78d6", "o", True, True),
    ("spline_prob", "SplineX (prob)", "#2a78d6", "o", True, False),
    ("step", "PriX Step", "#b8860b", "d", True, True),
    ("step_prob", "PriX Step (prob)", "#b8860b", "d", True, False),
    ("sigma_official", "SIGMA", "#1baf7a", "^", False, True),
    ("fusefss_official", "FuseFSS", "#eb6834", "s", False, False),
    ("curl_official", "Curl*", "#e87ba4", "D", False, False),
    ("shaft_official", "SHAFT*", "#008300", "P", False, False),
    ("crypten_official", "CrypTen*", "#e34948", "*", False, False),
]
_STEP_EXT128_STYLES = [
    # (key, label, color, marker, is_ours, is_standard_trunc)
    ("plaintext_pytorch", "Plaintext", "#4d4d4d", "x", False, True),
    ("step", "PriX", "#0072B2", "D", True, True),
    ("step_prob", "PriX-Prob", "#0072B2", "D", True, False),
    ("sigma_official", "SIGMA", "#008a66", "^", False, True),
    ("fusefss_official", "FuseFSS", "#E69F00", "s", False, False),
    ("curl_official", "Curl*", "#c45100", "s", False, False),
    ("shaft_official", "SHAFT*", "#7A4FA3", "P", False, False),
    ("crypten_official", "CrypTen*", "#B22222", "*", False, False),
]


def _load_ext128_glob(results_dir, prefix, prof, dev_tag):
    """Load highest-ranked ext128_<prefix>_<prof>_<dev_tag>[_*.json]."""
    import make_tables

    path = make_tables._ext128_find(results_dir, prefix, prof, dev_tag)
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def _load_ext128_plaintext(results_dir, dev_tag):
    """Load highest-ranked ext128_plaintext_<dev_tag>[_*.json]."""
    import make_tables

    path = make_tables._ext128_find_plaintext(results_dir, dev_tag)
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def _extract_ext128_model(entry):
    """Normalize a 12L BERT-base model dict from PriX/SIGMA/FuseFSS/PyTorch."""
    import make_tables

    return make_tables._extract_ext128_row(entry)


def _load_ext128_backend(results_dir, dev_tag):
    """Collect measured local/lan/wan records per system for one backend."""
    plain_rec = {}
    plain_d = _load_ext128_plaintext(results_dir, dev_tag)
    if plain_d:
        vs = plain_d.get("variants") or {}
        for base in ("pytorch", "jax"):
            for cand in (
                f"plaintext_{base}_{dev_tag}",
                f"plaintext_{base}_cuda",
                f"plaintext_{base}_cpu",
            ):
                if cand in vs:
                    m = _extract_ext128_model(vs[cand])
                    if m:
                        plain_rec[f"plaintext_{base}"] = m
                    break

    by_prof = {}
    for prof in ("local", "lan", "wan"):
        rec = {}
        prix_d = _load_ext128_glob(results_dir, "prix", prof, dev_tag)
        if prix_d:
            for k in ("spline", "spline_prob", "step", "step_prob"):
                m = _extract_ext128_model(prix_d.get(k))
                if m:
                    rec[k] = m
        if dev_tag == "cpu":
            sig_d = _load_ext128_glob(results_dir, "sigma", prof, "cpu")
            if sig_d:
                v = (sig_d.get("variants") or {}).get("sigma_official_cpu")
                m = _extract_ext128_model(v)
                if m:
                    rec["sigma_official"] = m
        else:
            fss_d = _load_ext128_glob(results_dir, "fss_gpu", prof, "gpu")
            if fss_d:
                vs = fss_d.get("variants") or {}
                for dst, src in (
                    ("sigma_official", "sigma_official_gpu"),
                    ("fusefss_official", "fusefss_official_gpu"),
                ):
                    m = _extract_ext128_model(vs.get(src))
                    if m:
                        rec[dst] = m
        pt_d = _load_ext128_glob(results_dir, "pytorch", prof, dev_tag)
        if pt_d:
            vs = pt_d.get("variants") or {}
            for base in ("curl", "shaft", "crypten"):
                for cand in (
                    f"{base}_official_{dev_tag}",
                    f"{base}_official_cuda",
                    f"{base}_official_cpu",
                ):
                    if cand in vs:
                        m = _extract_ext128_model(vs[cand])
                        if m:
                            rec[f"{base}_official"] = m
                        break
        if rec:
            for pk, pm in plain_rec.items():
                rec[pk] = pm
            by_prof[prof] = rec
    return by_prof


def _draw_ext128_err_scatter(
    ax,
    records,
    x_key,
    xticks_cand,
    xlabel,
    title,
    styles=None,
    show_whiskers=True,
    neutral_fail_band=False,
    step_layout=False,
):
    """Draw log-log NMAE (or MAE fallback) + optional Max-Error whisker."""
    style_list = styles if styles is not None else _EXT128_STYLES
    cands = []
    for k, *_ in style_list:
        m = records.get(k)
        if not m:
            continue
        xv = m.get(x_key)
        if (
            xv is not None
            and xv > 0
            and (m.get("nmae") is not None or m.get("mae") is not None)
        ):
            cands.append(m)
    use_nmae = bool(cands) and all(m.get("nmae") is not None for m in cands)
    y_cap = 5.0 if use_nmae else 1e2

    valid = []
    for k, lab, col, mk, is_ours, is_std in style_list:
        m = records.get(k)
        if not m:
            continue
        xv = m.get(x_key)
        raw_ev = m.get("nmae") if use_nmae else m.get("mae")
        if xv is None or xv <= 0 or raw_ev is None:
            continue
        ev_f = float(raw_ev)
        max_e = m.get("max_err")
        if use_nmae:
            mae_v = m.get("mae")
            if (
                max_e is not None
                and mae_v is not None
                and float(mae_v) > 0
                and math.isfinite(ev_f)
                and math.isfinite(float(mae_v))
            ):
                max_f = float(max_e) * (ev_f / float(mae_v))
            else:
                max_f = None
        else:
            max_f = float(max_e) if max_e is not None else None
        capped = not math.isfinite(ev_f) or ev_f > y_cap
        py = y_cap if capped else max(ev_f, 1e-6)
        valid.append(
            (
                k,
                lab,
                col,
                mk,
                is_ours,
                is_std,
                float(xv),
                ev_f,
                py,
                max_f,
                capped,
            )
        )
    if not valid:
        ax.text(
            0.5,
            0.5,
            "No accuracy data",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8,
            color=MUTED,
        )
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        _style(ax)
        return

    rounds_offsets = {
        "spline": (6, -3),
        "spline_prob": (-4, -12),
        "step": (6, -6),
        "step_prob": (6, 4),
        "sigma_official": (-7, 2),
        "fusefss_official": (6, -3),
        "curl_official": (-7, 2),
        "shaft_official": (-7, -3),
        "crypten_official": (-7, -11),
    }
    online_offsets = {
        "spline": (6, 2),
        "spline_prob": (-4, -12),
        "step": (6, -6),
        "step_prob": (6, 5),
        "sigma_official": (6, 3),
        "fusefss_official": (6, -3),
        "curl_official": (-7, 2),
        "shaft_official": (-7, -3),
        "crypten_official": (-7, 6),
    }
    offsets = rounds_offsets if x_key == "rounds" else online_offsets

    x_min = min(v[6] for v in valid)
    x_max = max(v[6] for v in valid)
    log_span = math.log10(x_max) - math.log10(x_min) if x_max > x_min else 0.0
    x_right_thresh = (
        10 ** (math.log10(x_min) + 0.72 * log_span)
        if log_span > 0
        else math.sqrt(x_min * x_max)
    )

    capped_items = sorted((v for v in valid if v[10]), key=lambda v: v[6])
    cap_tier_l = [(6, -12), (6, 6), (6, -21), (6, -30)]
    cap_tier_r = [(-6, -12), (-6, 6), (-6, -21), (-6, -30)]
    cap_offsets = {
        v[0]: (
            (cap_tier_r if v[6] > x_right_thresh else cap_tier_l)[i % 4],
            "right" if v[6] > x_right_thresh else "left",
        )
        for i, v in enumerate(capped_items)
    }
    step_offsets = {
        "rounds": {
            "step_prob": ((-8, 4), "right"),
            "step": ((8, -4), "left"),
            "sigma_official": ((-8, -12), "right"),
            "shaft_official": ((-8, 1), "right"),
            "curl_official": ((4, 11), "left"),
            "crypten_official": ((8, -12), "left"),
        },
        "online_gb_1p": {
            "sigma_official": ((8, -11), "left"),
            "step_prob": ((9, 6), "left"),
            "step": ((9, -9), "left"),
            "curl_official": ((-9, -2), "right"),
            "crypten_official": ((-4, 12), "right"),
            "shaft_official": ((-8, -14), "right"),
        },
    }

    y_vals = []
    for (
        k,
        lab,
        col,
        mk,
        is_ours,
        is_std,
        rx,
        raw_err,
        py,
        max_f,
        capped,
    ) in valid:
        y_vals.append(py)
        # Draw vertical stem from point error up to max error (capped at y_cap).
        if (
            show_whiskers
            and max_f is not None
            and math.isfinite(max_f)
            and max_f > py
        ):
            top_y = min(max_f, y_cap)
            y_vals.append(top_y)
            ax.plot(
                [rx, rx],
                [py, top_y],
                color=col,
                linewidth=1.0,
                alpha=0.65,
                linestyle="-" if is_std else ":",
                zorder=2,
            )
            ax.scatter(
                rx,
                top_y,
                s=18,
                color=col,
                marker="_",
                linewidth=1.3,
                zorder=3,
            )

        if step_layout and is_ours and not is_std:
            sz = 82
            face = "#e6f2fa"
            edge = col
            lw = 1.5
            zorder = 4
        else:
            sz = 64 if mk == "*" else 44
            face = col if is_std else "white"
            edge = "white" if is_std else col
            lw = (
                0.4
                if (is_std and mk == "*")
                else ((0.8 if step_layout else 0.9) if is_std else 1.4)
            )
            zorder = (
                (6 if step_layout else 5)
                if (is_ours and is_std)
                else (4 if is_ours else 3)
            )
        ax.scatter(
            rx,
            py,
            s=sz,
            facecolor=face,
            edgecolor=edge,
            marker=mk,
            linewidth=lw,
            zorder=zorder,
        )
        if step_layout and k in step_offsets.get(x_key, {}):
            (dx, dy), ha = step_offsets[x_key][k]
            ann = (
                f"{lab.rstrip('*')} ({_fmt_nmae_cap(raw_err)})"
                if capped
                else lab.rstrip("*")
            )
        elif capped:
            (dx, dy), ha = cap_offsets[k]
            ann = f"{lab.rstrip('*')} ({_fmt_nmae_cap(raw_err)})"
        else:
            dx, dy = offsets.get(k, (6, 3))
            if (
                log_span > 0
                and math.log10(rx) > math.log10(x_min) + 0.62 * log_span
                and dx > 0
            ):
                dx, ha = -abs(dx), "right"
            else:
                ha = "right" if dx < 0 else "left"
            ann = lab.rstrip("*")
        ax.annotate(
            ann,
            (rx, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=7.2 if step_layout else 6.5,
            fontweight="bold" if is_ours else "normal",
            color=col,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    if step_layout and not show_whiskers:
        ymin = min(min(y_vals) * 0.28, 1e-3)
        ymax = max(y_vals) * (4.2 if capped_items else 2.5)
    else:
        ymin = min(y_vals) * 0.28
        ymax = max(y_vals) * (3.6 if capped_items else 2.5)
    if use_nmae:
        if not (step_layout and not show_whiskers):
            ymin = min(ymin, 1.5e-4)
        ymax = max(ymax, 0.15)
        ax.axhspan(
            0.05,
            ymax,
            color="#f1f2f5" if neutral_fail_band else "#fdf0f0",
            zorder=0,
        )
        ax.axhline(
            0.05,
            color="#8c2d2d" if neutral_fail_band else "#c0392b",
            linestyle="--",
            linewidth=0.9 if neutral_fail_band else 0.95,
            alpha=0.85 if neutral_fail_band else 1.0,
            zorder=2,
        )
        fail_x = 0.02 if (step_layout and x_key == "rounds") else 0.98
        fail_ha = "left" if (step_layout and x_key == "rounds") else "right"
        ax.text(
            fail_x,
            0.058 if step_layout else 0.056,
            "0.05 (fail)",
            transform=ax.get_yaxis_transform(),
            ha=fail_ha,
            va="bottom",
            fontsize=7.0 if step_layout else 6.3,
            color="#8c2d2d" if neutral_fail_band else "#c0392b",
        )
    ax.set_ylim(ymin, ymax)
    if step_layout:
        ax.set_xlim(
            x_min * 0.45,
            x_max * (1.65 if x_key == "online_gb_1p" else 1.55),
        )
    else:
        ax.set_xlim(x_min * 0.28, x_max * (1.65 if capped_items else 1.55))
    tick_lo = 0.55 if step_layout else 0.75
    tick_hi = 1.45 if step_layout else 1.3
    xticks = [t for t in xticks_cand if tick_lo * x_min <= t <= tick_hi * x_max]
    if len(xticks) >= 2:
        ax.set_xticks(xticks)
        ax.set_xticklabels(
            [f"{t:g}" for t in xticks],
            fontsize=7.5 if step_layout else 7.4,
        )
    else:
        ax.tick_params(axis="x", labelsize=7.5 if step_layout else 7.4)
    ax.minorticks_off()
    ax.tick_params(axis="y", labelsize=7.5 if step_layout else 7.4)
    ax.set_xlabel(xlabel, fontsize=8.2)
    if show_whiskers:
        ylabel = (
            "12L NMAE (pt) / norm. max"
            if use_nmae
            else "12L MAE (pt) / Max (cap)"
        )
    else:
        ylabel = "12L NMAE" if use_nmae else "12L MAE"
    ax.set_ylabel(ylabel, fontsize=8.2 if step_layout else 8.0)
    ax.set_title(title, fontsize=8.8 if step_layout else 8.5, fontweight="bold")
    _style(ax)


def _draw_ext128_bars(
    ax,
    rec,
    title,
    styles=None,
    log_scale=False,
    soft_hatch=False,
    step_layout=False,
):
    """Draw sorted 12L BERT-base latency bars (fastest-first)."""
    style_list = styles if styles is not None else _EXT128_STYLES
    items = []
    for k, lab, col, _mk, is_ours, is_std in style_list:
        m = rec.get(k)
        if m and m.get("time_s") is not None:
            items.append((float(m["time_s"]), k, lab, col, is_ours, is_std))
    if not items:
        if step_layout:
            ax.set_facecolor("#fafbfc")
            ax.set_xticks([0.5])
            ax.set_xticklabels([" "], fontsize=7.5)
            ax.set_yticks([])
            ax.tick_params(axis="both", length=0)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#cfd4dc")
                sp.set_linestyle("--")
                sp.set_linewidth(0.75)
            ax.grid(False)
            ax.set_xlabel(
                "12L BERT-base time (s, log)"
                if log_scale
                else "12L BERT-base time (s)",
                fontsize=8.2,
                color=MUTED,
            )
            ax.text(
                0.5,
                0.5,
                "Pending run",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=8.5,
                color=MUTED,
            )
            ax.set_title(title, fontsize=8.8, fontweight="bold")
            return
        ax.text(
            0.5,
            0.5,
            "Pending run",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8,
            color=MUTED,
        )
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        _style(ax)
        return

    items.sort(key=lambda it: it[0])
    y = np.arange(len(items))
    vals = [it[0] for it in items]

    if log_scale:
        pos_vals = [v for v in vals if v > 0]
        min_v = min(pos_vals) if pos_vals else 1e-2
        max_v = max(vals) if vals else 1.0
        xmin = 10.0 ** math.floor(math.log10(min_v) - 0.35)
        xmax = max(
            max_v * (11.5 if step_layout else 8.5),
            xmin * 100.0,
        )
        for idx, (val, _k, _lab, col, _is_ours, is_std) in enumerate(items):
            bar_w = max(val - xmin, 0.0)
            if soft_hatch:
                if is_std:
                    ax.barh(
                        idx,
                        bar_w,
                        left=xmin,
                        height=0.64,
                        color=col,
                        alpha=0.92,
                        edgecolor=col,
                        linewidth=0.6,
                    )
                else:
                    rgb = np.array(matplotlib.colors.to_rgb(col))
                    fill_tint = tuple(0.13 * rgb + 0.87)
                    hatch_col = tuple(0.42 * rgb + 0.58)
                    ax.barh(
                        idx,
                        bar_w,
                        left=xmin,
                        height=0.64,
                        facecolor=fill_tint,
                        edgecolor=hatch_col,
                        linewidth=0.3,
                        hatch="///",
                    )
                    ax.barh(
                        idx,
                        bar_w,
                        left=xmin,
                        height=0.64,
                        facecolor="none",
                        edgecolor=col,
                        linewidth=1.15,
                    )
            else:
                ax.barh(
                    idx,
                    bar_w,
                    left=xmin,
                    height=0.64,
                    color=col if is_std else "white",
                    edgecolor=col,
                    linewidth=0.5 if is_std else 1.3,
                    hatch="" if is_std else "////",
                )
            if val < 0.2:
                lbl = f"{val * 1000:.0f}ms"
            elif val >= 100:
                lbl = f"{val:.1f}s"
            else:
                lbl = f"{val:.2f}s"
            x_lbl = max(val, xmin) * (
                (xmax / xmin) ** (0.024 if step_layout else 0.022)
            )
            ax.text(
                x_lbl,
                idx,
                lbl,
                va="center",
                ha="left",
                fontsize=7.2 if step_layout else 6.4,
                color=INK,
                fontweight="bold" if _is_ours else "normal",
            )
    else:
        outlier_cap = (
            vals[-2] * 1.45
            if len(vals) >= 3 and vals[-2] > 0 and vals[-1] > 4.0 * vals[-2]
            else None
        )
        plot_vals = (
            [min(v, outlier_cap) for v in vals]
            if outlier_cap is not None
            else vals
        )
        max_v = max(plot_vals)

        for idx, (pv, (val, _k, _lab, col, is_ours, is_std)) in enumerate(
            zip(plot_vals, items, strict=True)
        ):
            bar = ax.barh(
                idx,
                pv,
                height=0.64,
                color=col if is_std else "white",
                edgecolor=col,
                linewidth=0.5 if is_std else 1.3,
                hatch="" if is_std else "////",
            )[0]
            by = bar.get_y()
            bh = bar.get_height()
            if outlier_cap is not None and val > outlier_cap:
                bx = pv * 0.84
                dx = max_v * 0.032
                for off in (-dx * 0.65, dx * 0.65):
                    ax.plot(
                        [bx + off - dx * 0.5, bx + off + dx * 0.5],
                        [by - bh * 0.08, by + bh * 1.08],
                        color="white",
                        linewidth=2.2,
                        zorder=5,
                    )
                    ax.plot(
                        [bx + off - dx * 0.5, bx + off + dx * 0.5],
                        [by - bh * 0.08, by + bh * 1.08],
                        color=INK,
                        linewidth=0.8,
                        zorder=6,
                    )
            if val < 0.2:
                lbl = f"{val * 1000:.0f}ms"
            elif val >= 100:
                lbl = f"{val:.1f}s"
            else:
                lbl = f"{val:.2f}s"
            ax.text(
                pv + max_v * 0.03,
                by + bh / 2,
                lbl,
                va="center",
                ha="left",
                fontsize=7.2 if step_layout else 6.4,
                color=INK,
                fontweight="bold" if is_ours else "normal",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [it[2] for it in items], fontsize=7.6 if step_layout else 6.9
    )
    for tick, it in zip(ax.get_yticklabels(), items, strict=True):
        if it[4]:
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    if log_scale:
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        e_lo = int(math.ceil(math.log10(xmin) - 1e-9))
        e_hi = int(math.floor(math.log10(xmax) + 1e-9))
        xticks = [10.0**e for e in range(e_lo, e_hi + 1)]
        if len(xticks) >= 2:
            ax.set_xticks(xticks)
            ax.set_xticklabels(
                [
                    "1k" if e == 3 else f"{10.0**e:g}"
                    for e in range(e_lo, e_hi + 1)
                ],
                fontsize=7.5 if step_layout else 7.4,
            )
        ax.minorticks_off()
        ax.set_xlabel(
            "12L BERT-base time (s, log)",
            fontsize=8.2,
        )
    else:
        ax.set_xlim(0, max_v * (1.46 if outlier_cap is not None else 1.38))
        ax.xaxis.set_major_locator(
            matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
        )
        ax.tick_params(axis="x", labelsize=7.5 if step_layout else 7.4)
        ax.set_xlabel("12L BERT-base time (s)", fontsize=8.2)
    ax.set_title(title, fontsize=8.8 if step_layout else 8.2, fontweight="bold")
    _style(ax)
    ax.grid(False, axis="y")


def plot_fig_external_tradeoff(
    results_dir=None,
    filename="fig_external_tradeoff.pdf",
    styles=None,
    prefer_local_when_no_wan=False,
    include_rounds=True,
    lan_wan_only=False,
    log_bars=False,
    show_whiskers=True,
    neutral_fail_band=False,
    soft_hatch=False,
    step_layout=False,
):
    """12L BERT-base (L=128): PriX (+_prob) vs official artifacts."""
    style_list = styles if styles is not None else _EXT128_STYLES
    rdir = results_dir or RESULTS
    cpu_by_prof = _load_ext128_backend(rdir, "cpu")
    gpu_by_prof = _load_ext128_backend(rdir, "gpu")

    backends = []
    for hw_lbl, bp in (("CPU", cpu_by_prof), ("GPU", gpu_by_prof)):
        has_data = (
            (bp.get("lan") or bp.get("wan"))
            if lan_wan_only
            else (bp.get("lan") or bp.get("wan") or bp.get("local"))
        )
        if has_data:
            backends.append((hw_lbl, bp))
    if not backends:
        return False

    # Merge accuracy + rounds + online traffic across available profiles.
    # Prefer CPU accuracy (where SIGMA outputs float64 MAE/NMAE) and keep GPU
    # SIGMA rounds (if reported) instead of overwriting with CPU unbatched.
    merged = {}
    sigma_has_gpu_rounds = False
    merge_profs = ("wan", "lan") if lan_wan_only else ("wan", "lan", "local")
    for hw_lbl, bp in backends:
        for prof in merge_profs:
            for k, m in (bp.get(prof) or {}).items():
                cur = merged.setdefault(k, {})
                for fld, val in m.items():
                    if val is None:
                        continue
                    if hw_lbl == "CPU":
                        cur[fld] = val
                    elif cur.get(fld) is None or (
                        k == "sigma_official" and fld == "rounds"
                    ):
                        cur[fld] = val
                        if k == "sigma_official" and fld == "rounds":
                            sigma_has_gpu_rounds = True

    pt_keys = ("curl_official", "shaft_official", "crypten_official")
    present_pt = [k for k in pt_keys if k in merged]
    pt_is_inline = bool(present_pt) and any(
        merged[k].get("time_offline_s") is None for k in present_pt
    )
    if not pt_is_inline and present_pt:
        style_list = [
            (k, lbl.rstrip("*") if k in pt_keys else lbl, col, mk, ours, std)
            for k, lbl, col, mk, ours, std in style_list
        ]

    # Load optional paper-reported reference numbers for online traffic panel
    # when FuseFSS GPU has not yet been measured on this host.
    paper_path = os.path.join(HERE, "external_paper_numbers.json")
    paper_refs = {}
    if os.path.isfile(paper_path):
        with open(paper_path) as f:
            paper_refs = (json.load(f) or {}).get("systems") or {}

    def _slot_bars(bp, hw_lbl, lbl_a, lbl_b):
        if lan_wan_only:
            return (
                (bp.get("lan") or {}, f"{lbl_a} Online LAN ({hw_lbl})"),
                (bp.get("wan") or {}, f"{lbl_b} Online WAN ({hw_lbl})"),
            )
        if (
            prefer_local_when_no_wan
            and not bp.get("wan")
            and bp.get("local")
            and bp.get("lan")
        ):
            return (
                (bp["local"], f"{lbl_a} Local ({hw_lbl})"),
                (bp["lan"], f"{lbl_b} Online LAN ({hw_lbl})"),
            )
        rec_a = bp.get("lan") or bp.get("local") or {}
        title_a = (
            f"{lbl_a} Online LAN ({hw_lbl})"
            if bp.get("lan")
            else f"{lbl_a} Local ({hw_lbl})"
        )
        return (rec_a, title_a), (
            bp.get("wan") or {},
            f"{lbl_b} Online WAN ({hw_lbl})",
        )

    rounds_cands = (
        (500, 1000, 2000, 4000, 8000)
        if step_layout
        else (250, 500, 1000, 2000, 4000, 8000)
    )
    online_cands = (
        (0.5, 1, 2, 4, 8)
        if step_layout
        else (0.03, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16)
    )

    if not include_rounds:
        if len(backends) >= 2:
            (hw0, bp0), (hw1, bp1) = backends[0], backends[1]
            (r0a, t0a), (r0b, t0b) = _slot_bars(bp0, hw0, "(b)", "(c)")
            (r1a, t1a), (r1b, t1b) = _slot_bars(bp1, hw1, "(d)", "(e)")
            fig = plt.figure(figsize=(7.0, 4.75), dpi=300)
            gs = fig.add_gridspec(2, 3, width_ratios=[1.22, 1.0, 1.0])
            ax_err = fig.add_subplot(gs[:, 0])
            _draw_ext128_err_scatter(
                ax_err,
                merged,
                "online_gb_1p",
                online_cands,
                "Online traffic / party (GB, log)",
                "(a) Error vs. online traffic",
                styles=style_list,
                show_whiskers=show_whiskers,
                neutral_fail_band=neutral_fail_band,
                step_layout=step_layout,
            )
            for ax_b, rec_b, ttl_b in (
                (fig.add_subplot(gs[0, 1]), r0a, t0a),
                (fig.add_subplot(gs[0, 2]), r0b, t0b),
                (fig.add_subplot(gs[1, 1]), r1a, t1a),
                (fig.add_subplot(gs[1, 2]), r1b, t1b),
            ):
                _draw_ext128_bars(
                    ax_b,
                    rec_b,
                    ttl_b,
                    styles=style_list,
                    log_scale=log_bars,
                    soft_hatch=soft_hatch,
                    step_layout=step_layout,
                )
            fig.tight_layout(
                w_pad=0.95, h_pad=1.1, rect=[0.0, 0.075, 0.99, 1.0]
            )
        else:
            hw0, bp0 = backends[0]
            (r0a, t0a), (r0b, t0b) = _slot_bars(bp0, hw0, "(b)", "(c)")
            fig, axes = plt.subplots(
                1,
                3,
                figsize=(6.8, 2.85),
                dpi=300,
                gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]},
            )
            _draw_ext128_err_scatter(
                axes[0],
                merged,
                "online_gb_1p",
                online_cands,
                "Online traffic / party (GB, log)",
                "(a) Error vs. online traffic",
                styles=style_list,
                show_whiskers=show_whiskers,
                neutral_fail_band=neutral_fail_band,
                step_layout=step_layout,
            )
            _draw_ext128_bars(
                axes[1],
                r0a,
                t0a,
                styles=style_list,
                log_scale=log_bars,
                soft_hatch=soft_hatch,
                step_layout=step_layout,
            )
            _draw_ext128_bars(
                axes[2],
                r0b,
                t0b,
                styles=style_list,
                log_scale=log_bars,
                soft_hatch=soft_hatch,
                step_layout=step_layout,
            )
            fig.tight_layout(w_pad=0.95, rect=[0.0, 0.115, 0.99, 1.0])
    elif len(backends) >= 2:
        (hw0, bp0), (hw1, bp1) = backends[0], backends[1]
        (r0a, t0a), (r0b, t0b) = _slot_bars(bp0, hw0, "(b)", "(c)")
        (r1a, t1a), (r1b, t1b) = _slot_bars(bp1, hw1, "(e)", "(f)")
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(7.2, 4.85) if step_layout else (7.4, 4.85),
            dpi=300,
            gridspec_kw={"width_ratios": [1.28, 1.05, 1.05]},
        )
        _draw_ext128_err_scatter(
            axes[0, 0],
            merged,
            "rounds",
            rounds_cands,
            "Total rounds (12L, log)",
            "(a) Error vs. rounds",
            styles=style_list,
            show_whiskers=show_whiskers,
            neutral_fail_band=neutral_fail_band,
            step_layout=step_layout,
        )
        _draw_ext128_bars(
            axes[0, 1],
            r0a,
            t0a,
            styles=style_list,
            log_scale=log_bars,
            soft_hatch=soft_hatch,
            step_layout=step_layout,
        )
        _draw_ext128_bars(
            axes[0, 2],
            r0b,
            t0b,
            styles=style_list,
            log_scale=log_bars,
            soft_hatch=soft_hatch,
            step_layout=step_layout,
        )
        _draw_ext128_err_scatter(
            axes[1, 0],
            merged,
            "online_gb_1p",
            online_cands,
            "Online traffic / party (GB, log)",
            "(d) Error vs. online traffic",
            styles=style_list,
            show_whiskers=show_whiskers,
            neutral_fail_band=neutral_fail_band,
            step_layout=step_layout,
        )
        _draw_ext128_bars(
            axes[1, 1],
            r1a,
            t1a,
            styles=style_list,
            log_scale=log_bars,
            soft_hatch=soft_hatch,
            step_layout=step_layout,
        )
        _draw_ext128_bars(
            axes[1, 2],
            r1b,
            t1b,
            styles=style_list,
            log_scale=log_bars,
            soft_hatch=soft_hatch,
            step_layout=step_layout,
        )
        if step_layout:
            fig.tight_layout(
                w_pad=1.15, h_pad=1.15, rect=[0.0, 0.075, 0.99, 1.0]
            )
        else:
            fig.tight_layout(
                w_pad=0.9, h_pad=1.05, rect=[0.0, 0.065, 0.99, 1.0]
            )
    else:
        hw0, bp0 = backends[0]
        (r0a, t0a), (r0b, t0b) = _slot_bars(bp0, hw0, "(b)", "(d)")
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(6.8, 4.65) if step_layout else (7.2, 4.75),
            dpi=300,
            gridspec_kw={"width_ratios": [1.18, 1.0]},
        )
        _draw_ext128_err_scatter(
            axes[0, 0],
            merged,
            "rounds",
            rounds_cands,
            "Total rounds (12L, log)",
            "(a) Error vs. rounds",
            styles=style_list,
            show_whiskers=show_whiskers,
            neutral_fail_band=neutral_fail_band,
            step_layout=step_layout,
        )
        _draw_ext128_bars(
            axes[0, 1],
            r0a,
            t0a,
            styles=style_list,
            log_scale=log_bars,
            soft_hatch=soft_hatch,
            step_layout=step_layout,
        )
        _draw_ext128_err_scatter(
            axes[1, 0],
            merged,
            "online_gb_1p",
            online_cands,
            "Online traffic / party (GB, log)",
            "(c) Error vs. online traffic",
            styles=style_list,
            show_whiskers=show_whiskers,
            neutral_fail_band=neutral_fail_band,
            step_layout=step_layout,
        )
        _draw_ext128_bars(
            axes[1, 1],
            r0b,
            t0b,
            styles=style_list,
            log_scale=log_bars,
            soft_hatch=soft_hatch,
            step_layout=step_layout,
        )
        if step_layout:
            fig.tight_layout(
                w_pad=1.15, h_pad=1.15, rect=[0.0, 0.075, 0.99, 1.0]
            )
        else:
            fig.tight_layout(
                w_pad=1.1, h_pad=1.05, rect=[0.0, 0.065, 0.99, 1.0]
            )

    # Annotate FuseFSS accuracy/paper reference and SIGMA CPU batching note.
    extra_notes = []
    fuse_rec = merged.get("fusefss_official")
    if (
        fuse_rec
        and fuse_rec.get("nmae") is None
        and fuse_rec.get("mae") is None
    ):
        extra_notes.append(
            "FuseFSS GPU: latency/traffic only (dummy-weight binary)."
        )
    elif "fusefss_official" not in merged and "fusefss_paper" in paper_refs:
        fp = paper_refs["fusefss_paper"]
        extra_notes.append(
            f"Paper ref.: FuseFSS GPU = {fp['online_gb_1p']:.2f} GB online"
            f" / {fp['key_gb_1p']:.1f} GB key."
        )
    if (
        include_rounds
        and "sigma_official" in merged
        and not sigma_has_gpu_rounds
    ):
        extra_notes.append("SIGMA CPU rounds unbatched.")
    pt_note = (
        "*PyTorch inline TFP (total time)."
        if pt_is_inline
        else ("PyTorch baselines: cached TFP online." if present_pt else "")
    )
    footer = (
        "Filled = standard trunc. (ARS / Step-ARS); open/hatched = TruncPr /"
        " local." + (f"  {pt_note}" if pt_note else "")
    )
    if extra_notes:
        footer = footer + "\n" + "  ".join(extra_notes)
    fig.text(
        0.5,
        0.008,
        footer,
        ha="center",
        va="bottom",
        fontsize=6.8 if step_layout else 6.4,
        color=MUTED,
        linespacing=1.25,
    )
    _save(fig, filename)
    return True


def plot_fig_step_external_tradeoff(
    results_dir=None, filename="fig_step_external_tradeoff.pdf"
):
    """12L BERT-base (L=128): PriX Step (+_prob) vs official artifacts."""
    return plot_fig_external_tradeoff(
        results_dir=results_dir,
        filename=filename,
        styles=_STEP_EXT128_STYLES,
        prefer_local_when_no_wan=False,
        include_rounds=False,
        lan_wan_only=True,
        log_bars=True,
        show_whiskers=False,
        neutral_fail_band=True,
        soft_hatch=True,
        step_layout=True,
    )


PARETO_FSS = ("spline", "grotto", "fusefss", "sigma", "wave")
PARETO_NONFSS = ("step", "curl", "shaft", "poly", "crypten")
PARETO_FIXED = ("shaft", "poly", "crypten")


def _load_pareto_backend(pareto_name, modes_name, hw_label):
    """Load one hardware backend's pareto sweeps plus fixed non-FSS defaults."""
    import variants_sweep

    d = load_json(pareto_name)
    if not d:
        return None
    style_keys = {k for k, *_ in PRESETS}
    modes_d = load_json(modes_name) if modes_name else None
    raw_items = []
    for name, entry in d.items():
        if name.startswith("_") or not isinstance(entry, dict):
            continue
        m = entry.get("models", {}).get("bert_base")
        if not m or not m.get("block_time_s"):
            continue
        preset, lvl = variants_sweep.sweep_level(name)
        if preset not in style_keys:
            continue
        raw_items.append((preset, lvl, m, entry.get("_env") or {}))
    if not raw_items:
        return None
    fixed_items = []
    if modes_d:
        seen_presets = {p for p, _, _, _ in raw_items}
        for preset in PARETO_FIXED:
            if preset in seen_presets:
                continue
            m = (modes_d.get(preset) or {}).get("models", {}).get("bert_base")
            if m and m.get("block_time_s"):
                fixed_items.append((preset, 0.0, m, {}))
    all_ms = [it[2] for it in raw_items + fixed_items]
    use_nmae = all(m.get("nmae") is not None for m in all_ms)
    err_key = "nmae" if use_nmae else "mae"

    curves = {}
    online_flags = []
    for preset, lvl, m, env in raw_items + fixed_items:
        ev = m.get(err_key)
        if ev is None:
            continue
        fev = float(ev)
        if not math.isfinite(fev) and not use_nmae:
            continue
        curves.setdefault(preset, []).append(
            (lvl, float(m["block_time_s"]), fev)
        )
        if "online_only" in env:
            online_flags.append(bool(env["online_only"]))
    if not any(len(v) >= 2 for v in curves.values()):
        return None
    is_online = bool(online_flags) and all(online_flags)
    xlbl = (
        f"{hw_label} online time per block (s)"
        if is_online
        else f"{hw_label} time per block (s)"
    )
    return (hw_label, xlbl, curves, use_nmae)


def _draw_pareto_panel(ax, keys, curves, style, y_cap=None):
    """Plot swept curves and fixed-preset markers on one Pareto subplot."""
    capped_pts = []
    for k in keys:
        pts = sorted(curves.get(k, []))
        if not pts:
            continue
        lab, col, mk, ls = style[k]
        xs = [p[1] for p in pts]
        raw_ys = [float(p[2]) for p in pts]
        if y_cap is not None:
            ys = [
                y_cap if (not math.isfinite(y) or y > y_cap) else y
                for y in raw_ys
            ]
            capped_idxs = [
                i
                for i, y in enumerate(raw_ys)
                if not math.isfinite(y) or y > y_cap
            ]
            if capped_idxs:
                ci = capped_idxs[-1]
                capped_pts.append((k, lab, col, xs[ci], raw_ys[ci]))
        else:
            ys = raw_ys
        if len(pts) >= 2:
            ax.plot(
                xs,
                ys,
                color=col,
                linestyle=ls,
                linewidth=2.0 if k in ("spline", "step") else 1.4,
                marker=mk,
                ms=3.6,
                markerfacecolor="white",
                markeredgecolor=col,
                markeredgewidth=0.9,
                label=lab,
                zorder=3,
            )
            base = [p for p in pts if p[0] == 0.0]
            if base:
                by = float(base[0][2])
                if y_cap is not None:
                    by = y_cap if (not math.isfinite(by) or by > y_cap) else by
                ax.plot(
                    [base[0][1]],
                    [by],
                    marker=mk,
                    ms=7.5,
                    color=col,
                    markeredgecolor="white",
                    markeredgewidth=0.9,
                    linestyle="none",
                    zorder=4,
                )
        else:
            ax.plot(
                xs,
                ys,
                marker=mk,
                ms=9.5 if mk == "*" else 8.0,
                color=col,
                markeredgecolor="white",
                markeredgewidth=0.35 if mk == "*" else 0.7,
                linestyle="none",
                label=lab,
                zorder=4,
            )
    if capped_pts:
        capped_pts.sort(key=lambda it: it[3])
        tiers = [(-6, 5), (-18, 12), (-4, -11), (-20, 19)]
        for i, (_k, lab, col, cx, raw_y) in enumerate(capped_pts):
            dx, dy = tiers[i % len(tiers)]
            ax.annotate(
                f"{lab} ({_fmt_nmae_cap(raw_y)})",
                (cx, y_cap),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.0,
                color=col,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.margins(x=0.07)
    ax.xaxis.set_major_locator(
        matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 3.0, 5.0))
    )
    ax.xaxis.set_minor_locator(
        matplotlib.ticker.LogLocator(subs=tuple(range(2, 10)))
    )
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    )
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_locator(
        matplotlib.ticker.LogLocator(subs=tuple(range(2, 10)))
    )
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, which="major", color="#cccccc", linewidth=0.65)
    ax.grid(True, which="minor", color="#ebebeb", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)
    return bool(capped_pts)


def _load_cpu_tpu_pairs(keys):
    """Load paired `(tpu_s, cpu_s, k, lab, col)` BERT-base block timings."""
    cpu = load_json("fss_modes_cpu.json")
    tpu = load_json("fss_modes_tpu.json")
    if not (cpu and tpu):
        return None
    meta = {k: (lab, col) for k, lab, col, _, _ in PRESETS}
    pairs = []
    for k in keys:
        cm = (cpu.get(k) or {}).get("models", {}).get("bert_base")
        tm = (tpu.get(k) or {}).get("models", {}).get("bert_base")
        if not (cm and tm):
            continue
        cs = cm.get("block_time_s")
        ts = tm.get("block_time_s")
        if cs and ts and cs > 0 and ts > 0:
            lab, col = meta[k]
            pairs.append((float(ts), float(cs), k, lab, col))
    if len(pairs) < 3:
        return None
    pairs.sort(key=lambda it: it[0])
    return pairs


def _draw_cpu_vs_tpu_bars(ax, pairs, title, bold_key=None):
    """Draw paired horizontal CPU vs TPU block-time bars (fastest TPU first)."""
    y = np.arange(len(pairs))
    h = 0.36
    cpu_v = np.array([it[1] for it in pairs])
    tpu_v = np.array([it[0] for it in pairs])
    cols = [it[4] for it in pairs]

    ax.barh(
        y - h / 2,
        cpu_v,
        height=h,
        color="#c2c6ce",
        edgecolor="white",
        linewidth=0.4,
        label="CPU (f64, AES-NI)",
        zorder=3,
    )
    ax.barh(
        y + h / 2,
        tpu_v,
        height=h,
        color=cols,
        edgecolor="white",
        linewidth=0.4,
        zorder=3,
    )
    max_v = float(max(cpu_v.max(), tpu_v.max()))
    for idx, (ts, cs, k, _lab, _col) in enumerate(pairs):
        ratio = cs / ts
        is_bold = bold_key is not None and k == bold_key
        ax.text(
            max(cs, ts) + max_v * 0.025,
            idx,
            f"{ts:.2f}s ({ratio:.1f}\u00d7)",
            va="center",
            ha="left",
            fontsize=6.5,
            color=INK,
            fontweight="bold" if is_bold else "normal",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([it[3] for it in pairs], fontsize=7.2)
    if bold_key is not None:
        for tick, (_, _, k, _, _) in zip(
            ax.get_yticklabels(), pairs, strict=True
        ):
            if k == bold_key:
                tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max_v * 1.52)
    ax.xaxis.set_major_locator(
        matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
    )
    ax.tick_params(axis="x", labelsize=7.4)
    ax.set_xlabel("Time per block (s, inline)", fontsize=8.0)
    ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left")
    _style(ax)
    ax.grid(False, axis="y")
    leg_handles = [
        matplotlib.patches.Patch(
            facecolor="#c2c6ce", edgecolor="white", label="CPU (AES-NI)"
        ),
        matplotlib.patches.Patch(
            facecolor="#555555",
            edgecolor="white",
            label="TPU (colored)",
        ),
    ]
    ax.legend(
        handles=leg_handles,
        loc="upper right",
        fontsize=6.3,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        borderpad=0.25,
        handlelength=1.2,
    )


def _load_real_weights_pareto(
    pareto_file="real_weights_pareto_cpu.json",
    rw_file="real_weights_cpu.json",
    model="qwen3_06b",
    layer="6",
):
    """Load real-checkpoint Pareto curves plus FSS/non-FSS defaults."""
    import variants_sweep

    d = load_json(pareto_file)
    variants = ((d or {}).get(model) or {}).get(str(layer), {}).get("variants")
    if not isinstance(variants, dict):
        return None
    style_keys = {k for k, *_ in PRESETS}
    curves = {}
    for name, r in variants.items():
        if not isinstance(r, dict):
            continue
        if not r.get("time_s") or not r.get("nmae"):
            continue
        preset, lvl = variants_sweep.sweep_level(name)
        if preset not in style_keys:
            continue
        curves.setdefault(preset, []).append(
            (lvl, float(r["time_s"]), float(r["nmae"]))
        )
    if not any(len(v) >= 2 for v in curves.values()):
        return None
    rw = load_json(rw_file)
    rw_vars = ((rw or {}).get(model) or {}).get(str(layer), {}).get("variants")
    if isinstance(rw_vars, dict):
        for preset in ("spline", "grotto", "wave", "sigma", "fusefss"):
            if preset in curves:
                continue
            r = rw_vars.get(preset)
            if isinstance(r, dict) and r.get("time_s") and r.get("nmae"):
                curves[preset] = [(0.0, float(r["time_s"]), float(r["nmae"]))]
    return curves


def plot_fig_pareto():
    """Combined 10-preset Pareto sweeps (incl. SplineX): BERT-base vs Qwen3.

    When real-checkpoint sweep data (`real_weights_pareto_cpu.json`) exists,
    pairs BERT-base layer-6 sweeps with Qwen3-0.6B layer-6 sweeps.
    Otherwise renders side-by-side CPU and GPU BERT-base sweeps (or a single
    CPU panel if GPU sweep results are absent).
    """
    cpu = _load_pareto_backend(
        "fss_pareto_cpu.json", "fss_modes_cpu.json", "CPU"
    )
    gpu = _load_pareto_backend(
        "fss_pareto_gpu_online.json", "fss_modes_gpu_online.json", "GPU"
    ) or _load_pareto_backend(
        "fss_pareto_gpu.json", "fss_modes_gpu.json", "GPU"
    )
    style = {k: (lab, col, mk, ls) for k, lab, col, mk, ls in PRESETS}
    all_keys = PARETO_FSS + PARETO_NONFSS

    def _add_fail_band(ax, any_capped):
        ylo, yhi = ax.get_ylim()
        yhi = max(yhi, 24.0 if any_capped else 0.9)
        ax.set_ylim(min(ylo, 1.5e-4), yhi)
        ax.axhspan(0.05, yhi, color="#fdf0f0", zorder=0)
        ax.axhline(
            0.05, color="#c0392b", linestyle="--", linewidth=0.95, zorder=2
        )
        ax.text(
            0.98,
            0.056,
            "0.05 (fail)",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#c0392b",
        )

    rw_curves = _load_real_weights_pareto()
    if rw_curves is not None and cpu is not None:
        _, _, cpu_curves, cpu_use_nmae = cpu
        fig, axes = plt.subplots(
            1, 2, figsize=(7.2, 2.85), dpi=300, squeeze=False
        )
        axes_row = axes[0]

        cap0 = _draw_pareto_panel(
            axes_row[0],
            all_keys,
            cpu_curves,
            style,
            y_cap=5.0 if cpu_use_nmae else None,
        )
        if cpu_use_nmae:
            axes_row[0].set_title(
                "(a) Real checkpoint (BERT-base, layer 6)",
                fontsize=8.5,
                fontweight="bold",
                loc="left",
            )
            axes_row[0].set_xlabel("CPU time per block (s)", fontsize=8.0)
            axes_row[0].set_ylabel("Layer-6 NMAE", fontsize=8.0)
            _add_fail_band(axes_row[0], cap0)
        else:
            axes_row[0].set_title(
                r"(a) Synthetic BERT-base ($N(0,1)$ inputs)",
                fontsize=8.5,
                fontweight="bold",
                loc="left",
            )
            axes_row[0].set_xlabel("CPU time per block (s)", fontsize=8.0)
            axes_row[0].set_ylabel("Block MAE", fontsize=8.0)

        cap1 = _draw_pareto_panel(
            axes_row[1], all_keys, rw_curves, style, y_cap=5.0
        )
        axes_row[1].set_title(
            "(b) Real checkpoint (Qwen3-0.6B, layer 6)",
            fontsize=8.5,
            fontweight="bold",
            loc="left",
        )
        axes_row[1].set_xlabel("CPU time per layer (s)", fontsize=8.0)
        axes_row[1].set_ylabel("Layer-6 NMAE", fontsize=8.0)
        _add_fail_band(axes_row[1], cap1)
        curl_pts = sorted(rw_curves.get("curl", []))
        if curl_pts and not cap1 and curl_pts[-1][2] < 4.5:
            tx, ty = curl_pts[-1][1], curl_pts[-1][2]
            axes_row[1].annotate(
                "Curl (16x LUT sweep):\ndomain clipped",
                xy=(tx, ty),
                xytext=(5.1, 0.115),
                fontsize=6.5,
                color="#9e3059",
                ha="left",
                va="center",
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#9e3059",
                    "lw": 0.75,
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
            )

        handles, labels = axes_row[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=5,
            frameon=False,
            fontsize=7.4,
            columnspacing=0.95,
            handletextpad=0.35,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.84], w_pad=1.2)
        _save(fig, "fig_pareto.pdf")
        return True

    backends = [b for b in (cpu, gpu) if b is not None]
    if not backends:
        return False
    if len(backends) == 2:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(7.2, 2.85),
            dpi=300,
            sharey=True,
            squeeze=False,
        )
        axes_row = axes[0]
        tags = ("(a)", "(b)")
        for c, (hw_lbl, xlbl, curves, u_nmae) in enumerate(backends):
            ax = axes_row[c]
            cap = _draw_pareto_panel(
                ax, all_keys, curves, style, y_cap=5.0 if u_nmae else None
            )
            ax.set_title(
                f"{tags[c]} Real checkpoint ({hw_lbl}, BERT-base L6)"
                if u_nmae
                else f"{tags[c]} Resolution sweeps ({hw_lbl})",
                fontsize=8.5,
                fontweight="bold",
                loc="left",
            )
            ax.set_xlabel(xlbl, fontsize=8.0)
            if c == 0:
                ax.set_ylabel(
                    "Layer-6 NMAE" if u_nmae else "Block MAE", fontsize=8.0
                )
            if u_nmae:
                _add_fail_band(ax, cap)
        handles, labels = axes_row[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=5,
            frameon=False,
            fontsize=7.4,
            columnspacing=0.95,
            handletextpad=0.35,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.84], w_pad=1.1)
    else:
        hw_lbl, xlbl, curves, u_nmae = backends[0]
        fig, axes = plt.subplots(
            1, 1, figsize=(4.8, 3.05), dpi=300, squeeze=False
        )
        ax0 = axes[0, 0]
        cap = _draw_pareto_panel(
            ax0, all_keys, curves, style, y_cap=5.0 if u_nmae else None
        )
        ax0.set_title(
            f"Real checkpoint ({hw_lbl}, BERT-base L6)"
            if u_nmae
            else f"Resolution sweeps ({hw_lbl})",
            fontsize=8.5,
            fontweight="bold",
            loc="left",
        )
        ax0.set_xlabel(xlbl, fontsize=8.0)
        ax0.set_ylabel("Layer-6 NMAE" if u_nmae else "Block MAE", fontsize=8.0)
        if u_nmae:
            _add_fail_band(ax0, cap)
        handles, labels = ax0.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=5,
            frameon=False,
            fontsize=7.0,
            columnspacing=0.75,
            handletextpad=0.3,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.84])
    _save(fig, "fig_pareto.pdf")
    return True


TRUNC_PROB_FSS = ("spline", "fusefss", "wave", "grotto", "sigma")
TRUNC_PROB_NONFSS = ("step", "curl", "shaft", "poly", "crypten")
TRUNC_PROB_MARKS = {
    "spline": "*",
    "fusefss": "*",
    "curl": "\u2020",
    "shaft": "\u2020",
    "poly": "\u2020",
    "crypten": "\u2020",
}


def _draw_dumbbell_panel(ax, rows, getter, fmt_label, ticks, xlim, title, xlab):
    """Draw one horizontal log-scale std -> *_prob dumbbell panel."""
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [f"{t:g}" for t in ticks],
        fontsize=7.6,
    )
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(True, axis="x", which="major", linestyle=":", alpha=0.65)
    ax.grid(False, axis="y")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    for y, key, col, m_std, m_prb in rows:
        vs = getter(m_std)
        vp = getter(m_prb)
        if not vs or not vp or vs <= 0 or vp <= 0:
            continue
        is_spline = key == "spline"
        lw = 1.9 if is_spline else 1.45
        ms = 5.4 if is_spline else 4.8

        log_diff = abs(np.log10(vs) - np.log10(vp))
        if log_diff > 0.008:
            ax.plot(
                [vs, vp],
                [y, y],
                color=col,
                linewidth=lw,
                zorder=3,
            )

        if log_diff <= 0.008:
            # Coincident markers: concentric open ring + inner filled dot.
            ax.plot(
                vp,
                y,
                marker="o",
                markersize=ms + 0.6,
                markerfacecolor="white",
                markeredgecolor=col,
                markeredgewidth=1.35 if is_spline else 1.2,
                linestyle="none",
                zorder=5 if is_spline else 4,
            )
            ax.plot(
                vs,
                y,
                marker="o",
                markersize=ms * 0.48,
                color=col,
                linestyle="none",
                zorder=6 if is_spline else 5,
            )
        else:
            ax.plot(
                vs,
                y,
                marker="o",
                markersize=ms,
                color=col,
                markeredgecolor="white",
                markeredgewidth=0.5,
                linestyle="none",
                zorder=5 if is_spline else 4,
            )
            ax.plot(
                vp,
                y,
                marker="o",
                markersize=ms,
                markerfacecolor="white",
                markeredgecolor=col,
                markeredgewidth=1.4 if is_spline else 1.25,
                linestyle="none",
                zorder=6 if is_spline else 5,
            )

        txt, muted = fmt_label(vs, vp)
        ax.annotate(
            txt,
            (max(vs, vp), y),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=7.0,
            fontweight="bold" if (is_spline and not muted) else "normal",
            color=MUTED if muted else INK,
            zorder=7,
        )

    ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=5)
    ax.set_xlabel(xlab, fontsize=8.0)


def _dumbbell_log_axis(rows, getter, candidates, left_pad=0.72, right_pad=2.0):
    """Compute log-scale `(ticks, xlim)` with room for right-hand labels."""
    vals = []
    for _, _, _, m_std, m_prb in rows:
        for m in (m_std, m_prb):
            v = getter(m)
            if v and v > 0:
                vals.append(float(v))
    lo = min(vals) * left_pad
    hi = max(vals) * right_pad
    ticks = [t for t in candidates if lo * 0.95 <= t <= hi * 0.92]
    if len(ticks) < 2:
        ticks = [t for t in candidates if lo * 0.6 <= t <= hi * 1.1]
    return tuple(ticks), (lo, hi)


def _plot_trunc_prob(include_spline=True, filename="fig_trunc_prob.pdf"):
    """Standard vs cutoff-revealing TruncPr (*_prob) dumbbell on BERT-base."""
    d = load_json("fss_ablation_cpu.json")
    lan = load_json("fss_net_lan_cpu.json")
    wan = load_json("fss_net_wan_cpu.json")
    if not (d and lan and wan):
        return False

    meta = {k: (lab, col) for k, lab, col, _, _ in PRESETS}
    fss_keys = (
        TRUNC_PROB_FSS
        if include_spline
        else tuple(k for k in TRUNC_PROB_FSS if k != "spline")
    )
    ordered = list(fss_keys) + list(TRUNC_PROB_NONFSS)
    pairs = []
    for k in ordered:
        kp = f"{k}_prob"
        m_std = d.get(k, {}).get("models", {}).get("bert_base")
        m_prb = d.get(kp, {}).get("models", {}).get("bert_base")
        lan_std = lan.get(k, {}).get("models", {}).get("bert_base")
        lan_prb = lan.get(kp, {}).get("models", {}).get("bert_base")
        wan_std = wan.get(k, {}).get("models", {}).get("bert_base")
        wan_prb = wan.get(kp, {}).get("models", {}).get("bert_base")
        if not (
            m_std and m_prb and lan_std and lan_prb and wan_std and wan_prb
        ):
            continue
        if not (
            m_std.get("key_bytes_1p_l128")
            and m_prb.get("key_bytes_1p_l128")
            and m_std.get("block_rounds")
            and m_prb.get("block_rounds")
            and lan_std.get("block_time_s")
            and lan_prb.get("block_time_s")
            and wan_std.get("block_time_s")
            and wan_prb.get("block_time_s")
        ):
            continue
        rec_std = {
            "key_bytes_1p_l128": m_std["key_bytes_1p_l128"],
            "block_rounds": m_std["block_rounds"],
            "lan_time_s": lan_std["block_time_s"],
            "wan_time_s": wan_std["block_time_s"],
        }
        rec_prb = {
            "key_bytes_1p_l128": m_prb["key_bytes_1p_l128"],
            "block_rounds": m_prb["block_rounds"],
            "lan_time_s": lan_prb["block_time_s"],
            "wan_time_s": wan_prb["block_time_s"],
        }
        lab, col = meta[k]
        pairs.append(
            (k, lab + TRUNC_PROB_MARKS.get(k, ""), col, rec_std, rec_prb)
        )
    if len(pairs) < 2:
        return False

    # Optional accelerator LAN/WAN rows (GPU, TPU) matching the same presets.
    extra_nets = []
    for dev_tag, hw_lbl in (("gpu", "GPU"), ("tpu", "TPU")):
        lan_a = load_json(f"fss_net_lan_{dev_tag}.json")
        wan_a = load_json(f"fss_net_wan_{dev_tag}.json")
        if not (lan_a and wan_a):
            continue
        ok_all = True
        per_k = {}
        for k, *_ in pairs:
            kp = f"{k}_prob"
            ls = (lan_a.get(k) or {}).get("models", {}).get("bert_base")
            lp = (lan_a.get(kp) or {}).get("models", {}).get("bert_base")
            ws = (wan_a.get(k) or {}).get("models", {}).get("bert_base")
            wp = (wan_a.get(kp) or {}).get("models", {}).get("bert_base")
            if not (
                ls
                and lp
                and ws
                and wp
                and ls.get("block_time_s")
                and lp.get("block_time_s")
                and ws.get("block_time_s")
                and wp.get("block_time_s")
            ):
                ok_all = False
                break
            per_k[k] = (
                {
                    "lan_time_s": ls["block_time_s"],
                    "wan_time_s": ws["block_time_s"],
                },
                {
                    "lan_time_s": lp["block_time_s"],
                    "wan_time_s": wp["block_time_s"],
                },
            )
        if ok_all:
            extra_nets.append((hw_lbl, per_k))

    fss_set = set(TRUNC_PROB_FSS)
    fss_rows = [p for p in pairs if p[0] in fss_set]
    non_rows = [p for p in pairs if p[0] not in fss_set]

    # Assign y-coordinates from top to bottom with a clear group gap.
    gap = 1.0 if (fss_rows and non_rows) else 0.0
    total_h = len(fss_rows) + len(non_rows) - 1 + gap
    rows = []
    yticks = []
    ylabels = []
    y_cur = total_h
    for k, lab, col, m_std, m_prb in fss_rows:
        rows.append((y_cur, k, col, m_std, m_prb))
        yticks.append(y_cur)
        ylabels.append(lab)
        y_cur -= 1.0
    div_y = y_cur + 0.5 - gap / 2.0 if (fss_rows and non_rows) else None
    y_cur -= gap
    for k, lab, col, m_std, m_prb in non_rows:
        rows.append((y_cur, k, col, m_std, m_prb))
        yticks.append(y_cur)
        ylabels.append(lab)
        y_cur -= 1.0

    n_rows = 2 + len(extra_nets)
    fig_h = 5.4 if n_rows == 2 else (7.6 if n_rows == 3 else 9.6)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(7.15, fig_h), dpi=300, sharey=True
    )

    def _fmt_ratio(vs, vp):
        r = vs / vp
        return f"{r:.2f}\u00d7" if r < 1.05 else f"{r:.1f}\u00d7", r < 1.05

    def _fmt_rds(vs, vp):
        pct = 100.0 * (vp - vs) / vs
        if abs(pct) < 0.5:
            return "0%", True
        return f"{pct:+.0f}%", False

    lan_ticks, lan_xlim = _dumbbell_log_axis(
        rows,
        lambda m: m["lan_time_s"],
        (0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
    )
    wan_ticks, wan_xlim = _dumbbell_log_axis(
        rows,
        lambda m: m["wan_time_s"],
        (1, 2, 5, 10, 20, 40, 80),
        right_pad=2.1,
    )

    _draw_dumbbell_panel(
        axes[0, 0],
        rows,
        lambda m: m["key_bytes_1p_l128"] / 1e9,
        _fmt_ratio,
        (0.25, 0.5, 1, 2, 4, 8, 16),
        (0.17, 32.0),
        "(a) Key size / party",
        "GB per block (log)",
    )
    _draw_dumbbell_panel(
        axes[0, 1],
        rows,
        lambda m: m["block_rounds"],
        _fmt_rds,
        (40, 60, 100, 200, 400),
        (35.0, 820.0),
        "(b) Online rounds",
        "Rounds per block (log)",
    )
    _draw_dumbbell_panel(
        axes[1, 0],
        rows,
        lambda m: m["lan_time_s"],
        _fmt_ratio,
        lan_ticks,
        lan_xlim,
        "(c) Online LAN (CPU)",
        "Seconds per block (log)",
    )
    _draw_dumbbell_panel(
        axes[1, 1],
        rows,
        lambda m: m["wan_time_s"],
        _fmt_ratio,
        wan_ticks,
        wan_xlim,
        "(d) Online WAN (CPU)",
        "Seconds per block (log)",
    )

    extra_letters = (("(e)", "(f)"), ("(g)", "(h)"))
    for idx, (hw_lbl, per_k) in enumerate(extra_nets[:2]):
        r_idx = 2 + idx
        e_rows = [
            (yc, k, col, per_k[k][0], per_k[k][1]) for yc, k, col, _, _ in rows
        ]
        el_ticks, el_xlim = _dumbbell_log_axis(
            e_rows,
            lambda m: m["lan_time_s"],
            (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
        )
        ew_ticks, ew_xlim = _dumbbell_log_axis(
            e_rows,
            lambda m: m["wan_time_s"],
            (1, 2, 5, 10, 20, 40, 80),
            right_pad=2.1,
        )
        ll, lr = extra_letters[idx]
        _draw_dumbbell_panel(
            axes[r_idx, 0],
            e_rows,
            lambda m: m["lan_time_s"],
            _fmt_ratio,
            el_ticks,
            el_xlim,
            f"{ll} Online LAN ({hw_lbl})",
            "Seconds per block (log)",
        )
        _draw_dumbbell_panel(
            axes[r_idx, 1],
            e_rows,
            lambda m: m["wan_time_s"],
            _fmt_ratio,
            ew_ticks,
            ew_xlim,
            f"{lr} Online WAN ({hw_lbl})",
            "Seconds per block (log)",
        )

    for r_idx in range(n_rows):
        ax_l, ax_r = axes[r_idx, 0], axes[r_idx, 1]
        ax_l.set_yticks(yticks)
        ax_l.set_yticklabels(ylabels, fontsize=8.0)
        for tick_lbl, (_, k, _, _, _) in zip(
            ax_l.get_yticklabels(), rows, strict=True
        ):
            if k == "spline":
                tick_lbl.set_fontweight("bold")
        ax_l.set_ylim(-0.65, total_h + 0.65)
        ax_r.tick_params(axis="y", length=0)

    if div_y is not None:
        for ax in axes.flat:
            ax.axhline(
                div_y,
                color="#bbbbbb",
                linestyle="--",
                linewidth=0.8,
                zorder=1,
            )
        for r_idx in range(n_rows):
            ax_l = axes[r_idx, 0]
            ax_l.text(
                0.02,
                (div_y + 0.65 + 0.14) / (total_h + 1.3),
                "FSS (2PC)",
                transform=ax_l.transAxes,
                fontsize=6.8,
                color="#666666",
                style="italic",
                va="bottom",
                ha="left",
            )
            ax_l.text(
                0.02,
                (div_y + 0.65 - 0.16) / (total_h + 1.3),
                "Non-FSS (N-PC)",
                transform=ax_l.transAxes,
                fontsize=6.8,
                color="#666666",
                style="italic",
                va="top",
                ha="left",
            )

    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            markersize=5.4,
            color="#444444",
            markeredgecolor="white",
            markeredgewidth=0.5,
            linestyle="none",
            label=(
                r"Standard preset "
                r"($\Pi^{\mathrm{ARS}}$ / $\Pi_{\mathsf{Trunc}}$)"
            ),
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            markersize=5.4,
            markerfacecolor="white",
            markeredgecolor="#444444",
            markeredgewidth=1.35,
            linestyle="none",
            label=r"Cutoff-revealing (*_prob, $\mathsf{TruncPr}$)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.995),
        ncol=2,
        frameon=False,
        fontsize=8.0,
        handletextpad=0.35,
        columnspacing=1.4,
    )
    top_rect = 0.945 if n_rows == 2 else (0.962 if n_rows == 3 else 0.970)
    fig.tight_layout(rect=[0, 0, 1, top_rect], w_pad=0.9, h_pad=1.0)
    _save(fig, filename)
    return True


def plot_fig_trunc_prob():
    """Standard vs TruncPr (*_prob) dumbbell (10 presets incl. SplineX)."""
    return _plot_trunc_prob(include_spline=True, filename="fig_trunc_prob.pdf")


def plot_fig_prix_trunc_prob():
    """Standard vs TruncPr (*_prob) dumbbell (PriX 9 presets, no SplineX)."""
    return _plot_trunc_prob(
        include_spline=False, filename="fig_prix_trunc_prob.pdf"
    )


def _draw_compile_panel(ax, c_rows, title, show_legend=True):
    """Draw cold compile vs cached startup vs steady-state bars (log scale)."""
    y1 = np.arange(len(c_rows))
    cold_v = np.array([float(r["cold_s"]) for _, r in c_rows])
    warm_v = np.array([float(r["warm_cache_s"]) for _, r in c_rows])
    stdy_v = np.array([float(r["steady_s"]) for _, r in c_rows])
    pos_vals = np.concatenate([cold_v, warm_v, stdy_v])
    pos_vals = pos_vals[pos_vals > 0]
    min_t1 = float(pos_vals.min()) if pos_vals.size else 0.1
    max_t1 = float(cold_v.max()) if cold_v.size else 1.0
    x_min = (
        0.1 if min_t1 >= 0.15 else (0.05 if min_t1 >= 0.06 else min_t1 * 0.5)
    )
    x_max = max(max_t1 * 2.8, float(warm_v.max()) * 25.0)
    h1 = 0.25
    ax.barh(
        y1 - h1,
        np.maximum(cold_v - x_min, 0.0),
        left=x_min,
        height=h1,
        color="#e15759",
        edgecolor="white",
        label="Cold compile",
    )
    ax.barh(
        y1,
        np.maximum(warm_v - x_min, 0.0),
        left=x_min,
        height=h1,
        color="#4e79a7",
        edgecolor="white",
        label="Cached start",
    )
    ax.barh(
        y1 + h1,
        np.maximum(stdy_v - x_min, 0.0),
        left=x_min,
        height=h1,
        color="#59a14f",
        edgecolor="white",
        label="Steady block",
    )
    ax.set_xscale("log")
    for idx, (_lab, r) in enumerate(c_rows):
        sp_x = float(r.get("cache_speedup_x", 0.0))
        cmb = float(r.get("cache_mb", 0.0))
        mb_str = f"{cmb:.0f} MB" if cmb >= 100.0 else f"{cmb:.1f} MB"
        warm_s = max(float(r["warm_cache_s"]), x_min)
        stdy_s = max(float(r["steady_s"]), x_min)
        ax.text(
            warm_s * 1.15,
            idx + 0.01,
            f"{sp_x:.1f}\u00d7 ({mb_str})",
            va="center",
            ha="left",
            fontsize=6.4,
            color="#2b4c70",
        )
        stdy_txt = f"{stdy_s:.2f}s" if stdy_s < 10.0 else f"{stdy_s:.1f}s"
        ax.text(
            stdy_s * 1.15,
            idx + h1 + 0.01,
            stdy_txt,
            va="center",
            ha="left",
            fontsize=6.3,
            color="#2c6b26",
        )
    ax.set_yticks(y1)
    ax.set_yticklabels([lab for lab, _ in c_rows], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(x_min, x_max)
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    )
    ax.set_xlabel("Time (s, log scale)", fontsize=8.2)
    ax.set_title(title, fontsize=8.4, fontweight="bold", loc="left")
    _style(ax)
    ax.grid(False, axis="y")
    if show_legend:
        ax.legend(
            loc="lower right",
            fontsize=6.6,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="none",
        )


def plot_fig_prix_systems():
    """Systems breakdown: dealer pipeline, CPU vs TPU blocks, XLA cache."""
    dealer = load_json("dealer_cpu.json")
    comp = load_json("compile_cpu.json")
    if not dealer or not comp:
        return False

    d_order = [
        ("curl", "Curl"),
        ("step", "PriX Step"),
        ("sigma", "SIGMA"),
        ("wave", "Wave"),
    ]
    d_rows = []
    for k, lab in d_order:
        rec = (dealer.get(f"{k}/bert_base") or {}).get("secure")
        if isinstance(rec, dict) and all(
            f in rec for f in ("gen_s", "recv_s", "online_s")
        ):
            d_rows.append((lab, rec))

    c_order = [
        ("step/bert_base", "PriX Step (L=128)"),
        ("step/bert_base_16", "PriX Step (L=16)"),
        ("sigma/bert_base", "SIGMA (L=128)"),
        ("sigma/bert_base_16", "SIGMA (L=16)"),
    ]
    runs = comp.get("runs") or {}
    c_rows = [
        (lab, runs[k]) for k, lab in c_order if isinstance(runs.get(k), dict)
    ]
    if not d_rows or not c_rows:
        return False

    comp_tpu = load_json("compile_tpu.json")
    tpu_runs = (comp_tpu or {}).get("runs") or {}
    c_tpu_rows = [
        (lab, tpu_runs[k])
        for k, lab in c_order
        if isinstance(tpu_runs.get(k), dict)
    ]
    prix_keys = tuple(k for k, *_ in PRESETS_NO_SPLINE)
    tpu_pairs = _load_cpu_tpu_pairs(prix_keys)

    def _draw_dealer(ax, title):
        y0 = np.arange(len(d_rows))
        gen_v = np.array([float(r["gen_s"]) for _, r in d_rows])
        rcv_v = np.array([float(r["recv_s"]) for _, r in d_rows])
        on_v = np.array([float(r["online_s"]) for _, r in d_rows])
        h0 = 0.54
        ax.barh(
            y0,
            gen_v,
            height=h0,
            color="#4e79a7",
            edgecolor="white",
            label="Gen.",
        )
        ax.barh(
            y0,
            rcv_v,
            left=gen_v,
            height=h0,
            color="#f28e2b",
            edgecolor="white",
            label="Transfer",
        )
        ax.barh(
            y0,
            on_v,
            left=gen_v + rcv_v,
            height=h0,
            color="#59a14f",
            edgecolor="white",
            label="Online",
        )
        tots = gen_v + rcv_v + on_v
        max_t0 = float(tots.max())
        for idx, ((_lab, r), tot) in enumerate(zip(d_rows, tots, strict=True)):
            mb = float(r.get("bundle_mb_1p", 0.0))
            ax.text(
                tot + max_t0 * 0.025,
                idx,
                f"{tot:.1f}s ({mb / 1000:.2f} GB)",
                va="center",
                ha="left",
                fontsize=6.8,
                color=INK,
            )
        ax.set_yticks(y0)
        ax.set_yticklabels([lab for lab, _ in d_rows], fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlim(0, max_t0 * 1.50)
        ax.set_xlabel("Time per block (s)", fontsize=8.2)
        ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left")
        _style(ax)
        ax.grid(False, axis="y")
        ax.legend(
            loc="upper right",
            fontsize=6.8,
            frameon=True,
            facecolor="white",
            framealpha=0.88,
            edgecolor="none",
        )

    if c_tpu_rows and tpu_pairs:
        raw_tpu_lbl = str(
            ((comp_tpu or {}).get("_meta") or {}).get("label") or "TPU"
        ).strip()
        tpu_comp_lbl = "TPU" if raw_tpu_lbl.lower() == "tpu" else raw_tpu_lbl
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(7.2, 4.95),
            dpi=300,
            gridspec_kw={
                "width_ratios": [1.05, 1.0],
                "height_ratios": [1.18, 1.0],
            },
        )
        _draw_dealer(axes[0, 0], "(a) Dealer pipeline (CPU, L=128)")
        _draw_cpu_vs_tpu_bars(
            axes[0, 1],
            tpu_pairs,
            "(b) CPU vs. TPU block time (L=128)",
        )
        _draw_compile_panel(
            axes[1, 0],
            c_rows,
            "(c) XLA cold vs. cached (CPU)",
            show_legend=False,
        )
        _draw_compile_panel(
            axes[1, 1],
            c_tpu_rows,
            f"(d) XLA cold vs. cached ({tpu_comp_lbl})",
            show_legend=False,
        )
        handles, labels = axes[1, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.54, 0.005),
            ncol=3,
            frameon=False,
            fontsize=7.4,
            handletextpad=0.4,
            columnspacing=1.5,
        )
        fig.tight_layout(rect=[0, 0.055, 1, 1], w_pad=1.3, h_pad=1.2)
    elif c_tpu_rows:
        fig, (ax0, ax1, ax2) = plt.subplots(
            1,
            3,
            figsize=(7.2, 2.35),
            dpi=300,
            gridspec_kw={"width_ratios": [1.05, 1.0, 1.0]},
        )
        _draw_dealer(ax0, "(a) Dealer pipeline (CPU)")
        _draw_compile_panel(ax1, c_rows, "(b) XLA cache (CPU)")
        _draw_compile_panel(
            ax2, c_tpu_rows, "(c) XLA cache (TPU)", show_legend=False
        )
        fig.tight_layout(w_pad=1.1)
    else:
        fig, (ax0, ax1) = plt.subplots(
            1,
            2,
            figsize=(7.2, 2.35),
            dpi=300,
            gridspec_kw={"width_ratios": [1.05, 1.0]},
        )
        _draw_dealer(ax0, "(a) Dealer pipeline (BERT-base, L=128)")
        _draw_compile_panel(ax1, c_rows, "(b) XLA cold vs. cached startup")
        fig.tight_layout(w_pad=1.3)

    _save(fig, "fig_prix_systems.pdf")
    return True


def _draw_throughput_row(
    ax0, ax1, nets, pre_title, dec_title, show_xlabel=True, show_legend=True
):
    """Draw one backend's prefill + KV-cached decode scaling panels."""
    bs = (1, 4, 8, 16)
    xs = np.arange(len(bs))

    # Panel (a): Prefill throughput (tok/min)
    pre_models = [
        ("smollm2_135m", "SmolLM2-135M", "#1baf7a", "o"),
        ("bert_base", "BERT-base", "#2a78d6", "s"),
    ]
    pre_links = [("lan", "LAN", "-"), ("wan", "WAN", "--")]
    max_pre = 0.0
    for m_key, m_lab, col, mk in pre_models:
        for n_key, n_lab, ls in pre_links:
            grid = (
                ((nets.get(n_key) or {}).get("prefill") or {})
                .get(m_key, {})
                .get("grid")
            )
            if not isinstance(grid, dict):
                continue
            best_vals, m1_vals = [], []
            for b in bs:
                cand = [
                    float(grid[f"B={b},M={m}"]["tokens_per_min"])
                    for m in (1, 2, 4)
                    if isinstance(grid.get(f"B={b},M={m}"), dict)
                    and "tokens_per_min" in grid[f"B={b},M={m}"]
                ]
                best_vals.append(max(cand) if cand else np.nan)
                c1 = grid.get(f"B={b},M=1")
                m1_vals.append(
                    float(c1["tokens_per_min"])
                    if isinstance(c1, dict) and "tokens_per_min" in c1
                    else np.nan
                )
            arr_b = np.asarray(best_vals, float)
            if np.all(np.isnan(arr_b)):
                continue
            max_pre = max(max_pre, float(np.nanmax(arr_b)))
            ax0.plot(
                xs,
                arr_b,
                color=col,
                linestyle=ls,
                marker=mk,
                ms=4.5,
                lw=1.8,
                label=f"{m_lab} ({n_lab})",
                zorder=4,
            )
            if n_key == "wan":
                arr_1 = np.asarray(m1_vals, float)
                ax0.plot(
                    xs,
                    arr_1,
                    color=col,
                    linestyle=":",
                    marker=mk,
                    ms=3.5,
                    markerfacecolor="white",
                    lw=1.1,
                    alpha=0.8,
                    zorder=3,
                )
                ax0.fill_between(
                    xs, arr_1, arr_b, color=col, alpha=0.14, zorder=2
                )
    ax0.plot(
        [], [], color=INK, linestyle=":", lw=1.1, label="WAN M=1 (unpipelined)"
    )
    ax0.set_xticks(xs)
    ax0.set_xticklabels([str(b) for b in bs], fontsize=7.8)
    ax0.set_ylim(0, max(100.0, max_pre * 1.15))
    if show_xlabel:
        ax0.set_xlabel("Batch size B", fontsize=8.2)
    ax0.set_ylabel("Prefill throughput (tok/min)", fontsize=8.2)
    ax0.set_title(pre_title, fontsize=8.5, fontweight="bold", loc="left")
    _style(ax0)
    if show_legend:
        ax0.legend(
            loc="center",
            bbox_to_anchor=(0.54, 0.43),
            ncol=2,
            fontsize=5.5,
            columnspacing=0.8,
            handlelength=1.5,
            borderpad=0.25,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="none",
        )

    # Panel (b): KV-cached decode (tok/min, log)
    dec_models = [
        ("smollm2_block", "SmolLM2 block", "#1baf7a", "o"),
        ("gpt2_block", "GPT-2 block", "#eb6834", "^"),
    ]
    min_dec, max_dec = np.inf, 0.0
    for m_key, m_lab, col, mk in dec_models:
        for n_key, n_lab, ls in pre_links:
            grid = (
                ((nets.get(n_key) or {}).get("kv_decode") or {})
                .get(m_key, {})
                .get("grid")
            )
            if not isinstance(grid, dict):
                continue
            best_vals = []
            for b in bs:
                cand = [
                    float(grid[f"B={b},M={m}"]["decode_tokens_per_min"])
                    for m in (1, 2, 4)
                    if isinstance(grid.get(f"B={b},M={m}"), dict)
                    and "decode_tokens_per_min" in grid[f"B={b},M={m}"]
                ]
                best_vals.append(max(cand) if cand else np.nan)
            arr_d = np.asarray(best_vals, float)
            if np.all(np.isnan(arr_d)):
                continue
            min_dec = min(min_dec, float(np.nanmin(arr_d)))
            max_dec = max(max_dec, float(np.nanmax(arr_d)))
            ax1.plot(
                xs,
                arr_d,
                color=col,
                linestyle=ls,
                marker=mk,
                ms=4.5,
                lw=1.8,
                label=f"{m_lab} ({n_lab})",
                zorder=4,
            )
            if m_key == "smollm2_block" and arr_d[0] > 0:
                sp = float(arr_d[-1] / arr_d[0])
                ax1.annotate(
                    f"{sp:.1f}x",
                    (xs[-1], arr_d[-1]),
                    xytext=(-6, 6),
                    textcoords="offset points",
                    ha="right",
                    fontsize=6.8,
                    fontweight="bold",
                    color=col,
                )

    ax1.set_yscale("log")
    if np.isfinite(min_dec) and max_dec > 0:
        lo = max(1.0, min_dec * 0.65)
        hi = max_dec * 1.85
        ax1.set_ylim(lo, hi)
        cand_ticks = [10, 30, 100, 300, 1000, 3000, 10000, 30000]
        yticks = [t for t in cand_ticks if lo * 0.8 <= t <= hi * 1.1]
        if len(yticks) < 2:
            yticks = [10, 30, 100, 300, 1000]
        ax1.set_yticks(yticks)
        ax1.set_yticklabels([f"{t:,}" for t in yticks], fontsize=7.6)
    ax1.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(b) for b in bs], fontsize=7.8)
    if show_xlabel:
        ax1.set_xlabel("Batch size B", fontsize=8.2)
    ax1.set_ylabel("Decode throughput (tok/min, log)", fontsize=8.2)
    ax1.set_title(dec_title, fontsize=8.5, fontweight="bold", loc="left")
    _style(ax1)
    if show_legend:
        ax1.legend(
            loc="lower right",
            fontsize=6.5,
            frameon=True,
            facecolor="white",
            framealpha=0.9,
            edgecolor="none",
        )


def plot_fig_prix_throughput():
    """Batching & pipelining scaling for PriX Step across backends."""
    backends = []
    for dev_tag, hw_lbl in (("cpu", "CPU"), ("gpu", "GPU"), ("tpu", "TPU")):
        d = load_json(f"throughput_{dev_tag}.json")
        nets = ((d or {}).get("step") or {}).get("nets")
        if isinstance(nets, dict) and nets:
            backends.append((hw_lbl, nets))
    if not backends:
        return False

    n_rows = len(backends)
    if n_rows == 1:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.50), dpi=300)
        _draw_throughput_row(
            ax0,
            ax1,
            backends[0][1],
            "(a) Prefill scaling (PriX Step, L=64)",
            "(b) KV-cached decode (PriX Step)",
            show_xlabel=True,
            show_legend=True,
        )
        fig.tight_layout(w_pad=1.3)
    else:
        fig_h = 4.75 if n_rows == 2 else 6.8
        fig, axes = plt.subplots(
            n_rows, 2, figsize=(7.2, fig_h), dpi=300, squeeze=False
        )
        letters = (("(a)", "(b)"), ("(c)", "(d)"), ("(e)", "(f)"))
        for idx, (hw_lbl, nets) in enumerate(backends[:3]):
            ll, lr = letters[idx]
            _draw_throughput_row(
                axes[idx, 0],
                axes[idx, 1],
                nets,
                f"{ll} Prefill scaling ({hw_lbl}, L=64)",
                f"{lr} KV-cached decode ({hw_lbl})",
                show_xlabel=(idx == n_rows - 1),
                show_legend=(idx == 0),
            )
        fig.tight_layout(w_pad=1.3, h_pad=1.1)

    _save(fig, "fig_prix_throughput.pdf")
    return True


FIGURES = {
    "fig_range.pdf": plot_fig_range,
    "fig_step_range.pdf": plot_fig_step_range,
    "fig_sweep.pdf": plot_fig_sweep,
    "fig_depth.pdf": plot_fig_depth,
    "fig_tradeoff.pdf": plot_fig_tradeoff,
    "fig_prix_tradeoff.pdf": plot_fig_prix_tradeoff,
    "fig_tradeoff_prob.pdf": plot_fig_tradeoff_prob,
    "fig_external_tradeoff.pdf": plot_fig_external_tradeoff,
    "fig_step_external_tradeoff.pdf": plot_fig_step_external_tradeoff,
    "fig_pareto.pdf": plot_fig_pareto,
    "fig_trunc_prob.pdf": plot_fig_trunc_prob,
    "fig_prix_trunc_prob.pdf": plot_fig_prix_trunc_prob,
    "fig_prix_systems.pdf": plot_fig_prix_systems,
    "fig_prix_throughput.pdf": plot_fig_prix_throughput,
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

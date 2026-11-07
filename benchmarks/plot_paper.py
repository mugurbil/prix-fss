#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Render publication-quality vector PDF figures for the PriX ePrint paper.

Figures produced:
- paper/figures/fig1_teaser.pdf: Speedup teaser vs CrypTen across CPU, T4,
  A100 (total & online)
- paper/figures/fig3_crypten_speedup.pdf: Per-block speedup across CPU, T4,
  A100 with geomean lines
- paper/figures/fig4_fss_landscape.pdf: Rounds vs online traffic Pareto
  bubble plot on BERT-base block
- paper/figures/fig5_network.pdf: Network scaling (Local, LAN, WAN) per
  protocol preset
- paper/figures/fig6_real_weights.pdf: Real-checkpoint accuracy heatmap across
  models and presets
"""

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
import provenance  # noqa: E402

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

# Color palette: consistent across all figures
PALETTE = {
    "default": "#1f77b4",  # Primary Navy / Blue
    "fss": "#4c78a8",
    "fusefss": "#e7298a",
    "wave": "#0099cc",  # Cyan / Blue
    "sigma": "#d95f02",  # Vermillion
    "sigma_ext": "#ff7f00",  # Orange
    "curl": "#2ca02c",  # Green
    "shaft": "#9467bd",  # Purple
    "poly": "#17becf",  # Sky blue
    "crypten": "#7f7f7f",  # Neutral gray
    "fission": "#8c564b",  # Brown
    "baseline": "#444444",
}


def load_json(filename):
    """Load a benchmark result JSON file from `RESULTS`, or return None."""
    p = os.path.join(RESULTS, filename)
    if not os.path.exists(p):
        print(f"Warning: {p} not found", file=sys.stderr)
        return None
    with open(p) as f:
        return json.load(f, object_hook=provenance.rename_legacy_variants)


def _load_cpu_crypten():
    """Load CPU CrypTen benchmark results (prefer Xeon, fallback EPYC)."""
    modes = ("crypten", "poly", "shaft", "curl", "fission")
    for fname, label in (
        ("cpu_intel_xeon.json", "CPU (Intel Xeon @ 2.20 GHz)"),
        ("cpu_amd_epyc_7b12.json", "CPU (AMD EPYC)"),
    ):
        d = load_json(fname)
        if d is not None and all(
            m in d.get("crypten", {}) and m in d.get("prix", {}) for m in modes
        ):
            return d, label
    return None, "CPU"


def plot_fig1_teaser():
    """Fig 1: 2-panel teaser: accuracy-rounds frontier & compiler speedup."""
    fss_cpu = load_json("fss_modes_cpu.json")
    cpu, cpu_label = _load_cpu_crypten()
    t4 = load_json("gpu_tesla_t4.json")
    a100 = load_json("gpu_nvidia_a100-sxm4-40gb.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.0), dpi=300)

    # Panel (a): Protocol trade-off space on BERT-base block
    presets_a = [
        ("fss", "PriX FSS", PALETTE["fss"]),
        ("default", "PriX default", PALETTE["default"]),
        ("fusefss", "FuseFSS", PALETTE["fusefss"]),
        ("wave", "Wave", PALETTE["wave"]),
        ("sigma", "SIGMA", PALETTE["sigma"]),
        ("curl", "Curl", PALETTE["curl"]),
        ("shaft", "SHAFT", PALETTE["shaft"]),
    ]
    offsets_a = {
        "curl": ((100, 2.0e-2), "left", "center"),
        "wave": ((100, 6.5e-3), "left", "center"),
        "sigma": ((112, 2.1e-3), "left", "center"),
        "fusefss": ((105, 6.8e-4), "left", "center"),
        "default": ((120, 2.2e-4), "left", "center"),
        "fss": ((50, 8.0e-5), "left", "center"),
        "shaft": ((222, 4.5e-3), "right", "bottom"),
    }
    for k, lbl, col in presets_a:
        if k not in fss_cpu or "bert_base" not in fss_cpu[k].get("models", {}):
            continue
        bb = fss_cpu[k]["models"]["bert_base"]
        rds = bb["block_rounds"]
        mae = bb["mae"]
        key_gb = bb.get("key_bytes_1p_l128", 0) / 1e9
        sz = 50 + (key_gb / 2.5) * 160
        is_ours = k in ("default", "fss")
        ax1.scatter(
            rds,
            mae,
            s=sz,
            color=col,
            edgecolors="#111111",
            linewidth=1.2 if is_ours else 0.8,
            zorder=5,
            marker="*" if is_ours else "o",
        )
        xytext, ha, va = offsets_a.get(
            k, ((rds, mae * 1.5), "center", "bottom")
        )
        ax1.annotate(
            f"{lbl}\n{rds} rds · {mae:.4f}",
            xy=(rds, mae),
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=7.5,
            fontweight="bold" if is_ours else "normal",
            bbox=dict(
                boxstyle="round,pad=0.2",
                fc="#ffffff",
                ec=col,
                lw=0.9,
                alpha=0.9,
            ),
            arrowprops=dict(
                arrowstyle="->", color=col, lw=0.85, shrinkA=2, shrinkB=4
            ),
            zorder=6,
        )

    ax1.set_yscale("log")
    ax1.set_xlim(42, 232)
    ax1.set_ylim(4e-5, 5e-2)
    ax1.set_xlabel(
        "Rounds per Transformer Block (lower is better)", fontsize=8.5
    )
    ax1.set_ylabel("Block Mean Absolute Error (MAE)", fontsize=8.5)
    ax1.set_title(
        "(a) Block Error vs. Rounds Across Protocols",
        fontweight="bold",
        fontsize=9.5,
    )
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel (b): Speedup over CrypTen across platforms
    platforms = [cpu_label, "T4 GPU", "A100 GPU"]
    total_speedups, online_speedups = [], []
    for d in [cpu, t4, a100]:
        ts, os_list = [], []
        for m in ["crypten", "poly", "shaft", "curl", "fission"]:
            for b in d["prix"][m]["llm"]:
                c_val = d["crypten"][m]["llm"][b]
                p_val = d["prix"][m]["llm"][b]
                c_s = c_val["total_s"] if isinstance(c_val, dict) else c_val
                p_s = p_val["total_s"] if isinstance(p_val, dict) else p_val
                ts.append(c_s / p_s)
                if (
                    "prix_online" in d
                    and m in d["prix_online"]
                    and b in d["prix_online"][m]["llm"]
                ):
                    po_val = d["prix_online"][m]["llm"][b]
                    po_s = (
                        po_val["total_s"]
                        if isinstance(po_val, dict)
                        else po_val
                    )
                    os_list.append(c_s / po_s)
        total_speedups.append(float(np.exp(np.mean(np.log(ts)))))
        online_speedups.append(
            float(np.exp(np.mean(np.log(os_list))))
            if os_list
            else total_speedups[-1]
        )

    y = np.arange(len(platforms))
    h = 0.35
    bars1 = ax2.barh(
        y + h / 2,
        total_speedups,
        height=h,
        label="PriX Total (incl. dealer)",
        color="#1f77b4",
        edgecolor="#0b3c61",
    )
    bars2 = ax2.barh(
        y - h / 2,
        online_speedups,
        height=h,
        label="PriX Online-only",
        color="#aec7e8",
        edgecolor="#1f77b4",
    )
    ax2.axvline(
        1.0,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label="CrypTen (1.0x)",
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(platforms, fontweight="bold", fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Speedup over CrypTen (Geometric Mean)", fontsize=8.5)
    ax2.set_xlim(0, max(online_speedups) * 1.25)
    ax2.set_title(
        "(b) Speedup Over CrypTen (Matched Math)",
        fontweight="bold",
        fontsize=9.5,
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.7)

    for b in bars1:
        w = b.get_width()
        ax2.text(
            w + 0.1,
            b.get_y() + b.get_height() / 2,
            f"{w:.2f}x",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#0b3c61",
        )
    for b in bars2:
        w = b.get_width()
        ax2.text(
            w + 0.1,
            b.get_y() + b.get_height() / 2,
            f"{w:.2f}x",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#1f77b4",
        )
    ax2.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig1_teaser.pdf"))
    plt.close(fig)
    print("Generated paper/figures/fig1_teaser.pdf")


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
    modes = [
        ("crypten", "CrypTen"),
        ("poly", "Poly"),
        ("shaft", "SHAFT"),
        ("curl", "Curl"),
        ("fission", "Fission"),
    ]
    mode_colors = [
        PALETTE["crypten"],
        PALETTE["poly"],
        PALETTE["shaft"],
        PALETTE["curl"],
        PALETTE["fission"],
    ]

    for ax_idx, (d, title) in enumerate(datasets):
        ax = axes[ax_idx]
        x = np.arange(len(models))
        w = 0.15
        all_speedups = []

        for m_idx, (m, label) in enumerate(modes):
            sp = []
            for b_key, _ in models:
                c_val = d["crypten"][m]["llm"][b_key]
                p_val = d["prix"][m]["llm"][b_key]
                c_s = c_val["total_s"] if isinstance(c_val, dict) else c_val
                p_s = p_val["total_s"] if isinstance(p_val, dict) else p_val
                ratio = c_s / p_s
                sp.append(ratio)
                all_speedups.append(ratio)
            offset = (m_idx - 2) * w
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
        ax.set_ylim(0, 10.5)
        ax.grid(axis="y", linestyle=":", alpha=0.7)
        if ax_idx == 0:
            ax.set_ylabel("Speedup over CrypTen (x)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=6,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e0e0e0",
        fontsize=8.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(os.path.join(FIGS, "fig3_crypten_speedup.pdf"))
    plt.close(fig)
    print("Generated paper/figures/fig3_crypten_speedup.pdf")


def plot_fig4_fss_landscape():
    """Fig 4: Protocol Pareto trade-off space (rounds, traffic, accuracy)."""
    fss_cpu = load_json("fss_modes_cpu.json")

    presets = [
        ("wave", "Wave", PALETTE["wave"]),
        ("default", "PriX default", PALETTE["default"]),
        ("fusefss", "FuseFSS", PALETTE["fusefss"]),
        ("fss", "PriX FSS", PALETTE["fss"]),
        ("sigma_ext", "SIGMA-ext", PALETTE["sigma_ext"]),
        ("sigma", "SIGMA", PALETTE["sigma"]),
        ("curl", "Curl", PALETTE["curl"]),
        ("shaft", "SHAFT", PALETTE["shaft"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Efficiency Trade-off Space
    pts = {}
    for key, label, color in presets:
        if (
            key not in fss_cpu
            or "models" not in fss_cpu[key]
            or "bert_base" not in fss_cpu[key]["models"]
        ):
            continue
        bb = fss_cpu[key]["models"]["bert_base"]
        rounds = bb["block_rounds"]
        online_mb = (bb["online_bytes_1p"] * 2) / (1024 * 1024)
        key_mb = bb.get("key_bytes_1p_l128", bb.get("key_bytes_1p", 0)) / (
            1024 * 1024
        )
        pts[key] = (rounds, online_mb, key_mb, label, color)

    for _key, (rounds, online_mb, key_mb, _label, color) in pts.items():
        s = 50 + (key_mb / 2100.0) * 180
        ax1.scatter(
            rounds,
            online_mb,
            s=s,
            color=color,
            alpha=0.85,
            edgecolors="#111111",
            linewidth=1.1,
            zorder=4,
        )

    offsets_a = {
        "fss": ((42, 245), "left", "bottom"),
        "wave": ((38, 18), "left", "bottom"),
        "sigma": ((105, 265), "left", "bottom"),
        "default": ((112, 175), "left", "bottom"),
        "curl": ((105, 92), "left", "bottom"),
        "fusefss": ((98, 12), "left", "bottom"),
        "shaft": ((195, 275), "center", "bottom"),
    }

    for p_key, (rounds, online_mb, key_mb, p_label, color) in pts.items():
        xytext, ha, va = offsets_a.get(
            p_key, ((rounds + 2, online_mb + 10), "left", "center")
        )
        txt = (
            f"{p_label}\n{rounds} rds · {online_mb:.0f} MB\n"
            f"key: {key_mb:.0f} MB"
        )
        ax1.annotate(
            txt,
            xy=(rounds, online_mb),
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=7.5,
            fontweight="bold",
            color="#222222",
            bbox=dict(
                boxstyle="round,pad=0.25",
                fc="#ffffff",
                ec=color,
                lw=1.1,
                alpha=0.95,
            ),
            arrowprops=dict(
                arrowstyle="->", color=color, lw=0.9, shrinkA=2, shrinkB=5
            ),
            zorder=6,
        )

    legend_elements = [
        ax1.scatter(
            [],
            [],
            s=50 + (500 / 2100.0) * 180,
            color="#888888",
            alpha=0.6,
            edgecolors="#222222",
            label="500 MB key",
        ),
        ax1.scatter(
            [],
            [],
            s=50 + (1000 / 2100.0) * 180,
            color="#888888",
            alpha=0.6,
            edgecolors="#222222",
            label="1,000 MB key",
        ),
        ax1.scatter(
            [],
            [],
            s=50 + (2000 / 2100.0) * 180,
            color="#888888",
            alpha=0.6,
            edgecolors="#222222",
            label="2,000 MB key",
        ),
    ]
    leg = ax1.legend(
        handles=legend_elements,
        loc="upper left",
        title="Bubble: Offline Key",
        title_fontsize=8,
        fontsize=7.5,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cccccc",
        framealpha=0.95,
        borderpad=0.5,
    )
    leg.get_title().set_fontweight("bold")

    ax1.set_xlabel(
        "Rounds per Transformer Block (lower is better)", fontsize=8.5
    )
    ax1.set_ylabel("Online Traffic per Block (2-Party, MB)", fontsize=8.5)
    ax1.set_title(
        "(a) Protocol Round vs. Traffic Trade-off Space",
        fontweight="bold",
        fontsize=9.5,
    )
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.set_xlim(35, 235)
    ax1.set_ylim(0, 480)

    # Panel (b): The True Pareto Frontier: Downstream Task Accuracy vs. Rounds
    glue_acc = {
        "default": (87, 94.5, "PriX default (Ours)", PALETTE["default"]),
        "fss": (62, 94.5, "PriX FSS", PALETTE["fss"]),
        "wave": (61, 43.0, "Wave", PALETTE["wave"]),
        "sigma": (75, 44.5, "SIGMA", PALETTE["sigma"]),
        "shaft": (211, 46.9, "SHAFT", PALETTE["shaft"]),
        "curl": (72, 44.5, "Curl", PALETTE["curl"]),
    }

    ax2.axhspan(90, 100, color="#d9f0a3", alpha=0.35, zorder=1)
    ax2.axhspan(30, 55, color="#fee0d2", alpha=0.35, zorder=1)
    ax2.axhline(
        94.5,
        color="#238b45",
        linestyle="--",
        linewidth=1.1,
        label="FP32 Plaintext (94.5%)",
        zorder=2,
    )
    ax2.axhline(
        50.0,
        color="#cb181d",
        linestyle=":",
        linewidth=1.1,
        label="Random Guessing Baseline",
        zorder=2,
    )

    ax2.text(
        135,
        96.5,
        "High Fidelity (>90%)",
        color="#238b45",
        fontsize=7.5,
        fontweight="bold",
        ha="center",
    )
    ax2.text(
        145,
        32.0,
        "Near-Chance Accuracy (<55%)",
        color="#cb181d",
        fontsize=7.5,
        fontweight="bold",
        ha="center",
    )

    for k, (rds, acc, _lbl, col) in glue_acc.items():
        is_default = k in ("default", "fss")
        sz = 140 if is_default else 75
        marker = "*" if is_default else "o"
        ax2.scatter(
            rds,
            acc,
            s=sz,
            color=col,
            marker=marker,
            edgecolors="#111111",
            linewidth=1.2,
            zorder=5,
        )

    # Connect the true Pareto frontier (Plaintext baseline to PriX default).
    ax2.plot(
        [40, 87],
        [94.5, 94.5],
        color=PALETTE["default"],
        linestyle="-",
        linewidth=1.8,
        zorder=4,
    )

    offsets_b = {
        "fss": ((56, 82), "center", "top"),
        "default": ((112, 82), "left", "top"),
        "wave": ((52, 57), "center", "bottom"),
        "sigma": ((95, 57), "left", "bottom"),
        "curl": ((72, 36), "center", "top"),
        "shaft": ((211, 60), "center", "bottom"),
    }

    for k, (rds, acc, lbl, col) in glue_acc.items():
        xytext, ha, va = offsets_b[k]
        fw = "bold" if k in ("default", "fss") else "normal"
        ax2.annotate(
            f"{lbl}\n{acc:.1f}% Acc",
            xy=(rds, acc),
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=7.5,
            fontweight=fw,
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.2",
                fc="#ffffff",
                ec=col,
                lw=1.1 if k in ("default", "fss") else 0.8,
                alpha=0.95,
            ),
            arrowprops=dict(
                arrowstyle="->", color=col, lw=0.9, shrinkA=2, shrinkB=4
            ),
            zorder=6,
        )

    ax2.set_xlabel(
        "Rounds per Transformer Block (lower is better)", fontsize=8.5
    )
    ax2.set_ylabel("12-Layer BERT-base SST-2 Accuracy (%)", fontsize=8.5)
    ax2.set_title(
        "(b) The True Pareto Frontier: Accuracy vs. Rounds",
        fontweight="bold",
        fontsize=9.5,
    )
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.set_xlim(35, 235)
    ax2.set_ylim(25, 104)
    ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig4_fss_landscape.pdf"))
    plt.close(fig)
    print("Generated paper/figures/fig4_fss_landscape.pdf")


def plot_fig5_network():
    """Fig 5: Local / LAN / WAN latency per protocol preset on BERT-base."""
    local = load_json("fss_net_local_cpu.json")
    lan = load_json("fss_net_lan_cpu.json")
    wan = load_json("fss_net_wan_cpu.json")

    envs = [
        ("Local (shared)", local),
        ("LAN (0.2 ms)", lan),
        ("WAN (40 ms)", wan),
    ]

    candidate_presets = [
        ("default", "PriX default", PALETTE["default"]),
        ("fusefss", "FuseFSS", PALETTE["fusefss"]),
        ("fss", "PriX FSS", PALETTE["fss"]),
        ("wave", "Wave", PALETTE["wave"]),
        ("sigma_ext", "SIGMA-ext", PALETTE["sigma_ext"]),
        ("sigma", "SIGMA", PALETTE["sigma"]),
        ("curl", "Curl", PALETTE["curl"]),
        ("shaft", "SHAFT", PALETTE["shaft"]),
    ]
    presets = [
        p
        for p in candidate_presets
        if all(
            env_data is not None
            and p[0] in env_data
            and "models" in env_data[p[0]]
            and "bert_base" in env_data[p[0]]["models"]
            for _, env_data in envs
        )
    ]

    x = np.arange(len(presets))
    w = 0.26

    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=300)

    for env_idx, (env_name, env_data) in enumerate(envs):
        vals = []
        for key, _, _ in presets:
            t = env_data[key]["models"]["bert_base"]["block_time_s"]
            vals.append(t)
        offset = (env_idx - 1) * w
        ax.bar(
            x + offset,
            vals,
            width=w,
            label=env_name,
            edgecolor="#333333",
            linewidth=0.6,
            color=["#9ecae1", "#4292c6", "#084594"][env_idx],
        )

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([p[1] for p in presets], fontweight="bold")
    ax.set_ylabel("Block Latency (seconds, log scale)")
    ax.set_title(
        "Network Latency Scaling on BERT-base (Local vs LAN vs WAN)",
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.7)
    ax.legend(
        loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e0e0e0"
    )

    plt.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig5_network.pdf"))
    plt.close(fig)
    print("Generated paper/figures/fig5_network.pdf")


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
        ("default", "PriX def."),
        ("fusefss", "FuseFSS"),
        ("fss", "PriX FSS"),
        ("wave", "Wave"),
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
            nmae = None
            if (
                rw
                and m_key in rw
                and "6" in rw[m_key]
                and "variants" in rw[m_key]["6"]
            ):
                entry = rw[m_key]["6"]["variants"].get(p_key)
                if entry:
                    val = entry.get("mae")
                    nmae = entry.get("nmae")

            if val is None:
                matrix_nmae[m_idx, p_idx] = np.nan
                row_text.append("--")
            else:
                matrix_nmae[m_idx, p_idx] = min(
                    nmae if nmae is not None else val, 100.0
                )
                if val < 0.01:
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

    fig, ax = plt.subplots(figsize=(7.8, 3.3), dpi=300)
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
        "Real Checkpoint Accuracy across Protocols "
        "(Layer MAE, green = accurate)",
        fontweight="bold",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("nMAE (normalized error)", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig6_real_weights.pdf"))
    plt.close(fig)
    print("Generated paper/figures/fig6_real_weights.pdf")


def main():
    """Generate all ePrint paper figures."""
    plot_fig1_teaser()
    plot_fig3_crypten_speedup()
    plot_fig4_fss_landscape()
    plot_fig5_network()
    plot_fig6_real_weights()
    print("All paper figures successfully generated in paper/figures/")


if __name__ == "__main__":
    main()

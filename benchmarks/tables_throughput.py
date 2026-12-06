#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Throughput (`tokens/min`) and pipelining tables from benchmark_throughput.py.

Validates every PriX variant and grid cell with `provenance.assert_consistent`
(single code version, single config hash per preset, cryptographic PRG).
"""

import json
import os
import sys

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import provenance  # noqa: E402

MODE_ORDER = (
    "spline",
    "fusefss",
    "wave",
    "grotto",
    "sigma",
    "step",
    "curl",
    "shaft",
    "poly",
    "crypten",
)
MODE_NAMES = {
    "spline": "SplineX",
    "fusefss": "FuseFSS",
    "wave": "Wave",
    "grotto": "Grotto",
    "sigma": "SIGMA",
    "step": "PriX Step",
    "curl": "Curl",
    "shaft": "SHAFT",
    "poly": "Poly",
    "crypten": "CrypTen",
}
NET_ORDER = ("local", "lan", "lan1g", "wan")
NET_NAMES = {
    "local": "Local",
    "lan": "LAN (10G)",
    "lan1g": "LAN (1G)",
    "wan": "WAN (100M)",
}

PREFILL_COLSPEC = "lllrrrrrrr"
PREFILL_MULTI_COLSPEC = "l" + PREFILL_COLSPEC
PREFILL_HEADER = (
    "Model",
    "Preset",
    "Link",
    "$B{=}1$ s/tok",
    "$B{=}1$ tok/min",
    "Peak $(B, M)$",
    "Peak tok/min",
    "Batch $\\times$",
    "Pipe $\\times$",
    "BW (Mbps)",
)
PREFILL_HEADER_MD = (
    "Model",
    "Preset",
    "Link",
    "B=1 ms/tok",
    "B=1 tok/min",
    "Peak (B, M)",
    "Peak tok/min",
    "Batch speedup",
    "Pipe speedup",
    "BW (Mbps / util)",
)

DECODE_COLSPEC = "lllrrrrrr"
DECODE_MULTI_COLSPEC = "l" + DECODE_COLSPEC
DECODE_HEADER = (
    "Model",
    "Preset",
    "Link",
    "$B{=}1$ s/tok",
    "$B{=}1$ tok/min",
    "Peak $(B, M)$",
    "Decode tok/min",
    "Prefill tok/min",
    "Batch $\\times$",
)
DECODE_HEADER_MD = (
    "Model",
    "Preset",
    "Link",
    "B=1 s/tok",
    "B=1 decode tok/min",
    "Peak (B, M)",
    "Peak decode tok/min",
    "Prefill tok/min",
    "Batch speedup",
)


def _load(results):
    if isinstance(results, (str, os.PathLike)):
        with open(results) as f:
            return json.load(f)
    return results


def _modes(d):
    present = [k for k, v in (d or {}).items() if not k.startswith("_") and v]
    ordered = [m for m in MODE_ORDER if m in present]
    rest = [m for m in present if m not in ordered]
    return ordered + rest


def _nets(mode_entry):
    nets = (mode_entry or {}).get("nets") or {}
    ordered = [n for n in NET_ORDER if n in nets]
    rest = [n for n in nets if n not in ordered]
    return ordered + rest


def collect_entries(d):
    """Collect `(mode_key, _env)` across all variants and cells for guard."""
    entries = []
    for mode in _modes(d):
        me = d[mode]
        if not isinstance(me, dict):
            continue
        entries.append((mode, me.get("_env")))
        for net in _nets(me):
            ne = me["nets"][net]
            for kind in ("prefill", "kv_decode"):
                for mod_res in (ne.get(kind) or {}).values():
                    for cell in (mod_res.get("grid") or {}).values():
                        entries.append((mode, cell.get("_env")))
    return entries


def check(d, table="tab:throughput"):
    """Verify provenance consistency across all results in `d`."""
    entries = collect_entries(d)
    if not entries:
        return None
    if any(e is None for _, e in entries):
        raise provenance.ProvenanceError(
            f"[{table}] result without a per-result _env; "
            "rerun benchmark_throughput.py"
        )
    return provenance.assert_consistent(entries, table)


def _base_cell(grid: dict):
    """Return `(B=1, M=1)` cell or smallest-B `M=1` cell in `grid`."""
    if "B=1,M=1" in grid:
        return grid["B=1,M=1"]
    m1 = [c for c in grid.values() if c.get("microbatches") == 1]
    if m1:
        return min(m1, key=lambda c: c["batch_size"])
    return min(
        grid.values(), key=lambda c: (c["batch_size"], c["microbatches"])
    )


def _peak_cell(grid: dict, metric: str):
    """Return cell maximizing `metric` in `grid`."""
    return max(grid.values(), key=lambda c: float(c.get(metric) or 0.0))


def _batch_speedup(b1: dict, pk: dict, metric: str) -> float:
    """Return batch scaling factor `pk[metric] / b1[metric]`."""
    if pk.get("batch_scaling"):
        return float(pk["batch_scaling"])
    base = float(b1.get(metric) or 0.0)
    return float(pk.get(metric) or 0.0) / base if base > 0 else 1.0


def _fmt_bw(cell, tex=True):
    mbps = cell.get("achieved_mbps_1p")
    util = cell.get("bandwidth_utilization")
    if mbps is None:
        return "--"
    if util is not None and not tex:
        return f"{mbps:.1f} ({100.0 * util:.0f}%)"
    return f"{mbps:.1f}"


def prefill_rows(d, exclude_modes=()):
    """Extract structured summary rows for prefill/encoder throughput."""
    excl = set(exclude_modes or ())
    rows = []
    for mode in _modes(d):
        if mode in excl:
            continue
        me = d[mode]
        for net in _nets(me):
            ne = me["nets"][net]
            for m_name, mr in (ne.get("prefill") or {}).items():
                grid = mr.get("grid") or {}
                if not grid:
                    continue
                b1 = _base_cell(grid)
                pk = _peak_cell(grid, "tokens_per_min")
                rows.append(
                    {
                        "model": m_name,
                        "mode": mode,
                        "net": net,
                        "b1": b1,
                        "peak": pk,
                    }
                )
    return rows


def decode_rows(d, exclude_modes=()):
    """Extract structured summary rows for KV-cached decode throughput."""
    excl = set(exclude_modes or ())
    rows = []
    for mode in _modes(d):
        if mode in excl:
            continue
        me = d[mode]
        for net in _nets(me):
            ne = me["nets"][net]
            for m_name, mr in (ne.get("kv_decode") or {}).items():
                grid = mr.get("grid") or {}
                if not grid:
                    continue
                b1 = _base_cell(grid)
                pk = _peak_cell(grid, "decode_tokens_per_min")
                rows.append(
                    {
                        "model": m_name,
                        "mode": mode,
                        "net": net,
                        "b1": b1,
                        "peak": pk,
                    }
                )
    return rows


def render_prefill(results, exclude_modes=()):
    """Render LaTeX rows for `throughput_prefill.tex`."""
    d = _load(results)
    check(d, "tab:throughput_prefill")
    rows = prefill_rows(d, exclude_modes=exclude_modes)
    if not rows:
        return ""
    lines = [" & ".join(PREFILL_HEADER) + " \\\\", "\\midrule"]
    for r in rows:
        b1, pk = r["b1"], r["peak"]
        m_tex = r["model"].replace("_", "\\_")
        lines.append(
            " & ".join(
                [
                    f"\\texttt{{{m_tex}}}",
                    MODE_NAMES.get(r["mode"], r["mode"]),
                    NET_NAMES.get(r["net"], r["net"]),
                    f"{b1['sec_per_token']:.4f}",
                    f"{b1['tokens_per_min']:,.0f}",
                    f"$({pk['batch_size']}, {pk['microbatches']})$",
                    f"{pk['tokens_per_min']:,.0f}",
                    f"{_batch_speedup(b1, pk, 'tokens_per_min'):.2f}$\\times$",
                    f"{pk.get('pipeline_speedup', 1.0):.2f}$\\times$",
                    _fmt_bw(pk, tex=True),
                ]
            )
            + " \\\\"
        )
    return "\n".join(lines) + "\n"


def render_prefill_multi(backends, exclude_modes=()):
    """Render combined LaTeX rows across `(hw_label, results)` pairs."""
    if len(backends) == 1:
        return render_prefill(backends[0][1], exclude_modes=exclude_modes)
    hdr = ("Backend", *PREFILL_HEADER)
    lines = [" & ".join(hdr) + " \\\\", "\\midrule"]
    has_any = False
    for idx, (hw_lbl, res) in enumerate(backends):
        d = _load(res)
        check(d, f"tab:throughput_prefill ({hw_lbl})")
        rows = prefill_rows(d, exclude_modes=exclude_modes)
        if not rows:
            continue
        if has_any and idx > 0:
            lines.append("\\midrule")
        has_any = True
        for r in rows:
            b1, pk = r["b1"], r["peak"]
            m_tex = r["model"].replace("_", "\\_")
            b_sp = _batch_speedup(b1, pk, "tokens_per_min")
            lines.append(
                " & ".join(
                    [
                        hw_lbl,
                        f"\\texttt{{{m_tex}}}",
                        MODE_NAMES.get(r["mode"], r["mode"]),
                        NET_NAMES.get(r["net"], r["net"]),
                        f"{b1['sec_per_token']:.4f}",
                        f"{b1['tokens_per_min']:,.0f}",
                        f"$({pk['batch_size']}, {pk['microbatches']})$",
                        f"{pk['tokens_per_min']:,.0f}",
                        f"{b_sp:.2f}$\\times$",
                        f"{pk.get('pipeline_speedup', 1.0):.2f}$\\times$",
                        _fmt_bw(pk, tex=True),
                    ]
                )
                + " \\\\"
            )
    return "\n".join(lines) + "\n" if has_any else ""


def render_prefill_md(results):
    """Render Markdown table for prefill throughput in `docs/benchmarks.md`."""
    d = _load(results)
    check(d, "tab:throughput_prefill")
    rows = prefill_rows(d)
    if not rows:
        return ""
    hdr = PREFILL_HEADER_MD
    md = ["| " + " | ".join(hdr) + " |", "|---|---|---|" + "---:|" * 7]
    for r in rows:
        b1, pk = r["b1"], r["peak"]
        md.append(
            "| "
            + " | ".join(
                [
                    f"`{r['model']}`",
                    MODE_NAMES.get(r["mode"], r["mode"]),
                    NET_NAMES.get(r["net"], r["net"]),
                    f"{1e3 * b1['sec_per_token']:.2f}",
                    f"{b1['tokens_per_min']:,.1f}",
                    f"({pk['batch_size']}, {pk['microbatches']})",
                    f"**{pk['tokens_per_min']:,.1f}**",
                    f"{_batch_speedup(b1, pk, 'tokens_per_min'):.2f}x",
                    f"{pk.get('pipeline_speedup', 1.0):.2f}x",
                    _fmt_bw(pk, tex=False),
                ]
            )
            + " |"
        )
    return "\n".join(md)


def render_decode(results, exclude_modes=()):
    """Render LaTeX rows for `throughput_decode.tex` (KV-cached decode)."""
    d = _load(results)
    check(d, "tab:throughput_decode")
    rows = decode_rows(d, exclude_modes=exclude_modes)
    if not rows:
        return ""
    lines = [" & ".join(DECODE_HEADER) + " \\\\", "\\midrule"]
    for r in rows:
        b1, pk = r["b1"], r["peak"]
        m_tex = r["model"].replace("_", "\\_")
        b_sp = _batch_speedup(b1, pk, "decode_tokens_per_min")
        lines.append(
            " & ".join(
                [
                    f"\\texttt{{{m_tex}}}",
                    MODE_NAMES.get(r["mode"], r["mode"]),
                    NET_NAMES.get(r["net"], r["net"]),
                    f"{b1['decode_sec_per_token']:.3f}",
                    f"{b1['decode_tokens_per_min']:,.1f}",
                    f"$({pk['batch_size']}, {pk['microbatches']})$",
                    f"{pk['decode_tokens_per_min']:,.1f}",
                    f"{pk['prefill_tokens_per_min']:,.1f}",
                    f"{b_sp:.2f}$\\times$",
                ]
            )
            + " \\\\"
        )
    return "\n".join(lines) + "\n"


def render_decode_multi(backends, exclude_modes=()):
    """Render combined KV-decode LaTeX rows across `(hw_label, results)`."""
    if len(backends) == 1:
        return render_decode(backends[0][1], exclude_modes=exclude_modes)
    hdr = ("Backend", *DECODE_HEADER)
    lines = [" & ".join(hdr) + " \\\\", "\\midrule"]
    has_any = False
    for idx, (hw_lbl, res) in enumerate(backends):
        d = _load(res)
        check(d, f"tab:throughput_decode ({hw_lbl})")
        rows = decode_rows(d, exclude_modes=exclude_modes)
        if not rows:
            continue
        if has_any and idx > 0:
            lines.append("\\midrule")
        has_any = True
        for r in rows:
            b1, pk = r["b1"], r["peak"]
            m_tex = r["model"].replace("_", "\\_")
            b_sp = _batch_speedup(b1, pk, "decode_tokens_per_min")
            lines.append(
                " & ".join(
                    [
                        hw_lbl,
                        f"\\texttt{{{m_tex}}}",
                        MODE_NAMES.get(r["mode"], r["mode"]),
                        NET_NAMES.get(r["net"], r["net"]),
                        f"{b1['decode_sec_per_token']:.3f}",
                        f"{b1['decode_tokens_per_min']:,.1f}",
                        f"$({pk['batch_size']}, {pk['microbatches']})$",
                        f"{pk['decode_tokens_per_min']:,.1f}",
                        f"{pk['prefill_tokens_per_min']:,.1f}",
                        f"{b_sp:.2f}$\\times$",
                    ]
                )
                + " \\\\"
            )
    return "\n".join(lines) + "\n" if has_any else ""


def render_decode_md(results):
    """Render Markdown table for KV-cached decode in `docs/benchmarks.md`."""
    d = _load(results)
    check(d, "tab:throughput_decode")
    rows = decode_rows(d)
    if not rows:
        return ""
    hdr = DECODE_HEADER_MD
    md = ["| " + " | ".join(hdr) + " |", "|---|---|---|" + "---:|" * 6]
    for r in rows:
        b1, pk = r["b1"], r["peak"]
        b_sp = _batch_speedup(b1, pk, "decode_tokens_per_min")
        md.append(
            "| "
            + " | ".join(
                [
                    f"`{r['model']}`",
                    MODE_NAMES.get(r["mode"], r["mode"]),
                    NET_NAMES.get(r["net"], r["net"]),
                    f"{b1['decode_sec_per_token']:.3f}",
                    f"{b1['decode_tokens_per_min']:,.1f}",
                    f"({pk['batch_size']}, {pk['microbatches']})",
                    f"**{pk['decode_tokens_per_min']:,.1f}**",
                    f"{pk['prefill_tokens_per_min']:,.1f}",
                    f"{b_sp:.2f}x",
                ]
            )
            + " |"
        )
    return "\n".join(md)


_DIGIT_WORDS = "Zero One Two Three Four Five Six Seven Eight Nine".split()


def _camel(s: str) -> str:
    """CamelCase `s`, digits spelled out: smollm2_block -> SmollmTwoBlock.

    LaTeX macro names take letters only, and `make_tables.macro` drops any
    other character, so digits are spelled out here rather than lost there.
    """
    camel = "".join(p.capitalize() for p in s.replace("-", "_").split("_") if p)
    return "".join(_DIGIT_WORDS[int(c)] if c.isdigit() else c for c in camel)


def macros(results):
    """Build LaTeX macro dictionary for peak prefill and decode throughputs."""
    d = _load(results)
    out = {}
    for r in prefill_rows(d):
        tag = (
            f"TputPre{_camel(r['model'])}{_camel(r['mode'])}{_camel(r['net'])}"
        )
        out[f"{tag}PeakTokMin"] = f"{r['peak']['tokens_per_min']:,.0f}"
        out[f"{tag}PipeX"] = f"{r['peak'].get('pipeline_speedup', 1.0):.2f}"
        grid = (
            d.get(r["mode"], {})
            .get("nets", {})
            .get(r["net"], {})
            .get("prefill", {})
            .get(r["model"], {})
            .get("grid")
            or {}
        )
        m1_cells = [c for c in grid.values() if c.get("microbatches") == 1]
        b1_tok = float((r.get("b1") or {}).get("tokens_per_min") or 0.0)
        if m1_cells and b1_tok > 0:
            best_m1 = max(
                float(c.get("tokens_per_min") or 0.0) for c in m1_cells
            )
            out[f"{tag}BatchX"] = f"{best_m1 / b1_tok:.1f}"
    for r in decode_rows(d):
        tag = (
            f"TputDec{_camel(r['model'])}{_camel(r['mode'])}{_camel(r['net'])}"
        )
        out[f"{tag}PeakTokMin"] = f"{r['peak']['decode_tokens_per_min']:,.1f}"
        out[f"{tag}PipeX"] = f"{r['peak'].get('pipeline_speedup', 1.0):.2f}"
        b_sp = _batch_speedup(r["b1"], r["peak"], "decode_tokens_per_min")
        out[f"{tag}BatchX"] = f"{b_sp:.1f}"
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    a = ap.parse_args()
    p_md = render_prefill_md(a.results)
    d_md = render_decode_md(a.results)
    if p_md:
        print(p_md)
    if d_md:
        print("\n" + d_md)

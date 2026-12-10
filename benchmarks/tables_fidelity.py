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
    "spline": "SplineX",
    "fusefss": "FuseFSS",
    "sigma": "SIGMA",
    "wave": "Wave",
    "grotto": "Grotto",
    "step": "PriX Step",
    "curl": "Curl",
    "shaft": "SHAFT",
    "poly": "Poly",
    "crypten": "CrypTen",
    "puma": "PUMA",
    "sigma_mid": "SIGMA, midpoint tables",
    "sigma_prob": "SIGMA, TruncPr",
    "sigma_big": r"SIGMA, $8\times$ tables",
    "spline_prob": r"SplineX, $\mathsf{TruncPr}$",
    "spline_narrow": r"SplineX, gates to $2^7$",
    "spline_deg2": "SplineX, degree-2 gates",
    "spline_grotto": "SplineX, Grotto selection",
    "wave_prob": r"Wave, $\mathsf{TruncPr}$",
    "fusefss_prob": r"FuseFSS, $\mathsf{TruncPr}$",
    "grotto_prob": r"Grotto, $\mathsf{TruncPr}$",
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
        return r"\text{div.}"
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
            + f" & {_pct(fd.get('act_frac_ge_2p12'))}"
            + f" & {_pct(fd.get('norm_frac_ge_2p16'))}"
            + f" & {_pct(fd.get('norm_frac_ge_2p16_prescaled'))}"
            + r" \\"
        )
        k = _key(m)
        if fd:
            macros[f"RangeAct{k}OverPct"] = _pct(fd.get("act_frac_ge_2p12"))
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


def _fmt_kl(kl):
    if kl is None or not math.isfinite(float(kl)) or float(kl) > 100.0:
        return r"\text{div.}"
    return texsci(kl)


def _fmt_ppl(ppl):
    if ppl is None or not math.isfinite(float(ppl)) or float(ppl) > 1e5:
        return r"\text{div.}"
    return f"{float(ppl):.2f}"


def _llm_variant_order(keys):
    order = list(PRESET_LABELS)
    rank = {k: i for i, k in enumerate(order)}
    return sorted(keys, key=lambda k: (rank.get(k, len(order)), k))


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
            kl_s = _fmt_kl(r["kl_mean"])
            ppl_s = _fmt_ppl(r["ppl_mpc"])
            ppl_cell = (
                f"${ppl_s}$ / {r['ppl_plain']:.2f}"
                if ppl_s.startswith("\\")
                else f"{ppl_s} / {r['ppl_plain']:.2f}"
            )
            rows.append(
                f"{MODEL_LABELS.get(m, m)} & {PRESET_LABELS.get(v, v)} & "
                f"{agree:.1f} & ${kl_s}$ & {ppl_cell} & "
                f"${texsci(last)}$ & {slope_s} & {share_s} \\\\"
            )
            if slope is not None:
                macros[f"{k}Growth"] = slope_s
            if share is not None:
                macros[f"{k}BiasShare"] = share_s
            macros[f"{k}Agree"] = f"{agree:.1f}"
            macros[f"{k}Kl"] = kl_s
            macros[f"{k}Ppl"] = ppl_s
            macros[f"Llm{_key(m)}PplPlain"] = f"{r['ppl_plain']:.2f}"
            macros[f"{k}LastNmae"] = texsci(last)
        macros[f"Llm{_key(m)}Layers"] = str(e.get("n_layers", "?"))
        macros[f"Llm{_key(m)}Windows"] = str(e.get("n_seq", "?"))
    return rows, macros


def llm_wide_table(d):
    """Return `(colspec, body_tex, macros)` side-by-side layout for >= 2 LMs."""
    models = [
        m for m, e in d.items() if not m.startswith("_") and isinstance(e, dict)
    ]
    if len(models) < 2:
        return None
    # Keep canonical order (smollm2_135m then qwen3_06b first)
    pref = {"smollm2_135m": 0, "qwen3_06b": 1}
    models.sort(key=lambda m: (pref.get(m, 99), m))
    _, macros = llm_tables(d)
    all_vars = _llm_variant_order(
        {v for m in models for v in d[m].get("variants", {})}
    )
    main_set = {
        "spline",
        "fusefss",
        "sigma",
        "wave",
        "grotto",
        "step",
        "curl",
        "shaft",
        "poly",
        "crypten",
    }
    main_vars = [v for v in all_vars if v in main_set]
    ctrl_vars = [v for v in all_vars if v not in main_set]

    def _model_hdr(m):
        p_plain = next(
            (
                r["ppl_plain"]
                for r in d[m].get("variants", {}).values()
                if "ppl_plain" in r
            ),
            None,
        )
        p_txt = (
            f" ($\\text{{PPL}}_{{\\text{{plain}}}} = {p_plain:.2f}$)"
            if p_plain is not None
            else ""
        )
        return (
            rf"\multicolumn{{5}}{{c}}{{\textbf{{{MODEL_LABELS.get(m, m)}}}"
            f"{p_txt}}}"
        )

    hdr1 = " & " + " & ".join(_model_hdr(m) for m in models) + r" \\"
    cmid = " ".join(
        rf"\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}" for i in range(len(models))
    )
    sub = (
        " & ".join(
            [r"\textbf{Preset}"]
            + [
                r"\textbf{Agr.\ (\%)} & \textbf{KL} & \textbf{PPL} & "
                r"\textbf{NMAE$_L$} & \textbf{$\gamma$ / Syst.}"
                for _ in models
            ]
        )
        + r" \\"
    )

    def _cells(r):
        if not r:
            return r"-- & -- & -- & -- & --"
        if "error" in r:
            return r"\multicolumn{5}{c}{failed}"
        agree = f"{100 * r['top1_agree']:.1f}"
        kl_s = _fmt_kl(r["kl_mean"])
        ppl_raw = _fmt_ppl(r["ppl_mpc"])
        ppl_s = f"${ppl_raw}$" if ppl_raw.startswith("\\") else ppl_raw
        last = texsci(r["layers"][-1]["nmae"])
        slope = growth_exponent([x["nmae"] for x in r["layers"]])
        share = r["layers"][-1].get("bias_share")
        slope_s = "--" if slope is None else f"{slope:.2f}"
        share_s = "--" if share is None else f"{100 * share:.0f}\\%"
        return (
            f"{agree} & ${kl_s}$ & {ppl_s} & ${last}$ & {slope_s} / {share_s}"
        )

    lines = [hdr1, cmid, sub, r"\midrule"]
    for group_idx, vlist in enumerate((main_vars, ctrl_vars)):
        if not vlist:
            continue
        if group_idx > 0 and main_vars:
            lines.append(r"\midrule")
            lines.append(
                rf"\multicolumn{{{1 + 5 * len(models)}}}{{@{{}}l}}"
                r"{\textit{Accuracy \& truncation controls}} \\"
            )
        for v in vlist:
            lab = PRESET_LABELS.get(v, v)
            row = " & ".join(
                [lab]
                + [_cells(d[m].get("variants", {}).get(v)) for m in models]
            )
            lines.append(row + r" \\")
    colspec = "@{}l" + "rrrrr" * len(models) + "@{}"
    return colspec, "\n".join(lines) + "\n", macros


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
    ("spline", r"SplineX (\texttt{spline})"),
)


def baseline_rows(prix_glue, official):
    r"""Rows comparing official artifacts with PriX on identical subsets.

    `prix_glue`: merged benchmark_glue results; `official`: list of
    baseline result files (baselines/ schema). Rows are grouped by task with
    `\multirow` spanning each task block.
    """
    runs = {}
    for doc in [prix_glue, *official]:
        for tag, run in (doc or {}).get("runs", {}).items():
            task = tag.split("_")[2].upper()
            runs.setdefault(task, {}).update(run.get("variants", {}))
    rows, macros = [], {}
    for task in sorted(runs):
        task_items = [
            (key, label, runs[task][key])
            for key, label in BASELINE_SYSTEMS
            if runs[task].get(key)
        ]
        if not task_items:
            continue
        k_rows = len(task_items)
        n_samp = task_items[0][2]["n_samples"]
        same_n = all(it[2]["n_samples"] == n_samp for it in task_items)
        if rows:
            rows.append(r"\midrule")
        for r_idx, (key, label, r) in enumerate(task_items):
            fin = r.get("finite_frac", 1.0)
            task_col = (
                rf"\multirow{{{k_rows}}}{{*}}{{\textbf{{{task}}}}}"
                if r_idx == 0
                else ""
            )
            n_col = (
                rf"\multirow{{{k_rows}}}{{*}}{{{n_samp}}}"
                if (r_idx == 0 and same_n)
                else ("" if r["n_samples"] == n_samp else str(r["n_samples"]))
            )
            rows.append(
                f"{task_col} & {label} & {n_col} & "
                f"{100 * r['task_acc']:.1f} & {100 * r['agreement']:.1f} & "
                f"${texsci(r.get('logit_mae'))}$ & {100 * fin:.0f} \\\\"
            )
            macros[f"Base{_key(task)}{_key(key)}Agree"] = (
                f"{100 * r['agreement']:.1f}"
            )
    return rows, macros


def audit_macros(fusefss, shaft, fusefss_dcf=None):
    """Return macros for the artifact audits (trials per config)."""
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
    if fusefss_dcf:
        rows = fusefss_dcf.get("results", [])
        n_bad = sum(int(r.get("cutpoint_corrupt", 0)) for r in rows)
        n_tot = sum(int(r.get("trials", fusefss_dcf["trials"])) for r in rows)
        n_fix = sum(int(r.get("fixed_failures", 0)) for r in rows)
        m["AuditFusefssLeafTrials"] = f"{fusefss_dcf['trials']:,}"
        m["AuditFusefssLeafConfigs"] = str(len(rows))
        m["AuditFusefssLeafCorruptPct"] = f"{100.0 * n_bad / max(1, n_tot):.0f}"
        m["AuditFusefssLeafFixedFailures"] = str(n_fix)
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


def _ext_val(st, key):
    if not isinstance(st, dict):
        return None
    if key in st:
        return st[key]
    return st.get(f"{key}_extrapolated")


def _fmt_fuse_key(st):
    kb = float(st.get("key_bytes_per_elem", 0.0))
    k1 = float(st.get("key_bytes_per_elem_unreused", kb))
    k1_s = f"{k1 / 1e3:.0f}k" if k1 >= 1e5 else f"{k1 / 1e3:.1f}k"
    return f"{kb:.1f} ({k1_s})"


def _fmt_mae_cell(st):
    mae = st.get("mae")
    corrupt = int(st.get("corrupt_elems", 0) or 0)
    if corrupt > 0 and st.get("mae_interior") is not None:
        return f"${texsci(mae)}$ (${texsci(st['mae_interior'])}$$^*$)"
    return f"${texsci(mae)}$"


def fss_baseline_rows(prix_doc, sigma_cpu, fusefss_cpu, include_spline=True):
    """Render official SIGMA / FuseFSS CPU vs PriX comparison LaTeX table."""
    sigma_v = (sigma_cpu or {}).get("variants", {}).get("sigma_official_cpu")
    sigma_v = sigma_v or {}
    fuse_vars = (fusefss_cpu or {}).get("variants", {})
    fuse_lut = fuse_vars.get("fusefss_lut16_cpu", {})
    fuse_sp = fuse_vars.get("fusefss_spline_cpu", {})

    prims_spec = [
        ("gelu", r"$\operatorname{GeLU}$"),
        ("silu", r"$\operatorname{SiLU}$"),
        ("exp", r"$\exp$"),
        ("reciprocal", r"$1/x$"),
        ("inv_sqrt", r"$x^{-1/2}$"),
    ]
    sys_specs = [
        ("Official SIGMA C++", sigma_v, False),
        (
            r"Official FuseFSS (\texttt{lut16}, 1-mask$^\dagger$)",
            fuse_lut,
            True,
        ),
        (
            r"Official FuseFSS (\texttt{spline}, 1-mask$^\ddagger$)",
            fuse_sp,
            True,
        ),
        (r"PriX \texttt{sigma}", prix_doc.get("sigma", {}), False),
        (r"PriX \texttt{fusefss}", prix_doc.get("fusefss", {}), False),
    ]
    if include_spline:
        sys_specs.append(
            (r"PriX \texttt{spline}", prix_doc.get("spline", {}), False)
        )

    lines = [
        r"\textbf{Workload} & \textbf{System} & \textbf{Rounds} & "
        r"\textbf{Online} & \textbf{Key ($\lambda{=}128$)} & "
        r"\textbf{CPU} & \textbf{MAE} \\",
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Scalar gates (B/elem online \& key; "
        r"ms CPU; FuseFSS un-reused gate key in parens)}} \\",
    ]
    for pkey, plabel in prims_spec:
        group = []
        for sname, body, is_fuse in sys_specs:
            st = (body.get("primitives") or {}).get(pkey)
            if not st:
                continue
            kb = st.get("key_bytes_per_elem_l128", st.get("key_bytes_per_elem"))
            kstr = _fmt_fuse_key(st) if is_fuse else f"{float(kb):,.0f}"
            group.append(
                (
                    sname,
                    str(int(st["rounds"])),
                    f"{float(st['online_bytes_per_elem']):.1f} B",
                    kstr,
                    f"{float(st['time_ms']):.1f} ms",
                    _fmt_mae_cell(st),
                )
            )
        if not group:
            continue
        lines.append(
            f"\\multirow{{{len(group)}}}{{*}}{{{plabel}}}"
            f" & {group[0][0]} & {' & '.join(group[0][1:])} \\\\"
        )
        for row in group[1:]:
            lines.append(f" & {row[0]} & {' & '.join(row[1:])} \\\\")
        lines.append(r"\midrule")

    sig_mods = sigma_v.get("models") or {}
    prix_mods = (prix_doc.get("spline") or {}).get("models") or {}
    sigma_prix_mods = (prix_doc.get("sigma") or {}).get("models") or {}
    check_mods = prix_mods if include_spline and prix_mods else sigma_prix_mods
    m_key = (
        "bert_base"
        if ("bert_base" in sig_mods and "bert_base" in check_mods)
        else (
            "bert_base_16"
            if ("bert_base_16" in sig_mods and "bert_base_16" in check_mods)
            else None
        )
    )
    macros = {}
    if m_key:
        seq = 128 if m_key == "bert_base" else 16
        mod_systems = [
            ("Official SIGMA C++", sigma_v),
            (r"PriX \texttt{sigma\_paper}", prix_doc.get("sigma_paper", {})),
            (r"PriX \texttt{sigma}", prix_doc.get("sigma", {})),
            (r"PriX \texttt{fusefss}", prix_doc.get("fusefss", {})),
        ]
        if include_spline:
            mod_systems.append(
                (r"PriX \texttt{spline}", prix_doc.get("spline", {}))
            )
        mod_stats = [
            (sname, (body.get("models") or {}).get(m_key))
            for sname, body in mod_systems
            if (body.get("models") or {}).get(m_key)
        ]
        use_mod_nmae = bool(mod_stats) and all(
            st.get("nmae") is not None for _, st in mod_stats
        )
        err_lbl = "NMAE" if use_mod_nmae else "MAE"
        lines.append(
            f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{12-layer BERT-base "
            f"($L = {seq}$; 1P online MB, 1P key GB, CPU s, "
            f"block {err_lbl})}}}} \\\\"
        )
        mgroup = []
        for sname, st in mod_stats:
            rds = int(_ext_val(st, "total_rounds"))
            on_mb = float(_ext_val(st, "total_online_gb_1p")) * 1000.0
            key_gb = float(_ext_val(st, "total_key_gb_1p"))
            t_s = float(_ext_val(st, "total_time_s"))
            err = float(st["nmae"] if use_mod_nmae else st["mae"])
            if not math.isfinite(err) or abs(err) >= 1e9:
                err_cell = "div."
                err_macro = "div."
            else:
                err_cell = f"${texsci(err)}$"
                err_macro = texsci(err)
            mgroup.append(
                (
                    sname,
                    f"{rds:,}",
                    f"{on_mb:.1f} MB",
                    f"{key_gb:.2f} GB",
                    f"{t_s:.2f} s",
                    err_cell,
                )
            )
            if sname == "Official SIGMA C++":
                macros["BaseOfficialSigmaBertRounds"] = f"{rds:,}"
                macros["BaseOfficialSigmaBertOnlineMB"] = f"{on_mb:.0f}"
                macros["BaseOfficialSigmaBertKeyGB"] = f"{key_gb:.2f}"
                macros["BaseOfficialSigmaBertTimeS"] = f"{t_s:.1f}"
                macros["BaseOfficialSigmaBertMae"] = err_macro
                sig_st = sigma_prix_mods.get(m_key)
                if sig_st:
                    sig_rds = float(_ext_val(sig_st, "total_rounds"))
                    if sig_rds > 0:
                        macros["BaseSigmaVsOfficialSigmaRoundsX"] = (
                            f"{rds / sig_rds:.1f}"
                        )
                fss_st = prix_mods.get(m_key)
                if include_spline and fss_st:
                    fss_rds = float(_ext_val(fss_st, "total_rounds"))
                    if fss_rds > 0:
                        macros["BaseSplineVsOfficialSigmaRoundsX"] = (
                            f"{rds / fss_rds:.1f}"
                        )
        if mgroup:
            lbl = f"BERT-base ($L={seq}$)"
            lines.append(
                f"\\multirow{{{len(mgroup)}}}{{*}}{{{lbl}}}"
                f" & {mgroup[0][0]} & {' & '.join(mgroup[0][1:])} \\\\"
            )
            for row in mgroup[1:]:
                lines.append(f" & {row[0]} & {' & '.join(row[1:])} \\\\")

    tex = (
        "\\begin{tabular}{@{}llrrrrl@{}}\n\\toprule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    return tex, macros


def trunc_failure_macros(d):
    """Total secure-truncation calls and wrap failures on real checkpoints.

    Sums the `trunc_prob` site over every model, layer count and preset of
    trunc_failure_study's real-checkpoint runs (stress runs excluded).
    """
    n = k = 0
    for layers in (d or {}).get("models", {}).values():
        for presets in layers.values():
            for r in presets.values():
                s = r.get("sites", {}).get("trunc_prob")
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


# External-artifact decomposition (tab:decomp). `decomp_blocks` is the single
# source of the records and chains; `decomp_external_rows` renders them and
# compare_fss_baselines.py reports the same ratios.
DECOMP_METRICS = (
    ("rounds", "Rounds"),
    ("online", "Online"),
    ("key", "Key"),
    ("cpu", "Cpu"),
    ("gpu", "Gpu"),
    ("mae", "Mae"),
)
# Ratios that only become macros: the same chains for each phase alone,
# wherever both systems of a step have that phase.
PHASE_METRICS = (
    ("cpu_online", "CpuOnline"),
    ("gpu_online", "GpuOnline"),
    ("cpu_offline", "CpuOffline"),
    ("gpu_offline", "GpuOffline"),
)
PYTORCH_LABEL = "BertBase (1-Block, seq=16)"
_SIGMA_GPU_TAGS = {
    "bert_base": "bert-base_s128",
    "bert_base_16": "bert-base_s16",
}


def _ratio(num, den):
    if num is None or den is None or float(den) <= 0:
        return None
    v = float(num) / float(den)
    return v if math.isfinite(v) else None


def _fmt_x(val):
    if val is None:
        return "--"
    val = float(val)
    if not math.isfinite(val) or val >= 1e9:
        return "div."
    if val >= 1e4:
        m, e = f"{val:.2e}".split("e")
        return rf"\ensuremath{{{m}\text{{e}}{int(e)}}}"
    if val >= 100.0:
        return f"{val:.0f}"
    if val >= 1.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _first(*vals):
    for v in vals:
        if v is not None:
            return float(v)
    return None


def _scaled(v, k):
    return None if v is None else float(v) * k


def _fmt_bytes(b):
    if b is None:
        return "--"
    if b >= 1e9:
        return f"{b / 1e9:.2f}\\,GB"
    if b >= 1e6:
        return f"{b / 1e6:.1f}\\,MB"
    if b >= 1e4:
        return f"{b / 1e3:.1f}\\,KB"
    return f"{b:,.0f}\\,B" if b >= 100 else f"{b:.1f}\\,B"


def _fmt_time(s):
    if s is None:
        return "--"
    return f"{s:.2f}\\,s" if s >= 1.0 else f"{s * 1e3:.1f}\\,ms"


def _whole_run(online, offline):
    """Whole-run seconds from an online time and a driver's offline time.

    Every driver reports the offline phase alone (PriX: generating and staging
    the stored randomness, `Bundle.offline_ms`; the artifacts: their dealer),
    so a whole run is the two added.
    """
    if online is None or offline is None:
        return None
    return offline + online


def _model_rec(st):
    """Bytes and seconds of one model entry (PriX or official artifact)."""
    if not isinstance(st, dict):
        return None
    online = _first(
        _ext_val(st, "total_time_s"),
        st.get("time_s"),
        st.get("online_time_s"),
        st.get("online_time_s_median"),
        st.get("time_per_sample_s"),
        _scaled(st.get("online_time_ms"), 1e-3),
    )
    return {
        "rounds": _first(_ext_val(st, "total_rounds"), st.get("rounds")),
        "online": _first(
            _scaled(_ext_val(st, "total_online_gb_1p"), 1e9),
            st.get("online_bytes_1p"),
            # Upstream GPU-MPC Total Comm sums bytesSent + bytesReceived.
            _scaled(st.get("online_comm_bytes_P0"), 0.5),
        ),
        "key": _first(
            _scaled(_ext_val(st, "total_key_gb_1p_l128"), 1e9),
            _scaled(_ext_val(st, "total_key_gb_1p"), 1e9),
            st.get("key_bytes_1p_l128"),
            st.get("key_bytes_1p"),
            st.get("key_size_bytes_P0"),
            st.get("key_bytes_P0"),
        ),
        "time": online,
        "total": _whole_run(online, _model_offline(st)),
        "mae": _first(st.get("mae")),
    }


def _model_offline(st):
    """Offline seconds of a model entry, on the same layers as its time."""
    if "measured" in st:  # per-block entries carry totals over the layers
        return _first(_ext_val(st, "total_time_offline_s"))
    return _first(st.get("time_offline_s"), st.get("dealer_time_s_median"))


def _variants(doc):
    return doc.get("variants", doc) if isinstance(doc, dict) else {}


def _prix_model(doc, vkey, m_key):
    return _model_rec(
        ((_variants(doc).get(vkey) or {}).get("models") or {}).get(m_key)
    )


def _sigma_model(doc, m_key):
    for vk in ("sigma_official_cpu", "sigma_official_gpu"):
        st = ((_variants(doc).get(vk) or {}).get("models") or {}).get(m_key)
        if st:
            return _model_rec(st)
    runs = (doc or {}).get("runs") or {}
    r_vars = (runs.get(_SIGMA_GPU_TAGS.get(m_key)) or {}).get("variants") or {}
    for vb in r_vars.values():
        if isinstance(vb, dict):
            return _model_rec(vb)
    return None


def _pytorch_rec(doc, fw, mode):
    """One BERT-base block of the PyTorch-artifact study; `time` as run."""
    body = ((doc or {}).get(fw) or {}).get(mode)
    if not isinstance(body, dict) or PYTORCH_LABEL not in (
        body.get("llm") or {}
    ):
        return None
    cm = ((body.get("comm") or {}).get("llm") or {}).get(PYTORCH_LABEL) or {}
    ac = ((body.get("accuracy") or {}).get("llm") or {}).get(PYTORCH_LABEL)
    off_ms = ((body.get("offline") or {}).get("llm") or {}).get(PYTORCH_LABEL)
    return {
        "rounds": _first(cm.get("rounds")),
        "online": _first(cm.get("bytes")),
        "key": _first(cm.get("key_bytes_1p_l128"), cm.get("key_bytes_1p")),
        "time": _scaled(body["llm"][PYTORCH_LABEL], 1e-3),
        "offline": _scaled(off_ms, 1e-3),
        "mae": _first(ac.get("mae")) if isinstance(ac, dict) else None,
    }


def _pytorch_times(doc, mode, artifact):
    """Online and whole-run seconds of a PyTorch-study row, or None.

    When an artifact ran with cached TupleProvider replay (`offline` present),
    `time` is online replay and `total` adds the offline fill time; otherwise
    (inline TFP), `whole` stands in for both. PriX's whole run is the inline
    run (`prix`) and its online phase the replay run (`prix_online`).
    """
    whole = _pytorch_rec(doc, "crypten" if artifact else "prix", mode)
    if whole is None:
        return None
    if artifact:
        off = whole.get("offline")
        total = whole["time"] + off if off is not None else whole["time"]
        return {"time": whole["time"], "total": total}
    online = _pytorch_rec(doc, "prix_online", mode)
    return {
        "time": online["time"] if online else None,
        "total": whole["time"],
    }


def _gate_rec(st, key=None, mae=None, tex=None):
    """Row of one scalar gate on CPU: per-element bytes, batch seconds."""
    online = _scaled(st.get("time_ms"), 1e-3)
    counters = {
        "rounds": _first(st.get("rounds")),
        "online": _first(st.get("online_bytes_per_elem")),
        "key": _first(
            key,
            st.get("key_bytes_per_elem_l128"),
            st.get("key_bytes_per_elem"),
        ),
        "mae": _first(mae, st.get("mae")),
    }
    total = _whole_run(online, _first(st.get("time_offline_s")))
    return _row(counters, cpu={"time": online, "total": total}, tex=tex)


def _official_gate_rec(st):
    """Upstream FuseFSS gate: fresh-mask key and interior MAE in the chain."""
    return _gate_rec(
        st,
        key=st.get("key_bytes_per_elem_unreused"),
        mae=st.get("mae_interior"),
        tex={"key": _fmt_fuse_key(st) + r"\,B", "mae": _fmt_mae_cell(st)},
    )


def _row(counters, cpu=None, gpu=None, tex=None):
    """Row record: counters plus each device's online and whole-run times."""
    rec = {k: counters.get(k) for k in ("rounds", "online", "key", "mae")}
    for dev, timed in (("cpu", cpu), ("gpu", gpu)):
        rec[f"{dev}_online"] = timed["time"] if timed else None
        rec[f"{dev}_total"] = timed["total"] if timed else None
    rec["tex"] = tex or {}
    return rec


def _block(block_id, prefix, label, names, chain, factors, extra_rows=()):
    """Assemble a block and settle what its CPU and GPU columns time.

    A device column times whole runs (offline + online) when every system of
    the chain has one, and the online phase otherwise, so a factor never
    compares a whole run with an online phase. `cpu` / `gpu` hold that time,
    and `*_offline` the offline part where the column shows whole runs.
    """
    rows = [*extra_rows, *zip(names, chain, strict=True)]
    for dev in ("cpu", "gpu"):
        whole = all(r[f"{dev}_total"] is not None for r in chain)
        for _, rec in rows:
            total, online = rec[f"{dev}_total"], rec[f"{dev}_online"]
            rec[dev] = total if whole else online
            split = whole and None not in (total, online) and online < total
            rec[f"{dev}_offline"] = total - online if split else None
    return {
        "id": block_id,
        "prefix": prefix,
        "label": label,
        "rows": rows,
        "chain": chain,
        "factors": tuple(name for name, _ in factors),
        "factor_tex": tuple(tex for _, tex in factors),
    }


def _gelu_gate(doc, vkey):
    return ((_variants(doc).get(vkey) or {}).get("primitives") or {}).get(
        "gelu"
    )


def decomp_blocks(
    prix_cpu,
    sigma_cpu,
    fusefss_cpu,
    pytorch_cpu=None,
    prix_gpu=None,
    sigma_gpu=None,
    fusefss_gpu=None,
    pytorch_gpu=None,
    include_spline=True,
):
    """Return the decomposition blocks, one per external artifact.

    A block has display `rows` of (TeX name, record) and a `chain` of records
    from the artifact to PriX `spline` (or to PriX's matching preset when
    `include_spline=False`); factor i is chain[i] / chain[i + 1], named
    `factors[i]`, and their product is chain[0] / chain[-1]. Records hold
    rounds, bytes (`online`, `key`), seconds (`cpu`, `gpu`, and their
    `*_online` and `*_offline` parts) and `mae`; see `_block` for the times.
    """
    blocks = []
    pfx = "" if include_spline else "Sys"

    # SIGMA on 12-layer BERT-base (L=128; L=16 in smoke runs). The artifact
    # runs SIGMA's published settings, so the implementation factor compares
    # it with `sigma_paper`; `sigma_paper` -> `sigma` is the move to the
    # common ring and precision.
    sigma_presets = (
        ("sigma_paper", "sigma", "spline")
        if include_spline
        else ("sigma_paper", "sigma")
    )
    sigma_names = (
        r"Official SIGMA (EzPC, 50b, $f{=}12$)",
        r"PriX \texttt{sigma\_paper} (50b, $f{=}12$)",
        r"PriX \texttt{sigma} (64b, $f{=}16$)",
        *((r"SplineX (64b, $f{=}16$)",) if include_spline else ()),
    )
    sigma_factors = (
        (("Impl", "Impl."), ("Ring", "Ring"), ("Prot", "Prot."))
        if include_spline
        else (("Impl", "Impl."), ("Ring", "Ring"))
    )
    for m_key in ("bert_base", "bert_base_16"):
        cpu = [_sigma_model(sigma_cpu, m_key)] + [
            _prix_model(prix_cpu, v, m_key) for v in sigma_presets
        ]
        if not all(cpu):
            continue
        gpu = [_sigma_model(sigma_gpu, m_key)] + [
            _prix_model(prix_gpu, v, m_key) for v in sigma_presets
        ]
        seq = 128 if m_key == "bert_base" else 16
        blocks.append(
            _block(
                f"sigma:{m_key}",
                f"{pfx}DecompSigma",
                rf"\textbf{{SIGMA}}\\12L BERT ($L={seq}$)",
                sigma_names,
                [_row(c, c, g) for c, g in zip(cpu, gpu, strict=True)],
                sigma_factors,
            )
        )
        break

    # FuseFSS: the scalar GeLU gate on CPU.
    flut = _gelu_gate(fusefss_cpu, "fusefss_lut16_cpu")
    fsp = _gelu_gate(fusefss_cpu, "fusefss_spline_cpu")
    pf_g = _gelu_gate(prix_cpu, "fusefss")
    px_g = _gelu_gate(prix_cpu, "spline") if include_spline else None
    if fsp and pf_g and (px_g or not include_spline):
        lut_name = r"Official FuseFSS (\texttt{lut16}, 1-mask$^\dagger$)"
        fuse_names = (
            r"Official FuseFSS (\texttt{spline}, 1-mask$^\ddagger$)",
            r"PriX \texttt{fusefss} (fresh, ARS)",
            *((r"SplineX (deferred shift)",) if include_spline else ()),
        )
        fuse_chain = [
            _official_gate_rec(fsp),
            _gate_rec(pf_g),
            *((_gate_rec(px_g),) if include_spline else ()),
        ]
        fuse_factors = (
            (("Impl", r"Impl.$^{\S\P}$"), ("Prot", "Prot."))
            if include_spline
            else (("Impl", r"Impl.$^{\S\P}$"),)
        )
        blocks.append(
            _block(
                "fusefss:gelu",
                f"{pfx}DecompFuse",
                r"\textbf{FuseFSS}\\GeLU gate (per elem.)",
                fuse_names,
                fuse_chain,
                fuse_factors,
                extra_rows=[(lut_name, _official_gate_rec(flut))]
                if flut
                else (),
            )
        )

    # FuseFSS: 12-layer BERT-base through the artifact's CUDA bridge.
    f_gpu = _variants(fusefss_gpu).get("fusefss_official_gpu") or {}
    models = [
        _model_rec((f_gpu.get("models") or {}).get("bert_base")),
        _prix_model(prix_gpu, "fusefss", "bert_base"),
        *(
            (_prix_model(prix_gpu, "spline", "bert_base"),)
            if include_spline
            else ()
        ),
    ]
    if all(models):
        blocks.append(
            _block(
                "fusefss:bert_base_gpu",
                f"{pfx}DecompFuseModel",
                r"\textbf{FuseFSS}\\12L BERT GPU",
                (
                    r"Official FuseFSS (GPU bridge)",
                    r"PriX \texttt{fusefss} (GPU)",
                    *((r"SplineX (GPU)",) if include_spline else ()),
                ),
                [
                    _row({"online": m["online"], "key": m["key"]}, gpu=m)
                    for m in models
                ],
                (
                    (("Impl", r"Impl.$^\P$"), ("Prot", "Prot."))
                    if include_spline
                    else (("Impl", r"Impl.$^\P$"),)
                ),
            )
        )

    # Curl: 3-step decomposition separating pure compiler/implementation
    # speedup (`curl_gmw`, 8-round GMW) from the comparison protocol change
    # (`curl_prob`, 2-round Pi_Cmp) and the full move to `spline`. The
    # PyTorch results' "curl" / "shaft" keys hold PriX's `curl_prob` /
    # `shaft_prob` (benchmark_prix_vs_crypten.PRIX_VARIANTS).
    curl_sides = (
        (
            ("crypten", "curl"),
            ("prix", "curl_gmw"),
            ("prix", "curl"),
            ("prix", "spline"),
        )
        if include_spline
        else (("crypten", "curl"), ("prix", "curl_gmw"), ("prix", "curl"))
    )
    curl_counters = [_pytorch_rec(pytorch_cpu, fw, m) for fw, m in curl_sides]
    if all(curl_counters):
        curl_chain = [
            _row(
                rec,
                _pytorch_times(pytorch_cpu, m, fw == "crypten"),
                _pytorch_times(pytorch_gpu, m, fw == "crypten"),
            )
            for rec, (fw, m) in zip(curl_counters, curl_sides, strict=True)
        ]
        blocks.append(
            _block(
                "curl:bert_base_16",
                f"{pfx}DecompCurl",
                r"\textbf{Curl}\\1-Blk ($L{=}16$)",
                (
                    r"Official Curl (PyTorch, TFP, GMW)",
                    r"PriX \texttt{curl\_gmw} (same protocol)",
                    r"PriX \texttt{curl\_prob} ($\Pi_{\mathsf{Cmp}}$)",
                    *((r"SplineX (ours)",) if include_spline else ()),
                ),
                curl_chain,
                (
                    (("Impl", "Impl."), ("Cmp", "Cmp."), ("Prot", "Prot."))
                    if include_spline
                    else (("Impl", "Impl."), ("Cmp", "Cmp."))
                ),
            )
        )

    # SHAFT: one BERT-base block (L=16) against the PyTorch artifact, whose
    # run generates correlated randomness inline with 0-round local truncation.
    shaft_sides = (
        (("crypten", "shaft"), ("prix", "shaft"), ("prix", "spline"))
        if include_spline
        else (("crypten", "shaft"), ("prix", "shaft"))
    )
    shaft_counters = [_pytorch_rec(pytorch_cpu, fw, m) for fw, m in shaft_sides]
    if all(shaft_counters):
        shaft_chain = [
            _row(
                rec,
                _pytorch_times(pytorch_cpu, m, fw == "crypten"),
                _pytorch_times(pytorch_gpu, m, fw == "crypten"),
            )
            for rec, (fw, m) in zip(shaft_counters, shaft_sides, strict=True)
        ]
        blocks.append(
            _block(
                "shaft:bert_base_16",
                f"{pfx}DecompShaft",
                r"\textbf{SHAFT}\\1-Blk ($L{=}16$)",
                (
                    r"Official SHAFT (PyTorch, local trunc.$^\parallel$)",
                    r"PriX \texttt{shaft\_prob} ($\mathsf{TruncPr}$, "
                    r"$\Pi_{\mathsf{Cmp}}$, $\bmod P$)",
                    *((r"SplineX (ours)",) if include_spline else ()),
                ),
                shaft_chain,
                (
                    (("Impl", r"Impl.$^\P$"), ("Prot", "Prot."))
                    if include_spline
                    else (("Impl", r"Impl.$^\P$"),)
                ),
            )
        )
    return blocks


def decomp_ratios(block):
    """Return {factor: {metric: ratio}}, with the product under "Tot"."""
    chain = block["chain"]
    steps = list(zip(block["factors"], chain, chain[1:], strict=False))
    steps.append(("Tot", chain[0], chain[-1]))
    metrics = [m for m, _ in DECOMP_METRICS + PHASE_METRICS]
    return {
        name: {m: _ratio(a.get(m), b.get(m)) for m in metrics}
        for name, a, b in steps
    }


def _fmt_split_time(rec, dev):
    """A time cell: whole run (offline + online), or the online phase."""
    if rec.get(f"{dev}_offline") is None:
        return _fmt_time(rec.get(dev))
    return (
        f"{_fmt_time(rec[dev])} ({_fmt_time(rec[f'{dev}_offline'])} + "
        f"{_fmt_time(rec[f'{dev}_online'])})"
    )


def _fmt_rec_cells(rec, include_gpu=True):
    tex = rec.get("tex") or {}
    mae = rec.get("mae")
    cells = [
        f"{int(rec['rounds']):,}" if rec.get("rounds") else "--",
        _fmt_bytes(rec.get("online")),
        tex.get("key") or _fmt_bytes(rec.get("key") or None),
        _fmt_split_time(rec, "cpu"),
    ]
    if include_gpu:
        cells.append(_fmt_split_time(rec, "gpu"))
    cells.append(
        tex.get("mae") or (f"${texsci(mae)}$" if mae is not None else "--")
    )
    return tuple(cells)


def _fmt_factor_val(v, bold=False):
    """Format a single factor ratio without appending ``x`` to ``div.``."""
    if v is None:
        return "--"
    s = _fmt_x(v)
    if s == "div.":
        return r"\textbf{div.}" if bold else "div."
    if bold:
        if s.startswith(r"\ensuremath{") and s.endswith("}"):
            inner = s[len(r"\ensuremath{") : -1]
            return rf"$\boldsymbol{{{inner}\times}}$"
        return rf"\textbf{{{s}$\times$}}"
    return rf"{s}$\times$"


def _fmt_factor_cell(ratios, metric):
    vals = [r[metric] for name, r in ratios.items() if name != "Tot"]
    if all(v is None for v in vals):
        return "--"
    tot = ratios["Tot"][metric]
    tot_s = _fmt_factor_val(tot, bold=True)
    if len(vals) == 1:
        return tot_s
    parts = " / ".join(_fmt_factor_val(v) for v in vals)
    return f"{parts} ({tot_s})"


def decomp_external_rows(*docs, include_spline=True, **more_docs):
    """Render the external-artifact decomposition table and its macros.

    Takes the arguments of `decomp_blocks`. Each block ends in a row of
    factors whose product is the total, up to rounding of the printed values.
    The macros also carry the factors of each phase (`...CpuOnlineX`,
    `...CpuOfflineX`) wherever both systems of a step have that phase.
    """
    blocks = decomp_blocks(*docs, include_spline=include_spline, **more_docs)
    has_gpu = any(
        rec.get("gpu") is not None for blk in blocks for _, rec in blk["rows"]
    )
    gpu_hdr = r"\textbf{GPU} & " if has_gpu else ""
    row_metrics = [m for m, _ in DECOMP_METRICS if has_gpu or m != "gpu"]
    lines = [
        r"\textbf{Baseline} & \textbf{System / Factor} & \textbf{Rounds} & "
        r"\textbf{Online 1P} & \textbf{Key ($\lambda{=}128$)} & "
        rf"\textbf{{CPU}} & {gpu_hdr}\textbf{{MAE}} \\",
    ]
    macros = {}
    for block in blocks:
        ratios = decomp_ratios(block)
        rows = [
            (name, *_fmt_rec_cells(rec, include_gpu=has_gpu))
            for name, rec in block["rows"]
        ]
        if len(block["factor_tex"]) == 1:
            factor_name = block["factor_tex"][0]
        else:
            factor_name = r"\ / ".join(block["factor_tex"]) + r"\ (Total)"
        rows.append(
            (
                rf"\emph{{{factor_name}}}",
                *(_fmt_factor_cell(ratios, m) for m in row_metrics),
            )
        )
        for name, by_metric in ratios.items():
            for m, suffix in DECOMP_METRICS + PHASE_METRICS:
                if by_metric[m] is not None:
                    macros[f"{block['prefix']}{name}{suffix}X"] = _fmt_x(
                        by_metric[m]
                    )
        if block["id"] == "fusefss:gelu":
            macros["DecompFuseUnreusedKeyKB"] = (
                f"{block['chain'][0]['key'] / 1e3:.1f}"
            )
        label = rf"\shortstack[l]{{{block['label']}}}"
        lines.append(r"\midrule")
        lines.append(
            f"\\multirow{{{len(rows)}}}{{*}}{{{label}}}"
            f" & {' & '.join(rows[0])} \\\\"
        )
        lines.extend(f" & {' & '.join(row)} \\\\" for row in rows[1:])
    colspec = "@{}llrrrrrr@{}" if has_gpu else "@{}llrrrrr@{}"
    tex = (
        f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    return tex, macros

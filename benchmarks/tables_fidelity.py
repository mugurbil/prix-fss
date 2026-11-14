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


def fss_baseline_rows(prix_doc, sigma_cpu, fusefss_cpu):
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
        (r"PriX \texttt{fss}", prix_doc.get("fss", {}), False),
    ]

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
    prix_mods = (prix_doc.get("fss") or {}).get("models") or {}
    m_key = (
        "bert_base"
        if ("bert_base" in sig_mods and "bert_base" in prix_mods)
        else (
            "bert_base_16"
            if ("bert_base_16" in sig_mods and "bert_base_16" in prix_mods)
            else None
        )
    )
    macros = {}
    if m_key:
        seq = 128 if m_key == "bert_base" else 16
        lines.append(
            f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{12-layer BERT-base "
            f"($L = {seq}$; 1P online MB, 1P key GB, CPU s, block MAE)}}}} \\\\"
        )
        mod_systems = [
            ("Official SIGMA C++", sigma_v),
            (r"PriX \texttt{sigma\_paper}", prix_doc.get("sigma_paper", {})),
            (r"PriX \texttt{sigma}", prix_doc.get("sigma", {})),
            (r"PriX \texttt{fusefss}", prix_doc.get("fusefss", {})),
            (r"PriX \texttt{fss}", prix_doc.get("fss", {})),
        ]
        mgroup = []
        for sname, body in mod_systems:
            st = (body.get("models") or {}).get(m_key)
            if not st:
                continue
            rds = int(_ext_val(st, "total_rounds"))
            on_mb = float(_ext_val(st, "total_online_gb_1p")) * 1000.0
            key_gb = float(_ext_val(st, "total_key_gb_1p"))
            t_s = float(_ext_val(st, "total_time_s"))
            mae = float(st["mae"])
            mgroup.append(
                (
                    sname,
                    f"{rds:,}",
                    f"{on_mb:.1f} MB",
                    f"{key_gb:.2f} GB",
                    f"{t_s:.2f} s",
                    f"${texsci(mae)}$",
                )
            )
            if sname == "Official SIGMA C++":
                macros["BaseOfficialSigmaBertRounds"] = f"{rds:,}"
                macros["BaseOfficialSigmaBertOnlineMB"] = f"{on_mb:.0f}"
                macros["BaseOfficialSigmaBertKeyGB"] = f"{key_gb:.2f}"
                macros["BaseOfficialSigmaBertTimeS"] = f"{t_s:.1f}"
                macros["BaseOfficialSigmaBertMae"] = texsci(mae)
                fss_st = prix_mods.get(m_key)
                if fss_st:
                    fss_rds = float(_ext_val(fss_st, "total_rounds"))
                    if fss_rds > 0:
                        macros["BaseFssVsOfficialSigmaRoundsX"] = (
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


def _ratio(num, den):
    if num is None or den is None or float(den) <= 0:
        return None
    v = float(num) / float(den)
    return v if math.isfinite(v) else None


def _fmt_x(val):
    if val is None:
        return "--"
    if val >= 100.0:
        return f"{val:.0f}"
    if val >= 1.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _fmt_decomp_cell(art, mid, tgt, bold=True):
    ir = _ratio(art, mid)
    pr = _ratio(mid, tgt)
    tr = _ratio(art, tgt)
    if ir is not None and pr is not None and tr is not None:
        tot = (
            rf"\textbf{{{_fmt_x(tr)}$\times$}}"
            if bold
            else f"{_fmt_x(tr)}$\\times$"
        )
        return rf"{_fmt_x(ir)}$\times$ / {_fmt_x(pr)}$\times$ ({tot})"
    if pr is not None:
        return rf"-- / {_fmt_x(pr)}$\times$ (--)"
    return "--"


def _fmt_mb_or_gb(gb):
    if gb is None:
        return "--"
    if gb < 1.0:
        return f"{gb * 1000.0:.1f} MB"
    return f"{gb:.2f} GB"


def _prix_model_rec(doc, vkey, m_key):
    st = ((doc or {}).get(vkey) or {}).get("models", {}).get(m_key)
    if not isinstance(st, dict):
        return None
    on_gb = _ext_val(st, "total_online_gb_1p")
    if on_gb is None and st.get("online_bytes_1p") is not None:
        on_gb = float(st["online_bytes_1p"]) / 1e9
    key_gb = _ext_val(st, "total_key_gb_1p_l128") or _ext_val(
        st, "total_key_gb_1p"
    )
    if key_gb is None:
        kb = st.get("key_bytes_1p_l128", st.get("key_bytes_1p"))
        key_gb = float(kb) / 1e9 if kb is not None else None
    rds = _ext_val(st, "total_rounds") or st.get("rounds")
    t_s = _ext_val(st, "total_time_s") or st.get("time_s")
    return {
        "rounds": float(rds) if rds is not None else None,
        "online_gb": float(on_gb) if on_gb is not None else None,
        "key_gb": float(key_gb) if key_gb is not None else None,
        "time_s": float(t_s) if t_s is not None else None,
        "mae": float(st["mae"]) if st.get("mae") is not None else None,
    }


def _official_model_rec(st):
    if not isinstance(st, dict):
        return None
    rds = _ext_val(st, "total_rounds") or st.get("rounds")
    on_gb = _ext_val(st, "total_online_gb_1p")
    if on_gb is None:
        if st.get("online_bytes_1p") is not None:
            on_gb = float(st["online_bytes_1p"]) / 1e9
        elif st.get("online_comm_bytes_P0") is not None:
            on_gb = float(st["online_comm_bytes_P0"]) / 2e9
    key_gb = _ext_val(st, "total_key_gb_1p")
    if key_gb is None:
        kb = (
            st.get("key_bytes_1p")
            or st.get("key_size_bytes_P0")
            or st.get("key_bytes_P0")
        )
        key_gb = float(kb) / 1e9 if kb is not None else None
    t_s = (
        _ext_val(st, "total_time_s")
        or st.get("time_s")
        or st.get("online_time_s_median")
        or st.get("time_per_sample_s")
    )
    if t_s is None and st.get("online_time_ms") is not None:
        t_s = float(st["online_time_ms"]) / 1000.0
    return {
        "rounds": float(rds) if rds is not None else None,
        "online_gb": float(on_gb) if on_gb is not None else None,
        "key_gb": float(key_gb) if key_gb is not None else None,
        "time_s": float(t_s) if t_s is not None else None,
        "mae": float(st["mae"]) if st.get("mae") is not None else None,
    }


def _lookup_sigma_model(doc, m_key):
    if not isinstance(doc, dict):
        return None
    variants = doc.get("variants") or {}
    for vk in ("sigma_official_cpu", "sigma_official_gpu"):
        m = (variants.get(vk) or {}).get("models", {}).get(m_key)
        if m:
            return _official_model_rec(m)
    spec_map = {"bert_base": "bert-base_s128", "bert_base_16": "bert-base_s16"}
    tag = spec_map.get(m_key)
    if tag:
        r_vars = (doc.get("runs") or {}).get(tag, {}).get("variants") or {}
        for vb in r_vars.values():
            rec = _official_model_rec(vb)
            if rec:
                return rec
    return None


def _pytorch_rec(doc, fw, mode, label="BertBase (1-Block, seq=16)"):
    if not isinstance(doc, dict):
        return None
    fw_d = doc.get(fw)
    if not fw_d and fw == "prix_online":
        fw_d = doc.get("prix")
    body = (fw_d or {}).get(mode)
    if not isinstance(body, dict) or label not in (body.get("llm") or {}):
        return None
    cm = ((body.get("comm") or {}).get("llm") or {}).get(label) or {}
    ac = ((body.get("accuracy") or {}).get("llm") or {}).get(label) or {}
    kb = cm.get("key_bytes_1p_l128", cm.get("key_bytes_1p"))
    return {
        "rounds": float(cm["rounds"]) if cm.get("rounds") is not None else None,
        "online_mb": (
            float(cm["bytes"]) / 1e6 if cm.get("bytes") is not None else None
        ),
        "key_mb": float(kb) / 1e6 if kb is not None else None,
        "time_ms": float(body["llm"][label]),
        "mae": (
            float(ac["mae"])
            if isinstance(ac, dict) and ac.get("mae") is not None
            else None
        ),
    }


def _emit_decomp_macros(macros, prefix, art, mid, tgt, keys):
    for m_key, suffix in keys:
        a = (art or {}).get(m_key)
        m = (mid or {}).get(m_key)
        t = (tgt or {}).get(m_key)
        ir = _ratio(a, m)
        pr = _ratio(m, t)
        tr = _ratio(a, t)
        if ir is not None:
            macros[f"{prefix}Impl{suffix}X"] = _fmt_x(ir)
        if pr is not None:
            macros[f"{prefix}Prot{suffix}X"] = _fmt_x(pr)
        if tr is not None:
            macros[f"{prefix}Tot{suffix}X"] = _fmt_x(tr)


def decomp_external_rows(
    prix_cpu,
    sigma_cpu,
    fusefss_cpu,
    pytorch_cpu=None,
    prix_gpu=None,
    sigma_gpu=None,
    fusefss_gpu=None,
    pytorch_gpu=None,
):
    """Render external-artifact Impl x Prot = Total decomposition table."""
    lines = [
        r"\textbf{Baseline} & \textbf{System / Factor} & \textbf{Rounds} & "
        r"\textbf{Online 1P} & \textbf{Key ($\lambda{=}128$)} & "
        r"\textbf{CPU} & \textbf{GPU} & \textbf{MAE} \\",
        r"\midrule",
    ]
    macros = {}

    # 1. SIGMA: 12L BERT-base (prefer L=128; fallback L=16 for SMOKE)
    m_key = None
    for cand in ("bert_base", "bert_base_16"):
        if _lookup_sigma_model(sigma_cpu, cand) and _prix_model_rec(
            prix_cpu, "fss", cand
        ):
            m_key = cand
            break
    if m_key:
        seq = 128 if m_key == "bert_base" else 16
        sig_art = _lookup_sigma_model(sigma_cpu, m_key)
        sig_gpu = _lookup_sigma_model(sigma_gpu, m_key)
        sig_pap = _prix_model_rec(prix_cpu, "sigma_paper", m_key)
        sig_pap_g = _prix_model_rec(prix_gpu, "sigma_paper", m_key)
        sig_px = _prix_model_rec(prix_cpu, "sigma", m_key)
        sig_px_g = _prix_model_rec(prix_gpu, "sigma", m_key)
        fss_px = _prix_model_rec(prix_cpu, "fss", m_key)
        fss_px_g = _prix_model_rec(prix_gpu, "fss", m_key)

        srows = []
        for sname, cpu_r, gpu_r in [
            (r"Official SIGMA (EzPC, 50b, $f{=}12$)", sig_art, sig_gpu),
            (r"PriX \texttt{sigma\_paper} (50b, $f{=}12$)", sig_pap, sig_pap_g),
            (r"PriX \texttt{sigma} (64b, $f{=}16$)", sig_px, sig_px_g),
            (r"PriX \texttt{fss} (64b, $f{=}16$)", fss_px, fss_px_g),
        ]:
            if not cpu_r:
                continue
            gt_s = (
                f"{gpu_r['time_s']:.2f}\\,s"
                if gpu_r and gpu_r.get("time_s") is not None
                else "--"
            )
            mae_s = (
                f"${texsci(cpu_r['mae'])}$"
                if cpu_r.get("mae") is not None
                else "--"
            )
            srows.append(
                (
                    sname,
                    f"{int(cpu_r['rounds']):,}" if cpu_r["rounds"] else "--",
                    _fmt_mb_or_gb(cpu_r["online_gb"]),
                    _fmt_mb_or_gb(cpu_r["key_gb"]),
                    f"{cpu_r['time_s']:.2f}\\,s"
                    if cpu_r.get("time_s") is not None
                    else "--",
                    gt_s,
                    mae_s,
                )
            )
        if sig_art and sig_px and fss_px:
            gt_a = sig_gpu["time_s"] if sig_gpu else None
            gt_m = sig_px_g["time_s"] if sig_px_g else None
            gt_t = fss_px_g["time_s"] if fss_px_g else None
            srows.append(
                (
                    r"\emph{Impl.\ / Prot.\ (Total)}",
                    _fmt_decomp_cell(
                        sig_art["rounds"], sig_px["rounds"], fss_px["rounds"]
                    ),
                    _fmt_decomp_cell(
                        sig_art["online_gb"],
                        sig_px["online_gb"],
                        fss_px["online_gb"],
                    ),
                    _fmt_decomp_cell(
                        sig_art["key_gb"], sig_px["key_gb"], fss_px["key_gb"]
                    ),
                    _fmt_decomp_cell(
                        sig_art["time_s"], sig_px["time_s"], fss_px["time_s"]
                    ),
                    _fmt_decomp_cell(gt_a, gt_m, gt_t),
                    _fmt_decomp_cell(
                        sig_art["mae"], sig_px["mae"], fss_px["mae"]
                    ),
                )
            )
            _emit_decomp_macros(
                macros,
                "DecompSigma",
                {
                    "rounds": sig_art["rounds"],
                    "online": sig_art["online_gb"],
                    "key": sig_art["key_gb"],
                    "cpu": sig_art["time_s"],
                    "gpu": gt_a,
                    "mae": sig_art["mae"],
                },
                {
                    "rounds": sig_px["rounds"],
                    "online": sig_px["online_gb"],
                    "key": sig_px["key_gb"],
                    "cpu": sig_px["time_s"],
                    "gpu": gt_m,
                    "mae": sig_px["mae"],
                },
                {
                    "rounds": fss_px["rounds"],
                    "online": fss_px["online_gb"],
                    "key": fss_px["key_gb"],
                    "cpu": fss_px["time_s"],
                    "gpu": gt_t,
                    "mae": fss_px["mae"],
                },
                (
                    ("rounds", "Rounds"),
                    ("online", "Online"),
                    ("key", "Key"),
                    ("cpu", "Cpu"),
                    ("gpu", "Gpu"),
                    ("mae", "Mae"),
                ),
            )
        blk = f"\\shortstack[l]{{\\textbf{{SIGMA}}\\\\12L BERT ($L={seq}$)}}"
        lines.append(
            f"\\multirow{{{len(srows)}}}{{*}}{{{blk}}}"
            f" & {srows[0][0]} & {' & '.join(srows[0][1:])} \\\\"
        )
        for row in srows[1:]:
            lines.append(f" & {row[0]} & {' & '.join(row[1:])} \\\\")
        lines.append(r"\midrule")

    # 2. FuseFSS: GeLU scalar gate (+ 12L BERT GPU if present)
    fuse_vars = (fusefss_cpu or {}).get("variants", {})
    flut = (
        (fuse_vars.get("fusefss_lut16_cpu") or {})
        .get("primitives", {})
        .get("gelu")
    )
    fsp = (
        (fuse_vars.get("fusefss_spline_cpu") or {})
        .get("primitives", {})
        .get("gelu")
    )
    pf_g = (
        ((prix_cpu or {}).get("fusefss") or {}).get("primitives") or {}
    ).get("gelu")
    px_g = ((prix_cpu or {}).get("fss") or {}).get("primitives", {}).get("gelu")
    if fsp and pf_g and px_g:
        frows = []
        lut_lbl = r"Official FuseFSS (\texttt{lut16}, 1-mask$^\dagger$)"
        sp_lbl = r"Official FuseFSS (\texttt{spline}, 1-mask$^\ddagger$)"
        for sname, st, is_fuse in [
            (lut_lbl, flut, True),
            (sp_lbl, fsp, True),
            (r"PriX \texttt{fusefss} (fresh, ARS)", pf_g, False),
            (r"PriX \texttt{fss} (deferred shift)", px_g, False),
        ]:
            if not st:
                continue
            kb = st.get("key_bytes_per_elem_l128", st.get("key_bytes_per_elem"))
            kstr = (
                _fmt_fuse_key(st) + r"\,B"
                if is_fuse
                else f"{float(kb):,.0f}\\,B"
            )
            frows.append(
                (
                    sname,
                    str(int(st["rounds"])),
                    f"{float(st['online_bytes_per_elem']):.1f}\\,B",
                    kstr,
                    f"{float(st['time_ms']):.1f}\\,ms",
                    "--",
                    _fmt_mae_cell(st),
                )
            )
        f_unr_k = fsp.get(
            "key_bytes_per_elem_unreused", fsp.get("key_bytes_per_elem")
        )
        f_mae = fsp.get("mae_interior", fsp.get("mae"))
        pf_k = pf_g.get(
            "key_bytes_per_elem_l128", pf_g.get("key_bytes_per_elem")
        )
        px_k = px_g.get(
            "key_bytes_per_elem_l128", px_g.get("key_bytes_per_elem")
        )
        frows.append(
            (
                r"\emph{Impl.$^\S$ / Prot.\ (Total)}",
                _fmt_decomp_cell(fsp["rounds"], pf_g["rounds"], px_g["rounds"]),
                _fmt_decomp_cell(
                    fsp["online_bytes_per_elem"],
                    pf_g["online_bytes_per_elem"],
                    px_g["online_bytes_per_elem"],
                ),
                _fmt_decomp_cell(f_unr_k, pf_k, px_k),
                _fmt_decomp_cell(
                    fsp["time_ms"], pf_g["time_ms"], px_g["time_ms"]
                ),
                "--",
                _fmt_decomp_cell(f_mae, pf_g.get("mae"), px_g.get("mae")),
            )
        )
        if f_unr_k is not None:
            macros["DecompFuseUnreusedKeyKB"] = f"{float(f_unr_k) / 1e3:.1f}"
        _emit_decomp_macros(
            macros,
            "DecompFuse",
            {
                "rounds": fsp["rounds"],
                "online": fsp["online_bytes_per_elem"],
                "key": f_unr_k,
                "cpu": fsp["time_ms"],
                "mae": f_mae,
            },
            {
                "rounds": pf_g["rounds"],
                "online": pf_g["online_bytes_per_elem"],
                "key": pf_k,
                "cpu": pf_g["time_ms"],
                "mae": pf_g.get("mae"),
            },
            {
                "rounds": px_g["rounds"],
                "online": px_g["online_bytes_per_elem"],
                "key": px_k,
                "cpu": px_g["time_ms"],
                "mae": px_g.get("mae"),
            },
            (
                ("rounds", "Rounds"),
                ("online", "Online"),
                ("key", "Key"),
                ("cpu", "Cpu"),
                ("mae", "Mae"),
            ),
        )
        blk = r"\shortstack[l]{\textbf{FuseFSS}\\GeLU gate (per elem.)}"
        lines.append(
            f"\\multirow{{{len(frows)}}}{{*}}{{{blk}}}"
            f" & {frows[0][0]} & {' & '.join(frows[0][1:])} \\\\"
        )
        for row in frows[1:]:
            lines.append(f" & {row[0]} & {' & '.join(row[1:])} \\\\")
        lines.append(r"\midrule")

        fg_mod = _official_model_rec(
            (
                ((fusefss_gpu or {}).get("variants") or {}).get(
                    "fusefss_official_gpu"
                )
                or {}
            )
            .get("models", {})
            .get("bert_base")
        )
        pf_mod_g = _prix_model_rec(prix_gpu, "fusefss", "bert_base")
        px_mod_g = _prix_model_rec(prix_gpu, "fss", "bert_base")
        if fg_mod and pf_mod_g and px_mod_g:
            fgrows = [
                (
                    r"Official FuseFSS (GPU bridge)",
                    "--",
                    _fmt_mb_or_gb(fg_mod["online_gb"]),
                    _fmt_mb_or_gb(fg_mod["key_gb"]),
                    "--",
                    f"{fg_mod['time_s']:.2f}\\,s"
                    if fg_mod["time_s"] is not None
                    else "--",
                    "--",
                ),
                (
                    r"PriX \texttt{fusefss} / \texttt{fss} (GPU)",
                    "--",
                    f"{_fmt_mb_or_gb(pf_mod_g['online_gb'])} / "
                    f"{_fmt_mb_or_gb(px_mod_g['online_gb'])}",
                    f"{_fmt_mb_or_gb(pf_mod_g['key_gb'])} / "
                    f"{_fmt_mb_or_gb(px_mod_g['key_gb'])}",
                    "--",
                    f"{pf_mod_g['time_s']:.2f} / {px_mod_g['time_s']:.2f}\\,s",
                    "--",
                ),
                (
                    r"\emph{Impl.\ / Prot.\ (Total)}",
                    "--",
                    _fmt_decomp_cell(
                        fg_mod["online_gb"],
                        pf_mod_g["online_gb"],
                        px_mod_g["online_gb"],
                    ),
                    _fmt_decomp_cell(
                        fg_mod["key_gb"], pf_mod_g["key_gb"], px_mod_g["key_gb"]
                    ),
                    "--",
                    _fmt_decomp_cell(
                        fg_mod["time_s"], pf_mod_g["time_s"], px_mod_g["time_s"]
                    ),
                    "--",
                ),
            ]
            _emit_decomp_macros(
                macros,
                "DecompFuseModel",
                {
                    "online": fg_mod["online_gb"],
                    "key": fg_mod["key_gb"],
                    "gpu": fg_mod["time_s"],
                },
                {
                    "online": pf_mod_g["online_gb"],
                    "key": pf_mod_g["key_gb"],
                    "gpu": pf_mod_g["time_s"],
                },
                {
                    "online": px_mod_g["online_gb"],
                    "key": px_mod_g["key_gb"],
                    "gpu": px_mod_g["time_s"],
                },
                (("online", "Online"), ("key", "Key"), ("gpu", "Gpu")),
            )
            blk_g = r"\shortstack[l]{\textbf{FuseFSS}\\12L BERT GPU}"
            lines.append(
                f"\\multirow{{{len(fgrows)}}}{{*}}{{{blk_g}}}"
                f" & {fgrows[0][0]} & {' & '.join(fgrows[0][1:])} \\\\"
            )
            for row in fgrows[1:]:
                lines.append(f" & {row[0]} & {' & '.join(row[1:])} \\\\")
            lines.append(r"\midrule")

    # 3 & 4. Curl and SHAFT (PyTorch 1-block BERT-base, L=16)
    pt_fss_c = _pytorch_rec(pytorch_cpu, "prix_online", "fss")
    pt_fss_g = _pytorch_rec(pytorch_gpu, "prix_online", "fss")
    pt_specs = [
        (
            "curl",
            "DecompCurl",
            r"\shortstack[l]{\textbf{Curl}\\1-Blk ($L{=}16$)}",
            r"Official Curl (PyTorch, TFP)",
            r"PriX \texttt{curl} (same protocol)",
        ),
        (
            "shaft",
            "DecompShaft",
            r"\shortstack[l]{\textbf{SHAFT}\\1-Blk ($L{=}16$)}",
            r"Official SHAFT (PyTorch, local trunc.$^\parallel$)",
            r"PriX \texttt{shaft} ($\mathsf{TruncPr}$ + $\bmod P$)",
        ),
    ]
    for mode_k, mpref, blk_lbl, art_lbl, mid_lbl in pt_specs:
        art_c = _pytorch_rec(pytorch_cpu, "crypten", mode_k)
        mid_c = _pytorch_rec(pytorch_cpu, "prix_online", mode_k)
        art_g = _pytorch_rec(pytorch_gpu, "crypten", mode_k)
        mid_g = _pytorch_rec(pytorch_gpu, "prix_online", mode_k)
        if not (art_c and mid_c and pt_fss_c):
            continue
        prows = []
        for sname, cr, gr in [
            (art_lbl, art_c, art_g),
            (mid_lbl, mid_c, mid_g),
            (r"PriX \texttt{fss} (ours)", pt_fss_c, pt_fss_g),
        ]:
            k_str = f"{cr['key_mb']:.1f} MB" if cr.get("key_mb") else "--"
            g_str = (
                f"{gr['time_ms']:.1f}\\,ms"
                if gr and gr.get("time_ms") is not None
                else "--"
            )
            m_str = (
                f"${texsci(cr['mae'])}$" if cr.get("mae") is not None else "--"
            )
            prows.append(
                (
                    sname,
                    f"{int(cr['rounds']):,}" if cr["rounds"] else "--",
                    f"{cr['online_mb']:.1f} MB"
                    if cr["online_mb"] is not None
                    else "--",
                    k_str,
                    f"{cr['time_ms']:.1f}\\,ms",
                    g_str,
                    m_str,
                )
            )
        gt_a = art_g["time_ms"] if art_g else None
        gt_m = mid_g["time_ms"] if mid_g else None
        gt_t = pt_fss_g["time_ms"] if pt_fss_g else None
        prows.append(
            (
                r"\emph{Impl.\ / Prot.\ (Total)}",
                _fmt_decomp_cell(
                    art_c["rounds"], mid_c["rounds"], pt_fss_c["rounds"]
                ),
                _fmt_decomp_cell(
                    art_c["online_mb"],
                    mid_c["online_mb"],
                    pt_fss_c["online_mb"],
                ),
                _fmt_decomp_cell(
                    art_c["key_mb"], mid_c["key_mb"], pt_fss_c["key_mb"]
                ),
                _fmt_decomp_cell(
                    art_c["time_ms"], mid_c["time_ms"], pt_fss_c["time_ms"]
                ),
                _fmt_decomp_cell(gt_a, gt_m, gt_t),
                _fmt_decomp_cell(art_c["mae"], mid_c["mae"], pt_fss_c["mae"]),
            )
        )
        _emit_decomp_macros(
            macros,
            mpref,
            {
                "rounds": art_c["rounds"],
                "online": art_c["online_mb"],
                "key": art_c["key_mb"],
                "cpu": art_c["time_ms"],
                "gpu": gt_a,
                "mae": art_c["mae"],
            },
            {
                "rounds": mid_c["rounds"],
                "online": mid_c["online_mb"],
                "key": mid_c["key_mb"],
                "cpu": mid_c["time_ms"],
                "gpu": gt_m,
                "mae": mid_c["mae"],
            },
            {
                "rounds": pt_fss_c["rounds"],
                "online": pt_fss_c["online_mb"],
                "key": pt_fss_c["key_mb"],
                "cpu": pt_fss_c["time_ms"],
                "gpu": gt_t,
                "mae": pt_fss_c["mae"],
            },
            (
                ("rounds", "Rounds"),
                ("online", "Online"),
                ("key", "Key"),
                ("cpu", "Cpu"),
                ("gpu", "Gpu"),
                ("mae", "Mae"),
            ),
        )
        lines.append(
            f"\\multirow{{{len(prows)}}}{{*}}{{{blk_lbl}}}"
            f" & {prows[0][0]} & {' & '.join(prows[0][1:])} \\\\"
        )
        for row in prows[1:]:
            lines.append(f" & {row[0]} & {' & '.join(row[1:])} \\\\")
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines.pop()
    tex = (
        "\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    return tex, macros

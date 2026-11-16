#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Generate every number-bearing table of the paper, README, and docs.

Reads `benchmarks/results/*.json`:

    python benchmarks/make_tables.py
    python benchmarks/make_tables.py --check

(`make_tables.py` writes `paper/tables/*.tex` and README/docs blocks;
`--check` writes nothing and exits 1 if any generated output differs from
the working tree.)

Inputs (all optional; a missing file removes its tables, which the paper then
shows as placeholders, and marks its docs blocks as pending):
    results/cpu_<host>.json             -> CPU tables
    results/gpu_<name>.json             -> GPU tables
    results/accuracy_sweep.json         -> accuracy table, docs ranges
    results/fss_modes_cpu.json          -> FSS primitives / key-size tables
Outputs:
    paper/tables/*.tex                tabular bodies, \input{} by paper/prix.tex
    paper/tables/numbers.tex          \newcommand macros for prose numbers
    README.md, docs/benchmarks.md     <!-- generated:NAME:begin/end --> blocks
    docs/provenance.md                table -> script -> file -> commit map

Provenance guard: every table checks the
per-variant `_env` records (benchmarks/provenance.py) of the results it
renders: one code version (commit + diff hash) per table, one config hash per
row/variant, and a cryptographic EFFECTIVE PRG. Tables that fail are NOT
written and the run exits non-zero. Results files named `<stem>_<cpu>.json`
are found automatically.
"""

import argparse
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
RES = os.path.join(HERE, "results")
TABLES = os.path.join(ROOT, "paper", "tables")
sys.path.insert(0, HERE)
import provenance as _prov  # noqa: E402

REFUSED = []  # (table, reason)
_LOADED_FROM = {}  # id(results dict) -> path relative to benchmarks/

CRYPTEN_MODES = ["curl"]
_CRYPTEN_TAG_FILES = {
    "cpu": "cpu_intel_xeon.json",
    "gpu": "gpu_tesla_t4.json",
    "a100": "gpu_nvidia_a100-sxm4-40gb.json",
}
MODE_TITLES = {
    "crypten": "CrypTen Approx.",
    "poly": "Piecewise Poly",
    "shaft": "SHAFT (Fourier+ODE)",
    "curl": "Curl Wavelet LUTs",
}
MODE_SHORT = {
    "crypten": "CrypTen approx.",
    "poly": "Piecewise poly",
    "shaft": "SHAFT",
    "curl": "Curl LUTs",
}
LLM_ROWS = [
    ("BertTiny (2-Block, seq=16)", "BertTiny (2-Blk)"),
    ("BertBase (1-Block, seq=16)", "BertBase (1-Blk)"),
    ("GPT2 (1-Block, seq=16)", "GPT2 (1-Blk)"),
    ("Llama (1-Block, d=768, seq=16)", "Llama (1-Blk)"),
    ("ModernBert (1-Block, seq=16)", "ModernBert (1-Blk)"),
]
OP_ROWS = [
    ("Private MatMul (128x128)", r"Private MatMul ($128\times 128$)"),
    ("Private Mul (128x128)", r"Private Mul ($128\times 128$)"),
    ("Comparison / ReLU (32x64)", r"Comparison / ReLU ($32\times 64$)"),
    ("Exp (32x64)", r"Exp ($32\times 64$)"),
    ("Reciprocal (32x64)", r"Reciprocal ($32\times 64$)"),
    ("InvSqrt (32x64)", r"InvSqrt ($32\times 64$)"),
    ("GeLU (32x64)", r"GeLU ($32\times 64$)"),
    ("SiLU (32x64)", r"SiLU ($32\times 64$)"),
    ("Softmax (4x32x32)", r"Softmax ($4\times 32\times 32$)"),
    ("LayerNorm (4x32x64)", r"LayerNorm ($4\times 32\times 64$)"),
]
FSS_COLS = [
    ("fusefss", "FuseFSS", r'\texttt{mode="fusefss"}'),
    ("wave", "Wave", r'\texttt{mode="wave"}'),
    ("sigma", "SIGMA", r'\texttt{mode="sigma"}'),
    ("curl", "Curl", r'\texttt{mode="curl"}'),
    ("shaft", "SHAFT", r'\texttt{mode="shaft"}'),
    ("poly", "Poly", r'\texttt{mode="poly"}'),
]
EXISTING_PRESETS = (
    "fusefss",
    "wave",
    "sigma",
    "curl",
    "shaft",
    "poly",
    "crypten",
)
ACC_ROWS = [
    ("exp(neg)", r"$\exp$, $[-8, 0]$"),
    ("exp(mixed)", r"$\exp$, $[-4, 2]$"),
    ("log", r"$\log$, $[0.1, 50]$"),
    ("reciprocal", r"$1/x$, $[0.1, 50]$"),
    ("inv_sqrt", r"$1/\sqrt{x}$, $[0.05, 50]$"),
    ("sigmoid", r"Sigmoid, $[-8, 8]$"),
    ("tanh", r"Tanh, $[-6, 6]$"),
    ("erf", r"Erf, $[-4, 4]$"),
    ("gelu", r"GeLU, $[-6, 6]$"),
    ("silu", r"SiLU, $[-8, 8]$"),
    ("gelu(tail)", r"GeLU, $100 \le |x| \le 300$"),
    ("silu(tail)", r"SiLU, $100 \le |x| \le 300$"),
    ("exp(far)", r"$\exp$, $[-8000, -4000]$"),
    ("softmax", r"Softmax ($L=32$)"),
    ("layernorm", r"LayerNorm ($d=64$)"),
]

MACROS = {}
PROVENANCE = []
CLAIMS = {}


def _pct(v, more="fewer", less="more"):
    return f"{abs(v):.0f}% {more if v >= 0 else less}"


def md_fss_claims():
    """Return README + docs §2.1 summary comparing published presets."""
    if "wave_vs_sigma" not in CLAIMS:
        return None, None
    cl, tx, mae_w, mae_s = CLAIMS["wave_vs_sigma"]
    parts = (
        f"{_pct(cl['Rounds'])} rounds, "
        f"{_pct(cl['Online'], 'less', 'more')} online traffic, "
        f"{_pct(cl['Key'], 'smaller', 'larger')} keys and "
        f"{tx:.1f}× less CPU time"
    )
    readme = (
        f"- **Controlled protocol comparisons.** On a BERT-base block the "
        f"`wave` preset needs {parts} than `sigma` (block MAE "
        f"{mae_w:.2g} vs. {mae_s:.2g}) "
        f"([details](docs/benchmarks.md))."
    )
    sigma_pct = MACROS.get("SigmaGeluKeyMatchPct", "?")
    docs = (
        f"- **vs. SIGMA**: PriX's `sigma` mode reproduces SIGMA's "
        f"communication and key sizes within {sigma_pct}% (Tables 2/5 of their "
        f"paper). Against `sigma`, the `wave` preset needs **{parts}** "
        f"(block MAE {mae_w:.2g} vs. {mae_s:.2g})."
    )
    return readme, docs


# -------------------------------------------------------------------- helpers
def _cand_rank(path):
    """Rank candidate result files by provenance presence, timestamp, mtime."""
    try:
        with open(path) as f:
            text = f.read()
        d = json.loads(text)
    except Exception:  # noqa: BLE001
        return (False, "", os.path.getmtime(path))
    env = env_of(d) if isinstance(d, dict) else {}
    ts = str(env.get("timestamp") or env.get("timestamp_utc") or "")
    return ('"cfg_hash"' in text, ts, os.path.getmtime(path))


def resolve(name):
    """Return newest/provenance-bearing `<stem>[_<cpu>].json` if present."""
    p = os.path.join(RES, name)
    stem = name[: -len(".json")]
    cands = [
        c
        for c in glob.glob(os.path.join(RES, stem + "_*.json"))
        if not os.path.basename(c)[len(stem) + 1 :].startswith(
            ("online", "t4", "gpu")
        )
    ]
    if os.path.exists(p):
        cands.append(p)
    if not cands:
        return None
    return cands[0] if len(cands) == 1 else max(cands, key=_cand_rank)


def _alias_extrapolated(d):
    """Alias total_*_extrapolated model totals to their un-suffixed keys."""
    for k, v in (d or {}).items():
        if k.startswith("_") or not isinstance(v, dict):
            continue
        for st in (v.get("models") or {}).values():
            if isinstance(st, dict) and st.get("measured") is False:
                for kk in [x for x in st if x.endswith("_extrapolated")]:
                    st.setdefault(kk[: -len("_extrapolated")], st[kk])
    return d


def load(name):
    """Load JSON result file `name` (or its newest `<stem>_<cpu>.json`)."""
    p = resolve(name)
    if not p:
        return None
    with open(p) as f:
        d = json.load(f)
    _LOADED_FROM[id(d)] = os.path.relpath(p, HERE)
    return _alias_extrapolated(d)


def variant_entries(d, prefix="", key_env="cfg_hash"):
    """Return (row key, env) for every variant of a results file."""
    out = []
    fenv = env_of(d)
    for k, v in (d or {}).items():
        if k.startswith("_") or not isinstance(v, dict):
            continue
        env = v.get("_env") or fenv
        if key_env != "cfg_hash" and isinstance(env, dict):
            env = {**env, "cfg_hash": env.get(key_env)}
        out.append((f"{prefix}{k}", env))
    if not out and fenv:
        out.append((prefix or "file", fenv))
    return out


def guard(table, entries):
    """Check provenance of `table` inputs; return True if valid."""
    try:
        _prov.assert_consistent(entries, table)
        return True
    except _prov.ProvenanceError as e:
        REFUSED.append((table, str(e)))
        print(f"REFUSED {e}", file=sys.stderr)
        return False


def prov_row(tables, script, d, fallback_file=None, entries=None):
    """Append PROVENANCE row with code ID, CPU, and effective PRG."""
    env = env_of(d)
    venvs = [
        e
        for _, e in (entries if entries is not None else variant_entries(d))
        if isinstance(e, dict)
    ]
    e0 = venvs[0] if venvs else env
    prg = (
        sorted({_prov.env_prg_secure(e)[1] for e in venvs})
        if venvs
        else [_prov.env_prg_secure(env)[1]]
    )
    PROVENANCE.append(
        (
            tables,
            script,
            _LOADED_FROM.get(id(d)) or fallback_file,
            _prov.code_id(e0)
            if e0.get("git")
            else (env.get("git_commit") or env.get("prix_commit")),
            env.get("timestamp")
            or env.get("timestamp_utc")
            or e0.get("timestamp")
            or e0.get("timestamp_utc"),
            e0.get("cpu") or env.get("cpu") or env.get("cpu_model"),
            ",".join(prg),
        )
    )


def env_of(d):
    """Return file-level provenance/metadata dictionary."""
    return (d or {}).get("_env") or (d or {}).get("metadata") or {}


def geomean(xs):
    """Return geometric mean of positive numbers in `xs`."""
    xs = [x for x in xs if x and x > 0]
    return (
        math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")
    )


def sci(x):
    """Short scientific/decimal format used in the accuracy and FSS tables."""
    if x == 0:
        return "0"
    if x >= 1e4:
        return f"{x:.1e}".replace("e+0", "e").replace("e+", "e")
    if x >= 0.01:
        return f"{x:.3g}" if x < 1 else f"{x:.2f}".rstrip("0").rstrip(".")
    m, e = f"{x:.0e}".split("e")
    return f"{m}e-{int(e[1:])}"


def texsci(x):
    """Format float `x` as LaTeX scientific notation."""
    m, e = f"{x:.2e}".split("e")
    return f"{m}\\text{{e}}{int(e)}"


_DIGIT_WORDS = [
    "Zero",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
]


def _dw(s):
    """Spell out digits ('Gemma 3' -> 'GemmaThree') for LaTeX macro names."""
    return "".join(_DIGIT_WORDS[int(c)] if c.isdigit() else c for c in str(s))


def macro(name, value):
    """Register LaTeX macro `name` with `value`."""
    name = re.sub(r"[^A-Za-z]", "", name)
    MACROS[name] = value


def bold_best(vals, fmts, lower=True):
    r"""Wrap the best formatted value in `\textbf{...}`."""
    best = (min if lower else max)(v for v in vals if v is not None)
    return [
        (f"\\textbf{{{fm}}}" if v == best else fm)
        for v, fm in zip(vals, fmts, strict=True)
    ]


def tabular(colspec, body):
    """Wrap `body` in a LaTeX `tabular` environment."""
    return (
        "\\begin{tabular}{"
        + colspec
        + "}\n\\toprule\n"
        + body
        + "\\bottomrule\n\\end{tabular}\n"
    )


def body(lines):
    r"""Join rows for `\input{}` inside a tabular.

    The last row's `\\` is supplied by prix.tex (TeX's end-of-file token would
    otherwise sit between `\\` and `\bottomrule` and trigger
    'Misplaced \noalign').
    """
    text = "\n".join(lines)
    return (text[: -len(r" \\")] if text.endswith(r" \\") else text) + "\n"


# --check: generated text by path, kept in memory (None: write to disk); a
# value of None marks a generated file this run removes
CHECK_OUTPUTS = None
WRITTEN = set()  # generated paths produced by this run
REPLACED = set()  # (path, block name) pairs filled by this run
PLACEHOLDER_MD = (
    "_Pending: no current results. Regenerate with "
    "`benchmarks/run_studies.sh`, then `make tables`._"
)


def read_output(path):
    """Return current text of a generated file, including in-memory edits."""
    if CHECK_OUTPUTS is not None and path in CHECK_OUTPUTS:
        return CHECK_OUTPUTS[path]
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return f.read()


def write(path, text):
    """Write `text` to `path` (or memory in --check mode); return if changed."""
    WRITTEN.add(path)
    old = read_output(path)
    if old != text:
        if CHECK_OUTPUTS is not None:
            CHECK_OUTPUTS[path] = text
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
    return old != text


def remove_output(path):
    """Remove generated file `path` (or record its removal in --check mode)."""
    if CHECK_OUTPUTS is not None:
        CHECK_OUTPUTS[path] = None
    elif os.path.exists(path):
        os.remove(path)


def changed_outputs():
    """Return sorted list of generated paths that differ from disk."""
    changed = []
    for path, text in CHECK_OUTPUTS.items():
        on_disk = None
        if os.path.exists(path):
            with open(path) as f:
                on_disk = f.read()
        if on_disk != text:
            changed.append(path)
    return sorted(changed)


def replace_block(path, name, body):
    """Replace generated markdown block `name` in `path`."""
    s = read_output(path)
    b, e = f"<!-- generated:{name}:begin -->", f"<!-- generated:{name}:end -->"
    if s is None or b not in s or e not in s:
        return False
    REPLACED.add((path, name))
    new = (
        s[: s.index(b) + len(b)]
        + "\n"
        + body.strip("\n")
        + "\n"
        + s[s.index(e) :]
    )
    return write(path, new)


# --------------------------------------------------------- CrypTen comparison
def _crypten_prix(d):
    """Return the online PriX results block (falling back to inline)."""
    if not d:
        return {}, "prix"
    if d.get("prix_online"):
        return d["prix_online"], "prix_online"
    return d.get("prix", {}), "prix"


def crypten_tables(d, tag, device_label):
    """Write tab:<tag>_llm and tab:<tag>_ops bodies + speedup macros."""
    px_d, px_key = _crypten_prix(d)
    if not d or not all(
        m in d.get("crypten", {}) and m in px_d for m in CRYPTEN_MODES
    ):
        return
    env = env_of(d)
    entries = [
        (f"{px_key}:{m}", (px_d.get(m) or {}).get("_env") or env)
        for m in CRYPTEN_MODES
        if m in px_d
    ] or [(px_key, env)]
    if not guard(f"tab:{tag}_llm/ops", entries):
        return
    prov_row(
        f"tab:{tag}_llm, tab:{tag}_ops, fig:llm_*",
        "benchmark_prix_vs_crypten.py",
        d,
        fallback_file=(
            _LOADED_FROM.get(id(d))
            or f"results/{_CRYPTEN_TAG_FILES.get(tag, f'{tag}.json')}"
        ),
        entries=entries,
    )
    sp_llm, sp_ops = [], []
    # LLM table
    lines = []
    for key, label in LLM_ROWS:
        cells = []
        for m in CRYPTEN_MODES:
            ct, px = d["crypten"][m]["llm"][key], px_d[m]["llm"][key]
            sp = ct / px
            sp_llm.append(sp)
            cells.append(f"{ct:.2f} & \\textbf{{{px:.2f} ({sp:.2f}$\\times$)}}")
        lines.append(f"{label:<19}& " + " & ".join(cells) + r" \\")
    write(os.path.join(TABLES, f"{tag}_llm.tex"), body(lines))
    # ops table
    lines = []
    for key, label in OP_ROWS:
        cells = []
        for m in CRYPTEN_MODES:
            ct, px = d["crypten"][m]["micro"][key], px_d[m]["micro"][key]
            sp = ct / px
            sp_ops.append(sp)
            cells.append(f"{ct:.2f} / \\textbf{{{px:.2f} ({sp:.2f}$\\times$)}}")
        lines.append(f"{label:<36}& " + " & ".join(cells) + r" \\")
    write(os.path.join(TABLES, f"{tag}_ops.tex"), body(lines))
    # Per-cell macros: \cpuPrixCurlInvSqrt, \cpuCryptenCurlInvSqrt, \cpuSpCurl*
    short = {
        "Private MatMul (128x128)": "MatMul",
        "Private Mul (128x128)": "Mul",
        "Comparison / ReLU (32x64)": "ReLU",
        "Exp (32x64)": "Exp",
        "Reciprocal (32x64)": "Reciprocal",
        "InvSqrt (32x64)": "InvSqrt",
        "GeLU (32x64)": "GeLU",
        "SiLU (32x64)": "SiLU",
        "Softmax (4x32x32)": "Softmax",
        "LayerNorm (4x32x64)": "LayerNorm",
        "BertTiny (2-Block, seq=16)": "BertTiny",
        "BertBase (1-Block, seq=16)": "BertBase",
        "GPT2 (1-Block, seq=16)": "GPT",
        "Llama (1-Block, d=768, seq=16)": "Llama",
        "ModernBert (1-Block, seq=16)": "ModernBert",
    }
    pxo_d = d.get("prix_online") or px_d
    for m in CRYPTEN_MODES:
        for sec in ("micro", "llm"):
            for key, name in short.items():
                if key in px_d[m][sec]:
                    ct, px = d["crypten"][m][sec][key], px_d[m][sec][key]
                    macro(f"{tag}Crypten{m.title()}{name}", f"{ct:.1f}")
                    macro(f"{tag}Prix{m.title()}{name}", f"{px:.1f}")
                    macro(f"{tag}Sp{m.title()}{name}", f"{ct / px:.2f}")
                    if key in pxo_d.get(m, {}).get(sec, {}):
                        pxo = pxo_d[m][sec][key]
                        macro(f"{tag}PrixOnline{m.title()}{name}", f"{pxo:.1f}")
                        macro(
                            f"{tag}SpOnline{m.title()}{name}", f"{ct / pxo:.2f}"
                        )
    if pxo_d:
        spo_llm = [
            d["crypten"][m]["llm"][k] / pxo_d[m]["llm"][k]
            for k, _ in LLM_ROWS
            for m in CRYPTEN_MODES
            if k in pxo_d.get(m, {}).get("llm", {})
        ]
        spo_ops = [
            d["crypten"][m]["micro"][k] / pxo_d[m]["micro"][k]
            for k, _ in OP_ROWS
            for m in CRYPTEN_MODES
            if k in pxo_d.get(m, {}).get("micro", {})
        ]
        if spo_llm:
            macro(f"{tag}LlmOnlineSpeedupMin", f"{min(spo_llm):.2f}")
            macro(f"{tag}LlmOnlineSpeedupMax", f"{max(spo_llm):.2f}")
            macro(f"{tag}LlmOnlineSpeedupGeomean", f"{geomean(spo_llm):.2f}")
        if spo_ops:
            macro(f"{tag}OpsOnlineSpeedupMin", f"{min(spo_ops):.1f}")
            macro(f"{tag}OpsOnlineSpeedupMax", f"{max(spo_ops):.1f}")
            macro(f"{tag}OpsOnlineSpeedupGeomean", f"{geomean(spo_ops):.2f}")
    relu_ct = [
        d["crypten"][m]["micro"]["Comparison / ReLU (32x64)"]
        for m in CRYPTEN_MODES
    ]
    relu_px = [
        px_d[m]["micro"]["Comparison / ReLU (32x64)"] for m in CRYPTEN_MODES
    ]
    relu_sp = [
        d["crypten"][m]["micro"]["Comparison / ReLU (32x64)"]
        / px_d[m]["micro"]["Comparison / ReLU (32x64)"]
        for m in CRYPTEN_MODES
    ]
    mm_sp = [
        d["crypten"][m]["micro"]["Private MatMul (128x128)"]
        / px_d[m]["micro"]["Private MatMul (128x128)"]
        for m in CRYPTEN_MODES
    ]
    macro(f"{tag}CryptenReLUMin", f"{min(relu_ct):.1f}")
    macro(f"{tag}CryptenReLUMax", f"{max(relu_ct):.1f}")
    macro(f"{tag}PrixReLUMin", f"{min(relu_px):.1f}")
    macro(f"{tag}PrixReLUMax", f"{max(relu_px):.1f}")
    macro(f"{tag}SpReLUMin", f"{min(relu_sp):.1f}")
    macro(f"{tag}SpReLUMax", f"{max(relu_sp):.1f}")
    macro(f"{tag}SpMatMulMin", f"{min(mm_sp):.1f}")
    macro(f"{tag}SpMatMulMax", f"{max(mm_sp):.1f}")
    macro(f"{tag}LlmSpeedupMin", f"{min(sp_llm):.2f}")
    macro(f"{tag}LlmSpeedupMax", f"{max(sp_llm):.2f}")
    macro(f"{tag}LlmSpeedupGeomean", f"{geomean(sp_llm):.2f}")
    macro(f"{tag}OpsSpeedupMin", f"{min(sp_ops):.1f}")
    macro(f"{tag}OpsSpeedupMax", f"{max(sp_ops):.1f}")
    macro(f"{tag}AllFaster", "yes" if min(sp_llm + sp_ops) > 1 else "no")
    macro(f"{tag}NumFaster", str(sum(1 for v in sp_llm + sp_ops if v > 1)))
    macro(f"{tag}NumConfigs", str(len(sp_llm) + len(sp_ops)))
    macro(f"{tag}OpsSpeedupGeomean", f"{geomean(sp_ops):.2f}")
    return sp_llm, sp_ops


# ------------------------------------------------------------------- accuracy
def accuracy_table(a):
    """Write tab:accuracy LaTeX table and return docs markdown."""
    if a is None:
        return
    if not guard("tab:accuracy", variant_entries(a)):
        return
    prov_row(
        "tab:accuracy, docs ranges",
        "accuracy_sweep.py",
        a,
        fallback_file="results/accuracy_sweep.json",
    )
    modes = [
        m
        for m in [
            "fusefss",
            "wave",
            "sigma",
            "curl",
            "shaft",
            "poly",
            "crypten",
            "sigma_paper",
            "puma",
        ]
        if m in a
    ]

    def cell(st):
        med, worst = st["median_abs"], st["worst_run_max_abs"]
        f_med = sci(med)
        f_worst = sci(worst)
        if worst > 1:
            f_worst = f"\\textbf{{{f_worst}}}$^\\dagger$"
        elif worst > 0.1:
            f_worst = f"\\textbf{{{f_worst}}}"
        if med > 0.1:
            f_med = f"\\textbf{{{f_med}}}"
        return f"{f_med} / {f_worst}"

    header = (
        r"\textbf{Function (inputs)} & "
        + " & ".join("\\texttt{" + m.replace("_", r"\_") + "}" for m in modes)
        + r" \\"
    )
    lines = [header, r"\midrule"]
    for key, label in ACC_ROWS:
        cells = [cell(a[m][key]) if key in a[m] else "--" for m in modes]
        lines.append(f"{label:<26}& " + " & ".join(cells) + r" \\")
    write(
        os.path.join(TABLES, "accuracy.tex"),
        tabular("@{}l" + "r" * len(modes) + "@{}", "\n".join(lines) + "\n"),
    )
    # markdown for docs
    md = [
        "| Function (inputs) | " + " | ".join(f"`{m}`" for m in modes) + " |",
        "|---|" + "---:|" * len(modes),
    ]
    for key, label in ACC_ROWS:
        lab = label.replace("$", "").replace("\\", "")
        cells = [
            f"{sci(a[m][key]['median_abs'])} / "
            f"{sci(a[m][key]['worst_run_max_abs'])}"
            if key in a[m]
            else "--"
            for m in modes
        ]
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    md.append("")
    md.append(
        "Each cell is median absolute error / worst-case absolute error over "
        "the test grid (10 runs); worst-case values above 1 indicate an "
        "input-range violation, not approximation error."
    )
    return "\n".join(md)


# ----------------------------------------------------------------- FSS tables
def fss_tables(d, d_online=None):
    """Write tab:fss_primitives and tab:keysize tables + BERT macros."""
    if d is None:
        return None
    if not guard(
        "tab:fss_primitives/keysize/fss_bert_base",
        variant_entries(d) + variant_entries(d_online, "online:"),
    ):
        return None
    prov_row(
        "tab:fss_primitives, tab:keysize, docs §2.1 table",
        "benchmark_fss_modes.py",
        d,
    )
    cols = [c for c in FSS_COLS if c[0] in d]
    keys = [c[0] for c in cols]

    def r3(label, metric_rows):
        out = [f"\\multirow{{{len(metric_rows)}}}{{*}}{{{label}}}"]
        for name, cells in metric_rows:
            out.append(f" & {name} & " + " & ".join(cells) + r" \\")
        out.append(r"\midrule")
        return out

    # primitives (8 functions): rounds / online B, key, time / MAE
    prim_specs = [
        ("gelu", r"$\operatorname{GeLU}$"),
        ("silu", r"$\operatorname{SiLU}$"),
        ("sigmoid", r"$\operatorname{Sigmoid}$"),
        ("tanh", r"$\operatorname{Tanh}$"),
        ("erf", r"$\operatorname{Erf}$"),
        ("exp", r"$\operatorname{nexp}$"),
        ("reciprocal", r"$1/x$"),
        ("inv_sqrt", r"$1/\sqrt{x}$"),
    ]
    for prim, _ in prim_specs:
        for k in keys:
            q = d[k]["primitives"].get(prim)
            if q is None:
                continue
            tag = (
                "Prim"
                + _dw(prim).replace("_", " ").title().replace(" ", "")
                + k.replace("_", " ").title().replace(" ", "")
            )
            macro(f"{tag}Rounds", str(q["rounds"]))
            macro(f"{tag}OnlineB", f"{q['online_bytes_per_elem']:.1f}")
            macro(f"{tag}KeyB", f"{q['key_bytes_per_elem_l128']:,.0f}")
            macro(f"{tag}Mae", f"{q['mae']:.1e}")

    def _prim_tex(col_list):
        ks = [c[0] for c in col_list]
        out_lines = []
        for prim, label in prim_specs:
            P = [d[k]["primitives"].get(prim) for k in ks]
            if not P or any(p is None for p in P):
                continue
            rds = [p["rounds"] for p in P]
            ob = [p["online_bytes_per_elem"] for p in P]
            kb = [p["key_bytes_per_elem_l128"] for p in P]
            tm = [p["time_ms"] for p in P]
            mae = [p["mae"] for p in P]
            rows_ = [
                (
                    "Rounds / Online (B)",
                    bold_best(
                        rds,
                        [
                            f"{r} / {b:.1f}"
                            for r, b in zip(rds, ob, strict=True)
                        ],
                    ),
                ),
                (
                    r"Key (B, $\lambda{=}128$)",
                    bold_best(kb, [f"{v:,.0f}" for v in kb]),
                ),
                (
                    "Time / MAE",
                    [
                        f"${t:.1f}\\,\\text{{ms}}$ / ${texsci(m)}$"
                        for t, m in zip(tm, mae, strict=True)
                    ],
                ),
            ]
            out_lines += r3(label, rows_)
        if not out_lines:
            return None
        out_lines = out_lines[:-1]
        hdr = (
            r"\textbf{Primitive} & \textbf{Metric} & "
            + " & ".join(f"\\textbf{{{c[1]}}}" for c in col_list)
            + r" \\"
            + "\n"
            + " & & "
            + " & ".join(f"({c[2]})" for c in col_list)
            + r" \\"
            + "\n"
            + r"\midrule"
            + "\n"
        )
        return tabular(
            "@{}ll" + "c" * len(col_list) + "@{}",
            hdr + "\n".join(out_lines) + "\n",
        )

    prim_sys = _prim_tex(cols)
    if prim_sys:
        write(os.path.join(TABLES, "sys_primitives.tex"), prim_sys)

    # key-size / end-to-end table
    sub_specs = [
        ("gelu_128x3072", r"$\operatorname{GeLU}$ $(1,128,3072)$"),
        ("softmax_12x128x128", r"$\operatorname{Softmax}$ $(1,12,128,128)$"),
        ("layernorm_128x768", r"$\operatorname{LayerNorm}$ $(1,128,768)$"),
    ]
    mod_specs = [
        ("bert_base", r"\texttt{BERT-base} (12L, $L{=}128$)"),
        ("bert_base_16", r"\texttt{BERT-base} (12L, $L{=}16$)"),
        ("bert_base_full", r"\texttt{BERT-base} (12L measured, $L{=}128$)"),
        ("bert_large", r"\texttt{BERT-large} (24L)"),
        ("gpt2_64", r"\texttt{GPT-2} (12L, $L{=}64$)"),
        ("gpt2_128", r"\texttt{GPT-2} (12L, $L{=}128$)"),
    ]

    def _keysize_tex(col_list):
        ks = [c[0] for c in col_list]
        out_lines = []
        for sub, label in sub_specs:
            P = [d[k]["sublayers"].get(sub) for k in ks]
            if not P or any(p is None for p in P):
                continue
            rds = [p["rounds"] for p in P]
            ob = [p["online_bytes_1p"] / 1e6 for p in P]
            kb = [p["key_bytes_1p_l128"] / 1e9 for p in P]
            tm = [p["time_s"] for p in P]
            mae = [p["mae"] for p in P]
            out_lines += r3(
                label,
                [
                    (
                        "Rounds / Online (MB)",
                        bold_best(
                            rds,
                            [
                                f"{r} / {b:.1f}"
                                for r, b in zip(rds, ob, strict=True)
                            ],
                        ),
                    ),
                    (
                        r"Key (GB, $\lambda{=}128$)",
                        bold_best(kb, [f"{v:.3f}" for v in kb]),
                    ),
                    (
                        "Time / MAE",
                        [
                            f"${t:.2f}\\,\\text{{s}}$ / ${texsci(m)}$"
                            for t, m in zip(tm, mae, strict=True)
                        ],
                    ),
                ],
            )
        for mod, label in mod_specs:
            P = [d[k]["models"].get(mod) for k in ks]
            if not P or any(p is None for p in P):
                continue
            rds = [p["total_rounds"] for p in P]
            ob = [p["total_online_gb_1p"] for p in P]
            kb = [p["total_key_gb_1p_l128"] for p in P]
            tm = [p["total_time_s"] for p in P]
            mae = [p.get("mae") for p in P]
            rows_ = [
                (
                    "Rounds / Online 1P (GB)",
                    bold_best(
                        rds,
                        [
                            f"{r:,} / {b:.3f}"
                            for r, b in zip(rds, ob, strict=True)
                        ],
                    ),
                ),
                (
                    r"Key 1P (GB, $\lambda{=}128$)",
                    bold_best(kb, [f"{v:.2f}" for v in kb]),
                ),
                (
                    "Time",
                    bold_best(tm, [f"${v:.1f}\\,\\text{{s}}$" for v in tm]),
                ),
            ]
            if all(m is not None for m in mae):
                rows_.append(
                    ("Block MAE", bold_best(mae, [f"${v:.4f}$" for v in mae]))
                )
            out_lines += r3(label, rows_)
        if not out_lines:
            return None
        out_lines = out_lines[:-1]
        hdr = (
            r"\textbf{Benchmark} & \textbf{Metric} & "
            + " & ".join(f"\\textbf{{{c[1]}}}" for c in col_list)
            + r" \\"
            + "\n"
            + " & & "
            + " & ".join(f"({c[2]})" for c in col_list)
            + r" \\"
            + "\n"
            + r"\midrule"
            + "\n"
        )
        return tabular(
            "@{}ll" + "c" * len(col_list) + "@{}",
            hdr + "\n".join(out_lines) + "\n",
        )

    P_bb = [d[k]["models"].get("bert_base") for k in keys]
    if P_bb and all(p is not None for p in P_bb):
        for k, p in zip(keys, P_bb, strict=True):
            K = k.replace("_", " ").title().replace(" ", "")
            macro(f"BertBase{K}Rounds", f"{p['total_rounds']:,}")
            macro(f"BertBase{K}OnlineGB", f"{p['total_online_gb_1p']:.2f}")
            macro(f"BertBase{K}KeyGB", f"{p['total_key_gb_1p_l128']:.1f}")
            macro(f"BertBase{K}TimeS", f"{p['total_time_s']:.1f}")
            if (
                d_online
                and k in d_online
                and "bert_base" in d_online[k].get("models", {})
            ):
                macro(
                    f"BertBase{K}OnlineTimeS",
                    f"{d_online[k]['models']['bert_base']['total_time_s']:.1f}",
                )
            ship = p.get("key_transfer_s") or p.get(
                "key_transfer_s_extrapolated", {}
            )
            if "lan_10gbps" in ship:
                macro(f"BertBase{K}KeyShipLanS", f"{ship['lan_10gbps']:.0f}")
            if "wan_100mbps" in ship:
                macro(
                    f"BertBase{K}KeyShipWanMin",
                    f"{ship['wan_100mbps'] / 60:.0f}",
                )
            if p.get("mae") is not None:
                macro(f"BertBase{K}MAE", f"{p['mae']:.4f}")
                macro(f"BertBase{K}BlockMAE", f"{p['mae']:.2g}")
            if p.get("block_rounds") is not None:
                macro(f"BertBase{K}BlockRounds", f"{p['block_rounds']:,}")
            if p.get("online_bytes_1p") is not None:
                macro(
                    f"BertBase{K}BlockOnlineMB",
                    f"{p['online_bytes_1p'] / 1e6:.1f}",
                )
            if p.get("key_bytes_1p_l128") is not None:
                macro(
                    f"BertBase{K}BlockKeyGB",
                    f"{p['key_bytes_1p_l128'] / 1e9:.2f}",
                )
        if (
            d_online
            and "bert_base" in d_online.get("fusefss", {}).get("models", {})
            and "bert_base" in d_online.get("sigma", {}).get("models", {})
        ):
            ao = d_online["fusefss"]["models"]["bert_base"]["total_time_s"]
            bo = d_online["sigma"]["models"]["bert_base"]["total_time_s"]
            macro("FusefssVsSigmaOnlineTimeX", f"{bo / ao:.1f}")

    ks_sys = _keysize_tex(cols)
    if ks_sys:
        write(os.path.join(TABLES, "sys_keysize.tex"), ks_sys)

    # derived macros (published presets vs sigma, etc.)
    def _bb(*ks):
        return all("bert_base" in d.get(k, {}).get("models", {}) for k in ks)

    if _bb("fusefss", "sigma"):
        fuse_m, sig_m = (
            d["fusefss"]["models"]["bert_base"],
            d["sigma"]["models"]["bert_base"],
        )
        macro(
            "FusefssVsSigmaRoundsPct",
            f"{100 * (1 - fuse_m['total_rounds'] / sig_m['total_rounds']):.0f}",
        )
        fuse_on_ratio = (
            fuse_m["total_online_gb_1p"] / sig_m["total_online_gb_1p"]
        )
        macro("FusefssVsSigmaOnlinePct", f"{100 * (1 - fuse_on_ratio):.0f}")
        fuse_key_ratio = (
            fuse_m["total_key_gb_1p_l128"] / sig_m["total_key_gb_1p_l128"]
        )
        macro("FusefssVsSigmaKeyPct", f"{100 * (1 - fuse_key_ratio):.0f}")
        macro(
            "FusefssVsSigmaTimeX",
            f"{sig_m['total_time_s'] / fuse_m['total_time_s']:.1f}",
        )
    if _bb("wave", "sigma"):
        wav_m, sig_m = (
            d["wave"]["models"]["bert_base"],
            d["sigma"]["models"]["bert_base"],
        )
        macro(
            "WaveVsSigmaRoundsPct",
            f"{100 * (1 - wav_m['total_rounds'] / sig_m['total_rounds']):.0f}",
        )
        wav_on_ratio = wav_m["total_online_gb_1p"] / sig_m["total_online_gb_1p"]
        macro("WaveVsSigmaOnlinePct", f"{100 * (1 - wav_on_ratio):.0f}")
        wav_key_ratio = (
            wav_m["total_key_gb_1p_l128"] / sig_m["total_key_gb_1p_l128"]
        )
        macro("WaveVsSigmaKeyPct", f"{100 * (1 - wav_key_ratio):.0f}")
        macro(
            "WaveVsSigmaTimeX",
            f"{sig_m['total_time_s'] / wav_m['total_time_s']:.1f}",
        )
        cl = {
            "Rounds": 100 * (1 - wav_m["total_rounds"] / sig_m["total_rounds"]),
            "Online": 100
            * (1 - wav_m["total_online_gb_1p"] / sig_m["total_online_gb_1p"]),
            "Key": 100
            * (
                1
                - wav_m["total_key_gb_1p_l128"] / sig_m["total_key_gb_1p_l128"]
            ),
        }
        CLAIMS["wave_vs_sigma"] = (
            cl,
            sig_m["total_time_s"] / wav_m["total_time_s"],
            wav_m["mae"],
            sig_m["mae"],
        )
    if _bb("curl", "sigma"):
        crl_m, sig_m = (
            d["curl"]["models"]["bert_base"],
            d["sigma"]["models"]["bert_base"],
        )
        crl_key_ratio = (
            crl_m["total_key_gb_1p_l128"] / sig_m["total_key_gb_1p_l128"]
        )
        macro("CurlVsSigmaKeyPct", f"{100 * (1 - crl_key_ratio):.0f}")
        macro(
            "CurlVsSigmaTimeX",
            f"{sig_m['total_time_s'] / crl_m['total_time_s']:.1f}",
        )
    for m in (
        "fusefss",
        "wave",
        "sigma",
        "curl",
        "shaft",
        "poly",
    ):
        if _bb(m):
            macro(
                f"{m.capitalize()}BertRounds",
                f"{d[m]['models']['bert_base']['total_rounds']:,}",
            )
    if "gelu" in d.get("sigma", {}).get("primitives", {}):
        g = d["sigma"]["primitives"]["gelu"]["key_bytes_per_elem_l128"]
        macro("SigmaGeluKeyBytes", f"{g:,.0f}")
        macro("SigmaGeluKeyMatchPct", f"{100 * abs(g / 1430 - 1):.0f}")
    bert_presets = [
        ("fusefss", "FuseFSS"),
        ("wave", "Wave"),
        ("sigma", "SIGMA"),
        ("curl", "Curl"),
        ("shaft", "SHAFT"),
        ("poly", "Poly"),
    ]
    sys_tex_rows = []
    t4_on = load("fss_modes_gpu_t4_online.json")
    gpu_on = load("fss_modes_gpu_online.json")
    for k, lab in bert_presets:
        if k not in d or "bert_base" not in d[k].get("models", {}):
            continue
        p = d[k]["models"]["bert_base"]
        rds = p["block_rounds"]
        on_mb = p["online_bytes_1p"] / 1e6
        key_gb = p["key_bytes_1p_l128"] / 1e9
        cpu_t = p["block_time_s"]
        mae = p.get("mae", 0.0)
        K = k.replace("_", " ").title().replace(" ", "")
        macro(f"CpuBertBase{K}BlockTimeS", f"{cpu_t:.2f}")
        t4_t_str = "--"
        if t4_on and k in t4_on and "bert_base" in t4_on[k].get("models", {}):
            t4_t = t4_on[k]["models"]["bert_base"]["block_time_s"]
            t4_t_str = f"{t4_t:.3f}"
            macro(f"TFourBertBase{K}BlockOnlineTimeS", f"{t4_t:.3f}")
        gpu_t_str = "--"
        if (
            gpu_on
            and k in gpu_on
            and "bert_base" in gpu_on[k].get("models", {})
        ):
            gpu_t = gpu_on[k]["models"]["bert_base"]["block_time_s"]
            gpu_t_str = f"{gpu_t:.3f}"
            macro(f"GpuBertBase{K}BlockOnlineTimeS", f"{gpu_t:.3f}")
        row_s = (
            f"{lab} & {rds} & {on_mb:.1f} & {key_gb:.2f} & {cpu_t:.2f} & "
            f"{t4_t_str} & {gpu_t_str} & {mae:.5f} \\\\"
        )
        sys_tex_rows.append(row_s)
    fss_header = (
        "\\textbf{Preset} & \\textbf{Rounds} & \\textbf{Online MB} & "
        "\\textbf{Key GB} & \\textbf{CPU Time (s)} & \\textbf{T4 Online (s)} "
        "& \\textbf{A100 Online (s)} & \\textbf{Block MAE} \\\\\n"
        "\\midrule\n"
    )
    if sys_tex_rows:
        write(
            os.path.join(TABLES, "sys_bert_base.tex"),
            tabular("lrrrrrrr", fss_header + "\n".join(sys_tex_rows) + "\n"),
        )
    # docs/benchmarks.md block
    desc = {
        "wave": "2-round Wave (Grotto DPF + DCF)",
        "sigma": "SIGMA 0th-order Haar FSS LUTs + float_lut inv_sqrt",
        "fusefss": (
            "FuseFSS DMPF piecewise-polynomial gates (Ma et al., ICML 2026)"
        ),
        "curl": "Curl wavelet LUTs (one-hot) + `[EGK+20]`",
        "shaft": "SHAFT Fourier activations + ODE Softmax",
        "poly": "PUMA / Nimbus-style piecewise polynomials",
    }
    cfgname = {
        "wave": "`wave`",
        "sigma": "`sigma`",
        "fusefss": "`fusefss`",
        "curl": "`curl`",
        "shaft": "`shaft`",
        "poly": "`poly`",
    }
    P = {k: d[k]["models"].get("bert_base") for k in keys}
    P = {k: p for k, p in P.items() if p}
    if not P:
        return None
    best = {
        m: (min if m != "x" else max)(p[m] for p in P.values())
        for m in (
            "total_rounds",
            "total_online_gb_1p",
            "total_key_gb_1p_l128",
            "total_time_s",
            "mae",
        )
    }

    def c(k, m, fmt):
        v = P[k][m]
        t = fmt.format(v)
        return f"**{t}**" if v == best[m] else t

    md = [
        "| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | "
        "CPU time | Block MAE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        if k in P:
            md.append(
                f"| {cfgname[k]} | {desc[k]} | "
                f"{c(k, 'total_rounds', '{:,}')} | "
                f"{c(k, 'total_online_gb_1p', '{:.2f} GB')} | "
                f"{c(k, 'total_key_gb_1p_l128', '{:.1f} GB')} | "
                f"{c(k, 'total_time_s', '{:.1f} s')} | "
                f"{c(k, 'mae', '{:.4f}')} |"
            )
    return "\n".join(md)


# ------------------------------------------------ markdown (docs/benchmarks.md)
MD_MODE_TITLES = {
    "crypten": "CrypTen approx.",
    "poly": "Piecewise poly",
    "shaft": "SHAFT (Fourier + ODE)",
    "curl": "Curl LUTs",
}


def md_crypten(d):
    """Return (llm_latency_md, llm_speedup_md, primitives_md) tables."""
    px_d, _ = _crypten_prix(d)
    if not d or not all(
        m in d.get("crypten", {}) and m in px_d for m in CRYPTEN_MODES
    ):
        return None
    hdr = (
        "| Model | "
        + " | ".join(
            f"CrypTen · {MD_MODE_TITLES[m]} | PriX · {MD_MODE_TITLES[m]}"
            for m in CRYPTEN_MODES
        )
        + " |"
    )
    lat = [hdr, "|---|" + "---:|" * (2 * len(CRYPTEN_MODES))]
    spd = [
        "| Model | "
        + " | ".join(MD_MODE_TITLES[m] for m in CRYPTEN_MODES)
        + " |",
        "|---|" + "---:|" * len(CRYPTEN_MODES),
    ]
    for key, _ in LLM_ROWS:
        lat_cells = [
            f"{d['crypten'][m]['llm'][key]:.2f} | {px_d[m]['llm'][key]:.2f}"
            for m in CRYPTEN_MODES
        ]
        lat.append(f"| {key} | " + " | ".join(lat_cells) + " |")
        spd_cells = [
            f"**{d['crypten'][m]['llm'][key] / px_d[m]['llm'][key]:.2f}x**"
            for m in CRYPTEN_MODES
        ]
        spd.append(f"| {key} | " + " | ".join(spd_cells) + " |")
    ops = [
        "| Benchmark | "
        + " | ".join(MD_MODE_TITLES[m] for m in CRYPTEN_MODES)
        + " |",
        "|---|" + "---:|" * len(CRYPTEN_MODES),
    ]
    for key, _ in OP_ROWS:
        cells = []
        for m in CRYPTEN_MODES:
            ct, px = d["crypten"][m]["micro"][key], px_d[m]["micro"][key]
            cells.append(f"{ct:.2f} / {px:.2f} (**{ct / px:.2f}x**)")
        ops.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lat), "\n".join(spd), "\n".join(ops)


def dealer_tables(d):
    """Build docs/dealer.md table and paper/tables/dealer.tex."""
    if not d:
        return None
    env = d.get("_env", {})
    entries = [
        (k, (v.get("secure") or {}).get("_env") or env)
        for k, v in d.items()
        if not k.startswith("_") and isinstance(v, dict)
    ]
    if not guard("docs:dealer", entries):
        return None
    rows = [
        "| Mode · block | Dealer gen. | Shipped / party | "
        "Seed-compressed (λ=128) | Setup / model | Receive | Prepare | "
        "Online | Rounds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, v in d.items():
        if key.startswith("_") or "secure" not in v:
            continue
        r = v["secure"]
        rows.append(
            f"| {key.replace('/', ' · ')} | {r['gen_s']:.2f} s | "
            f"{r['bundle_mb_1p']:.0f} MB | {r['key_mb_1p_l128']:.0f} MB | "
            f"{r['setup_mb_1p']:.0f} MB | {r['recv_s']:.2f} s | "
            f"{r['prepare_s']:.2f} s | {r['online_s']:.2f} s | {r['rounds']} |"
        )
    tex_rows = []
    sys_tex_rows = []
    for key, v in d.items():
        if key.startswith("_") or "secure" not in v:
            continue
        r = v["secure"]
        parts = key.split("/")
        mode_label = parts[0]
        block_label = parts[1].replace("_", "\\_") if len(parts) > 1 else ""
        if len(parts) == 2 and parts[1] == "bert_base":
            K = mode_label.replace("_", " ").title().replace(" ", "")
            macro(f"BertBase{K}BlockOfflineS", f"{r['gen_s']:.2f}")
            macro(f"BertBase{K}ShippedMB", f"{r['bundle_mb_1p']:.0f}")
            macro(f"BertBase{K}DealerRecvS", f"{r['recv_s']:.2f}")
            macro(f"BertBase{K}DealerOnlineS", f"{r['online_s']:.2f}")
        row_s = (
            f"{mode_label} & {block_label} & {r['gen_s']:.2f} & "
            f"{r['bundle_mb_1p']:.0f} & {r['setup_mb_1p']:.0f} & "
            f"{r['recv_s']:.2f} & {r['online_s']:.2f} & "
            f"{int(r['rounds'])} \\\\"
        )
        tex_rows.append(row_s)
        if mode_label in EXISTING_PRESETS:
            sys_tex_rows.append(row_s)
    dealer_hdr = (
        "\\textbf{Preset} & \\textbf{Block} & \\textbf{Dealer Gen. (s)} & "
        "\\textbf{Shipped (MB)} & \\textbf{Setup (MB)} & "
        "\\textbf{Receive (s)} & \\textbf{Online (s)} & "
        "\\textbf{Rounds} \\\\\n\\midrule\n"
    )
    if sys_tex_rows:
        write(
            os.path.join(TABLES, "sys_dealer.tex"),
            tabular("llrrrrrr", dealer_hdr + "\n".join(sys_tex_rows)),
        )
    host_display = env.get("host", "linux-workstation")
    if any(
        sub in host_display.lower() for sub in ("google", "corp", "internal")
    ):
        host_display = "linux-workstation"
    prg_labels = {
        "aes128-ni": "AES-128-NI",
        "aes128": "AES-128-NI",
        "siphash24": "SipHash-2-4",
        "chacha12": "ChaCha12",
        "chacha_12": "ChaCha12",
        "chacha20": "ChaCha20",
        "chacha_20": "ChaCha20",
    }
    prg_names = []
    for _, entry_env in entries:
        prg_block = (entry_env or {}).get("prg") or {}
        prof = prg_block.get("profile") or prg_block
        for field in ("prng_effective", "fss_prg_effective"):
            tag = str(prof.get(field) or "").strip().lower()
            if tag and tag in prg_labels:
                lbl = prg_labels[tag]
                if lbl not in prg_names:
                    prg_names.append(lbl)
    prg_desc = (
        f"cryptographic PRNGs ({', '.join(prg_names)})"
        if prg_names
        else "cryptographic PRNGs"
    )
    notes = [
        f"2 parties, one block per inference, CPU (`{host_display}`), "
        f"{prg_desc}, medians of "
        f"{env.get('n')} inferences, commit `{env.get('git_commit')}`. "
        f"Receive and online times are on loopback."
    ]
    for key, v in d.items():
        if key.startswith("_"):
            continue
        for net in ("lan", "wan"):
            if f"secure_{net}" in v:
                r = v[f"secure_{net}"]
                notes.append(
                    f"- {key} over emulated {net.upper()}: receiving one "
                    f"bundle takes {r['recv_s']:.1f} s, the online phase "
                    f"{r['online_s']:.1f} s."
                )
    prov_row(
        "docs/dealer.md costs",
        "benchmark_dealer.py",
        d,
        fallback_file="results/dealer_cpu.json",
        entries=entries,
    )
    return "\n".join(rows) + "\n\n" + "\n".join(notes)


def md_fss_sublayers(d):
    """Build markdown sublayer and model breakdown table for docs."""
    cols = [c for c in FSS_COLS if c[0] in d]
    hdr = (
        "| Benchmark | Metric | "
        + " | ".join(f"**{c[1]}**" for c in cols)
        + " |"
    )
    out = [hdr, "|---|---|" + "---:|" * len(cols)]
    for sub, label in [
        ("gelu_128x3072", "GeLU `(1,128,3072)`"),
        ("softmax_12x128x128", "Softmax `(1,12,128,128)`"),
        ("layernorm_128x768", "LayerNorm `(1,128,768)`"),
    ]:
        P = [d[c[0]]["sublayers"][sub] for c in cols]
        out.append(
            f"| **{label}** | rounds / online 1P | "
            + " | ".join(
                f"{p['rounds']} / {p['online_bytes_1p'] / 1e6:.1f} MB"
                for p in P
            )
            + " |"
        )
        key_cells = [
            f"{p['key_bytes_1p_l128'] / 1e6:.0f} MB / {p['time_s']:.2f} s / "
            f"{p['mae']:.1e}"
            for p in P
        ]
        out.append(
            "| | key 1P (λ=128) / time / MAE | " + " | ".join(key_cells) + " |"
        )
    for mod, label in [
        ("bert_base", "`BERT-base` (12L, L=128)"),
        ("bert_large", "`BERT-large` (24L, L=128)"),
        ("gpt2_64", "`GPT-2` (12L, L=64)"),
        ("gpt2_128", "`GPT-2` (12L, L=128)"),
    ]:
        P = [d[c[0]]["models"].get(mod) for c in cols]
        if any(p is None for p in P):
            continue
        out.append(
            f"| **{label}** | rounds / online 1P | "
            + " | ".join(
                f"{p['total_rounds']:,} / {p['total_online_gb_1p']:.3f} GB"
                for p in P
            )
            + " |"
        )
        mod_cells = [
            f"{p['total_key_gb_1p_l128']:.2f} GB / {p['total_time_s']:.1f} s / "
            f"{p['mae']:.4f}"
            for p in P
        ]
        out.append(
            "| | key 1P (λ=128) / time / block MAE | "
            + " | ".join(mod_cells)
            + " |"
        )
    return "\n".join(out)


def md_fss_gpu(
    gpu, cpu, gpu_online=None, cpu_online=None, t4=None, t4_online=None
):
    """Build markdown CPU vs GPU block time table per FSS variant."""
    src_gpu = (
        gpu
        if gpu is not None
        else (
            gpu_online
            if gpu_online is not None
            else (t4 if t4 is not None else t4_online)
        )
    )
    if src_gpu is None:
        return None
    keys = [c for c in FSS_COLS if c[0] in src_gpu and c[0] in (cpu or {})]
    env = env_of(src_gpu)
    gpu_name = env.get("gpu") or "GPU"
    t4_env = env_of(t4 or t4_online)
    t4_line = (
        f" T4 session: `{t4_env.get('gpu')}` "
        f"(commit `{t4_env.get('git_commit')}`)."
        if t4_env
        else ""
    )
    out = [
        f"GPU session: `{gpu_name}`, JAX `{env.get('jax')}`, "
        f"commit `{env.get('git_commit')}`, {env.get('repeats')} repeats, "
        f"both parties on one GPU.{t4_line} CPU column: the session of "
        f"§2.1/§2.2.",
        "",
        "| Model | Metric | " + " | ".join(f"**{c[1]}**" for c in keys) + " |",
        "|---|---|" + "---:|" * len(keys),
    ]
    for mod, label in [
        ("bert_base", "`BERT-base` (12L)"),
        ("bert_large", "`BERT-large` (24L)"),
        ("gpt2_64", "`GPT-2` (12L, L=64)"),
    ]:
        C = [cpu[c[0]]["models"].get(mod) for c in keys] if cpu else []
        if not C or any(p is None for p in C):
            continue
        out.append(
            f"| **{label}** | time, CPU (AMD EPYC 7B12, 24 vCPU) | "
            + " | ".join(f"{p['total_time_s']:.1f} s" for p in C)
            + " |"
        )
        if cpu_online and all(
            c[0] in cpu_online and mod in cpu_online[c[0]]["models"]
            for c in keys
        ):
            CO = [cpu_online[c[0]]["models"][mod] for c in keys]
            out.append(
                "| | online time, CPU | "
                + " | ".join(f"{p['total_time_s']:.1f} s" for p in CO)
                + " |"
            )
        if t4 and all(c[0] in t4 and mod in t4[c[0]]["models"] for c in keys):
            GT4 = [t4[c[0]]["models"][mod] for c in keys]
            out.append(
                "| | time, GPU (Tesla T4) | "
                + " | ".join(f"{p['total_time_s']:.1f} s" for p in GT4)
                + " |"
            )
        if t4_online and all(
            c[0] in t4_online and mod in t4_online[c[0]]["models"] for c in keys
        ):
            GT4O = [t4_online[c[0]]["models"][mod] for c in keys]
            out.append(
                "| | online time, GPU (Tesla T4) | "
                + " | ".join(f"{p['total_time_s']:.1f} s" for p in GT4O)
                + " |"
            )
        if gpu and all(
            c[0] in gpu and mod in gpu[c[0]]["models"] for c in keys
        ):
            G = [gpu[c[0]]["models"][mod] for c in keys]
            out.append(
                f"| | time, GPU ({gpu_name}) | "
                + " | ".join(f"{p['total_time_s']:.1f} s" for p in G)
                + " |"
            )
        if gpu_online and all(
            c[0] in gpu_online and mod in gpu_online[c[0]]["models"]
            for c in keys
        ):
            GO = [gpu_online[c[0]]["models"][mod] for c in keys]
            out.append(
                f"| | online time, GPU ({gpu_name}) | "
                + " | ".join(f"{p['total_time_s']:.1f} s" for p in GO)
                + " |"
            )
        out.append(
            "| | block MAE (GPU) | "
            + " | ".join(
                f"{src_gpu[c[0]]['models'][mod]['mae']:.4f}" for c in keys
            )
            + " |"
        )
        if mod == "bert_base":
            for c in keys:
                K = c[0].replace("_", " ").title().replace(" ", "")
                if t4 and c[0] in t4 and mod in t4[c[0]]["models"]:
                    macro(
                        f"TFourBertBase{K}TimeS",
                        f"{t4[c[0]]['models'][mod]['total_time_s']:.1f}",
                    )
                if (
                    t4_online
                    and c[0] in t4_online
                    and mod in t4_online[c[0]]["models"]
                ):
                    macro(
                        f"TFourBertBase{K}OnlineTimeS",
                        f"{t4_online[c[0]]['models'][mod]['total_time_s']:.1f}",
                    )
                if gpu and c[0] in gpu and mod in gpu[c[0]]["models"]:
                    macro(
                        f"GpuBertBase{K}TimeS",
                        f"{gpu[c[0]]['models'][mod]['total_time_s']:.1f}",
                    )
                if (
                    gpu_online
                    and c[0] in gpu_online
                    and mod in gpu_online[c[0]]["models"]
                ):
                    macro(
                        f"GpuBertBase{K}OnlineTimeS",
                        f"{gpu_online[c[0]]['models'][mod]['total_time_s']:.1f}",
                    )
    return "\n".join(out)


def md_env(d, keys):
    """Format selected environment metadata keys as a markdown string."""
    env = env_of(d)
    return " · ".join(
        f"{k}: `{env.get(k)}`" for k in keys if env.get(k) is not None
    )


# -------------------------------------------------------------------- outputs
def write_macros():
    """Write paper/tables/numbers.tex macro definitions."""
    lines = [
        "% Generated by benchmarks/make_tables.py -- do not edit by hand.",
        "% Every number quoted in prose comes from benchmarks/results/*.json "
        "through these macros.",
    ]
    for k in sorted(MACROS):
        lines.append(f"\\resdef{{{k}}}{{{MACROS[k]}}}")
    write(os.path.join(TABLES, "numbers.tex"), "\n".join(lines) + "\n")


MANUAL_PROVENANCE_HEADING = "## Per-result provenance"


def write_provenance():
    """Write docs/provenance.md table while preserving manual sections."""
    lines = [
        "# Provenance of every reported number",
        "",
        "Generated by `python benchmarks/make_tables.py`. Each table in the "
        "paper / README / docs is produced from a results file written by the "
        "listed script at the listed commit; re-run the script, then the "
        "generator, to refresh.",
        "",
        "| Table(s) | Script | Results file | PriX commit (+diff) | Measured "
        "| CPU | Effective FSS PRG |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in PROVENANCE:
        t, s, f, c, ts = row[:5]
        cpu, prg = (row[5], row[6]) if len(row) > 6 else (None, None)
        lines.append(
            f"| {t} | `benchmarks/{s}` | `benchmarks/{f}` | `{c or '?'}` | "
            f"{ts or '?'} | {cpu or '?'} | {prg or '?'} |"
        )
    if REFUSED:
        lines += ["", "## Refused tables (not regenerated)", ""] + [
            f"- {t}: {r}" for t, r in REFUSED
        ]
    lines += [
        "",
        "GPU results are produced with "
        "`DEVICE=cuda bash benchmarks/run_studies.sh "
        "fss_main fss_baselines throughput crypten` into "
        "`benchmarks/results/`.",
    ]
    path = os.path.join(ROOT, "docs", "provenance.md")
    # Hand-written reference sections ("## Per-result provenance") are kept.
    manual = ""
    old_text = read_output(path)
    if old_text is not None:
        k = old_text.find(MANUAL_PROVENANCE_HEADING)
        if k >= 0:
            manual = "\n" + old_text[k:].rstrip("\n")
    write(path, "\n".join(lines) + "\n" + manual + ("\n" if manual else ""))


NET_VARIANTS = [
    ("fusefss", "FuseFSS"),
    ("wave", "Wave"),
    ("sigma", "SIGMA"),
    ("curl", "Curl"),
    ("shaft", "SHAFT"),
    ("poly", "Poly"),
]
NET_PROFILES = [("local", "Local"), ("lan", "LAN"), ("wan", "WAN")]


def net_tables():
    """Write sys_net.tex and return docs §2.6 markdown table."""
    runs = {p: load(f"fss_net_{p}_cpu.json") for p, _ in NET_PROFILES}
    if not all(runs.values()):
        return None
    if not guard(
        "tab:net",
        [e for p, _ in NET_PROFILES for e in variant_entries(runs[p])],
    ):
        return None
    prov_row(
        "docs §2.6, tab:sys_net",
        "run_network.sh (benchmark_fss_modes.py)",
        runs["wan"],
    )
    md = [
        "| Variant | Rounds | Online MB | Key GB | Local s | LAN s | WAN s | "
        "Block MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex = []
    times = {}
    for v, label in NET_VARIANTS:
        if any(v not in runs[p] for p, _ in NET_PROFILES):
            continue
        m = runs["local"][v]["models"]["bert_base"]
        ts = [
            runs[p][v]["models"]["bert_base"]["block_time_s"]
            for p, _ in NET_PROFILES
        ]
        times[v] = ts
        tag = (
            label.replace(" ", "")
            .replace("+", "")
            .replace("(", "")
            .replace(")", "")
            .replace(".", "")
        )
        for (p, _), t in zip(NET_PROFILES, ts, strict=True):
            macro(f"Net{tag}{p.title()}S", f"{t:.2f}")
        row = (
            [
                str(m["block_rounds"]),
                f"{m['online_bytes_1p'] / 1e6:.0f}",
                f"{m['key_bytes_1p_l128'] / 1e9:.2f}",
            ]
            + [f"{t:.2f}" for t in ts]
            + [f"{m['mae']:.2g}"]
        )
        md.append(f"| {label} | " + " | ".join(row) + " |")
        tex.append((v, label, row, ts))
    if not times:
        return None
    best = [min(t[i] for t in times.values()) for i in range(3)]
    sys_lines = []
    for _, label, row, ts in tex:
        cells = (
            row[:3]
            + [
                (f"\\textbf{{{c}}}" if abs(t - b) < 1e-9 else c)
                for c, t, b in zip(row[3:6], ts, best, strict=True)
            ]
            + [row[6]]
        )
        sys_lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    if "fusefss" in times and "shaft" in times:
        macro(
            "NetWanShaftOverFusefss",
            f"{times['shaft'][2] / times['fusefss'][2]:.1f}",
        )
    if "sigma" in times and "shaft" in times:
        macro(
            "NetWanShaftOverSigma",
            f"{times['shaft'][2] / times['sigma'][2]:.1f}",
        )
    if "wave" in times and "curl" in times:
        macro(
            "NetWanCurlOverWave",
            f"{times['curl'][2] / times['wave'][2]:.1f}",
        )
    net_hdr = (
        "Variant & Rounds & Online MB & Key GB & Local s & LAN s & WAN s & "
        "MAE \\\\\n\\midrule\n"
    )
    if sys_lines:
        write(
            os.path.join(TABLES, "sys_net.tex"),
            tabular("lrrrrrrr", net_hdr + "\n".join(sys_lines) + "\n"),
        )
    return "\n".join(md)


MODERN_ROWS = [
    ("gemma3_270m", "Gemma 3 270M"),
    ("gemma2_2b", "Gemma 2 2B"),
    ("qwen3_06b", "Qwen3 0.6B"),
    ("smollm2_135m", "SmolLM2 135M"),
    ("vit_b16", "ViT-B/16"),
    ("smollm2_135m_full", "SmolLM2 135M, 30 layers"),
]
MODERN_COLS = [
    ("fusefss", "FuseFSS"),
    ("wave", "Wave"),
    ("sigma", "SIGMA"),
    ("curl", "Curl"),
    ("shaft", "SHAFT"),
]


def modern_tables():
    """Write modern.tex and return docs §2.7 markdown table."""
    d = load("fss_modern_cpu.json")
    if not d:
        return None
    if not guard("tab:modern", variant_entries(d)):
        return None
    prov_row(
        "docs §2.7, tab:modern", "benchmark_fss_modes.py (modern models)", d
    )
    cols = [(k, lab) for k, lab in MODERN_COLS if k in d]
    md = [
        "| Model | " + " | ".join(lab for _, lab in cols) + " |",
        "|---|" + "---:|" * len(cols),
    ]
    tex = []
    for m, label in MODERN_ROWS:
        cells_md, cells_tex = [], []
        for k, _ in cols:
            r = d[k]["models"].get(m)
            if r is None:
                cells_md.append("n/a")
                cells_tex.append("--")  # noqa: E702
                continue
            t, e = r["block_time_s"], r["mae"]
            cells_md.append(f"{t:.2f} / {e:.2g}")
            et = f"{e:.2g}" if e < 0.1 else f"\\textbf{{{e:.2g}}}"
            cells_tex.append(f"{t:.1f} / {et}")
            tag = _dw(
                label.split(",")[0]
                .replace(" ", "")
                .replace(".", "p")
                .replace("/", "")
                .replace("-", "")
            )
            tag += "Full" if m.endswith("_full") else ""
            ktag = k.title().replace("_", "")
            macro(f"Modern{tag}{ktag}S", f"{t:.2f}")
            macro(f"Modern{tag}{ktag}Mae", f"{e:.2g}")
        md.append(f"| {label} | " + " | ".join(cells_md) + " |")
        tex.append(f"{label} & " + " & ".join(cells_tex) + r" \\")
    write(
        os.path.join(TABLES, "modern.tex"),
        tabular(
            "l" + "r" * len(cols),
            "Model & "
            + " & ".join(lab for _, lab in cols)
            + " \\\\\n\\midrule\n"
            + "\n".join(tex)
            + "\n",
        ),
    )
    return "\n".join(md)


RW_MODELS = [
    ("qwen3_06b", "Qwen3 0.6B"),
    ("smollm2_135m", "SmolLM2 135M"),
    ("gemma3_270m", "Gemma 3 270M"),
    ("gemma2_2b", "Gemma 2 2B"),
    ("vit_b16", "ViT-B/16"),
]
RW_VARIANTS = [
    ("fusefss", "FuseFSS"),
    ("wave", "Wave"),
    ("sigma", "SIGMA"),
    ("curl", "Curl"),
    ("shaft", "SHAFT"),
    ("poly", "Poly"),
    ("crypten", "CrypTen"),
]


def real_weight_tables():
    """Write sys_real_weights.tex and return docs §2.8 markdown table."""
    d = load("real_weights_cpu.json")
    if not d:
        return None
    rw_entries = [
        (f"{m}:{v}", r.get("_env") or env_of(d))
        for m, layers in d.items()
        if not m.startswith("_") and isinstance(layers, dict)
        for e in layers.values()
        if isinstance(e, dict)
        for v, r in e.get("variants", {}).items()
    ]
    if not guard("tab:real_weights", rw_entries):
        return None
    prov_row(
        "docs §2.8, tab:real_weights",
        "real_weights.py",
        d,
        entries=rw_entries,
    )
    # Layer 6 of every model (paper setting); fallback if layer 6 was not run.
    lay = {
        m: ("6" if "6" in d[m] else sorted(d[m], key=int)[0])
        for m, _ in RW_MODELS
        if isinstance(d.get(m), dict) and any(k.isdigit() for k in d[m])
    }
    rows = [
        (m, lab if lay[m] == "6" else f"{lab} (layer {lay[m]})")
        for m, lab in RW_MODELS
        if m in lay
    ]
    cols = [
        (v, lab)
        for v, lab in RW_VARIANTS
        if any(v in d[m][lay[m]]["variants"] for m, _ in rows)
    ]
    md = [
        "| Model (layer 6) | max \\|x\\| | "
        + " | ".join(lab for _, lab in cols)
        + " |",
        "|---|---:|" + "---:|" * len(cols),
    ]
    sys_tex = []
    for m, lab in rows:
        e = d[m][lay[m]]
        ltag = (
            lab.replace(" ", "")
            .replace(".", "p")
            .replace("/", "")
            .replace("-", "")
        )
        if "x_max_abs" in e:
            macro(_dw(f"Rw{ltag}MaxAbs"), f"{e['x_max_abs']:.0f}")
        cm, sys_ct = [], []
        for v, _ in cols:
            r = e["variants"].get(v)
            if r is None or "mae" not in r:
                cm.append("n/a" if r is None else "error")
                sys_ct.append("--")  # noqa: E702
                continue
            bad = r["nmae"] > 0.05
            val = f"{r['mae']:.2g}" if r["mae"] < 1e4 else f"{r['mae']:.0e}"
            cell_t = f"\\textbf{{{val}}}" if bad else val
            cm.append(f"**{val}**" if bad else val)
            sys_ct.append(cell_t)
            vtag = v.title().replace("_", "")
            macro(_dw(f"Rw{ltag}{vtag}Mae"), val)
            macro(_dw(f"Rw{ltag}{vtag}Nmae"), f"{r['nmae']:.1g}")
        md.append(f"| {lab} | {e['x_max_abs']:.0f} | " + " | ".join(cm) + " |")
        if cols:
            sys_tex.append(
                f"{lab} & {e['x_max_abs']:.0f} & " + " & ".join(sys_ct) + r" \\"
            )
    if cols:
        write(
            os.path.join(TABLES, "sys_real_weights.tex"),
            tabular(
                "lr" + "r" * len(cols),
                "Model & $\\max|x|$ & "
                + " & ".join(lab for _, lab in cols)
                + " \\\\\n\\midrule\n"
                + "\n".join(sys_tex)
                + "\n",
            ),
        )
    return "\n".join(md)


PRG_CONFIGS = [
    ("aes128", "AES-128"),
    ("chacha12", "ChaCha12"),
    ("chacha20", "ChaCha20"),
]
PRG_VARIANTS = [
    ("fusefss", "FuseFSS"),
    ("wave", "Wave"),
    ("sigma", "SIGMA"),
]
# effective FSS PRG tag recorded by the driver -> PRG_CONFIGS key
_PRG_TAGS = {
    "aes128": "aes128",
    "aes128-ni": "aes128",
    "chacha_12": "chacha12",
    "chacha_20": "chacha20",
    "chacha12": "chacha12",
    "chacha20": "chacha20",
}


def _prg_runs():
    """Return {prg: results} from fss_prg_<key>[_<cpu>].json.

    Also accepts legacy fss_prg_cost_cpu_<key>.json.
    """
    runs = {}
    for k, _ in PRG_CONFIGS:
        runs[k] = load(f"fss_prg_{k}.json") or load(
            f"fss_prg_cost_cpu_{k}.json"
        )
    return {k: v for k, v in runs.items() if v}


def _iqr_cell(p):
    t = p["block_time_s"]
    q = p.get("time_s_iqr")
    return f"{t:.2f}" + (f" [{q:.2f}]" if q is not None else "")


def prg_table():
    """Write paper/tables/sys_prg.tex and return docs PRG comparison table.

    Every column must use the PRG it is labelled with (checked
    against the EFFECTIVE tag recorded by the driver: e.g. AES silently falls
    back to ChaCha on GPU / without AES-NI) and the configs must agree up to
    the PRG keys (cfg_hash_noprg) and come from one code version.
    """
    runs = _prg_runs()
    if "aes128" not in runs or len(runs) < 2:
        return None
    entries = []
    for k, d in runs.items():
        for v, _ in PRG_VARIANTS:
            if v not in d:
                continue
            env = (d.get(v) or {}).get("_env")
            if env is None:
                entries.append((v, env_of(d)))
                continue
            eff = _PRG_TAGS.get(
                str((env.get("prg") or {}).get("fss_prg_effective"))
            )
            if eff != k:
                msg = f"column {k}: effective FSS PRG is {eff!r}"
                REFUSED.append(("tab:prg", msg))
                print(f"REFUSED [tab:prg] {msg}", file=sys.stderr)
                return None
            entries.append((v, {**env, "cfg_hash": env.get("cfg_hash_noprg")}))
    if not guard("tab:prg", entries):
        return None
    prov_row(
        "tab:sys_prg",
        "benchmark_fss_modes.py --fss-prg (run_studies.sh prg)",
        runs["aes128"],
    )
    cfgs = [(k, lab) for k, lab in PRG_CONFIGS if k in runs]
    md = [
        "| Variant | " + " | ".join(lab for _, lab in cfgs) + " |",
        "|---|" + "---:|" * len(cfgs),
    ]
    sys_tex = []
    for v, lab in PRG_VARIANTS:
        if any(
            v not in runs[k] or "bert_base" not in runs[k][v].get("models", {})
            for k, _ in cfgs
        ):
            continue
        base = runs["aes128"][v]["models"]["bert_base"]["block_time_s"]
        cells = []
        for k, _ in cfgs:
            p = runs[k][v]["models"]["bert_base"]
            t = p["block_time_s"]
            cells.append(
                _iqr_cell(p)
                if k == "aes128"
                else f"{_iqr_cell(p)} ({t / base:.2f}$\\times$)"
            )
            macro(
                _dw(f"Prg{v.title().replace('_', '')}{k.title()}X"),
                f"{t / base:.2f}",
            )
            macro(
                _dw(f"Prg{v.title().replace('_', '')}{k.title()}S"), f"{t:.2f}"
            )
        md.append(
            f"| {lab} | "
            + " | ".join(c.replace("$\\times$", "×") for c in cells)
            + " |"
        )
        sys_tex.append(f"{lab} & " + " & ".join(cells) + r" \\")
    prg_hdr = (
        "Variant & " + " & ".join(lab for _, lab in cfgs) + " \\\\\n\\midrule\n"
    )
    if sys_tex:
        write(
            os.path.join(TABLES, "sys_prg.tex"),
            tabular("l" + "r" * len(cfgs), prg_hdr + "\n".join(sys_tex) + "\n"),
        )
    return "\n".join(md)


MOE_CONFIGS = [
    ("oblivious", "pairwise", "Oblivious", "Pairwise tournament"),
    ("oblivious", "argmax", "Oblivious", "Iterated argmax"),
    ("revealed", "pairwise", "Revealed indices", "Pairwise tournament"),
    ("revealed", "argmax", "Revealed indices", "Iterated argmax"),
]


def moe_tables():
    """Write moe.tex and real_weights_moe.tex and return markdown tables."""
    runs = {(r, t): load(f"moe_{r}_{t}_cpu.json") for r, t, _, _ in MOE_CONFIGS}
    md_routing, md_rw = None, None
    moe_ok = False
    if all(runs.values()):
        moe_ok = guard(
            "tab:moe",
            [
                (f"{r}_{t}:{k}", e)
                for (r, t), d in runs.items()
                for k, e in variant_entries(d)
            ],
        )
        prov_row(
            "docs §2.9, tab:moe",
            "benchmark_fss_modes.py --models moonlight_moe",
            runs[("oblivious", "pairwise")],
        )
    if all(runs.values()) and moe_ok:
        mode_k = next(
            (
                k
                for k in ("sigma", "fusefss", "wave")
                if all(k in runs[(r, t)] for r, t, _, _ in MOE_CONFIGS)
            ),
            None,
        )
        if mode_k:
            # 26 = MoE layers of Moonlight-16B (27 layers incl. 1 dense); totals
            # extrapolated from one measured layer. WAN floor = rounds x 40 ms.
            md_rows = [
                "| Routing | Top-k method | Rounds / blk | 26 MoE-layer rounds "
                "(extrap.) | Online 1P (26L) | Key 1P (λ=128, 26L) | Online "
                "time / blk | 26L online time (extrap.) | WAN latency floor "
                "/ blk | Block MAE |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            tex_rows = []
            for r, t, rlab, tlab in MOE_CONFIGS:
                m = runs[(r, t)][mode_k]["models"]["moonlight_moe"]
                tag = f"Moe{r.title()}{t.title()}"
                macro(f"{tag}BlockRounds", f"{m['block_rounds']:,}")
                macro(f"{tag}TotalRounds", f"{m['total_rounds']:,}")
                macro(f"{tag}OnlineGB", f"{m['total_online_gb_1p']:.2f}")
                macro(f"{tag}KeyGB", f"{m['total_key_gb_1p_l128']:.1f}")
                macro(f"{tag}BlockTimeS", f"{m['block_time_s']:.2f}")
                macro(f"{tag}TotalTimeS", f"{m['total_time_s']:.1f}")
                macro(f"{tag}Mae", f"{m['mae']:.4f}")
                wan = m["block_rounds"] * 0.040
                macro(f"{tag}BlockWanFloorS", f"{wan:.1f}")
                md_rows.append(
                    f"| {rlab} | {tlab} | {m['block_rounds']:,} | "
                    f"{m['total_rounds']:,} | {m['total_online_gb_1p']:.2f} "
                    f"GB | {m['total_key_gb_1p_l128']:.1f} GB | "
                    f"{m['block_time_s']:.2f} s | {m['total_time_s']:.1f} s | "
                    f"{wan:.1f} s | {m['mae']:.4f} |"
                )
                tex_rows.append(
                    f"{rlab} & {tlab} & {m['block_rounds']:,} & "
                    f"{m['total_rounds']:,} & {m['total_online_gb_1p']:.2f} & "
                    f"{m['total_key_gb_1p_l128']:.1f} & "
                    f"{m['block_time_s']:.2f} & {m['total_time_s']:.1f} & "
                    f"{wan:.1f} & {m['mae']:.4f} \\\\"
                )
            write(
                os.path.join(TABLES, "moe.tex"),
                tabular(
                    "llrrrrrrrr",
                    "Routing & Top-$k$ & Blk Rds & 26L Rds$^\\ast$ & Online "
                    "GB & Key GB & Blk s & 26L s$^\\ast$ & WAN floor s & MAE "
                    "\\\\\n\\midrule\n" + "\n".join(tex_rows) + "\n",
                ),
            )
            md_routing = "\n".join(md_rows)

    rw = load("real_weights_moe_cpu.json")
    rw_moe_entries = (
        [
            (v, r.get("_env") or env_of(rw))
            for v, r in rw["moonlight_16b"]["1"]["variants"].items()
        ]
        if rw and "moonlight_16b" in rw and "1" in rw["moonlight_16b"]
        else []
    )
    if rw_moe_entries and guard("tab:real_weights_moe", rw_moe_entries):
        prov_row(
            "docs §2.9, tab:real_weights_moe",
            "real_weights.py --models moonlight_16b",
            rw,
            fallback_file="results/real_weights_moe_cpu.json",
            entries=rw_moe_entries,
        )
        e = rw["moonlight_16b"]["1"]
        vcols = [
            ("fusefss", "FuseFSS"),
            ("sigma", "SIGMA"),
            ("curl", "Curl"),
            ("crypten", "CrypTen"),
        ]
        md_rows = [
            "| Mode | Block MAE | Max error | NMAE | Rounds | Online 1P | "
            "CPU time |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        tex_rows = []
        for v, lab in vcols:
            r = e["variants"].get(v)
            if not r or "mae" not in r:
                continue
            tag = f"RwMoonlight{v.title().replace('_', '')}"
            macro(
                f"{tag}Mae",
                f"{r['mae']:.4f}" if r["mae"] < 0.01 else f"{r['mae']:.3f}",
            )
            macro(f"{tag}Nmae", f"{r['nmae']:.2g}")
            macro(f"{tag}Rounds", f"{r['rounds']:,}")
            macro(f"{tag}OnlineMB", f"{r['online_bytes_1p'] / 1e6:.0f}")
            macro(f"{tag}TimeS", f"{r['time_s']:.1f}")
            bad = r["nmae"] > 0.05
            mstr = f"{r['mae']:.4f}" if r["mae"] < 0.01 else f"{r['mae']:.3f}"
            md_rows.append(
                f"| {lab} | {'**' + mstr + '**' if bad else mstr} | "
                f"{r['max_err']:.3f} | {r['nmae']:.3f} | {r['rounds']:,} | "
                f"{r['online_bytes_1p'] / 1e6:.0f} MB | {r['time_s']:.1f} s |"
            )
            mtex = "\\textbf{" + mstr + "}" if bad else mstr
            tex_rows.append(
                f"{lab} & {mtex} & {r['max_err']:.3f} & {r['nmae']:.3f} & "
                f"{r['rounds']:,} & {r['online_bytes_1p'] / 1e6:.0f} & "
                f"{r['time_s']:.1f} \\\\"
            )
        write(
            os.path.join(TABLES, "real_weights_moe.tex"),
            tabular(
                "lrrrrrr",
                "Mode & MAE & Max Err & NMAE & Rounds & Online MB & "
                "Time s \\\\\n\\midrule\n" + "\n".join(tex_rows) + "\n",
            ),
        )
        md_rw = "\n".join(md_rows)
    return md_routing, md_rw


def training_tables(d, name="training_mnist_cpu.json"):
    """Write training.tex and return docs §3 markdown table.

    Renders PriX / plaintext / CrypTen test accuracy and step time
    (benchmark_training.py; rows and labels derived from the model
    definitions, tables_training.py).
    """
    import tables_training

    if not d or "prix" not in d:
        return None
    try:
        rows = tables_training.render(d)
        md = tables_training.render_md(d)
    except _prov.ProvenanceError as e:
        REFUSED.append(("tab:training", str(e)))
        print(f"REFUSED [tab:training] {e}", file=sys.stderr)
        return None
    env = env_of(d)
    train_entries = [
        (f"prix/{k}", v.get("_env") or env)
        for k, v in (d.get("prix") or {}).items()
        if isinstance(v, dict) and not k.startswith("_")
    ]
    prov_row(
        "docs §3, tab:training",
        "benchmark_training.py",
        d,
        fallback_file=f"results/{name}",
        entries=train_entries,
    )
    for k, v in tables_training.macros(d).items():
        macro(k, v)
    write(
        os.path.join(TABLES, "training.tex"),
        tabular(tables_training.COLSPEC, rows),
    )
    return md


def finetuning_tables(d, name="training_finetune_cpu.json"):
    """Write sys_training_finetune.tex and return docs §3.2 markdown table."""
    import tables_training

    if not d or "prix" not in d:
        return None
    try:
        rows = tables_training.render_finetune(d)
        md = tables_training.render_finetune_md(d)
    except _prov.ProvenanceError as e:
        REFUSED.append(("tab:training_finetune", str(e)))
        print(f"REFUSED [tab:training_finetune] {e}", file=sys.stderr)
        return None
    if not rows:
        return None
    entries = tables_training.finetune_entries(d)
    prov_row(
        "docs §3.2, tab:sys_training_finetune",
        "benchmark_finetuning.py",
        d,
        fallback_file=f"results/{name}",
        entries=entries,
    )
    for k, v in tables_training.finetune_macros(d).items():
        macro(k, v)
    write(
        os.path.join(TABLES, "sys_training_finetune.tex"),
        tabular(tables_training.FINETUNE_COLSPEC, rows),
    )
    return md


def throughput_tables(d, name="throughput_cpu.json"):
    """Write throughput LaTeX tables and return docs Markdown pair."""
    import tables_throughput

    if not d:
        return None, None
    try:
        pre_rows = tables_throughput.render_prefill(d)
        pre_md = tables_throughput.render_prefill_md(d)
        dec_rows = tables_throughput.render_decode(d)
        dec_md = tables_throughput.render_decode_md(d)
    except _prov.ProvenanceError as e:
        REFUSED.append(("tab:throughput", str(e)))
        print(f"REFUSED [tab:throughput] {e}", file=sys.stderr)
        return None, None
    if not pre_rows and not dec_rows:
        return None, None
    entries = tables_throughput.collect_entries(d)
    prov_row(
        "docs §2.10, tab:throughput",
        "benchmark_throughput.py",
        d,
        fallback_file=f"results/{name}",
        entries=entries,
    )
    for k, v in tables_throughput.macros(d).items():
        macro(k, v)
    if pre_rows:
        write(
            os.path.join(TABLES, "sys_throughput_prefill.tex"),
            tabular(tables_throughput.PREFILL_COLSPEC, pre_rows),
        )
    if dec_rows:
        write(
            os.path.join(TABLES, "sys_throughput_decode.tex"),
            tabular(tables_throughput.DECODE_COLSPEC, dec_rows),
        )
    return pre_md or None, dec_md or None


def _collect_multidevice_entries(d, mode_key):
    """Collect provenance `(name, env)` pairs for one multidevice mode."""
    me = d[mode_key]
    fenv = me.get("_env") or env_of(d)
    entries = [(mode_key, fenv)]
    tp_inf = me.get("tp_infer") or {}
    if isinstance(tp_inf, dict) and tp_inf.get("_env"):
        entries.append((mode_key, tp_inf["_env"]))
    for rec in (tp_inf.get("runs") or {}).values():
        if isinstance(rec, dict):
            entries.append((mode_key, rec.get("_env") or fenv))
    dp_trn = me.get("dp_train") or {}
    if isinstance(dp_trn, dict) and dp_trn.get("_env"):
        entries.append((mode_key, dp_trn["_env"]))
    for reg_runs in (dp_trn.get("regimes") or {}).values():
        if isinstance(reg_runs, dict):
            for rec in reg_runs.values():
                if isinstance(rec, dict):
                    entries.append((mode_key, rec.get("_env") or fenv))
    return entries


def _render_multidevice_mode(me, prefix=""):
    """Format multidevice TP/DP rows and emit `{prefix}MultiDev*` macros."""
    tp_inf = me.get("tp_infer") or {}
    tp_lines = []
    tp_runs = tp_inf.get("runs") or {}
    tp_model = str(tp_inf.get("model", "model")).replace("_", "\\_")
    for k in sorted(tp_runs, key=lambda x: int(x)):
        rec = tp_runs[k]
        est = float(rec.get("est_mem_gb_per_chip", 0.0))
        mem_s = f"{est:.1f} GB" if est >= 0.1 else f"{est * 1e3:.1f} MB"
        w_lbl = f"\\texttt{{{tp_model}}} (TP infer)"
        sh_lbl = f"$\\text{{tp}}={rec.get('tp_degree', k)}$"
        if rec.get("status") == "oom":
            tp_lines.append(
                f"{w_lbl} & {sh_lbl} & {mem_s} & OOM & -- & -- & -- \\\\"
            )
        else:
            t_s = rec.get("time_s", rec.get("median_ms", 0.0) / 1000.0)
            tp_lines.append(
                f"{w_lbl} & {sh_lbl} & {mem_s} & {t_s:.2f} & "
                f"{rec['tokens_per_min']:,.1f} & {int(rec['rounds']):,} & "
                f"{rec['online_mb']:.1f} \\\\"
            )

    dp_trn = me.get("dp_train") or {}
    dp_lines = []
    dp_regs = dp_trn.get("regimes") or {}
    dp_model = str(dp_trn.get("model", "model")).replace("_", "\\_")
    reg_order = [r for r in ("lora", "full") if r in dp_regs] + [
        r for r in dp_regs if r not in ("lora", "full")
    ]
    for reg in reg_order:
        runs = dp_regs.get(reg) or {}
        reg_lbl = "LoRA" if reg == "lora" else reg.capitalize()
        for k in sorted(runs, key=lambda x: int(x)):
            rec = runs[k]
            w_lbl = f"\\texttt{{{dp_model}}} ({reg_lbl} DP)"
            sh_lbl = f"$\\text{{dp}}={rec.get('dp_degree', k)}$"
            b_lbl = f"$B{{=}}{int(rec['global_batch'])}$"
            dp_lines.append(
                f"{w_lbl} & {sh_lbl} & {b_lbl} & {rec['step_time_s']:.2f} & "
                f"{rec['tokens_per_min']:,.0f} & {int(rec['rounds']):,} & "
                f"{rec['online_mb']:.1f} \\\\"
            )

    if not tp_lines and not dp_lines:
        return None

    if tp_runs:
        macro(f"{prefix}MultiDevTpModel", f"\\texttt{{{tp_model}}}")
        sh_gb = tp_inf.get("share_gb_total")
        if sh_gb is not None:
            fmt_gb = (
                f"{sh_gb:.1f}"
                if sh_gb >= 1.0
                else (f"{sh_gb:.2f}" if sh_gb >= 0.01 else f"{sh_gb:.3f}")
            )
            macro(f"{prefix}MultiDevTpShareGB", fmt_gb)
        ok_tp = [
            tp_runs[k]
            for k in sorted(tp_runs, key=lambda x: int(x))
            if tp_runs[k].get("status") == "ok"
        ]
        if ok_tp:
            pk = ok_tp[-1]
            macro(f"{prefix}MultiDevTpMaxDeg", str(int(pk["tp_degree"])))
            macro(
                f"{prefix}MultiDevTpMaxTokMin", f"{pk['tokens_per_min']:,.1f}"
            )
            macro(
                f"{prefix}MultiDevTpMaxSpeedupX",
                f"{pk.get('speedup_vs_base', 1.0):.2f}",
            )
            macro(f"{prefix}MultiDevTpRounds", f"{int(pk['rounds']):,}")

    if dp_lines:
        macro(f"{prefix}MultiDevDpModel", f"\\texttt{{{dp_model}}}")
        pref_reg = "lora" if dp_regs.get("lora") else reg_order[0]
        runs = dp_regs[pref_reg]
        pk = runs[max(runs, key=lambda x: int(x))]
        macro(f"{prefix}MultiDevDpMaxDeg", str(int(pk["dp_degree"])))
        macro(f"{prefix}MultiDevDpMaxTokMin", f"{pk['tokens_per_min']:,.0f}")
        macro(
            f"{prefix}MultiDevDpMaxScaleX",
            f"{pk.get('throughput_scale_vs_dp1', 1.0):.2f}",
        )
        macro(f"{prefix}MultiDevDpRounds", f"{int(pk['rounds']):,}")

    body_rows = list(tp_lines)
    if tp_lines and dp_lines:
        body_rows.append("\\midrule")
    body_rows.extend(dp_lines)
    return body_rows


def multidevice_tables(d=None):
    """Write `sys_multidevice.tex` and `SysMultiDev*` macros."""
    if d is None:
        d = (
            load("multidevice_tpu.json")
            or load("multidevice_gpu.json")
            or load("multidevice_cpu.json")
            or load("multidevice.json")
        )
    if not d:
        return None
    sys_mode_key = next(
        (k for k in EXISTING_PRESETS if isinstance(d.get(k), dict)),
        None,
    ) or next(
        (
            k
            for k, v in d.items()
            if not k.startswith("_") and isinstance(v, dict)
        ),
        None,
    )
    if not sys_mode_key:
        return None
    entries = _collect_multidevice_entries(d, sys_mode_key)
    if not guard("tab:multidevice", entries):
        return None

    sys_body_rows = _render_multidevice_mode(d[sys_mode_key], prefix="Sys")
    if not sys_body_rows:
        return None

    prov_row(
        "tab:sys_multidevice",
        "benchmarks/benchmark_multidevice.py (run_studies.sh multidevice)",
        d,
        fallback_file="results/multidevice.json",
        entries=entries,
    )
    header = (
        r"\textbf{Workload} & \textbf{Shard} & \textbf{Chip Mem / $B$} & "
        r"\textbf{Time (s)} & \textbf{Tok/min} & \textbf{Rounds} & "
        r"\textbf{Online MB} \\"
        "\n\\midrule\n"
    )
    write(
        os.path.join(TABLES, "sys_multidevice.tex"),
        tabular("llrrrrr", header + "\n".join(sys_body_rows) + "\n"),
    )
    return True


def glue_tables():
    """Write glue_full.tex, glue_subset1000.tex, and glue_layer_drift.tex.

    Processes merged GLUE shards (merge_glue_shards.py) with Wilson CIs
    and McNemar p (tables_glue.py).
    """
    import tables_glue

    done = False
    for stem, out in (
        ("glue_full", "glue_full.tex"),
        ("glue_subset1000", "glue_subset1000.tex"),
        ("glue_ablation", "glue_layer_drift.tex"),
    ):
        d = load(f"{stem}.json")
        if not d:
            continue
        header = (
            "Task & Preset & $n$ & Acc.\\ (\\%) [95\\% CI] & "
            "Agree (\\%) [95\\% CI] & McNemar $p$ & NMAE$_{L}$ \\\\\n"
            "\\midrule\n"
            if stem != "glue_ablation"
            else "Task & Preset & \\multicolumn{3}{c}{NMAE (signed mean "
            "error) after layer} \\\\\n\\midrule\n"
        )
        try:
            if stem == "glue_ablation":
                rows = tables_glue.render_layer_drift(d)
                spec = "llrrr"
            else:
                rows = tables_glue.render(d)
                spec = "llrrrrr"
        except _prov.ProvenanceError as e:
            REFUSED.append((f"tab:{stem}", str(e)))
            print(f"REFUSED [tab:{stem}] {e}", file=sys.stderr)
            continue
        write(os.path.join(TABLES, out), tabular(spec, header + rows))
        glue_entries = [
            (v.split("#")[0], r.get("_env") or env_of(d))
            for _, v, r in tables_glue._envs(d)
        ]
        prov_row(
            f"tab:{stem}",
            "benchmark_glue.py + merge_glue_shards.py",
            d,
            entries=glue_entries,
        )
        done = True
    return done


def baseline_tables():
    """Write baselines_glue.tex: official artifacts vs PriX, same subsets."""
    import tables_fidelity as tf

    prix_glue = load("glue_baselines.json")
    official = [load("shaft_glue_cpu.json"), load("puma_glue_cpu.json")]
    if not prix_glue or not all(official):
        return
    rows, macros = tf.baseline_rows(prix_glue, official)
    for k, v in macros.items():
        macro(k, v)
    header = (
        r"\textbf{Task} & \textbf{System} & $n$ & \textbf{Acc.\ (\%)} & "
        r"\textbf{Agree (\%)} & \textbf{Logit MAE} & "
        r"\textbf{Finite (\%)} \\"
        "\n\\midrule\n"
    )
    write(
        os.path.join(TABLES, "baselines_glue.tex"),
        tabular("llrrrrr", header + "\n".join(rows) + "\n"),
    )
    prov_row(
        "tab:baselines_glue",
        "baselines/{shaft,spu}/run_*_glue.py + benchmark_glue.py",
        prix_glue,
    )


def fss_baseline_tables():
    """Write sys_baselines_fss.tex: official SIGMA/FuseFSS CPU vs PriX."""
    import tables_fidelity as tf

    prix_doc = load("fss_baselines_prix_cpu.json")
    sigma_cpu = load("sigma_official_cpu.json")
    fusefss_cpu = load("fusefss_official_cpu.json")
    if not (prix_doc and sigma_cpu and fusefss_cpu):
        return
    if not guard("tab:baselines_fss", variant_entries(prix_doc)):
        return
    for label, bdoc in (
        ("sigma_official_cpu", sigma_cpu),
        ("fusefss_official_cpu", fusefss_cpu),
    ):
        meta = (bdoc or {}).get("meta") or {}
        if meta.get("tree_clean") is not True:
            reason = f"{label}: tree_clean is not True"
            REFUSED.append(("tab:baselines_fss", reason))
            print(f"REFUSED tab:baselines_fss: {reason}", file=sys.stderr)
            return
    sys_tex, sys_macros = tf.fss_baseline_rows(prix_doc, sigma_cpu, fusefss_cpu)
    for k, v in sys_macros.items():
        macro(k, v)
    write(os.path.join(TABLES, "sys_baselines_fss.tex"), sys_tex)
    prov_row(
        "tab:sys_baselines_fss",
        "baselines/{sigma,fusefss}/run_*_cpu.py + benchmark_fss_modes.py",
        prix_doc,
    )


def _pytorch_entries(doc, prefix="pytorch:"):
    if not isinstance(doc, dict):
        return []
    fenv = env_of(doc)
    return [
        (f"{prefix}{fw}:{m}", v.get("_env") or fenv)
        for fw in ("prix", "prix_online")
        for m, v in (doc.get(fw) or {}).items()
        if isinstance(v, dict)
    ]


def _refuse(table, reason):
    REFUSED.append((table, reason))
    print(f"REFUSED {table}: {reason}", file=sys.stderr)


def _artifact_clean(table, label, doc):
    """Check an official C++/CUDA results file ran on a clean pinned tree."""
    if ((doc or {}).get("meta") or {}).get("tree_clean") is True:
        return True
    _refuse(table, f"{label}: tree_clean is not True")
    return False


def _pytorch_clean(table, label, doc):
    """Check the Curl and SHAFT clones behind a PyTorch results file."""
    meta = (doc or {}).get("metadata") or {}
    flags = [("curl", meta.get("crypten_tree_clean"))]
    if "shaft" in (doc.get("crypten") or {}):
        flags.append(("shaft", meta.get("shaft_tree_clean")))
    for name, flag in flags:
        if flag is not True:
            _refuse(table, f"{label}_{name}: tree_clean is not True")
            return False
    return True


def decomp_external_table():
    """Write sys_decomp_external.tex: artifact -> matched PriX preset factors.

    The CPU inputs are required. Each GPU input that is missing or refused
    leaves its GPU cells empty and the CPU table intact.
    """
    import tables_fidelity as tf

    table = "tab:sys_decomp"
    prix_cpu = load("fss_baselines_prix_cpu.json")
    sigma_cpu = load("sigma_official_cpu.json")
    fusefss_cpu = load("fusefss_official_cpu.json")
    if not (prix_cpu and sigma_cpu and fusefss_cpu):
        return
    pytorch_cpu = load("pytorch_baselines_cpu.json")
    entries = variant_entries(prix_cpu) + _pytorch_entries(
        pytorch_cpu, "pytorch_cpu:"
    )
    if not guard(table, entries):
        return
    if not (
        _artifact_clean(table, "sigma_official_cpu", sigma_cpu)
        and _artifact_clean(table, "fusefss_official_cpu", fusefss_cpu)
        and (
            not pytorch_cpu or _pytorch_clean(table, "pytorch_cpu", pytorch_cpu)
        )
    ):
        return

    cmp_gpu = load("compare_fss_gpu.json") or {}
    gpu_table = "tab:decomp_gpu"
    prix_gpu = load("fss_baselines_prix_gpu.json") or (
        _alias_extrapolated(cmp_gpu["prix"]) if cmp_gpu.get("prix") else None
    )
    pytorch_gpu = load("pytorch_baselines_gpu.json") or cmp_gpu.get("pytorch")
    gpu_entries = variant_entries(prix_gpu, "gpu:") + _pytorch_entries(
        pytorch_gpu, "pytorch_gpu:"
    )
    if gpu_entries and not guard(gpu_table, gpu_entries):
        prix_gpu = pytorch_gpu = None
        gpu_entries = []
    if pytorch_gpu and not _pytorch_clean(
        gpu_table, "pytorch_gpu", pytorch_gpu
    ):
        gpu_entries = [e for e in gpu_entries if not e[0].startswith("pytorch")]
        pytorch_gpu = None
    official_gpu = {}
    for name in ("sigma", "fusefss"):
        doc = load(f"{name}_official_gpu.json") or cmp_gpu.get(name)
        if doc and _artifact_clean(gpu_table, f"{name}_official_gpu", doc):
            official_gpu[name] = doc

    sys_tex, sys_macros = tf.decomp_external_rows(
        prix_cpu,
        sigma_cpu,
        fusefss_cpu,
        pytorch_cpu=pytorch_cpu,
        prix_gpu=prix_gpu,
        sigma_gpu=official_gpu.get("sigma"),
        fusefss_gpu=official_gpu.get("fusefss"),
        pytorch_gpu=pytorch_gpu,
    )
    for k, v in sys_macros.items():
        macro(k, v)
    write(os.path.join(TABLES, "sys_decomp_external.tex"), sys_tex)
    prov_row(
        table,
        "run_studies.sh fss_baselines / compare_fss_baselines.py",
        prix_cpu,
        entries=entries + gpu_entries,
    )


DOC_FILES = ("README.md", "docs/*.md")
_BLOCK_RE = re.compile(r"<!-- generated:([A-Za-z0-9_]+):begin -->")


def finalize_placeholders(docs=True):
    r"""Remove tables this run did not produce; mark unfilled docs blocks.

    A table whose results file is missing or refused is deleted rather than
    left stale, and the paper's `\restable` shows a placeholder for it.
    Generated README/docs blocks that no current result fills get
    `PLACEHOLDER_MD`.
    """
    keep = {os.path.join(TABLES, "numbers.tex")}
    for path in sorted(glob.glob(os.path.join(TABLES, "*.tex"))):
        if path not in WRITTEN and path not in keep:
            remove_output(path)
    if not docs:
        return
    for pattern in DOC_FILES:
        for path in sorted(glob.glob(os.path.join(ROOT, pattern))):
            if os.path.basename(path) == "provenance.md":
                continue
            text = read_output(path) or ""
            for name in _BLOCK_RE.findall(text):
                if (path, name) not in REPLACED:
                    replace_block(path, name, PLACEHOLDER_MD)


def main(argv=None):
    """Run the table, macro, and docs generator CLI."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--cpu",
        default=None,
        help=(
            "CrypTen-comparison CPU results JSON "
            "(default: newest results/cpu_*.json)"
        ),
    )
    ap.add_argument(
        "--gpu",
        default=None,
        help=(
            "CrypTen-comparison GPU results JSON "
            "(default: newest results/gpu_*.json)"
        ),
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="write nothing; fail if any generated file would change",
    )
    ap.add_argument(
        "--results-dir",
        default=None,
        help="read results from this directory (default: benchmarks/results)",
    )
    ap.add_argument(
        "--tables-dir",
        default=None,
        help=(
            "write LaTeX tables here instead of paper/tables "
            "(e.g. for smoke runs)"
        ),
    )
    ap.add_argument(
        "--no-docs",
        action="store_true",
        help="do not touch README.md / docs/*.md",
    )
    args = ap.parse_args(argv)
    global tag_file, RES, TABLES, CHECK_OUTPUTS
    if args.check:
        CHECK_OUTPUTS = {}
    if args.results_dir:
        RES = os.path.abspath(args.results_dir)
    if args.tables_dir:
        TABLES = os.path.abspath(args.tables_dir)
    if args.no_docs:
        globals()["replace_block"] = lambda *a, **k: False
        globals()["write_provenance"] = lambda: None
    cpu_path = (
        args.cpu
        or (
            sorted(glob.glob(os.path.join(RES, "cpu_*.json")), key=_cand_rank)
            or [None]
        )[-1]
    )
    t4_default = os.path.join(RES, "gpu_tesla_t4.json")
    a100_default = os.path.join(RES, "gpu_nvidia_a100-sxm4-40gb.json")
    gpu_path = args.gpu or (
        t4_default
        if os.path.exists(t4_default)
        else (
            sorted(glob.glob(os.path.join(RES, "gpu_*.json")), key=_cand_rank)
            or [None]
        )[-1]
    )
    tag_file = {
        "cpu": os.path.basename(cpu_path) if cpu_path else "?",
        "gpu": os.path.basename(gpu_path) if gpu_path else "?",
        "a100": os.path.basename(a100_default)
        if os.path.exists(a100_default)
        else "?",
    }
    cpu = json.load(open(cpu_path)) if cpu_path else None
    gpu = json.load(open(gpu_path)) if gpu_path else None
    a100 = (
        json.load(open(a100_default)) if os.path.exists(a100_default) else None
    )
    for obj, path in ((cpu, cpu_path), (gpu, gpu_path), (a100, a100_default)):
        if obj is not None and path:
            _LOADED_FROM[id(obj)] = os.path.relpath(path, HERE)

    crypten_tables(cpu, "cpu", "CPU")
    crypten_tables(gpu, "gpu", "GPU")
    if a100:
        crypten_tables(a100, "a100", "A100")
    acc_md = accuracy_table(load("accuracy_sweep.json"))
    fss_md = fss_tables(
        load("fss_modes_cpu.json"), load("fss_modes_cpu_online.json")
    )
    docs_bench = os.path.join(ROOT, "docs", "benchmarks.md")
    if fss_md:
        replace_block(
            docs_bench, "fss_bert_base", "\n".join(fss_md.splitlines()[:-1])
        )
        replace_block(
            docs_bench,
            "fss_sublayers",
            md_fss_sublayers(load("fss_modes_cpu.json")),
        )
    for d, tag in ((cpu, "cpu"), (gpu, "gpu"), (a100, "a100")):
        t = md_crypten(d)
        if t:
            replace_block(docs_bench, f"{tag}_llm_latency", t[0])
            replace_block(docs_bench, f"{tag}_llm_speedup", t[1])
            replace_block(docs_bench, f"{tag}_ops", t[2])
            replace_block(
                docs_bench,
                f"{tag}_env",
                md_env(
                    d,
                    [
                        "cpu_model",
                        "gpu_model",
                        "python_version",
                        "jax_version",
                        "torch_version",
                        "prix_commit",
                        "timestamp_utc",
                        "loadavg_1m_at_start",
                    ],
                ),
            )
    readme_claim, docs_claim = md_fss_claims()
    if readme_claim:
        replace_block(
            os.path.join(ROOT, "README.md"), "fss_claim", readme_claim
        )
        replace_block(docs_bench, "fss_claim", docs_claim)
    prg_md = prg_table()
    if prg_md:
        replace_block(docs_bench, "fss_prg", prg_md)
    rw_md = real_weight_tables()
    if rw_md:
        replace_block(docs_bench, "real_weights", rw_md)
    modern_md = modern_tables()
    if modern_md:
        replace_block(docs_bench, "fss_modern", modern_md)
    net_md = net_tables()
    if net_md:
        replace_block(docs_bench, "fss_net", net_md)
    dealer_md = dealer_tables(load("dealer_cpu.json"))
    if dealer_md:
        replace_block(
            os.path.join(ROOT, "docs", "dealer.md"), "dealer", dealer_md
        )
    fss_gpu = load("fss_modes_gpu.json")
    fss_gpu_on = load("fss_modes_gpu_online.json")
    fss_t4 = load("fss_modes_gpu_t4.json")
    fss_t4_on = load("fss_modes_gpu_t4_online.json")
    fss_gpu_md = md_fss_gpu(
        fss_gpu,
        load("fss_modes_cpu.json"),
        fss_gpu_on,
        load("fss_modes_cpu_online.json"),
        t4=fss_t4,
        t4_online=fss_t4_on,
    )
    if fss_gpu_md:
        replace_block(docs_bench, "fss_gpu", fss_gpu_md)
        src_d = fss_gpu or fss_gpu_on
        if src_d:
            prov_row(
                "docs §2.4 (FSS modes on GPU)",
                "benchmark_fss_modes.py --device cuda",
                src_d,
                fallback_file="results/fss_modes_gpu.json",
            )
        if fss_t4_on:
            prov_row(
                "tab:fss_summary (T4 Online), docs §2.4",
                "benchmark_fss_modes.py --device cuda",
                fss_t4_on,
                fallback_file="results/fss_modes_gpu_t4_online.json",
            )
        write_provenance()
    if acc_md:
        replace_block(
            os.path.join(ROOT, "docs", "modes_and_configuration.md"),
            "accuracy_ranges",
            acc_md,
        )
    moe_routing_md, moe_rw_md = moe_tables()
    if moe_routing_md:
        replace_block(docs_bench, "moe_routing", moe_routing_md)
    if moe_rw_md:
        replace_block(docs_bench, "real_weights_moe", moe_rw_md)
    train_md = training_tables(
        load("training_mnist_cpu.json")
    ) or training_tables(load("training_cpu.json"), "training_cpu.json")
    if train_md:
        replace_block(docs_bench, "training", train_md)
    ft_md = finetuning_tables(load("training_finetune_cpu.json"))
    if ft_md:
        replace_block(docs_bench, "training_finetune", ft_md)
    tput_cpu = load("throughput_cpu.json")
    tput_gpu = load("throughput_gpu.json")
    tput_pre_md, tput_dec_md = throughput_tables(
        tput_cpu or tput_gpu,
        name="throughput_cpu.json" if tput_cpu else "throughput_gpu.json",
    )
    if tput_cpu and tput_gpu:
        import tables_throughput

        try:
            tables_throughput.check(tput_gpu, "tab:throughput_gpu")
            prov_row(
                "tab:throughput_gpu",
                "benchmark_throughput.py --device cuda",
                tput_gpu,
                fallback_file="results/throughput_gpu.json",
                entries=tables_throughput.collect_entries(tput_gpu),
            )
            for k, v in tables_throughput.macros(tput_gpu).items():
                macro(f"Gpu{k}", v)
        except _prov.ProvenanceError as e:
            REFUSED.append(("tab:throughput_gpu", str(e)))
            print(f"REFUSED [tab:throughput_gpu] {e}", file=sys.stderr)
    if tput_pre_md:
        replace_block(docs_bench, "throughput_prefill", tput_pre_md)
    if tput_dec_md:
        replace_block(docs_bench, "throughput_decode", tput_dec_md)
    multidevice_tables()
    glue_tables()
    baseline_tables()
    fss_baseline_tables()
    decomp_external_table()
    write_macros()
    write_provenance()
    finalize_placeholders(docs=not args.no_docs)
    if args.check:
        print(
            f"nothing written, {len(MACROS)} macros, "
            f"{len(PROVENANCE)} provenance rows"
        )
    else:
        n_tables = len(os.listdir(TABLES))
        rel_tables = os.path.relpath(TABLES, ROOT)
        print(
            f"wrote {n_tables} files to {rel_tables}, {len(MACROS)} macros, "
            f"{len(PROVENANCE)} provenance rows"
        )
    if REFUSED:
        print(
            f"ERROR: {len(REFUSED)} table(s) refused by the provenance guard "
            f"(see above):",
            file=sys.stderr,
        )
        for t, r in REFUSED:
            print(f"  {t}: {r[:300]}", file=sys.stderr)
    if args.check:
        changed = changed_outputs()
        if changed:
            print(
                "ERROR: generated outputs differ from the working tree:\n"
                + "\n".join(os.path.relpath(p, ROOT) for p in changed)
            )
            sys.exit(1)
    if REFUSED:
        sys.exit(2)


if __name__ == "__main__":
    main()

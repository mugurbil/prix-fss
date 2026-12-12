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
    paper/tables/*.tex                tabular bodies (\input{} by system.tex)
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

CRYPTEN_MODES = ["curl", "shaft", "poly", "crypten"]
_CRYPTEN_TAG_FILES = {"cpu": "cpu_intel_xeon.json"}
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
    ("spline", "SplineX", r'\texttt{mode="spline"}'),
    ("fusefss", "FuseFSS", r'\texttt{mode="fusefss"}'),
    ("wave", "Wave", r'\texttt{mode="wave"}'),
    ("grotto", "Grotto", r'\texttt{mode="grotto"}'),
    ("sigma", "SIGMA", r'\texttt{mode="sigma"}'),
    ("step", "PriX Step", r'\texttt{mode="step"}'),
    ("curl", "Curl", r'\texttt{mode="curl"}'),
    ("shaft", "SHAFT", r'\texttt{mode="shaft"}'),
    ("poly", "Poly", r'\texttt{mode="poly"}'),
    ("crypten", "CrypTen", r'\texttt{mode="crypten"}'),
]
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


def _key_cmp(ratio):
    r"""LaTeX `N\% smaller` or `N\% larger` for a key-size ratio."""
    v = 100 * (1 - ratio)
    return f"{abs(v):.0f}\\% {'smaller' if v >= 0 else 'larger'}"


def _has_nmae(items):
    """Return True if all non-empty dicts provide a non-None `nmae`."""
    valid = [p for p in items if isinstance(p, dict)]
    return bool(valid) and all(p.get("nmae") is not None for p in valid)


def _err_val(p, use_nmae):
    """Return NMAE when `use_nmae` is True, else MAE."""
    if not isinstance(p, dict):
        return None
    return p.get("nmae") if use_nmae else p.get("mae")


def _fmt_err_tex(
    val, is_nmae=False, bold_fail=False, mae_fmt=".5f", math_sci=False
):
    """Format an error value safely for LaTeX tables."""
    if val is None:
        return "--"
    v = float(val)
    if not math.isfinite(v) or abs(v) >= 1e9:
        return r"\textbf{div.}" if bold_fail else "div."
    if abs(v) >= 1e4:
        s = f"{v:.1e}".replace("e+0", "e").replace("e+", "e")
        return rf"\textbf{{{s}}}" if bold_fail else s
    fail = bold_fail and v > 0.05
    if math_sci:
        t = texsci(v)
        return rf"$\boldsymbol{{{t}}}$" if fail else f"${t}$"
    if is_nmae:
        if v < 0.01:
            s = f"{v:.4f}"
        elif v < 0.1:
            s = f"{v:.3f}"
        elif v < 10.0:
            s = f"{v:.2f}"
        else:
            s = f"{v:.1e}".replace("e+0", "e").replace("e+", "e")
    else:
        s = format(v, mae_fmt)
    return rf"\textbf{{{s}}}" if fail else s


def _fmt_err_md(val, is_nmae=False, fmt=None):
    """Format an error value safely for Markdown tables."""
    if val is None:
        return "n/a"
    v = float(val)
    if not math.isfinite(v) or abs(v) >= 1e9:
        return "div."
    if abs(v) >= 1e4:
        return f"{v:.1e}".replace("e+0", "e").replace("e+", "e")
    if fmt is not None:
        return format(v, fmt)
    if is_nmae:
        return (
            f"{v:.4f}" if v < 0.01 else (f"{v:.3f}" if v < 0.1 else f"{v:.2f}")
        )
    return f"{v:.4f}"


def _fmt_err_macro(val, is_nmae=False, mae_fmt=".4f", math_sci=False):
    r"""Format an error value safely for prose \res{...} macros."""
    if val is None:
        return None
    v = float(val)
    if not math.isfinite(v) or abs(v) >= 1e9:
        return "div."
    if abs(v) >= 1e4:
        return f"{v:.1e}".replace("e+0", "e").replace("e+", "e")
    if math_sci:
        return rf"\ensuremath{{{texsci(v)}}}"
    if is_nmae:
        if v < 0.01:
            return f"{v:.4f}"
        if v < 0.1:
            return f"{v:.3f}"
        if v < 10.0:
            return f"{v:.2f}"
        return f"{v:.1e}".replace("e+0", "e").replace("e+", "e")
    return format(v, mae_fmt)


def _fmt_ratio_x(num, den, int_small=False):
    r"""Format ratio `num / den` safely for \res{...}X macros."""
    if num is None or den is None:
        return None
    num, den = float(num), float(den)
    if not math.isfinite(den) or den <= 0.0:
        return None
    if not math.isfinite(num):
        return "div."
    r = num / den
    if not math.isfinite(r) or r >= 1e9:
        return "div."
    if r >= 1e4:
        return rf"\ensuremath{{{texsci(r)}}}"
    if int_small or r >= 100.0:
        return f"{r:.0f}"
    return f"{r:.1f}"


def md_fss_claims():
    """Return README + docs §2.1 summary comparing spline with SIGMA."""
    if "fss_vs_sigma" not in CLAIMS:
        return None, None
    cl, tx, mae_f, mae_s, *rest = CLAIMS["fss_vs_sigma"]
    use_nmae = bool(rest[0]) if rest else False
    err_lbl = "NMAE" if use_nmae else "MAE"
    f_s = _fmt_err_md(mae_f, is_nmae=use_nmae, fmt=None if use_nmae else ".2g")
    s_s = _fmt_err_md(mae_s, is_nmae=use_nmae, fmt=None if use_nmae else ".2g")
    parts = (
        f"{_pct(cl['Rounds'])} rounds, "
        f"{_pct(cl['Online'], 'less', 'more')} online traffic, "
        f"{_pct(cl['Key'], 'smaller', 'larger')} keys and "
        f"{tx:.1f}× less CPU time"
    )
    readme = (
        f"- **Accurate and cheap.** On a BERT-base block SplineX (`spline`) "
        f"needs {parts} than SIGMA, with lower block error ({err_lbl} "
        f"{f_s} vs. {s_s}) "
        f"([details](docs/benchmarks.md))."
    )
    sigma_pct = MACROS.get("SigmaGeluKeyMatchPct", "?")
    docs = (
        f"- **vs. SIGMA**: PriX's `sigma` mode reproduces SIGMA's "
        f"communication and key sizes within {sigma_pct}% (Tables 2/5 of their "
        f"paper). Against `sigma`, SplineX (`spline`) needs **{parts}** "
        f"(block {err_lbl} {f_s} vs. {s_s})."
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


def _ext128_cand_rank(path):
    """Rank ext128 result candidates by provenance, timestamp, and mtime."""
    try:
        with open(path) as f:
            text = f.read()
        d = json.loads(text)
    except Exception:  # noqa: BLE001
        return (False, "", os.path.getmtime(path))
    ts = ""
    if isinstance(d, dict):
        for blk in (d.get("_env"), d.get("_meta"), d.get("meta")):
            if isinstance(blk, dict):
                ts = str(blk.get("timestamp") or blk.get("timestamp_utc") or "")
                if ts:
                    break
        if not ts and isinstance(d.get("variants"), dict):
            for vm in d["variants"].values():
                if isinstance(vm, dict) and isinstance(vm.get("meta"), dict):
                    ts = str(vm["meta"].get("timestamp_utc") or "")
                    if ts:
                        break
        if not ts:
            for k, v in d.items():
                if (
                    not k.startswith("_")
                    and isinstance(v, dict)
                    and isinstance(v.get("_env"), dict)
                ):
                    ts = str(v["_env"].get("timestamp") or "")
                    if ts:
                        break
    has_prov = ('"cfg_hash"' in text) or ('"tree_clean"' in text)
    return (has_prov, ts, os.path.getmtime(path))


def _ext128_find(results_dir, prefix, prof, dev_tag):
    """Return newest matching ext128 JSON path for `(prefix, prof, dev_tag)`."""
    pat = os.path.join(results_dir, f"ext128_{prefix}_{prof}_{dev_tag}_*.json")
    matches = glob.glob(pat)
    if not matches:
        exact = os.path.join(
            results_dir, f"ext128_{prefix}_{prof}_{dev_tag}.json"
        )
        if os.path.isfile(exact):
            matches = [exact]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    return max(matches, key=_ext128_cand_rank)


def _ext128_find_plaintext(results_dir, dev_tag):
    """Return newest matching ext128 plaintext JSON path for `dev_tag`."""
    pat = os.path.join(results_dir, f"ext128_plaintext_{dev_tag}_*.json")
    matches = glob.glob(pat)
    if not matches:
        exact = os.path.join(results_dir, f"ext128_plaintext_{dev_tag}.json")
        if os.path.isfile(exact):
            matches = [exact]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    return max(matches, key=_ext128_cand_rank)


def _extract_ext128_row(entry):
    """Normalize a 12L BERT-base model dict from PriX or external runners."""
    if not isinstance(entry, dict):
        return None
    mods = entry.get("models") or {}
    m = (
        mods.get("bert_base_full")
        or mods.get("bert_base")
        or mods.get("bert_base_16")
    )
    if not isinstance(m, dict):
        return None
    sfx = "" if m.get("measured", True) else "_extrapolated"
    rounds = m.get("total_rounds" + sfx, m.get("rounds"))
    online_gb = m.get("total_online_gb_1p" + sfx)
    if online_gb is None and m.get("online_bytes_1p") is not None:
        online_gb = float(m["online_bytes_1p"]) / 1e9
    key_gb = m.get("total_key_gb_1p" + sfx)
    if key_gb is None:
        kb = m.get("key_bytes_1p_l128", m.get("key_bytes_1p"))
        key_gb = float(kb) / 1e9 if kb is not None else None
    time_s = m.get("total_time_s" + sfx, m.get("time_s"))
    time_off_s = m.get("total_time_offline_s" + sfx, m.get("time_offline_s"))
    return {
        "rounds": float(rounds) if rounds is not None else None,
        "online_gb_1p": float(online_gb) if online_gb is not None else None,
        "key_gb_1p": float(key_gb) if key_gb is not None else None,
        "time_s": float(time_s) if time_s is not None else None,
        "time_offline_s": (
            float(time_off_s) if time_off_s is not None else None
        ),
        "mae": m.get("mae"),
        "nmae": m.get("nmae"),
        "p99_abs_err": m.get("p99_abs_err"),
        "max_err": m.get("max_err"),
    }


def resolve(name):
    """Return newest/provenance-bearing `<stem>[_<cpu>].json` if present."""
    p = os.path.join(RES, name)
    stem = name[: -len(".json")]
    cands = [
        c
        for c in glob.glob(os.path.join(RES, stem + "_*.json"))
        if not os.path.basename(c)[len(stem) + 1 :].startswith(
            ("online", "gpu")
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


def _env_commit(d):
    e = env_of(d)
    g = e.get("git")
    if isinstance(g, dict) and g.get("commit"):
        return g["commit"]
    c = e.get("prix_commit") or e.get("git_commit")
    if c:
        return c
    for _, ve in variant_entries(d):
        if isinstance(ve, dict):
            vg = ve.get("git")
            if isinstance(vg, dict) and vg.get("commit"):
                return vg["commit"]
    return None


def _env_cpu(d):
    e = env_of(d)
    m = e.get("cpu") or e.get("cpu_model")
    if m:
        return m
    for _, ve in variant_entries(d):
        if isinstance(ve, dict):
            vm = ve.get("cpu") or ve.get("cpu_model")
            if vm:
                return vm
    return None


def _load_matching_online(d, name, same_cpu=True):
    """Load `name` only when its commit (and CPU if `same_cpu`) matches `d`."""
    d_on = load(name)
    if d is None or d_on is None:
        return None
    c, c_on = _env_commit(d), _env_commit(d_on)
    if c and c_on and c != c_on:
        print(f"skip stale {name}: commit {c_on} != {c}", file=sys.stderr)
        return None
    if same_cpu:
        m, m_on = _env_cpu(d), _env_cpu(d_on)
        if m and m_on and m != m_on:
            print(f"skip stale {name}: cpu {m_on!r} != {m!r}", file=sys.stderr)
            return None
    return d_on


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


def gpu_label(d, key="gpu"):
    """Short accelerator name of a results file (e.g. `L4`, `TPU v6e`)."""
    env = env_of(d)
    name = str(env.get(key) or "").strip()
    if not name and str(env.get("backend") or "").lower() == "tpu":
        meta_lbl = str(
            ((d or {}).get("_meta") or {}).get("label") or ""
        ).strip()
        name = str(env.get("device_kind") or meta_lbl or "TPU").strip()
    name = re.sub(r"^(NVIDIA\s+)?(Tesla\s+)?", "", name)
    name = re.sub(r"\bTPU\s+v(\d+)\s+lite\b", r"TPU v\1e", name, flags=re.I)
    return name or "GPU"


def geomean(xs):
    """Return geometric mean of positive numbers in `xs`."""
    xs = [x for x in xs if x and x > 0]
    return (
        math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")
    )


def sci(x):
    """Short scientific/decimal format used in the accuracy and FSS tables."""
    if x is None or not math.isfinite(float(x)):
        return "div."
    x = float(x)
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
    if x is None or not math.isfinite(float(x)):
        return r"\text{div.}"
    x = float(x)
    if x == 0:
        return "0"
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

    The last row's `\\` is supplied by system.tex (TeX's end-of-file token would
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


def crypten_tables(d, tag):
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
def fss_tables(d, d_online=None, net_runs=None):
    """Write tab:fss_primitives and tab:keysize tables + BERT macros."""
    if d is None:
        return None
    has_net = bool(net_runs and net_runs.get("lan") and net_runs.get("wan"))
    net_profiles = (
        tuple(p for p in ("local", "lan", "wan") if net_runs.get(p))
        if has_net
        else ()
    )
    net_entries = [
        (f"net:{p}:{k}", v.get("_env") or env_of(net_runs[p]))
        for p in net_profiles
        for k, v in net_runs[p].items()
        if not k.startswith("_") and isinstance(v, dict)
    ]
    if not guard(
        "tab:fss_primitives/keysize/fss_bert_base",
        variant_entries(d) + variant_entries(d_online, "online:") + net_entries,
    ):
        return None
    prov_row(
        "tab:fss_primitives, tab:keysize, docs §2.1 table",
        "benchmark_fss_modes.py" + (" + run_network.sh" if has_net else ""),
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

    prim_full = _prim_tex(cols)
    if prim_full:
        write(os.path.join(TABLES, "fss_primitives.tex"), prim_full)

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
            sub_nmae = _has_nmae(P)
            rds = [p["rounds"] for p in P]
            ob = [p["online_bytes_1p"] / 1e6 for p in P]
            kb = [p["key_bytes_1p_l128"] / 1e9 for p in P]
            tm = [p["time_s"] for p in P]
            errs = [_err_val(p, sub_nmae) for p in P]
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
                        "Time / NMAE" if sub_nmae else "Time / MAE",
                        [
                            f"${t:.2f}\\,\\text{{s}}$ / "
                            + _fmt_err_tex(
                                m, is_nmae=sub_nmae, math_sci=not sub_nmae
                            )
                            for t, m in zip(tm, errs, strict=True)
                        ],
                    ),
                ],
            )
        for mod, label in mod_specs:
            P = [d[k]["models"].get(mod) for k in ks]
            if not P or any(p is None for p in P):
                continue
            mod_nmae = _has_nmae(P)
            rds = [p["total_rounds"] for p in P]
            ob = [p["total_online_gb_1p"] for p in P]
            kb = [p["total_key_gb_1p_l128"] for p in P]
            tm = [p["total_time_s"] for p in P]
            errs = [_err_val(p, mod_nmae) for p in P]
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
            if all(m is not None for m in errs):
                if mod_nmae:
                    rows_.append(
                        (
                            "Block NMAE",
                            [
                                _fmt_err_tex(m, is_nmae=True, bold_fail=True)
                                for m in errs
                            ],
                        )
                    )
                else:
                    rows_.append(
                        (
                            "Block MAE",
                            bold_best(errs, [f"${v:.4f}$" for v in errs]),
                        )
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
    use_bb_nmae = _has_nmae([p for p in P_bb if p is not None])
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
            ev = _err_val(p, use_bb_nmae)
            if ev is not None:
                macro(
                    f"BertBase{K}MAE",
                    _fmt_err_macro(ev, is_nmae=use_bb_nmae, mae_fmt=".4f"),
                )
                macro(
                    f"BertBase{K}BlockMAE",
                    _fmt_err_macro(ev, is_nmae=use_bb_nmae, mae_fmt=".2g"),
                )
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
        base = dict(zip(keys, P_bb, strict=True)).get("spline")
        for k, p in zip(keys, P_bb, strict=True):
            if k != "spline" and base:
                rx = _fmt_ratio_x(
                    _err_val(p, use_bb_nmae), _err_val(base, use_bb_nmae)
                )
                if rx is not None:
                    K = k.replace("_", " ").title().replace(" ", "")
                    macro(f"BertBase{K}VsSplineMaeX", rx)
        if (
            d_online
            and "bert_base" in d_online.get("spline", {}).get("models", {})
            and "bert_base" in d_online.get("sigma", {}).get("models", {})
        ):
            ao = d_online["spline"]["models"]["bert_base"]["total_time_s"]
            bo = d_online["sigma"]["models"]["bert_base"]["total_time_s"]
            macro("SplineVsSigmaOnlineTimeX", f"{bo / ao:.1f}")
        if (
            d_online
            and "bert_base" in d_online.get("fusefss", {}).get("models", {})
            and "bert_base" in d_online.get("sigma", {}).get("models", {})
        ):
            ao = d_online["fusefss"]["models"]["bert_base"]["total_time_s"]
            bo = d_online["sigma"]["models"]["bert_base"]["total_time_s"]
            macro("FusefssVsSigmaOnlineTimeX", f"{bo / ao:.1f}")

    ks_full = _keysize_tex(cols)
    if ks_full:
        write(os.path.join(TABLES, "fss_keysize.tex"), ks_full)

    # derived macros (spline vs sigma, existing presets vs sigma, etc.)
    def _bb(*ks):
        return all("bert_base" in d.get(k, {}).get("models", {}) for k in ks)

    if _bb("spline", "sigma"):
        fss_m, sig_m = (
            d["spline"]["models"]["bert_base"],
            d["sigma"]["models"]["bert_base"],
        )
        macro(
            "SplineVsSigmaRoundsPct",
            f"{100 * (1 - fss_m['total_rounds'] / sig_m['total_rounds']):.0f}",
        )
        fss_on_ratio = fss_m["total_online_gb_1p"] / sig_m["total_online_gb_1p"]
        macro("SplineVsSigmaOnlinePct", f"{100 * (1 - fss_on_ratio):.0f}")
        fss_key_ratio = (
            fss_m["total_key_gb_1p_l128"] / sig_m["total_key_gb_1p_l128"]
        )
        macro("SplineVsSigmaKeyCmp", _key_cmp(fss_key_ratio))
        macro(
            "SplineVsSigmaTimeX",
            f"{sig_m['total_time_s'] / fss_m['total_time_s']:.1f}",
        )
        rx = _fmt_ratio_x(
            _err_val(sig_m, use_bb_nmae), _err_val(fss_m, use_bb_nmae)
        )
        if rx is not None:
            macro("SplineVsSigmaMaeX", rx)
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
    if _bb("grotto", "sigma"):
        grt_m, sig_m = (
            d["grotto"]["models"]["bert_base"],
            d["sigma"]["models"]["bert_base"],
        )
        macro(
            "GrottoVsSigmaRoundsPct",
            f"{100 * (1 - grt_m['total_rounds'] / sig_m['total_rounds']):.0f}",
        )
        grt_on_ratio = grt_m["total_online_gb_1p"] / sig_m["total_online_gb_1p"]
        macro("GrottoVsSigmaOnlinePct", f"{100 * (1 - grt_on_ratio):.0f}")
        grt_key_ratio = (
            grt_m["total_key_gb_1p_l128"] / sig_m["total_key_gb_1p_l128"]
        )
        macro("GrottoVsSigmaKeyPct", f"{100 * (1 - grt_key_ratio):.0f}")
        macro(
            "GrottoVsSigmaTimeX",
            f"{sig_m['total_time_s'] / grt_m['total_time_s']:.1f}",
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
    if _bb("step", "curl"):
        stp_m, crl_m = (
            d["step"]["models"]["bert_base"],
            d["curl"]["models"]["bert_base"],
        )
        rx = _fmt_ratio_x(
            _err_val(crl_m, use_bb_nmae),
            max(float(_err_val(stp_m, use_bb_nmae) or 0.0), 1e-30),
            int_small=True,
        )
        if rx is not None:
            macro("StepVsCurlMaeX", rx)
        macro(
            "StepVsCurlRoundsX",
            f"{stp_m['total_rounds'] / crl_m['total_rounds']:.2f}",
        )
        macro(
            "StepVsCurlTimeX",
            f"{stp_m['total_time_s'] / crl_m['total_time_s']:.2f}",
        )
    for m in (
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
    ):
        if _bb(m):
            macro(
                f"{m.capitalize()}BertRounds",
                f"{d[m]['models']['bert_base']['total_rounds']:,}",
            )
    if _bb("spline", "sigma"):
        a, b = (
            d["spline"]["models"]["bert_base"],
            d["sigma"]["models"]["bert_base"],
        )
        cl = {
            "Rounds": 100 * (1 - a["total_rounds"] / b["total_rounds"]),
            "Online": 100
            * (1 - a["total_online_gb_1p"] / b["total_online_gb_1p"]),
            "Key": 100
            * (1 - a["total_key_gb_1p_l128"] / b["total_key_gb_1p_l128"]),
        }
        CLAIMS["fss_vs_sigma"] = (
            cl,
            b["total_time_s"] / a["total_time_s"],
            _err_val(a, use_bb_nmae),
            _err_val(b, use_bb_nmae),
            use_bb_nmae,
        )
    if "gelu" in d.get("sigma", {}).get("primitives", {}):
        g = d["sigma"]["primitives"]["gelu"]["key_bytes_per_elem_l128"]
        macro("SigmaGeluKeyBytes", f"{g:,.0f}")
        # 1.43 KB: GeLU (CPU) key size in SIGMA's Table 2 (vs Grotto, PoPETs
        # 2024(4)), whose sizes the paper calls independent of the setup. It
        # matches PriX's 64-bit `sigma` (1,392 B), not `sigma_paper` (50-bit
        # f=12: 1,072 B), so `sigma` is the preset compared here.
        macro("SigmaGeluKeyMatchPct", f"{100 * abs(g / 1430 - 1):.0f}")
    bert_presets = [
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
    tex_rows = []
    prix_tex_rows = []
    gpu_on = load("fss_modes_gpu_online.json")
    if gpu_on is not None:
        if not guard("tab:fss_bert_base_gpu", variant_entries(gpu_on)):
            gpu_on = None
    tpu_on = load("fss_modes_tpu_online.json")
    if tpu_on is not None:
        if not guard("tab:fss_bert_base_tpu", variant_entries(tpu_on)):
            tpu_on = None
    off_src = (
        (net_runs.get("local") if net_runs else None)
        or d_online
        or (net_runs.get("lan") if net_runs else None)
    )
    off_times = {}
    lan_times = {}
    wan_times = {}
    gpu_on_times = {}
    tpu_on_times = {}

    rw_max = {}
    rw_d = load("real_weights_cpu.json")
    if rw_d:
        rw_entries = [
            (f"{m}:{v}", r.get("_env") or env_of(rw_d))
            for m, layers in rw_d.items()
            if not m.startswith("_") and isinstance(layers, dict)
            for e in layers.values()
            if isinstance(e, dict)
            for v, r in e.get("variants", {}).items()
        ]
        try:
            if rw_entries:
                _prov.assert_consistent(rw_entries, "tab:prix_bert_base/rw")
            for k, _ in bert_presets:
                vals = []
                for m, _ in RW_MODELS:
                    layers = rw_d.get(m)
                    if not isinstance(layers, dict):
                        continue
                    lay = (
                        "6"
                        if "6" in layers
                        else next(
                            iter(
                                sorted(
                                    (x for x in layers if x.isdigit()),
                                    key=int,
                                )
                            ),
                            None,
                        )
                    )
                    r = (
                        (layers.get(lay) or {}).get("variants", {}).get(k)
                        if lay is not None
                        else None
                    )
                    if isinstance(r, dict) and r.get("nmae") is not None:
                        vals.append(float(r["nmae"]))
                if vals:
                    rw_max[k] = max(vals)
        except _prov.ProvenanceError:
            rw_max = {}

    has_gpu = bool(
        gpu_on
        and any(
            k in gpu_on and "bert_base" in (gpu_on[k].get("models") or {})
            for k, _ in bert_presets
        )
    )
    has_tpu = bool(
        tpu_on
        and any(
            k in tpu_on and "bert_base" in (tpu_on[k].get("models") or {})
            for k, _ in bert_presets
        )
    )
    if has_gpu:
        prov_row(
            "tab:fss_bert_base (GPU)",
            "benchmark_fss_modes.py --device cuda --online-only",
            gpu_on,
            fallback_file="results/fss_modes_gpu_online.json",
        )
    if has_tpu:
        prov_row(
            "tab:fss_bert_base (TPU)",
            "benchmark_fss_modes.py --device tpu --online-only",
            tpu_on,
            fallback_file="results/fss_modes_tpu_online.json",
        )
    accel_cols = []
    if has_gpu:
        accel_cols.append(("gpu", f"\\textbf{{{gpu_label(gpu_on)} (s)}}"))
    if has_tpu:
        accel_cols.append(("tpu", f"\\textbf{{{gpu_label(tpu_on)} (s)}}"))

    for k, lab in bert_presets:
        if k not in d or "bert_base" not in d[k].get("models", {}):
            continue
        p = d[k]["models"]["bert_base"]
        rds = p["block_rounds"]
        on_mb = p["online_bytes_1p"] / 1e6
        key_gb = p["key_bytes_1p_l128"] / 1e9
        cpu_t = p["block_time_s"]
        err_v = _err_val(p, use_bb_nmae)
        err_cell = _fmt_err_tex(
            err_v, is_nmae=use_bb_nmae, bold_fail=use_bb_nmae, mae_fmt=".5f"
        )
        K = k.replace("_", " ").title().replace(" ", "")
        macro(f"CpuBertBase{K}BlockTimeS", f"{cpu_t:.2f}")
        off_m = (
            ((off_src.get(k) or {}).get("models") or {}).get("bert_base")
            if off_src
            else None
        )
        off_val = off_m.get("time_offline_s") if off_m else None
        if off_val is not None:
            off_s = f"{off_val:.2f}"
            off_times[k] = off_val
            macro(f"CpuBertBase{K}BlockOfflineTimeS", off_s)
        else:
            off_s = "--"
        accel_vals = {"gpu": "--", "tpu": "--"}
        if (
            gpu_on
            and k in gpu_on
            and "bert_base" in gpu_on[k].get("models", {})
        ):
            gpu_t = gpu_on[k]["models"]["bert_base"]["block_time_s"]
            accel_vals["gpu"] = f"{gpu_t:.3f}"
            gpu_on_times[k] = gpu_t
            macro(f"GpuBertBase{K}BlockOnlineTimeS", f"{gpu_t:.3f}")
        if (
            tpu_on
            and k in tpu_on
            and "bert_base" in tpu_on[k].get("models", {})
        ):
            tpu_t = tpu_on[k]["models"]["bert_base"]["block_time_s"]
            accel_vals["tpu"] = f"{tpu_t:.3f}"
            tpu_on_times[k] = tpu_t
            macro(f"TpuBertBase{K}BlockOnlineTimeS", f"{tpu_t:.3f}")
        if has_net:
            lan_m = (
                (net_runs["lan"].get(k) or {})
                .get("models", {})
                .get("bert_base")
            )
            wan_m = (
                (net_runs["wan"].get(k) or {})
                .get("models", {})
                .get("bert_base")
            )
            lan_v = lan_m.get("block_time_s") if lan_m else None
            wan_v = wan_m.get("block_time_s") if wan_m else None
            if lan_v is not None:
                lan_times[k] = lan_v
            if wan_v is not None:
                wan_times[k] = wan_v
            lan_s = f"{lan_v:.2f}" if lan_v is not None else "--"
            wan_s = f"{wan_v:.2f}" if wan_v is not None else "--"
            net_cols = f"{lan_s} & {wan_s} & "
        else:
            net_cols = ""
        accel_str = "".join(f"{accel_vals[tag]} & " for tag, _ in accel_cols)
        row_s = (
            f"{lab} & {key_gb:.2f} & {off_s} & {rds} & {on_mb:.1f} & "
            f"{net_cols}{accel_str}{err_cell} \\\\"
        )
        tex_rows.append(row_s)
        if k != "spline":
            prix_row = (
                f"{lab} & {key_gb:.2f} & {off_s} & {rds} & {on_mb:.1f} & "
                f"{net_cols}{accel_str}{err_cell}"
            )
            if rw_max:
                if k in rw_max:
                    rn = _fmt_err_macro(rw_max[k], is_nmae=True)
                    macro(f"RwMaxNmae{K}", rn)
                    rn_cell = _fmt_err_tex(
                        rw_max[k], is_nmae=True, bold_fail=True
                    )
                else:
                    rn_cell = "--"
                prix_row += f" & {rn_cell}"
            prix_row += " \\\\"
            prix_tex_rows.append(prix_row)
    if "spline" in off_times and "sigma" in off_times:
        macro(
            "SplineVsSigmaOfflineTimeX",
            f"{off_times['sigma'] / off_times['spline']:.1f}",
        )
    if "spline" in lan_times and "sigma" in lan_times:
        macro(
            "SplineVsSigmaLanTimeX",
            f"{lan_times['sigma'] / lan_times['spline']:.1f}",
        )
    if "spline" in wan_times and "sigma" in wan_times:
        macro(
            "SplineVsSigmaWanTimeX",
            f"{wan_times['sigma'] / wan_times['spline']:.1f}",
        )
    if "spline" in gpu_on_times and "sigma" in gpu_on_times:
        macro(
            "SplineVsSigmaGpuOnlineTimeX",
            f"{gpu_on_times['sigma'] / gpu_on_times['spline']:.1f}",
        )
    if "spline" in tpu_on_times and "sigma" in tpu_on_times:
        macro(
            "SplineVsSigmaTpuOnlineTimeX",
            f"{tpu_on_times['sigma'] / tpu_on_times['spline']:.1f}",
        )
    net_hdr = (
        r"\textbf{CPU LAN (s)} & \textbf{CPU WAN (s)} & " if has_net else ""
    )
    online_span = (4 if has_net else 2) + len(accel_cols)
    online_end = 3 + online_span
    fss_n_r = 2 + online_span + 1
    fss_colspec = "@{}l" + "r" * fss_n_r + "@{}"
    accel_hdr = "".join(f"{hdr} & " for _, hdr in accel_cols)
    fss_err_hdr = (
        r"\textbf{Block NMAE} \\" if use_bb_nmae else r"\textbf{Block MAE} \\"
    )
    fss_header = (
        r" & \multicolumn{2}{c}{\textbf{Offline}} & "
        f"\\multicolumn{{{online_span}}}{{c}}{{\\textbf{{Online}}}} & \\\\\n"
        f"\\cmidrule(lr){{2-3}} \\cmidrule(lr){{4-{online_end}}}\n"
        r"\textbf{Preset} & \textbf{Key (GB)} & \textbf{CPU (s)} & "
        r"\textbf{Rounds} & \textbf{Comm (MB)} & "
        f"{net_hdr}{accel_hdr}"
        f"{fss_err_hdr}\n"
        "\\midrule\n"
    )
    write(
        os.path.join(TABLES, "fss_bert_base.tex"),
        tabular(fss_colspec, fss_header + "\n".join(tex_rows) + "\n"),
    )
    if prix_tex_rows:
        n_r = 2 + online_span + (2 if rw_max else 1)
        prix_colspec = "@{}l" + "r" * n_r + "@{}"
        tail_top = "& & \\\\" if rw_max else "& \\\\"
        if rw_max:
            mae_hdr = (
                r"\textbf{BERT NMAE} & \textbf{5-Model NMAE} \\"
                if use_bb_nmae
                else r"\textbf{Synth.\ MAE} & \textbf{Real NMAE} \\"
            )
        else:
            mae_hdr = (
                r"\textbf{Block NMAE} \\"
                if use_bb_nmae
                else r"\textbf{Block MAE} \\"
            )
        prix_header = (
            r" & \multicolumn{2}{c}{\textbf{Offline}} & "
            f"\\multicolumn{{{online_span}}}{{c}}{{\\textbf{{Online}}}} "
            f"{tail_top}\n"
            f"\\cmidrule(lr){{2-3}} \\cmidrule(lr){{4-{online_end}}}\n"
            r"\textbf{Preset} & \textbf{Key (GB)} & \textbf{CPU (s)} & "
            r"\textbf{Rounds} & \textbf{Comm (MB)} & "
            f"{net_hdr}{accel_hdr}{mae_hdr}\n\\midrule\n"
        )
        write(
            os.path.join(TABLES, "prix_bert_base.tex"),
            tabular(
                prix_colspec, prix_header + "\n".join(prix_tex_rows) + "\n"
            ),
        )
    # docs/benchmarks.md block
    desc = {
        "spline": (
            "SplineX (single-DCF spline gates + Wave-indexed spline LUTs)"
        ),
        "wave": "2-round Wave (Grotto DPF + DCF)",
        "grotto": "Grotto one-DPF prefix-parity spline gates",
        "sigma": "SIGMA 0th-order Haar FSS LUTs + float_lut inv_sqrt",
        "fusefss": (
            "FuseFSS DMPF piecewise-polynomial gates (Ma et al., ICML 2026)"
        ),
        "step": (
            "PriX Step (bior one-hot LUTs + exact tails, Step comparisons "
            "and Step-ARS, any N)"
        ),
        "curl": "Curl wavelet LUTs (one-hot) + Step-ARS truncation",
        "shaft": "SHAFT Fourier activations + ODE Softmax",
        "poly": "PUMA / Nimbus-style piecewise polynomials",
        "crypten": "CrypTen Taylor / Newton-Raphson approximations",
    }
    cfgname = {
        "spline": "`spline`",
        "wave": "`wave`",
        "grotto": "`grotto`",
        "sigma": "`sigma`",
        "fusefss": "`fusefss`",
        "step": "`step`",
        "curl": "`curl`",
        "shaft": "`shaft`",
        "poly": "`poly`",
        "crypten": "`crypten`",
    }
    P = {k: d[k]["models"].get("bert_base") for k in keys}
    P = {k: p for k, p in P.items() if p}
    if not P:
        return None
    md_nmae = _has_nmae(list(P.values()))
    err_key = "nmae" if md_nmae else "mae"
    best = {
        m: min(
            (
                p[m]
                for p in P.values()
                if p.get(m) is not None and math.isfinite(float(p[m]))
            ),
            default=None,
        )
        for m in (
            "total_rounds",
            "total_online_gb_1p",
            "total_key_gb_1p_l128",
            "total_time_s",
            err_key,
        )
    }

    def c(k, m, fmt):
        v = P[k][m]
        if m == err_key:
            t = _fmt_err_md(v, is_nmae=md_nmae)
        else:
            t = fmt.format(v)
        return f"**{t}**" if best[m] is not None and v == best[m] else t

    md = [
        "| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | "
        f"CPU time | {'Block NMAE' if md_nmae else 'Block MAE'} |",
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
                f"{c(k, err_key, '{:.4f}')} |"
            )
    return "\n".join(md)


def fss_ablation_table(d):
    """Write tab:fss_ablation LaTeX table and equal-accuracy / ARS macros."""
    if not d:
        return
    entries = variant_entries(d)
    if entries and not guard("tab:ablation", entries):
        return
    keys = [
        ("spline", r"SplineX (\texttt{spline})"),
        (
            "spline_narrow",
            r"activation gates to $|x| < 2^7$ only (\texttt{spline\_narrow})",
        ),
        (
            "spline_deg2",
            r"degree-2 activation and exp gates (\texttt{spline\_deg2})",
        ),
        (
            "spline_grotto",
            r"Grotto DPF selection instead of the vector DCF "
            r"(\texttt{spline\_grotto})",
        ),
        ("wave", r'Wave (\texttt{mode="wave"})'),
        (
            "wave_prob",
            r"\texttt{wave} with $\mathsf{TruncPr}$ (\texttt{wave\_prob})",
        ),
        ("fusefss", r'FuseFSS (\texttt{mode="fusefss"})'),
        (
            "fusefss_matched",
            r"\texttt{fusefss} on \texttt{spline}'s functions "
            r"(\texttt{fusefss\_matched})",
        ),
        (
            "fusefss_prob",
            r"\texttt{fusefss} with $\mathsf{TruncPr}$ "
            r"(\texttt{fusefss\_prob})",
        ),
        ("grotto", r'Grotto (\texttt{mode="grotto"})'),
        (
            "grotto_prob",
            r"\texttt{grotto} with $\mathsf{TruncPr}$ "
            r"(\texttt{grotto\_prob})",
        ),
        (
            "spline_prob",
            r"$\mathsf{TruncPr}$ instead of $\Pi^{\text{ARS}}$ "
            r"(\texttt{spline\_prob})",
        ),
        ("table", r"FSS LUTs instead of spline gates (\texttt{table})"),
        (
            "table_bior",
            r"-- Chebyshev fit $\to$ \texttt{bior(5,3)} wavelets "
            r"(\texttt{table\_bior})",
        ),
        ("table_lutonly", r"-- tail gating (\texttt{table\_lutonly})"),
        ("table_haar", r"-- 1st-order tables (\texttt{table\_haar})"),
        ("table_norange", r"-- range extension (\texttt{table\_norange})"),
        ("sigma", r'SIGMA (\texttt{mode="sigma"})'),
        ("sigma_mid", r"SIGMA, midpoint tables (\texttt{sigma\_mid})"),
        (
            "sigma_prob",
            r"SIGMA, $\mathsf{TruncPr}$ (\texttt{sigma\_prob})",
        ),
        ("sigma_big", r"SIGMA, $8\times$ tables (\texttt{sigma\_big})"),
        ("sigma_paper", r"SIGMA paper settings ($f{=}12$, 50b)"),
        ("step", r'PriX Step (\texttt{mode="step"})'),
        (
            "step_2r",
            r"\texttt{step} with ring-monomial $\Pi_{\mathsf{Cmp}}$ "
            r"(\texttt{step\_2r})",
        ),
        (
            "step_3r",
            r"\texttt{step} with 3-round $\Pi^{(3)}_{\mathsf{Cmp}}$ "
            r"(\texttt{step\_3r})",
        ),
        (
            "step_prob",
            r"\texttt{step} with $\mathsf{TruncPr}$ (\texttt{step\_prob})",
        ),
        (
            "curl_gmw",
            r"\texttt{curl\_prob} with 8-round GMW (\texttt{curl\_gmw})",
        ),
        (
            "curl_prob",
            r"\texttt{curl} with $\mathsf{TruncPr}$ (\texttt{curl\_prob})",
        ),
        (
            "curl",
            r'Curl (\texttt{mode="curl"}, 2-round '
            r"$\Pi_{\mathsf{Cmp}}$, $\Pi_{\mathsf{Trunc}}$)",
        ),
        (
            "curl_3r",
            r"\texttt{curl} with 3-round $\Pi^{(3)}_{\mathsf{Cmp}}$ "
            r"(\texttt{curl\_3r})",
        ),
        ("poly", r'Polynomials (\texttt{mode="poly"})'),
        (
            "poly_prob",
            r"\texttt{poly} with $\mathsf{TruncPr}$ (\texttt{poly\_prob})",
        ),
        ("shaft", r'SHAFT (\texttt{mode="shaft"})'),
        (
            "shaft_prob",
            r"\texttt{shaft} with $\mathsf{TruncPr}$ (\texttt{shaft\_prob})",
        ),
        ("crypten", r'CrypTen (\texttt{mode="crypten"})'),
        (
            "crypten_prob",
            r"\texttt{crypten} with $\mathsf{TruncPr}$ "
            r"(\texttt{crypten\_prob})",
        ),
        ("puma", r"PUMA ($f{=}18$, poly + SPU)"),
    ]

    def _blk_rds(m):
        return m.get("block_rounds", m.get("rounds", m.get("total_rounds")))

    def _blk_time(m):
        return m.get("block_time_s", m.get("time_s"))

    label_map = dict(keys)
    ab_items = [
        (d.get(k) or {}).get("models", {}).get("bert_base")
        for k, _ in keys
        if k in d and isinstance(d.get(k), dict)
    ]
    use_ab_nmae = _has_nmae([m for m in ab_items if m])

    def _fmt_ab_row(k):
        m1 = d[k].get("models", {}).get("bert_base", {})
        m12 = d[k].get("models", {}).get("bert_base_full", {})
        r_val = _blk_rds(m1)
        rds = str(r_val) if r_val is not None else "--"
        on_mb = (
            f"{m1['online_bytes_1p'] / 1e6:.1f}"
            if "online_bytes_1p" in m1
            else "--"
        )
        key_gb = (
            f"{m1['key_bytes_1p_l128'] / 1e9:.2f}"
            if "key_bytes_1p_l128" in m1
            else "--"
        )
        t_val = _blk_time(m1)
        t_str = f"{t_val:.2f}" if t_val is not None else "--"
        e1 = _err_val(m1, use_ab_nmae)
        e12 = _err_val(m12, use_ab_nmae)
        if use_ab_nmae:
            mae1 = _fmt_err_tex(e1, is_nmae=True, bold_fail=True)
            mae12 = _fmt_err_tex(e12, is_nmae=True, bold_fail=True)
        else:
            mae1 = f"${texsci(e1)}$" if e1 is not None else "--"
            mae12 = f"${texsci(e12)}$" if e12 is not None else "--"
        return (
            f"{label_map[k]} & {rds} & {on_mb} & {key_gb} & {t_str} & "
            f"{mae1} & {mae12} \\\\"
        )

    def _render_grouped(groups):
        out = []
        for g_title, g_keys in groups:
            g_rows = [
                _fmt_ab_row(k)
                for k in g_keys
                if k in d and isinstance(d[k], dict)
            ]
            if not g_rows:
                continue
            if out:
                out.append(r"\midrule")
            if g_title:
                out.append(
                    rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{g_title}}}}} \\"
                )
            out.extend(g_rows)
        return out

    main_groups = [
        (
            r"Spline gates \& functionality",
            [
                "spline",
                "spline_narrow",
                "spline_deg2",
                "spline_grotto",
                "fusefss_matched",
                "spline_prob",
            ],
        ),
        (
            r"Table interpolation \& domain",
            [
                "table",
                "table_bior",
                "table_haar",
                "table_lutonly",
                "table_norange",
            ],
        ),
        (
            r"SIGMA \& non-FSS comparison axes",
            [
                "sigma",
                "sigma_mid",
                "sigma_big",
                "step",
                "step_3r",
                "curl_gmw",
                "curl_prob",
                "curl",
                "curl_3r",
            ],
        ),
    ]
    full_groups = [
        (
            r"Spline \& 2PC FSS gates",
            [
                "spline",
                "spline_narrow",
                "spline_deg2",
                "spline_grotto",
                "wave",
                "fusefss",
                "fusefss_matched",
                "grotto",
            ],
        ),
        (
            r"Cutoff-revealing $\mathsf{TruncPr}$ vs.\ $\Pi^{\text{ARS}}$",
            [
                "spline_prob",
                "wave_prob",
                "fusefss_prob",
                "grotto_prob",
                "sigma_prob",
            ],
        ),
        (
            r"Table interpolation \& domain",
            [
                "table",
                "table_bior",
                "table_haar",
                "table_lutonly",
                "table_norange",
            ],
        ),
        (
            r"SIGMA accuracy \& ring controls",
            ["sigma", "sigma_mid", "sigma_big", "sigma_paper"],
        ),
        (
            r"Non-FSS comparisons \& cutoff-revealing $\mathsf{TruncPr}$ "
            r"vs.\ $\Pi_{\mathsf{Trunc}}$",
            [
                "step",
                "step_2r",
                "step_3r",
                "step_prob",
                "curl_gmw",
                "curl_prob",
                "curl",
                "curl_3r",
                "poly",
                "poly_prob",
                "shaft",
                "shaft_prob",
                "crypten",
                "crypten_prob",
                "puma",
            ],
        ),
    ]
    lines = _render_grouped(main_groups)
    full_lines = _render_grouped(full_groups)
    if not lines and not full_lines:
        return
    if not lines:
        lines = full_lines
    if entries:
        prov_row(
            "tab:ablation",
            "benchmarks/benchmark_fss_modes.py (run_studies.sh ablation)",
            d,
            fallback_file="results/fss_ablation_cpu.json",
            entries=entries,
        )

    def _bb_m(k):
        return (d.get(k) or {}).get("models", {}).get("bert_base")

    sb = _bb_m("sigma_big")
    if sb:
        if _blk_rds(sb) is not None:
            macro("SigmaBigBlockRounds", f"{int(_blk_rds(sb))}")
        if "online_bytes_1p" in sb:
            macro("SigmaBigBlockOnlineMB", f"{sb['online_bytes_1p'] / 1e6:.1f}")
        if "key_bytes_1p_l128" in sb:
            macro("SigmaBigBlockKeyGB", f"{sb['key_bytes_1p_l128'] / 1e9:.2f}")
        if _blk_time(sb) is not None:
            macro("SigmaBigBlockTimeS", f"{_blk_time(sb):.2f}")
        if _err_val(sb, use_ab_nmae) is not None:
            macro(
                "SigmaBigBlockMAE",
                _fmt_err_macro(
                    _err_val(sb, use_ab_nmae),
                    is_nmae=use_ab_nmae,
                    math_sci=not use_ab_nmae,
                ),
            )
    sb_full = (d.get("sigma_big") or {}).get("models", {}).get("bert_base_full")
    if sb_full and _err_val(sb_full, use_ab_nmae) is not None:
        macro(
            "SigmaBigFullMAE",
            _fmt_err_macro(
                _err_val(sb_full, use_ab_nmae),
                is_nmae=use_ab_nmae,
                math_sci=not use_ab_nmae,
            ),
        )

    sp = _bb_m("spline")
    if sp and sb:
        sp_r, sb_r = _blk_rds(sp), _blk_rds(sb)
        if sp_r and sb_r:
            macro("SplineVsSigmaBigRoundsPct", f"{100 * (1 - sp_r / sb_r):.0f}")
        if sp.get("online_bytes_1p") and sb.get("online_bytes_1p"):
            on_r = sp["online_bytes_1p"] / sb["online_bytes_1p"]
            macro("SplineVsSigmaBigOnlinePct", f"{100 * (1 - on_r):.0f}")
        if sp.get("key_bytes_1p_l128") and sb.get("key_bytes_1p_l128"):
            k_ratio = sp["key_bytes_1p_l128"] / sb.get("key_bytes_1p_l128")
            macro("SplineVsSigmaBigKeyPct", f"{100 * (1 - k_ratio):.0f}")
            macro("SplineVsSigmaBigKeyCmp", _key_cmp(k_ratio))
            macro(
                "SigmaBigOverSplineKeyX",
                f"{sb['key_bytes_1p_l128'] / sp['key_bytes_1p_l128']:.1f}",
            )
        sp_t, sb_t = _blk_time(sp), _blk_time(sb)
        if sp_t and sb_t:
            macro("SplineVsSigmaBigTimeX", f"{sb_t / sp_t:.1f}")
        rx = _fmt_ratio_x(_err_val(sb, use_ab_nmae), _err_val(sp, use_ab_nmae))
        if rx is not None:
            macro("SplineVsSigmaBigMaeX", rx)

    se = _bb_m("spline_prob")
    sg = _bb_m("sigma")
    se_sig = _bb_m("sigma_prob")
    if se:
        if _blk_rds(se) is not None:
            macro("SplineProbBlockRounds", f"{int(_blk_rds(se))}")
        if "key_bytes_1p_l128" in se:
            macro(
                "SplineProbBlockKeyGB", f"{se['key_bytes_1p_l128'] / 1e9:.2f}"
            )
        if _blk_time(se) is not None:
            macro("SplineProbBlockTimeS", f"{_blk_time(se):.2f}")
    if se and sg:
        se_r, sg_r = _blk_rds(se), _blk_rds(sg)
        if se_r and sg_r:
            macro(
                "SplineProbVsSigmaRoundsPct", f"{100 * (1 - se_r / sg_r):.0f}"
            )
        if se.get("online_bytes_1p") and sg.get("online_bytes_1p"):
            on_r = se["online_bytes_1p"] / sg["online_bytes_1p"]
            macro("SplineProbVsSigmaOnlinePct", f"{100 * (1 - on_r):.0f}")
        if se.get("key_bytes_1p_l128") and sg.get("key_bytes_1p_l128"):
            k_r = se["key_bytes_1p_l128"] / sg["key_bytes_1p_l128"]
            macro("SplineProbVsSigmaKeyCmp", _key_cmp(k_r))
        se_t, sg_t = _blk_time(se), _blk_time(sg)
        if se_t and sg_t:
            macro("SplineProbVsSigmaTimeX", f"{sg_t / se_t:.1f}")
    if se and se_sig:
        if se.get("key_bytes_1p_l128") and se_sig.get("key_bytes_1p_l128"):
            k_r = se["key_bytes_1p_l128"] / se_sig["key_bytes_1p_l128"]
            macro("SplineProbVsSigmaProbKeyPct", f"{100 * (1 - k_r):.0f}")

    cg = _bb_m("curl_gmw")
    cp = _bb_m("curl_prob")
    st_ab = _bb_m("step")
    if cg:
        if _blk_rds(cg) is not None:
            macro("AblCurlGmwRounds", f"{int(_blk_rds(cg))}")
        if cg.get("online_bytes_1p") is not None:
            macro("AblCurlGmwOnlineMB", f"{cg['online_bytes_1p'] / 1e6:.1f}")
        if _err_val(cg, use_ab_nmae) is not None:
            macro(
                "AblCurlGmwMAE",
                _fmt_err_macro(
                    _err_val(cg, use_ab_nmae),
                    is_nmae=use_ab_nmae,
                    mae_fmt=".5f",
                ),
            )
        if st_ab and st_ab.get("online_bytes_1p"):
            macro(
                "AblCurlGmwVsStepOnlineX",
                f"{cg['online_bytes_1p'] / st_ab['online_bytes_1p']:.2f}",
            )
    if cp:
        if _err_val(cp, use_ab_nmae) is not None:
            macro(
                "AblCurlProbMAE",
                _fmt_err_macro(
                    _err_val(cp, use_ab_nmae),
                    is_nmae=use_ab_nmae,
                    mae_fmt=".5f",
                ),
            )
        if st_ab:
            rx = _fmt_ratio_x(
                _err_val(cp, use_ab_nmae),
                _err_val(st_ab, use_ab_nmae),
                int_small=True,
            )
            if rx is not None:
                macro("AblCurlProbVsStepMaeX", rx)

    err_cols_hdr = (
        r"\textbf{1L NMAE} & \textbf{12L NMAE} \\"
        if use_ab_nmae
        else r"\textbf{1L MAE} & \textbf{12L MAE} \\"
    )
    header = (
        r"\textbf{Configuration} & \textbf{Blk Rds} & \textbf{Online MB} & "
        r"\textbf{Key GB} & \textbf{Time (s)} & "
        f"{err_cols_hdr}"
        "\n\\midrule\n"
    )
    write(
        os.path.join(TABLES, "fss_ablation.tex"),
        tabular("lrrrrrr", header + "\n".join(lines) + "\n"),
    )
    if full_lines:
        write(
            os.path.join(TABLES, "fss_ablation_full.tex"),
            tabular("lrrrrrr", header + "\n".join(full_lines) + "\n"),
        )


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
    """Build docs/dealer.md table and paper/tables/prix_dealer.tex."""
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
    prix_tex_rows = []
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
        if mode_label != "spline":
            prix_tex_rows.append(row_s)
    dealer_hdr = (
        "\\textbf{Preset} & \\textbf{Block} & \\textbf{Dealer Gen. (s)} & "
        "\\textbf{Shipped (MB)} & \\textbf{Setup (MB)} & "
        "\\textbf{Receive (s)} & \\textbf{Online (s)} & "
        "\\textbf{Rounds} \\\\\n\\midrule\n"
    )
    if prix_tex_rows:
        write(
            os.path.join(TABLES, "prix_dealer.tex"),
            tabular("llrrrrrr", dealer_hdr + "\n".join(prix_tex_rows)),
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
        sub_nmae = _has_nmae(P)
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
            + _fmt_err_md(
                _err_val(p, sub_nmae),
                is_nmae=sub_nmae,
                fmt=None if sub_nmae else ".1e",
            )
            for p in P
        ]
        out.append(
            f"| | key 1P (λ=128) / time / {'NMAE' if sub_nmae else 'MAE'} | "
            + " | ".join(key_cells)
            + " |"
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
        mod_nmae = _has_nmae(P)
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
            + _fmt_err_md(_err_val(p, mod_nmae), is_nmae=mod_nmae)
            for p in P
        ]
        out.append(
            "| | key 1P (λ=128) / time / "
            f"{'block NMAE' if mod_nmae else 'block MAE'} | "
            + " | ".join(mod_cells)
            + " |"
        )
    return "\n".join(out)


def md_fss_gpu(gpu, cpu, gpu_online=None, cpu_online=None):
    """Build markdown CPU vs GPU block time table per FSS variant."""
    src_gpu = gpu if gpu is not None else gpu_online
    if src_gpu is None:
        return None
    keys = [c for c in FSS_COLS if c[0] in src_gpu and c[0] in (cpu or {})]
    env = env_of(src_gpu)
    gpu_name = env.get("gpu") or "GPU"
    cpu_name = env_of(cpu).get("cpu") or "CPU"
    out = [
        f"GPU session: `{gpu_name}`, JAX `{env.get('jax')}`, "
        f"commit `{_env_commit(src_gpu) or env.get('git_commit')}`, "
        f"{env.get('repeats')} repeats, "
        f"both parties on one GPU. CPU column: the session of "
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
            f"| **{label}** | time, CPU ({cpu_name}) | "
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
        gpu_err_items = [src_gpu[c[0]]["models"][mod] for c in keys]
        gpu_nmae = _has_nmae(gpu_err_items)
        out.append(
            f"| | block {'NMAE' if gpu_nmae else 'MAE'} (GPU) | "
            + " | ".join(
                _fmt_err_md(_err_val(item, gpu_nmae), is_nmae=gpu_nmae)
                for item in gpu_err_items
            )
            + " |"
        )
        if mod == "bert_base":
            for c in keys:
                K = c[0].replace("_", " ").title().replace(" ", "")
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


RING_MODES = [
    ("spline", "SplineX"),
    ("fusefss", "FuseFSS"),
    ("wave", "Wave"),
    ("grotto", "Grotto"),
    ("sigma", "SIGMA"),
    ("step", "PriX Step"),
    ("curl", "Curl"),
    ("shaft", "SHAFT"),
    ("poly", "Piecewise poly"),
    ("crypten", "CrypTen approx."),
]


def ring_sweep_tables(d):
    """Write ring_sweep.tex and return docs §2.5 markdown table."""
    if not d:
        return None
    env = env_of(d)
    entries = [
        (f"{m}:f{f}", (d.get(m, {}).get(str(f)) or {}).get("_env") or env)
        for m, _ in RING_MODES
        if m in d
        for f in d[m]
        if not str(f).startswith("_") and isinstance(d[m][f], dict)
    ] or [("ring_sweep", env)]
    if not guard("tab:ring_sweep", entries):
        return None
    prov_row(
        "docs §2.5, tab:ring_sweep",
        "ring_sweep.py",
        d,
        fallback_file="results/ring_sweep.json",
        entries=entries,
    )
    precs = sorted(
        {int(f) for m, _ in RING_MODES if m in d for f in d[m]}, reverse=True
    )

    def cell(m, f):
        r = d.get(m, {}).get(str(f), {}).get("bert_base_block")
        if r is None:
            return None, None, False
        pr = r.get("probe", {})
        viol = sum(s.get("viol_k32", 0) for s in pr.values())
        efail = pr.get("trunc_local", {}).get("expected_fail_k32", 0.0)
        ok32 = viol == 0 and efail < 1.0
        mae = r.get("mae")
        return (
            mae,
            (
                max(
                    s["max_abs_log2"]
                    for s in pr.values()
                    if s.get("max_abs_log2") is not None
                )
                if pr
                else None
            ),
            ok32,
        )

    md = [
        "| Mode | " + " | ".join(f"$f={f}$" for f in precs) + " |",
        "|---|" + "---:|" * len(precs),
    ]
    tex = []
    for m, label in RING_MODES:
        if m not in d:
            continue
        mc, tc = [], []
        for f in precs:
            mae, mx, ok = cell(m, f)
            if mae is None:
                mc.append("n/a")
                tc.append("--")  # noqa: E702
                continue
            v = f"{mae:.2g}" if mae < 1e3 else "diverges"
            mc.append(f"{v} {'✓' if ok else '✗'}")
            tc.append(f"{v}" + ("" if ok else r"$^{\times}$"))
            macro(_dw(f"Ring{m.title().replace('_', '')}F{f}Mae"), v)
            macro(
                _dw(f"Ring{m.title().replace('_', '')}F{f}Ok"),
                "yes" if ok else "no",
            )
            if mx is not None:
                macro(
                    _dw(f"Ring{m.title().replace('_', '')}F{f}MaxLog"),
                    f"{mx:.1f}",
                )
        md.append(f"| {label} | " + " | ".join(mc) + " |")
        tex.append(f"{label} & " + " & ".join(tc) + r" \\")
    write(
        os.path.join(TABLES, "ring_sweep.tex"),
        tabular(
            "l" + "r" * len(precs),
            "Mode & "
            + " & ".join(f"$f={f}$" for f in precs)
            + " \\\\\n\\midrule\n"
            + "\n".join(tex)
            + "\n",
        ),
    )
    return "\n".join(md)


NET_VARIANTS = [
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
NET_PROFILES = [("local", "Local"), ("lan", "LAN"), ("wan", "WAN")]


def net_tables():
    """Emit Net* macros and return docs §2.6 markdown table."""
    _accel_net_provenance_and_macros()
    runs = {p: load(f"fss_net_{p}_cpu.json") for p, _ in NET_PROFILES}
    if not all(runs.values()):
        return None
    if not guard(
        "tab:net",
        [e for p, _ in NET_PROFILES for e in variant_entries(runs[p])],
    ):
        return None
    prov_row(
        "docs §2.6, tab:net",
        "run_network.sh (benchmark_fss_modes.py)",
        runs["wan"],
    )
    net_items = [
        runs["local"][v]["models"]["bert_base"]
        for v, _ in NET_VARIANTS
        if all(v in runs[p] for p, _ in NET_PROFILES)
    ]
    use_net_nmae = _has_nmae(net_items)
    md = [
        "| Variant | Rounds | Online MB | Key GB | Local s | LAN s | WAN s | "
        f"{'Block NMAE' if use_net_nmae else 'Block MAE'} |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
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
        ev = _err_val(m, use_net_nmae)
        err_s = _fmt_err_md(
            ev, is_nmae=use_net_nmae, fmt=None if use_net_nmae else ".2g"
        )
        row = (
            [
                str(m["block_rounds"]),
                f"{m['online_bytes_1p'] / 1e6:.0f}",
                f"{m['key_bytes_1p_l128'] / 1e9:.2f}",
            ]
            + [f"{t:.2f}" for t in ts]
            + [err_s]
        )
        md.append(f"| {label} | " + " | ".join(row) + " |")
    if "spline" in times and "shaft" in times:
        macro(
            "NetWanShaftOverSpline",
            f"{times['shaft'][2] / times['spline'][2]:.1f}",
        )
    if "spline" in times and "curl" in times:
        macro(
            "NetWanCurlOverSpline",
            f"{times['curl'][2] / times['spline'][2]:.1f}",
        )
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
    return "\n".join(md)


def _accel_net_provenance_and_macros():
    """Validate GPU/TPU/Metal network files and emit `Net{Gpu,Tpu,Metal}*`."""
    for dev_tag, prefix in (("gpu", "Gpu"), ("tpu", "Tpu"), ("metal", "Metal")):
        runs = {p: load(f"fss_net_{p}_{dev_tag}.json") for p, _ in NET_PROFILES}
        if not (runs.get("lan") and runs.get("wan")):
            continue
        present = [(p, runs[p]) for p, _ in NET_PROFILES if runs.get(p)]
        entries = [e for _, d in present for e in variant_entries(d)]
        tbl = f"fig:tradeoff ({dev_tag.upper()})"
        if not guard(tbl, entries):
            continue
        prov_row(
            tbl,
            f"run_network.sh (DEVICE={dev_tag})",
            runs["wan"],
            fallback_file=f"results/fss_net_wan_{dev_tag}.json",
            entries=entries,
        )
        lan_t, wan_t = {}, {}
        for v, label in NET_VARIANTS:
            tag = (
                label.replace(" ", "")
                .replace("+", "")
                .replace("(", "")
                .replace(")", "")
                .replace(".", "")
            )
            for suffix, key_v in (("", v), ("Prob", f"{v}_prob")):
                for p, doc in present:
                    m = (
                        (doc.get(key_v) or {})
                        .get("models", {})
                        .get("bert_base")
                    )
                    if isinstance(m, dict) and m.get("block_time_s"):
                        t = float(m["block_time_s"])
                        macro(
                            f"Net{prefix}{tag}{suffix}{p.title()}S", f"{t:.2f}"
                        )
                        if not suffix and p == "lan":
                            lan_t[v] = t
                        elif not suffix and p == "wan":
                            wan_t[v] = t
        if "spline" in lan_t and "sigma" in lan_t:
            macro(
                f"Net{prefix}SplineVsSigmaLanTimeX",
                f"{lan_t['sigma'] / lan_t['spline']:.1f}",
            )
        if "spline" in wan_t and "sigma" in wan_t:
            macro(
                f"Net{prefix}SplineVsSigmaWanTimeX",
                f"{wan_t['sigma'] / wan_t['spline']:.1f}",
            )


MODERN_ROWS = [
    ("gemma3_270m", "Gemma 3 270M"),
    ("gemma2_2b", "Gemma 2 2B"),
    ("qwen3_06b", "Qwen3 0.6B"),
    ("smollm2_135m", "SmolLM2 135M"),
    ("vit_b16", "ViT-B/16"),
    ("smollm2_135m_full", "SmolLM2 135M, 30 layers"),
]
MODERN_COLS = [
    ("spline", "SplineX"),
    ("fusefss", "FuseFSS"),
    ("wave", "Wave"),
    ("grotto", "Grotto"),
    ("sigma", "SIGMA"),
    ("step", "PriX Step"),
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
    use_mod_nmae = _has_nmae(
        [
            d[k]["models"].get(m)
            for m, _ in MODERN_ROWS
            for k, _ in cols
            if d[k]["models"].get(m) is not None
        ]
    )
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
            t, e = r["block_time_s"], _err_val(r, use_mod_nmae)
            cells_md.append(
                f"{t:.2f} / "
                + _fmt_err_md(
                    e,
                    is_nmae=use_mod_nmae,
                    fmt=None if use_mod_nmae else ".2g",
                )
            )
            et = _fmt_err_tex(
                e, is_nmae=use_mod_nmae, bold_fail=True, mae_fmt=".2g"
            )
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
            em = _fmt_err_macro(e, is_nmae=use_mod_nmae, mae_fmt=".2g")
            if em is not None:
                macro(f"Modern{tag}{ktag}Mae", em)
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


def real_weight_tables():
    """Write real_weights.tex and return docs §2.8 markdown table."""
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
    tex = []
    for m, lab in rows:
        e = d[m][lay[m]]
        cm, ct = [], []
        for v, _ in cols:
            r = e["variants"].get(v)
            if r is None or "mae" not in r:
                cm.append("n/a" if r is None else "error")
                ct.append("--")  # noqa: E702
                continue
            bad = r["nmae"] > 0.05
            val = f"{r['mae']:.2g}" if r["mae"] < 1e4 else f"{r['mae']:.0e}"
            cell_t = f"\\textbf{{{val}}}" if bad else val
            cm.append(f"**{val}**" if bad else val)
            ct.append(cell_t)
            ltag = (
                lab.replace(" ", "")
                .replace(".", "p")
                .replace("/", "")
                .replace("-", "")
            )
            vtag = v.title().replace("_", "")
            macro(_dw(f"Rw{ltag}{vtag}Mae"), val)
            macro(_dw(f"Rw{ltag}{vtag}Nmae"), f"{r['nmae']:.1g}")
        md.append(f"| {lab} | {e['x_max_abs']:.0f} | " + " | ".join(cm) + " |")
        tex.append(f"{lab} & {e['x_max_abs']:.0f} & " + " & ".join(ct) + r" \\")
    write(
        os.path.join(TABLES, "real_weights.tex"),
        tabular(
            "lr" + "r" * len(cols),
            "Model & $\\max|x|$ & "
            + " & ".join(lab for _, lab in cols)
            + " \\\\\n\\midrule\n"
            + "\n".join(tex)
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
    ("spline", "SplineX"),
    ("fusefss", "FuseFSS"),
    ("wave", "Wave"),
    ("grotto", "Grotto"),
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
    """Return {prg: results} from fss_prg_<key>[_<cpu>].json."""
    runs = {k: load(f"fss_prg_{k}.json") for k, _ in PRG_CONFIGS}
    return {k: v for k, v in runs.items() if v}


def _iqr_cell(p):
    t = p["block_time_s"]
    q = p.get("time_s_iqr")
    return f"{t:.2f}" + (f" [{q:.2f}]" if q is not None else "")


def prg_table():
    """Write paper/tables/prg.tex and return docs PRG comparison table.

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
        "tab:prg",
        "benchmark_fss_modes.py --fss-prg (run_studies.sh prg)",
        runs["aes128"],
    )
    cfgs = [(k, lab) for k, lab in PRG_CONFIGS if k in runs]
    md = [
        "| Variant | " + " | ".join(lab for _, lab in cfgs) + " |",
        "|---|" + "---:|" * len(cfgs),
    ]
    tex = []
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
        row_s = f"{lab} & " + " & ".join(cells) + r" \\"
        tex.append(row_s)
    prg_hdr = (
        "Variant & " + " & ".join(lab for _, lab in cfgs) + " \\\\\n\\midrule\n"
    )
    write(
        os.path.join(TABLES, "prg.tex"),
        tabular("l" + "r" * len(cfgs), prg_hdr + "\n".join(tex) + "\n"),
    )
    return "\n".join(md)


ATTR_FILES = [
    "real_weights_attribution_cpu.json",
    "real_weights_attribution_gemma_cpu.json",
]
ATTR_MODEL = dict(RW_MODELS)


def attribution_table():
    """Write paper/tables/attribution.tex for real-checkpoint failures."""
    rows = []
    for fn_ in ATTR_FILES:
        d = load(fn_)
        if not d:
            continue
        for m, entry in d.items():
            if m.startswith("_") or not isinstance(entry, dict):
                continue
            for variant, cases in entry.get("cases", {}).items():
                base = cases.get("baseline", {})
                for label, r in cases.items():
                    if label == "baseline":
                        continue
                    b = base.get("mae")
                    a = r.get("mae")
                    bn = base.get("nmae")
                    an = r.get("nmae")
                    # Override unsupported by mode; see direct inv_sqrt test.
                    if r.get("error"):
                        continue
                    rows.append(
                        (
                            ATTR_MODEL.get(m, m),
                            variant,
                            label,
                            (b, bn),
                            (a, an),
                            None,
                        )
                    )
    if not rows:
        return None
    attr_entries = []
    for fn_ in ATTR_FILES:
        d = load(fn_) or {}
        attr_entries += [
            (f"{m}:{v}:{lab}", r.get("_env") or env_of(d))
            for m, entry in d.items()
            if not m.startswith("_") and isinstance(entry, dict)
            for v, cases in entry.get("cases", {}).items()
            for lab, r in cases.items()
        ]
    if not guard("tab:attr", attr_entries):
        return None
    env = (load(ATTR_FILES[0]) or {}).get("_env", {})
    prov_row(
        "tab:attr",
        "real_weights_attribution.py",
        {"_env": env},
        fallback_file="results/real_weights_attribution*.json",
        entries=attr_entries,
    )

    def fmt(v):
        return "--" if v is None else (f"{v:.2g}" if v < 1e4 else f"{v:.0e}")

    def _sanitize_attr(s):
        s = s.replace("2^-16", "$2^{-16}$")
        s = s.replace("LUT(|x|) on |x| < 8", "LUT($|x|$) on $|x| < 8$")
        s = s.replace("[-32, 32)", "$[-32, 32)$")
        return s.replace("_", "\\_")

    def _escape_underscores(s):
        return s.replace("_", "\\_")

    def _fmt_pair(pair):
        mae, nmae = pair
        m_s = fmt(mae)
        if nmae is None:
            return m_s
        return f"{m_s} / {fmt(nmae)}"

    tex = [
        f"{m} & {_escape_underscores(v)} & {_sanitize_attr(lab)} & "
        f"{_fmt_pair(b)} & {('error' if err else _fmt_pair(a))} \\\\"
        for m, v, lab, b, a, err in rows
    ]
    write(
        os.path.join(TABLES, "attribution.tex"),
        tabular(
            "lllrr",
            r"\textbf{Model} & \textbf{Mode} & \textbf{Change} & "
            r"\textbf{Before (MAE / NMAE)} & \textbf{After (MAE / NMAE)} \\"
            "\n\\midrule\n" + "\n".join(tex) + "\n",
        ),
    )
    return True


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
        # 26 = MoE layers of Moonlight-16B (27 layers incl. 1 dense); totals
        # extrapolated from one measured layer. WAN floor = rounds x 40 ms RTT.
        md_rows = [
            "| Routing | Top-k method | Rounds / blk | 26 MoE-layer rounds "
            "(extrap.) | Online 1P (26L) | Key 1P (λ=128, 26L) | Online time "
            "/ blk | 26L online time (extrap.) | WAN latency floor / blk | "
            "Block MAE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        tex_rows = []
        for r, t, rlab, tlab in MOE_CONFIGS:
            m = runs[(r, t)]["spline"]["models"]["moonlight_moe"]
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
                f"{m['total_rounds']:,} | {m['total_online_gb_1p']:.2f} GB | "
                f"{m['total_key_gb_1p_l128']:.1f} GB | {m['block_time_s']:.2f} "
                f"s | {m['total_time_s']:.1f} s | {wan:.1f} s | "
                f"{m['mae']:.4f} |"
            )
            tex_rows.append(
                f"{rlab} & {tlab} & {m['block_rounds']:,} & "
                f"{m['total_rounds']:,} & {m['total_online_gb_1p']:.2f} & "
                f"{m['total_key_gb_1p_l128']:.1f} & {m['block_time_s']:.2f} & "
                f"{m['total_time_s']:.1f} & {wan:.1f} & {m['mae']:.4f} \\\\"
            )
        write(
            os.path.join(TABLES, "moe.tex"),
            tabular(
                "llrrrrrrrr",
                "Routing & Top-$k$ & Blk Rds & 26L Rds$^\\ast$ & Online GB & "
                "Key GB & Blk s & 26L s$^\\ast$ & WAN floor s & MAE \\\\\n"
                "\\midrule\n" + "\n".join(tex_rows) + "\n",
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
            ("spline", "SplineX"),
            ("fusefss", "FuseFSS"),
            ("grotto", "Grotto"),
            ("sigma", "SIGMA"),
            ("step", "PriX Step"),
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
    """Write training_finetune.tex and return docs §3.2 markdown table."""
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
        "docs §3.2, tab:training_finetune",
        "benchmark_finetuning.py",
        d,
        fallback_file=f"results/{name}",
        entries=entries,
    )
    for k, v in tables_training.finetune_macros(d).items():
        macro(k, v)
    write(
        os.path.join(TABLES, "training_finetune.tex"),
        tabular(tables_training.FINETUNE_COLSPEC, rows),
    )
    prix_rows = tables_training.render_finetune(d, exclude_modes=("spline",))
    if prix_rows:
        write(
            os.path.join(TABLES, "prix_training_finetune.tex"),
            tabular(tables_training.FINETUNE_COLSPEC, prix_rows),
        )
    step_rows = tables_training.render_finetune(
        d, include_modes=("step",), omit_preset_col=True
    )
    if step_rows:
        write(
            os.path.join(TABLES, "step_training_finetune.tex"),
            tabular(tables_training.FINETUNE_STEP_COLSPEC, step_rows),
        )
    return md


def throughput_tables(d, name="throughput_cpu.json", extra_backends=None):
    """Write throughput LaTeX tables and return docs Markdown pair."""
    import tables_throughput

    if not d and not extra_backends:
        return None, None
    valid_backends = []
    pre_md, dec_md = None, None
    if d:
        try:
            pre_md = tables_throughput.render_prefill_md(d)
            dec_md = tables_throughput.render_decode_md(d)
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
            lbl = "CPU" if "cpu" in name else gpu_label(d)
            valid_backends.append((lbl, d))
        except _prov.ProvenanceError as e:
            REFUSED.append(("tab:throughput", str(e)))
            print(f"REFUSED [tab:throughput] {e}", file=sys.stderr)
    for tag, prefix, dev_flag, fb_name, doc in extra_backends or ():
        if not doc:
            continue
        tbl = f"tab:throughput_{tag}"
        try:
            tables_throughput.check(doc, tbl)
            prov_row(
                tbl,
                f"benchmark_throughput.py --device {dev_flag}",
                doc,
                fallback_file=f"results/{fb_name}",
                entries=tables_throughput.collect_entries(doc),
            )
            for k, v in tables_throughput.macros(doc).items():
                macro(f"{prefix}{k}", v)
            valid_backends.append((gpu_label(doc), doc))
        except _prov.ProvenanceError as e:
            REFUSED.append((tbl, str(e)))
            print(f"REFUSED [{tbl}] {e}", file=sys.stderr)

    if not valid_backends:
        return None, None
    multi = len(valid_backends) > 1
    pre_spec = (
        tables_throughput.PREFILL_MULTI_COLSPEC
        if multi
        else tables_throughput.PREFILL_COLSPEC
    )
    dec_spec = (
        tables_throughput.DECODE_MULTI_COLSPEC
        if multi
        else tables_throughput.DECODE_COLSPEC
    )
    prix_pre = tables_throughput.render_prefill_multi(
        valid_backends, exclude_modes=("spline",)
    )
    if prix_pre:
        write(
            os.path.join(TABLES, "prix_throughput_prefill.tex"),
            tabular(pre_spec, prix_pre),
        )
    prix_dec = tables_throughput.render_decode_multi(
        valid_backends, exclude_modes=("spline",)
    )
    if prix_dec:
        write(
            os.path.join(TABLES, "prix_throughput_decode.tex"),
            tabular(dec_spec, prix_dec),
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
    tp_lad = me.get("tp_ladder") or {}
    if isinstance(tp_lad, dict):
        for lm in tp_lad.values():
            if not isinstance(lm, dict):
                continue
            if lm.get("_env"):
                entries.append((mode_key, lm["_env"]))
            for rec in (lm.get("runs") or {}).values():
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


_MULTIDEV_LABELS = {
    "tiny_tp": "Tiny-TP",
    "tiny_gqa": "Tiny-GQA",
    "bert_large": "BERT-large",
    "qwen3_1.7b": "Qwen3-1.7B",
    "llama3_8b": "Llama-3-8B",
    "qwen3_8b": "Qwen3-8B",
    "qwen3_14b": "Qwen3-14B",
    "gemma2_27b": "Gemma-2-27B",
    "qwen3_32b": "Qwen3-32B",
    "llama3_70b": "Llama-3-70B",
}


def _fmt_param_count(n_params):
    """Format parameter count compactly (e.g., 7.0B, 68.5B, 134M)."""
    if not n_params:
        return "--"
    n = float(n_params)
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    return f"{n / 1e3:.0f}K"


def _render_step_multidevice(me):
    """Format PriX Step large-model TP scaling/ladder rows."""
    rows_top = []
    rows_bot = []
    seen = set()
    ok_records = []

    def _emit_tp_block(tp_inf, target_rows, skip_seen=False):
        if not isinstance(tp_inf, dict):
            return
        runs = tp_inf.get("runs") or {}
        mname = str(tp_inf.get("model", "model"))
        spec = tp_inf.get("spec") or {}
        lbl = _MULTIDEV_LABELS.get(mname) or str(
            spec.get("label") or mname.replace("_", "-")
        )
        top_params = tp_inf.get("param_count")
        for k in sorted(runs, key=lambda x: int(x)):
            rec = runs[k]
            if not isinstance(rec, dict):
                continue
            tp_deg = int(rec.get("tp_degree", k))
            if skip_seen and (mname, tp_deg) in seen:
                continue
            seen.add((mname, tp_deg))
            p_cnt = rec.get("param_count", top_params)
            p_str = _fmt_param_count(p_cnt)
            est = float(rec.get("est_mem_gb_per_chip", 0.0))
            mem_s = f"{est:.1f} GB" if est >= 0.1 else f"{est * 1e3:.1f} MB"
            if rec.get("status") == "oom":
                target_rows.append(
                    f"{lbl} & {p_str} & {tp_deg} & {mem_s} & "
                    "OOM & -- & -- & -- \\\\"
                )
            else:
                t_s = float(
                    rec.get("time_s", rec.get("median_ms", 0.0) / 1000.0)
                )
                tpm = float(rec["tokens_per_min"])
                rds = int(rec["rounds"])
                ogb = float(rec["online_mb"]) / 1000.0
                target_rows.append(
                    f"{lbl} & {p_str} & {tp_deg} & {mem_s} & "
                    f"{t_s:.2f} & {tpm:,.1f} & {rds:,} & {ogb:.2f} \\\\"
                )
                ok_records.append(
                    (float(p_cnt or 0), lbl, tp_deg, est, t_s, tpm, rds, ogb)
                )

    tp_inf = me.get("tp_infer") or {}
    _emit_tp_block(tp_inf, rows_top, skip_seen=False)
    tp_lad = me.get("tp_ladder") or {}
    if isinstance(tp_lad, dict):
        for lm in tp_lad.values():
            _emit_tp_block(lm, rows_bot, skip_seen=True)

    if not rows_top and not rows_bot:
        return None

    tp_runs = tp_inf.get("runs") or {}
    if tp_runs:
        mname = str(tp_inf.get("model", "model"))
        spec = tp_inf.get("spec") or {}
        lbl = _MULTIDEV_LABELS.get(mname) or str(
            spec.get("label") or mname.replace("_", "-")
        )
        macro("StepMultiDevTpModel", lbl)
        ok_tp = [
            tp_runs[k]
            for k in sorted(tp_runs, key=lambda x: int(x))
            if isinstance(tp_runs[k], dict) and tp_runs[k].get("status") == "ok"
        ]
        if ok_tp:
            pk = ok_tp[-1]
            macro("StepMultiDevTpMaxDeg", str(int(pk["tp_degree"])))
            macro("StepMultiDevTpMaxTokMin", f"{pk['tokens_per_min']:,.1f}")
            macro(
                "StepMultiDevTpMaxSpeedupX",
                f"{pk.get('speedup_vs_base', 1.0):.2f}",
            )
            macro("StepMultiDevTpRounds", f"{int(pk['rounds']):,}")
    if ok_records:
        max_p, max_lbl, max_tp, max_hbm, max_ts, max_tpm, max_rds, max_ogb = (
            max(ok_records, key=lambda it: (it[0], it[2]))
        )
        macro("StepMultiDevMaxModel", max_lbl)
        macro("StepMultiDevMaxParamsB", f"{max_p / 1e9:.1f}")
        macro("StepMultiDevMaxDeg", str(max_tp))
        macro("StepMultiDevMaxChipGB", f"{max_hbm:.1f}")
        macro("StepMultiDevMaxTimeS", f"{max_ts:.2f}")
        macro("StepMultiDevMaxTokMin", f"{max_tpm:,.1f}")
        macro("StepMultiDevMaxRounds", f"{max_rds:,}")
        macro("StepMultiDevMaxOnlineGB", f"{max_ogb:.2f}")

    body = list(rows_top)
    if rows_top and rows_bot:
        body.append(r"\midrule")
    body.extend(rows_bot)
    return body


def multidevice_tables(d=None):
    """Write `multidevice.tex` and MultiDev macros."""
    if d is None:
        d = (
            load("multidevice_tpu.json")
            or load("multidevice_gpu.json")
            or load("multidevice_cpu.json")
            or load("multidevice.json")
        )
    if not d:
        return None
    mode_key = (
        "spline"
        if isinstance(d.get("spline"), dict)
        else next(
            (
                k
                for k, v in d.items()
                if not k.startswith("_") and isinstance(v, dict)
            ),
            None,
        )
    )
    if not mode_key:
        return None
    entries = _collect_multidevice_entries(d, mode_key)
    if not guard("tab:multidevice", entries):
        return None

    body_rows = _render_multidevice_mode(d[mode_key], prefix="")
    if not body_rows:
        return None

    prov_row(
        "tab:multidevice",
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
        os.path.join(TABLES, "multidevice.tex"),
        tabular("llrrrrr", header + "\n".join(body_rows) + "\n"),
    )
    prix_mode_key = next(
        (k for k in ("sigma", "step") if isinstance(d.get(k), dict)),
        None,
    ) or next(
        (
            k
            for k, v in d.items()
            if not k.startswith("_") and k != "spline" and isinstance(v, dict)
        ),
        None,
    )
    if prix_mode_key:
        prix_entries = _collect_multidevice_entries(d, prix_mode_key)
        if guard("tab:prix_multidevice", prix_entries):
            prix_rows = _render_multidevice_mode(
                d[prix_mode_key], prefix="Prix"
            )
            if prix_rows:
                write(
                    os.path.join(TABLES, "prix_multidevice.tex"),
                    tabular("llrrrrr", header + "\n".join(prix_rows) + "\n"),
                )
    step_key = next(
        (k for k in ("step", "step_prob") if isinstance(d.get(k), dict)),
        None,
    )
    if step_key:
        step_entries = _collect_multidevice_entries(d, step_key)
        if guard("tab:step_multidevice", step_entries):
            step_rows = _render_step_multidevice(d[step_key])
            if step_rows:
                prov_row(
                    "tab:step_multidevice",
                    "benchmarks/benchmark_multidevice.py (step)",
                    d,
                    fallback_file="results/multidevice.json",
                    entries=step_entries,
                )
                step_hdr = (
                    r"\textbf{Model} & \textbf{Params} & \textbf{TP} & "
                    r"\textbf{HBM / chip} & \textbf{Time (s)} & "
                    r"\textbf{Tok/min} & \textbf{Rounds} & "
                    r"\textbf{Online (GB)} \\"
                    "\n\\midrule\n"
                )
                write(
                    os.path.join(TABLES, "step_multidevice.tex"),
                    tabular(
                        "@{}lrrrrrrr@{}",
                        step_hdr + "\n".join(step_rows) + "\n",
                    ),
                )
    return True


def _load_prefix_files(prefix):
    """Return sorted `(fname, doc)` pairs for `<prefix>*.json` in `RES`."""
    if not os.path.isdir(RES):
        return []
    out = []
    for fn in sorted(os.listdir(RES)):
        if fn.startswith(prefix) and fn.endswith(".json"):
            with open(os.path.join(RES, fn)) as f:
                doc = json.load(f)
            if isinstance(doc, dict):
                doc.setdefault("_file", f"results/{fn}")
                out.append((fn, doc))
    return out


def _fmt_hw_backend_label(raw, env=None):
    """Normalize backend display labels for hardware and compile tables."""
    s = str(raw).strip()
    if s.lower() == "cpu":
        cpu = str((env or {}).get("cpu") or "").strip()
        if cpu:
            short = re.sub(
                r"\(R\)|\(TM\)|@.*$|\b\d+-Core\b|\bProcessor\b|\bCPU\b",
                "",
                cpu,
                flags=re.IGNORECASE,
            )
            for pfx in ("AMD ", "Intel ", "Apple "):
                if short.startswith(pfx):
                    short = short[len(pfx) :]
            short = " ".join(short.split())
            if short:
                return f"CPU {short}"
        return "CPU"
    for suf in ("Metal", "Accelerate"):
        s = s.replace(f" ({suf})", f" {suf}")
    return s


def _hw_item_ids(items, prefix):
    """Return unique `(row_id, macro_tag)` pairs per hardware/compile file."""
    devs = [str((d.get("_meta") or {}).get("device") or fn) for fn, d in items]
    lbls = [
        _fmt_hw_backend_label((d.get("_meta") or {}).get("label") or "")
        for _, d in items
    ]
    dev_counts = {}
    lbl_counts = {}
    for dev, lbl in zip(devs, lbls, strict=True):
        dev_counts[dev] = dev_counts.get(dev, 0) + 1
        lbl_counts[(dev, lbl)] = lbl_counts.get((dev, lbl), 0) + 1
    out = []
    for (fn, _), dev, lbl in zip(items, devs, lbls, strict=True):
        if dev_counts[dev] == 1:
            row_id = dev
        elif lbl and lbl_counts[(dev, lbl)] == 1:
            row_id = lbl
        else:
            row_id = os.path.splitext(fn)[0]
            if row_id.startswith(prefix):
                row_id = row_id[len(prefix) :]
        tag = _dw("".join(ch for ch in row_id.title() if ch.isalnum()))
        out.append((row_id, tag))
    return out


def _hw_sort_key(item, prefix):
    """Order hardware/compile files: base CPU first, then accelerators."""
    fn, d = item
    dev = str((d.get("_meta") or {}).get("device") or "").lower()
    if fn.startswith(f"{prefix}cpu"):
        rank = 0
    elif fn.startswith(f"{prefix}accelerate") or dev == "accelerate":
        rank = 1
    elif dev in ("metal", "mps") or fn.startswith(f"{prefix}metal"):
        rank = 2
    elif dev == "rocm" or fn.startswith(f"{prefix}rocm"):
        rank = 4
    elif dev == "cuda" or fn.startswith(f"{prefix}gpu"):
        rank = 3
    elif dev == "tpu" or fn.startswith(f"{prefix}tpu"):
        rank = 5
    else:
        rank = 6
    return (rank, fn)


def _render_hardware_rows(items, item_ids, use_hw_nmae, macro_prefix="Hw"):
    """Build hardware table rows and emit `<macro_prefix>*` macros."""
    rows = []
    for (fn, d), (_, tag) in zip(items, item_ids, strict=True):
        meta = d.get("_meta") or {}
        blk = d.get("block") or {}
        mm = d.get("matmuls") or {}
        ffn = mm.get("ffn_up") or next(iter(mm.values()), {})
        env = blk.get("_env") or env_of(d) or {}
        label = _fmt_hw_backend_label(
            meta.get("label") or meta.get("device") or fn,
            env=env,
        ).replace("_", r"\_")
        impl = str(meta.get("matmul_impl") or ffn.get("impl") or "--").replace(
            "_", r"\_"
        )
        exact = "Yes" if meta.get("all_bit_exact") else "No"
        ring_ms = ffn.get("ring_ms")
        ov_x = ffn.get("overhead_x")
        mm_cell = (
            f"{ring_ms:.2f} ({ov_x:.1f}$\\times$)"
            if ring_ms is not None and ov_x is not None
            else (f"{ring_ms:.2f}" if ring_ms is not None else "--")
        )
        bt = blk.get("block_time_s")
        bt_cell = f"{bt:.2f}" if bt is not None else "--"
        mae_cell = _fmt_err_tex(
            _err_val(blk, use_hw_nmae),
            is_nmae=use_hw_nmae,
            bold_fail=use_hw_nmae,
            mae_fmt=".5f",
        )
        _, prg_tag = _prov.env_prg_secure(env)
        prg_cell = str(prg_tag).replace("_", r"\_")
        rows.append(
            f"{label} & \\texttt{{{impl}}} & {exact} & {mm_cell} & "
            f"{bt_cell} & {mae_cell} & \\texttt{{{prg_cell}}} \\\\"
        )
        if bt is not None:
            macro(f"{macro_prefix}{tag}BlockS", f"{bt:.2f}")
        if ring_ms is not None:
            macro(f"{macro_prefix}{tag}MatmulMs", f"{ring_ms:.2f}")
    return rows


def hardware_tables(docs=None):
    """Write `hardware.tex`, `step_hardware.tex`, and hardware macros."""
    items = docs if docs is not None else _load_prefix_files("hardware_")
    if not items:
        return None
    items = sorted(items, key=lambda it: _hw_sort_key(it, "hardware_"))
    item_ids = _hw_item_ids(items, "hardware_")
    per_doc = []
    ok = True
    for (fn, d), (row_id, _) in zip(items, item_ids, strict=True):
        blk = d.get("block") or {}
        env = blk.get("_env") or env_of(d)
        if not env:
            continue
        doc_entries = [(f"hw:{row_id}", env)]
        tbl_lbl = (
            f"tab:hardware ({row_id})" if len(items) > 1 else "tab:hardware"
        )
        if not guard(tbl_lbl, doc_entries):
            ok = False
        per_doc.append((tbl_lbl, fn, d, doc_entries))
    if not per_doc or not ok:
        return None

    use_hw_nmae = _has_nmae([(d.get("block") or {}) for _, _, d, _ in per_doc])
    rows = _render_hardware_rows(items, item_ids, use_hw_nmae, "Hw")
    if not rows:
        return None
    for tbl_lbl, fn, d, doc_entries in per_doc:
        prov_row(
            tbl_lbl,
            "benchmarks/benchmark_hardware.py --bench hardware",
            d,
            fallback_file=f"results/{fn}",
            entries=doc_entries,
        )
    modes = {
        str((d.get("block") or {}).get("mode")).strip()
        for _, _, d, _ in per_doc
        if (d.get("block") or {}).get("mode")
    }
    if len(modes) == 1:
        mode_lbl = next(iter(modes)).replace("_", r"\_")
        blk_hdr = rf"\textbf{{Block (\texttt{{{mode_lbl}}}, s)}}"
    else:
        blk_hdr = r"\textbf{Block (s)}"
    hw_err_hdr = r"\textbf{NMAE}" if use_hw_nmae else r"\textbf{MAE}"
    hdr = (
        r"\textbf{Backend} & \textbf{Ring GEMM} & \textbf{Bit-Exact} & "
        rf"\textbf{{FFN MatMul ms ($\times$ fp32)}} & {blk_hdr} & "
        f"{hw_err_hdr} & \\textbf{{PRG}} \\\\"
        "\n\\midrule\n"
    )
    write(
        os.path.join(TABLES, "hardware.tex"),
        tabular("@{}lllrrrr@{}", hdr + "\n".join(rows) + "\n"),
    )

    step_pairs = [
        (it, iid)
        for it, iid in zip(items, item_ids, strict=True)
        if (it[1].get("block") or {}).get("mode") == "step"
    ]
    if step_pairs:
        step_items = [p[0] for p in step_pairs]
        step_ids = [p[1] for p in step_pairs]
        step_nmae = _has_nmae([(d.get("block") or {}) for _, d in step_items])
        step_rows = _render_hardware_rows(
            step_items, step_ids, step_nmae, "StepHw"
        )
        step_err_hdr = r"\textbf{NMAE}" if step_nmae else r"\textbf{MAE}"
        step_hdr = (
            r"\textbf{Backend} & \textbf{Ring GEMM} & \textbf{Bit-Exact} & "
            r"\textbf{FFN MatMul ms ($\times$ fp32)} & "
            r"\textbf{Block (PriX, s)} & "
            f"{step_err_hdr} & \\textbf{{PRG}} \\\\"
            "\n\\midrule\n"
        )
        write(
            os.path.join(TABLES, "step_hardware.tex"),
            tabular("@{}lllrrrr@{}", step_hdr + "\n".join(step_rows) + "\n"),
        )
    return True


def compile_tables(docs=None):
    """Write `prix_compile.tex` and `Compile*` macros from `compile_*.json`."""
    if docs is None:
        raw_items = _load_prefix_files("compile_")
    elif isinstance(docs, dict):
        raw_items = [("compile.json", docs)]
    else:
        raw_items = list(docs)
    items = [
        (fn, d)
        for fn, d in raw_items
        if isinstance(d, dict) and isinstance(d.get("runs"), dict) and d["runs"]
    ]
    if not items:
        return None

    items = sorted(items, key=lambda it: _hw_sort_key(it, "compile_"))
    item_ids = _hw_item_ids(items, "compile_")
    multi = len(items) > 1
    per_doc = []
    ok = True
    for (fn, d), (row_id, _) in zip(items, item_ids, strict=True):
        doc_entries = [
            (f"compile:{row_id}:{k}", v.get("_env") or env_of(d))
            for k, v in d["runs"].items()
            if isinstance(v, dict)
        ]
        if not doc_entries:
            continue
        tbl_lbl = f"tab:compile ({row_id})" if multi else "tab:compile"
        if not guard(tbl_lbl, doc_entries):
            ok = False
        per_doc.append((tbl_lbl, fn, d, doc_entries))
    if not per_doc or not ok:
        return None

    unqual_idx = next(
        (
            i
            for i, (fn, d) in enumerate(items)
            if fn.startswith("compile_cpu")
            and (d.get("_meta") or {}).get("device") == "cpu"
        ),
        None,
    )
    if unqual_idx is None:
        unqual_idx = next(
            (
                i
                for i, (_, d) in enumerate(items)
                if (d.get("_meta") or {}).get("device") == "cpu"
            ),
            0,
        )
    rows = []
    prix_rows = []
    step_rows = []
    for idx, ((fn, d), (_, dev_tag)) in enumerate(
        zip(items, item_ids, strict=True)
    ):
        meta = d.get("_meta") or {}
        runs = d["runs"]
        first_run = next((v for v in runs.values() if isinstance(v, dict)), {})
        env = first_run.get("_env") or env_of(d) or {}
        raw_be = meta.get("label") or meta.get("device") or fn
        backend_lbl = _fmt_hw_backend_label(raw_be, env=env).replace("_", r"\_")
        for key in sorted(runs):
            r = runs[key]
            if not isinstance(r, dict):
                continue
            mode = str(r.get("mode", "")).replace("_", r"\_")
            model = str(r.get("model", "")).replace("_", r"\_")
            cold = float(r["cold_s"])
            warm = float(r["warm_cache_s"])
            steady = float(r["steady_s"])
            sp = float(
                r.get("cache_speedup_x") or (cold / warm if warm else 0.0)
            )
            cmb = float(r.get("cache_mb", 0.0))
            prefix = f"{backend_lbl} & " if multi else ""
            row_s = (
                f"{prefix}\\texttt{{{mode}}} & \\texttt{{{model}}} & "
                f"{cold:.2f} & {warm:.2f} & {steady:.2f} & "
                f"{sp:.1f}$\\times$ & {cmb:.1f} \\\\"
            )
            rows.append(row_s)
            if r.get("mode") != "spline":
                prix_rows.append(row_s)
            if r.get("mode") == "step" and r.get("model") == "bert_base":
                step_rows.append(
                    f"{backend_lbl} & "
                    f"{cold:.2f} & {warm:.2f} & {steady:.2f} & "
                    f"{sp:.1f}$\\times$ & {cmb:.1f} \\\\"
                )
            tag = _dw(
                "".join(
                    p.title()
                    for p in f"{r.get('mode', '')}_{r.get('model', '')}".split(
                        "_"
                    )
                )
            )
            vals = (
                ("ColdS", f"{cold:.2f}"),
                ("WarmS", f"{warm:.2f}"),
                ("SpeedupX", f"{sp:.1f}"),
                ("CacheMB", f"{cmb:.1f}"),
            )
            if multi:
                for suffix, val in vals:
                    macro(f"Compile{dev_tag}{tag}{suffix}", val)
            if not multi or idx == unqual_idx:
                for suffix, val in vals:
                    macro(f"Compile{tag}{suffix}", val)

    if not rows:
        return None
    for tbl_lbl, fn, d, doc_entries in per_doc:
        prov_row(
            tbl_lbl,
            "benchmarks/benchmark_hardware.py --bench compile",
            d,
            fallback_file=f"results/{fn}",
            entries=doc_entries,
        )
    be_hdr = r"\textbf{Backend} & " if multi else ""
    hdr = (
        f"{be_hdr}\\textbf{{Preset}} & \\textbf{{Model}} & "
        r"\textbf{Cold (s)} & \textbf{Cached Start (s)} & "
        r"\textbf{Steady (s)} & \textbf{Cache Speedup} & "
        r"\textbf{Cache (MB)} \\"
        "\n\\midrule\n"
    )
    colspec = "@{}lllrrrrr@{}" if multi else "@{}llrrrrr@{}"
    if prix_rows:
        write(
            os.path.join(TABLES, "prix_compile.tex"),
            tabular(colspec, hdr + "\n".join(prix_rows) + "\n"),
        )
    if step_rows:
        step_hdr = (
            r"\textbf{Backend} & "
            r"\textbf{Cold (s)} & \textbf{Cached Start (s)} & "
            r"\textbf{Steady (s)} & \textbf{Cache Speedup} & "
            r"\textbf{Cache (MB)} \\"
            "\n\\midrule\n"
        )
        step_spec = "@{}lrrrrr@{}"
        write(
            os.path.join(TABLES, "step_compile.tex"),
            tabular(step_spec, step_hdr + "\n".join(step_rows) + "\n"),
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
                if stem == "glue_full":
                    for mk, mv in tables_glue.macros(d).items():
                        macro(mk, mv)
                    step_rows = tables_glue.render(
                        d, variants=["step"], label_map={"step": "PriX"}
                    )
                    if step_rows.strip():
                        step_hdr = (
                            "Task & System & $n$ & Acc.\\ (\\%) [95\\% CI] & "
                            "Agree (\\%) [95\\% CI] & McNemar $p$ & "
                            "NMAE$_{L}$ \\\\\n\\midrule\n"
                        )
                        write(
                            os.path.join(TABLES, "step_glue_full.tex"),
                            tabular("llrrrrr", step_hdr + step_rows),
                        )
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


def range_study_tables():
    """Write range_domains.tex and range_stats.tex from range_study."""
    import tables_fidelity as tf

    d = load("range_study_cpu.json")
    if not d:
        return
    sweep = d.get("sweep", {})
    if sweep and not guard("tab:range_domains", variant_entries(sweep)):
        return
    dom, stats, macros = tf.range_tables(d)
    for k, v in macros.items():
        macro(k, v)
    if dom:
        header = (
            r"\textbf{Preset} & $x^{-1/2}$ & \textbf{LN cov.\ (\%)} & "
            r"$1/x$ & $e^{-x}$ & GeLU & SiLU & "
            r"\textbf{Softmax pk.} & \textbf{Softmax flat} \\"
            "\n\\midrule\n"
        )
        write(
            os.path.join(TABLES, "range_domains.tex"),
            tabular("lcrcccccc", header + "\n".join(dom) + "\n"),
        )
        prov_row(
            "tab:range_domains",
            "range_study.py --part sweep",
            d,
            entries=variant_entries(sweep),
        )
    if stats:
        header = (
            r"\textbf{Model} & \multicolumn{3}{c}{\textbf{Norm input "
            r"(variance / mean square)}} & \multicolumn{2}{c}{\textbf{"
            r"Activation input} $|x|$} & \multicolumn{3}{c}{\textbf{"
            r"Outside \texttt{spline} domain (\%)}} \\"
            "\n"
            r" & min & median & max & p99.9 & max & $|x| \ge 2^{12}$ & "
            r"norm $\ge 2^{16}$ & prescaled \\"
            "\n\\midrule\n"
        )
        write(
            os.path.join(TABLES, "range_stats.tex"),
            tabular("lrrrrrrrr", header + "\n".join(stats) + "\n"),
        )
        step_header = (
            r"\textbf{Model} & \multicolumn{3}{c}{\textbf{Norm input "
            r"(variance / mean square)}} & \multicolumn{2}{c}{\textbf{"
            r"Activation input} $|x|$} & \multicolumn{3}{c}{\textbf{"
            r"Outside PriX domain (\%)}} \\"
            "\n"
            r" & min & median & max & p99.9 & max & $|x| \ge 2^{12}$ & "
            r"norm $\ge 2^{16}$ & prescaled \\"
            "\n\\midrule\n"
        )
        write(
            os.path.join(TABLES, "step_range_stats.tex"),
            tabular("lrrrrrrrr", step_header + "\n".join(stats) + "\n"),
        )


def llm_fidelity_tables():
    """Write llm_fidelity.tex from llm_fidelity results."""
    import tables_fidelity as tf

    d = load("llm_fidelity_cpu.json")
    if not d:
        return
    entries = [
        (f"{m}:{v}", r.get("_env") or env_of(d))
        for m, e in d.items()
        if not m.startswith("_") and isinstance(e, dict)
        for v, r in e.get("variants", {}).items()
    ]
    if not guard("tab:llm_fidelity", entries):
        return
    wide = tf.llm_wide_table(d)
    if wide is not None:
        colspec, body_tex, macros = wide
        for k, v in macros.items():
            macro(k, v)
        write(
            os.path.join(TABLES, "llm_fidelity.tex"),
            tabular(colspec, body_tex),
        )
    else:
        rows, macros = tf.llm_tables(d)
        for k, v in macros.items():
            macro(k, v)
        header = (
            r"\textbf{Model} & \textbf{Preset} & \textbf{Top-1 agr.\ (\%)} & "
            r"\textbf{KL} & \textbf{PPL (MPC / plain)} & "
            r"\textbf{Last-layer NMAE} & \textbf{Growth exp.} & "
            r"\textbf{Syst.\ (\%)} \\"
            "\n\\midrule\n"
        )
        write(
            os.path.join(TABLES, "llm_fidelity.tex"),
            tabular("llrrrrrr", header + "\n".join(rows) + "\n"),
        )
    prov_row("tab:llm_fidelity", "llm_fidelity.py", d, entries=entries)


def step_checkpoint_table():
    """Write `step_checkpoints.tex` (Plaintext vs. PriX Step fidelity)."""
    import tables_fidelity as tf

    llm_d = load("llm_fidelity_cpu.json")
    rw_d = load("real_weights_cpu.json")
    llm_specs = (
        ("smollm2_135m", "SmolLM2-135M (30L)", "RMSNorm / SiLU"),
        ("qwen3_06b", "Qwen3-0.6B (28L)", "RMSNorm / SiLU"),
    )
    rw_specs = (
        ("qwen3_06b", "Qwen3-0.6B", "RMSNorm / SiLU"),
        ("smollm2_135m", "SmolLM2-135M", "RMSNorm / SiLU"),
        ("gemma3_270m", "Gemma 3-270M", "RMSNorm / GeLU"),
        ("gemma2_2b", "Gemma 2-2B", "RMSNorm / GeLU"),
        ("vit_b16", "ViT-B/16", "LayerNorm / GeLU"),
    )

    llm_rows = []
    llm_entries = []
    if llm_d:
        cand_entries = [
            (f"{m}:step", r.get("_env") or env_of(llm_d))
            for m, _, _ in llm_specs
            for r in [(llm_d.get(m) or {}).get("variants", {}).get("step")]
            if isinstance(r, dict)
        ]
        if cand_entries and guard("tab:step_checkpoints (llm)", cand_entries):
            llm_entries = cand_entries
            for m, lbl, na in llm_specs:
                r = (llm_d.get(m) or {}).get("variants", {}).get("step")
                if not isinstance(r, dict) or "error" in r:
                    continue
                ppl_p = tf._fmt_ppl(r.get("ppl_plain"))
                ppl_m = tf._fmt_ppl(r.get("ppl_mpc"))
                ppl_m_cell = f"${ppl_m}$" if ppl_m.startswith("\\") else ppl_m
                agree = 100.0 * float(r["top1_agree"])
                kl_s = tf._fmt_kl(r.get("kl_mean"))
                last = texsci(r["layers"][-1]["nmae"])
                llm_rows.append(
                    f"{lbl} & {na} & {ppl_p} & {ppl_m_cell} & "
                    f"{agree:.1f} / ${kl_s}$ & ${last}$ \\\\"
                )
            prov_row(
                "tab:step_checkpoints (llm)",
                "llm_fidelity.py",
                llm_d,
                entries=llm_entries,
            )

    rw_rows = []
    rw_entries = []
    rw_nmaes = []
    if rw_d:
        cand_entries = [
            (f"{m}:step", r.get("_env") or env_of(rw_d))
            for m, _, _ in rw_specs
            for e in [(rw_d.get(m) or {}).get("6")]
            if isinstance(e, dict)
            for r in [(e.get("variants") or {}).get("step")]
            if isinstance(r, dict)
        ]
        if cand_entries and guard("tab:step_checkpoints (rw)", cand_entries):
            rw_entries = cand_entries
            for m, lbl, na in rw_specs:
                e = (rw_d.get(m) or {}).get("6")
                if not isinstance(e, dict):
                    continue
                r = (e.get("variants") or {}).get("step")
                if not isinstance(r, dict) or "mae" not in r:
                    continue
                xm = float(e["x_max_abs"])
                rds = int(round(r["rounds"]))
                mb = float(r["online_bytes_1p"]) / 1e6
                nmae_v = float(r["nmae"])
                rw_nmaes.append(nmae_v)
                nmae_cell = _fmt_err_tex(nmae_v, is_nmae=True, bold_fail=True)
                rw_rows.append(
                    f"{lbl} & {na} & {xm:,.0f} & {rds:,} & {mb:.1f} & "
                    f"{nmae_cell} \\\\"
                )
                if m == "gemma3_270m":
                    macro("StepRwGemmaThreeMaxAbs", f"{xm:,.0f}")
            if rw_nmaes:
                macro("StepRwMinNmae", _fmt_err_macro(min(rw_nmaes), True))
                macro("StepRwMaxNmae", _fmt_err_macro(max(rw_nmaes), True))
            prov_row(
                "tab:step_checkpoints (rw)",
                "real_weights.py",
                rw_d,
                entries=rw_entries,
            )

    if not llm_rows and not rw_rows:
        return False

    parts = []
    if llm_rows:
        parts.extend(
            [
                r"\textbf{Checkpoint (whole LM)} & \textbf{Norm / Act.} & "
                r"\textbf{Plain PPL} & \textbf{PriX PPL} & "
                r"\textbf{Agr.\ (\%) / KL} & \textbf{NMAE$_L$} \\",
                r"\midrule",
                *llm_rows,
            ]
        )
    if rw_rows:
        if parts:
            parts.append(r"\midrule")
        parts.extend(
            [
                r"\textbf{Checkpoint (Layer 6)} & \textbf{Norm / Act.} & "
                r"\textbf{$\max|x|$} & \textbf{Blk Rds} & "
                r"\textbf{Online MB} & \textbf{Layer-6 NMAE} \\",
                r"\midrule",
                *rw_rows,
            ]
        )
    write(
        os.path.join(TABLES, "step_checkpoints.tex"),
        tabular("@{}llrrrr@{}", "\n".join(parts) + "\n"),
    )
    return True


def baseline_tables():
    """Write baselines_glue.tex: official artifacts vs PriX, same subsets."""
    import tables_fidelity as tf
    import tables_glue

    prix_glue = load("glue_baselines.json")
    official = [
        ("shaft_glue_cpu", load("shaft_glue_cpu.json")),
        ("puma_glue_cpu", load("puma_glue_cpu.json")),
    ]
    if not prix_glue or not all(doc for _, doc in official):
        return
    glue_entries = [
        (v.split("#")[0], r.get("_env") or env_of(prix_glue))
        for _, v, r in tables_glue._envs(prix_glue)
    ]
    if not glue_entries or not guard("tab:baselines_glue", glue_entries):
        return
    for label, doc in official:
        for tag, run in (doc.get("runs") or {}).items():
            for v, r in (run.get("variants") or {}).items():
                if isinstance(r, dict) and r.get("tree_clean") is not True:
                    _refuse(
                        "tab:baselines_glue",
                        f"{label} ({tag}/{v}): tree_clean is not True",
                    )
                    return
    rows, macros = tf.baseline_rows(prix_glue, [doc for _, doc in official])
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
        entries=glue_entries,
    )


def audit_macros():
    """Macros for the FuseFSS and SHAFT artifact audits (baselines/)."""
    import tables_fidelity as tf

    res = os.path.join(ROOT, "baselines", "results")
    docs = []
    for name in (
        "fusefss_mask_leak.json",
        "shaft_fourier_leak.json",
        "fusefss_dcf_leaf_bug.json",
    ):
        path = os.path.join(res, name)
        docs.append(json.load(open(path)) if os.path.exists(path) else None)
    for k, v in tf.audit_macros(*docs).items():
        macro(k, v)
    tr = load("trunc_failure.json")
    if tr and guard(
        "macros:trunc_failure",
        [
            (f"{m}/{n}/{v}", r.get("_env"))
            for m, layers in tr.get("models", {}).items()
            for n, presets in layers.items()
            for v, r in presets.items()
            if r.get("_env")
        ],
    ):
        for k, v in tf.trunc_failure_macros(tr).items():
            macro(k, v)


def fss_baseline_tables():
    """Write baselines_fss.tex: official SIGMA/FuseFSS CPU vs PriX."""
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
    tex, macros = tf.fss_baseline_rows(prix_doc, sigma_cpu, fusefss_cpu)
    for k, v in macros.items():
        macro(k, v)
    write(os.path.join(TABLES, "baselines_fss.tex"), tex)
    prov_row(
        "tab:baselines_fss",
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
    """Write decomp_external.tex: artifact -> preset -> spline factors.

    The CPU inputs are required. Each GPU input that is missing or refused
    leaves its GPU cells empty and the CPU table intact.
    """
    import tables_fidelity as tf

    table = "tab:decomp"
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

    tex, macros = tf.decomp_external_rows(
        prix_cpu,
        sigma_cpu,
        fusefss_cpu,
        pytorch_cpu=pytorch_cpu,
        prix_gpu=prix_gpu,
        sigma_gpu=official_gpu.get("sigma"),
        fusefss_gpu=official_gpu.get("fusefss"),
        pytorch_gpu=pytorch_gpu,
    )
    for k, v in macros.items():
        macro(k, v)
    write(os.path.join(TABLES, "decomp_external.tex"), tex)
    prix_tex, prix_macros = tf.decomp_external_rows(
        prix_cpu,
        sigma_cpu,
        fusefss_cpu,
        pytorch_cpu=pytorch_cpu,
        prix_gpu=prix_gpu,
        sigma_gpu=official_gpu.get("sigma"),
        fusefss_gpu=official_gpu.get("fusefss"),
        pytorch_gpu=pytorch_gpu,
        include_spline=False,
    )
    for k, v in prix_macros.items():
        macro(k, v)
    write(os.path.join(TABLES, "prix_decomp_external.tex"), prix_tex)
    prov_row(
        table,
        "run_studies.sh fss_baselines / compare_fss_baselines.py",
        prix_cpu,
        entries=entries + gpu_entries,
    )


DOC_FILES = ("README.md", "docs/*.md")
_BLOCK_RE = re.compile(r"<!-- generated:([A-Za-z0-9_]+):begin -->")


CMP_BACKENDS = [
    ("step_2r", r"$\Pi_{\mathsf{Cmp}}$ (2-round)"),
    ("step_3r", r"$\Pi^{(3)}_{\mathsf{Cmp}}$ (3-round)"),
    ("malten4_4in", r"4-in AND ($\nu = 4$)"),
    ("malten4", r"Malten et al.\ ($\nu = 4$)"),
    ("edabit", "edaBit carry tree"),
    ("gmw", "GMW carry-lookahead"),
    ("fss", "DCF (FSS, $N = 2$)"),
]
CMP_OPS = [
    ("ltz", "sign"),
    ("relu", "ReLU"),
    ("gate", "gate"),
    ("trunc", "trunc."),
]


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


def _ext128_net_profile(d):
    """Return stamped `net_profile` dict from an ext128 result file."""
    if not isinstance(d, dict):
        return None
    for blk in (d.get("_env"), d.get("_meta"), d.get("meta")):
        if isinstance(blk, dict) and isinstance(blk.get("net_profile"), dict):
            return blk["net_profile"]
    if isinstance(d.get("variants"), dict):
        for vm in d["variants"].values():
            if not isinstance(vm, dict):
                continue
            for blk in (vm.get("meta"), vm.get("_env")):
                if isinstance(blk, dict) and isinstance(
                    blk.get("net_profile"), dict
                ):
                    return blk["net_profile"]
    for k, v in d.items():
        if (
            not k.startswith("_")
            and isinstance(v, dict)
            and isinstance(v.get("_env"), dict)
            and isinstance(v["_env"].get("net_profile"), dict)
        ):
            return v["_env"]["net_profile"]
    return None


def _ext128_check_meta_variants(tag, pfx, d, artifact_mod, record_refusals):
    """Validate `meta` blocks on an external or plaintext ext128 JSON."""
    vs = d.get("variants") if isinstance(d, dict) else None
    checks = []
    if isinstance(vs, dict) and vs:
        for vk, vm in vs.items():
            if isinstance(vm, dict):
                checks.append((f"{pfx}:{vk}", vm.get("meta") or d.get("meta")))
    else:
        checks.append((pfx, d.get("meta") if isinstance(d, dict) else None))
    ok = True
    for lbl, meta_d in checks:
        if not isinstance(meta_d, dict):
            if record_refusals:
                _refuse(tag, f"{lbl}: missing meta")
            ok = False
            continue
        probs = artifact_mod.official_problems(meta_d)
        if probs:
            if record_refusals:
                _refuse(tag, f"{lbl}: {'; '.join(probs)}")
            ok = False
    return ok


def _ext128_inspect_plaintext(dev_tag, artifact_mod, record_refusals=False):
    """Load and validate plaintext ext128 JSON for `dev_tag`."""
    path = _ext128_find_plaintext(RES, dev_tag)
    if not path:
        return None, True
    with open(path) as f:
        d = json.load(f)
    tag = f"tab:ext128_{dev_tag} (plaintext)"
    ok = _ext128_check_meta_variants(
        tag, "plaintext", d, artifact_mod, record_refusals
    )
    return d, ok


def _ext128_inspect_profile(dev_tag, prof, artifact_mod, record_refusals=False):
    """Load and validate ext128 MPC files for `(dev_tag, prof)`."""
    docs = {}
    paths = {}
    ext_pfx = "sigma" if dev_tag == "cpu" else "fss_gpu"
    for pfx in ("prix", "prix_inline", ext_pfx, "pytorch"):
        path = _ext128_find(RES, pfx, prof, dev_tag)
        if path:
            with open(path) as f:
                docs[pfx] = json.load(f)
            paths[pfx] = path
    if not docs:
        return {}, {}, True

    tag = f"fig:external_tradeoff ({dev_tag.upper()} {prof})"
    ok = True
    for pfx in ("prix", "prix_inline"):
        if pfx not in docs:
            continue
        entries = variant_entries(docs[pfx])
        if record_refusals:
            if not guard(tag, entries):
                ok = False
        else:
            try:
                _prov.assert_consistent(entries, tag)
            except _prov.ProvenanceError:
                ok = False
    for pfx in (ext_pfx, "pytorch"):
        if pfx not in docs:
            continue
        if not _ext128_check_meta_variants(
            tag, pfx, docs[pfx], artifact_mod, record_refusals
        ):
            ok = False

    net_specs = {}
    for pfx, d in docs.items():
        np_d = _ext128_net_profile(d)
        if not isinstance(np_d, dict):
            continue
        if np_d.get("name") != prof:
            if record_refusals:
                _refuse(
                    tag,
                    f"{pfx}: net_profile.name={np_d.get('name')!r} != {prof!r}",
                )
            ok = False
        if (
            prof in ("lan", "wan")
            and "no shaping" in str(np_d.get("method", "")).lower()
        ):
            if record_refusals:
                _refuse(
                    tag,
                    f"{pfx}: {prof} result ran without tc netem shaping",
                )
            ok = False
        net_specs[pfx] = (
            np_d.get("name"),
            np_d.get("latency_ms"),
            np_d.get("bandwidth_mbps"),
            np_d.get("method"),
        )
    if len(set(net_specs.values())) > 1:
        if record_refusals:
            _refuse(tag, f"mismatched net_profile across systems: {net_specs}")
        ok = False
    return docs, paths, ok


def ext128_provenance_check():
    """Validate provenance and net_profile consistency for ext128 results."""
    common_dir = os.path.join(ROOT, "baselines", "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    import artifact as _artifact

    any_found = False
    for dev_tag in ("cpu", "gpu"):
        plain_d, _plain_ok = _ext128_inspect_plaintext(
            dev_tag, _artifact, record_refusals=True
        )
        if plain_d is not None:
            any_found = True
        for prof in ("local", "lan", "wan"):
            docs, paths, ok = _ext128_inspect_profile(
                dev_tag, prof, _artifact, record_refusals=True
            )
            if not docs:
                continue
            any_found = True
            tag = f"fig:external_tradeoff ({dev_tag.upper()} {prof})"
            prix_key = (
                "prix"
                if "prix" in docs
                else ("prix_inline" if "prix_inline" in docs else None)
            )
            if ok and prix_key is not None:
                prix_d = docs[prix_key]
                rel = os.path.relpath(paths[prix_key], HERE)
                _LOADED_FROM[id(prix_d)] = rel
                prov_row(
                    tag,
                    "run_external_bert128.sh",
                    prix_d,
                    fallback_file=rel,
                )
    return any_found


_EXT128_SYSTEMS = [
    (
        "plaintext_pytorch",
        "Plaintext (PyTorch FP32)",
        "PlaintextPytorch",
        "plain",
    ),
    ("plaintext_jax", "Plaintext (JAX JIT FP32)", "PlaintextJax", "plain"),
    ("spline", "SplineX", "Spline", "prix"),
    ("spline_prob", "SplineX (prob)", "SplineProb", "prix"),
    ("step", "PriX Step", "Step", "prix"),
    ("step_prob", "PriX Step (prob)", "StepProb", "prix"),
    ("sigma_official", "SIGMA", "Sigma", "ext"),
    ("fusefss_official", "FuseFSS", "Fusefss", "ext"),
    ("curl_official", "Curl", "Curl", "ext_pt"),
    ("shaft_official", "SHAFT", "Shaft", "ext_pt"),
    ("crypten_official", "CrypTen", "Crypten", "ext_pt"),
]
_STEP_EXT128_SYSTEMS = [
    (
        "step",
        "PriX",
        "Step",
        "prix",
    )
    if k == "step"
    else (
        ("step_prob", "PriX-Prob", "StepProb", "prix")
        if k == "step_prob"
        else (k, lbl, msys, grp)
    )
    for k, lbl, msys, grp in _EXT128_SYSTEMS
    if k not in ("spline", "spline_prob")
]


def _fmt_ext128_s(t):
    """Format a latency/offline time in seconds cleanly across ms..100s+."""
    t = float(t)
    if t < 1.0:
        return f"{t:.3f}"
    if t < 100.0:
        return f"{t:.2f}"
    return f"{t:.1f}"


def _fmt_ext128_ratio(r):
    """Format slowdown ratio vs plaintext."""
    r = float(r)
    return f"{r:.1f}" if r < 10.0 else f"{r:,.0f}"


def _fmt_ext128_ratio_macro(r):
    """Format numeric slowdown ratio for LaTeX prose macros (no commas)."""
    r = float(r)
    return f"{r:.1f}" if r < 10.0 else f"{r:.0f}"


def ext128_tables():
    """Write `paper/tables/ext128_{cpu,gpu}.tex` and return Markdown tables."""
    common_dir = os.path.join(ROOT, "baselines", "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    import artifact as _artifact

    md_by_dev = {}
    for dev_tag in ("cpu", "gpu"):
        dev_macro = "Cpu" if dev_tag == "cpu" else "Gpu"
        plain_d, plain_ok = _ext128_inspect_plaintext(
            dev_tag, _artifact, record_refusals=False
        )
        plain_recs = {}
        if plain_d and plain_ok:
            vs = plain_d.get("variants") or {}
            for base in ("pytorch", "jax"):
                for cand in (
                    f"plaintext_{base}_{dev_tag}",
                    f"plaintext_{base}_cuda",
                    f"plaintext_{base}_cpu",
                ):
                    if cand in vs:
                        row = _extract_ext128_row(vs[cand])
                        if row:
                            plain_recs[f"plaintext_{base}"] = row
                        break

        by_prof = {}
        for prof in ("local", "lan", "wan"):
            docs, _paths, ok = _ext128_inspect_profile(
                dev_tag, prof, _artifact, record_refusals=False
            )
            if not docs or not ok:
                continue
            rec = {}
            prix_d = docs.get("prix") or docs.get("prix_inline")
            if prix_d:
                for k in ("spline", "spline_prob", "step", "step_prob"):
                    row = _extract_ext128_row(prix_d.get(k))
                    if row:
                        rec[k] = row
            if dev_tag == "cpu" and "sigma" in docs:
                vs = docs["sigma"].get("variants") or {}
                row = _extract_ext128_row(vs.get("sigma_official_cpu"))
                if row:
                    rec["sigma_official"] = row
            elif dev_tag == "gpu" and "fss_gpu" in docs:
                vs = docs["fss_gpu"].get("variants") or {}
                for dst, src in (
                    ("sigma_official", "sigma_official_gpu"),
                    ("fusefss_official", "fusefss_official_gpu"),
                ):
                    row = _extract_ext128_row(vs.get(src))
                    if row:
                        rec[dst] = row
            if "pytorch" in docs:
                vs = docs["pytorch"].get("variants") or {}
                for base in ("curl", "shaft", "crypten"):
                    for cand in (
                        f"{base}_official_{dev_tag}",
                        f"{base}_official_cuda",
                        f"{base}_official_cpu",
                    ):
                        if cand in vs:
                            row = _extract_ext128_row(vs[cand])
                            if row:
                                rec[f"{base}_official"] = row
                            break
            if rec:
                by_prof[prof] = rec

        if not plain_recs and not by_prof:
            continue

        prof_cols = [p for p in ("lan", "wan") if p in by_prof]
        if not prof_cols and ("local" in by_prof or plain_recs):
            prof_cols.append("local")

        plain_ref = plain_recs.get("plaintext_pytorch") or plain_recs.get(
            "plaintext_jax"
        )
        plain_t = (
            float(plain_ref["time_s"])
            if plain_ref and plain_ref.get("time_s")
            else None
        )
        primary_prof = next(
            (p for p in ("lan", "local", "wan") if p in by_prof),
            "local",
        )

        # Merge protocol-level properties (prefer lan -> local -> wan).
        merged_mpc = {}
        for p in ("wan", "local", "lan"):
            for k, m in (by_prof.get(p) or {}).items():
                cur = merged_mpc.setdefault(k, {})
                for fld, val in m.items():
                    if val is not None:
                        cur[fld] = val

        # Emit plaintext macros.
        for key, _lbl, macro_sys, _grp in _EXT128_SYSTEMS[:2]:
            pm = plain_recs.get(key)
            if pm and pm.get("time_s") is not None:
                pt = float(pm["time_s"])
                macro(f"ExtBert{dev_macro}{macro_sys}Ms", f"{pt * 1000.0:.1f}")
                macro(f"ExtBert{dev_macro}{macro_sys}S", _fmt_ext128_s(pt))

        prof_titles = {"local": "Local", "lan": "LAN", "wan": "WAN"}
        prof_macro = {"local": "Local", "lan": "Lan", "wan": "Wan"}

        def _render_ext128(
            systems,
            out_name,
            emit_macros=False,
            *,
            dev_macro=dev_macro,
            prof_cols=prof_cols,
            prof_titles=prof_titles,
            prof_macro=prof_macro,
            primary_prof=primary_prof,
            plain_t=plain_t,
            plain_recs=plain_recs,
            merged_mpc=merged_mpc,
            by_prof=by_prof,
        ):
            tex_cols = ["l", "r", "r", "r", "r"]
            tex_hdr = [
                r"\textbf{System}",
                r"\textbf{Key (GB)}",
                r"\textbf{Off.\ (s)}",
                r"\textbf{Rounds}",
                r"\textbf{Comm (GB)}",
            ]
            md_hdr = ["System", "Key (GB)", "Off. (s)", "Rounds", "Comm (GB)"]
            md_align = ["---", "---:", "---:", "---:", "---:"]
            for p in prof_cols:
                tex_cols.append("r")
                tex_hdr.append(rf"\textbf{{{prof_titles[p]} (s)}}")
                md_hdr.append(f"{prof_titles[p]} (s)")
                md_align.append("---:")
            if plain_t is not None:
                tex_cols.append("r")
                tex_hdr.append(r"\textbf{vs.\ Plain}")
                md_hdr.append("vs. Plain")
                md_align.append("---:")
            tex_cols.append("r")
            tex_hdr.append(r"\textbf{12L NMAE}")
            md_hdr.append("12L NMAE")
            md_align.append("---:")

            tex_rows = []
            md_rows = [
                "| " + " | ".join(md_hdr) + " |",
                "| " + " | ".join(md_align) + " |",
            ]

            last_group = None
            for key, lbl, macro_sys, grp in systems:
                is_plain = grp == "plain"
                base_m = (
                    plain_recs.get(key) if is_plain else merged_mpc.get(key)
                )
                if not base_m:
                    continue

                norm_grp = "ext" if grp == "ext_pt" else grp
                if last_group is not None and norm_grp != last_group:
                    tex_rows.append(r"\midrule")
                last_group = norm_grp

                is_inline_pt = (
                    grp == "ext_pt" and base_m.get("time_offline_s") is None
                )
                tex_lbl = f"{lbl}$^\\ast$" if is_inline_pt else lbl
                md_lbl = f"{lbl}*" if is_inline_pt else lbl

                if is_plain:
                    key_s = off_s = rds_s = comm_s = "--"
                    key_md = off_md = rds_md = comm_md = "—"
                else:
                    kv = base_m.get("key_gb_1p")
                    ov = base_m.get("time_offline_s")
                    rv = base_m.get("rounds")
                    cv = base_m.get("online_gb_1p")
                    key_s = f"{kv:.2f}" if kv is not None else "--"
                    key_md = f"{kv:.2f}" if kv is not None else "—"
                    off_s = _fmt_ext128_s(ov) if ov is not None else "--"
                    off_md = _fmt_ext128_s(ov) if ov is not None else "—"
                    rds_s = f"{int(round(rv)):,}" if rv is not None else "--"
                    rds_md = f"{int(round(rv)):,}" if rv is not None else "—"
                    comm_s = f"{cv:.3f}" if cv is not None else "--"
                    comm_md = f"{cv:.3f}" if cv is not None else "—"
                    if emit_macros:
                        pfx = f"ExtBert{dev_macro}{macro_sys}"
                        if kv is not None:
                            macro(f"{pfx}KeyGB", key_s)
                        if ov is not None:
                            macro(f"{pfx}OffS", off_s)
                        if rv is not None:
                            macro(f"{pfx}Rounds", rds_s)
                        if cv is not None:
                            macro(f"{pfx}CommGB", comm_s)

                lat_tex = []
                lat_md = []
                plain_col = "local" if "local" in prof_cols else primary_prof
                for p in prof_cols:
                    if is_plain:
                        tv = base_m.get("time_s") if p == plain_col else None
                    else:
                        pm = (by_prof.get(p) or {}).get(key)
                        tv = pm.get("time_s") if pm else None
                    if tv is not None:
                        fs = _fmt_ext128_s(tv)
                        lat_tex.append(fs)
                        lat_md.append(fs)
                        if not is_plain and emit_macros:
                            macro(
                                f"ExtBert{dev_macro}{macro_sys}"
                                f"{prof_macro[p]}S",
                                fs,
                            )
                            if plain_t is not None and plain_t > 0:
                                macro(
                                    f"ExtBert{dev_macro}{macro_sys}"
                                    f"{prof_macro[p]}VsPlainX",
                                    _fmt_ext128_ratio_macro(
                                        float(tv) / plain_t
                                    ),
                                )
                    else:
                        lat_tex.append("--")
                        lat_md.append("—")

                ratio_tex = []
                ratio_md = []
                if plain_t is not None:
                    if is_plain:
                        rt = base_m.get("time_s")
                    else:
                        pm_prim = (by_prof.get(primary_prof) or {}).get(key)
                        rt = pm_prim.get("time_s") if pm_prim else None
                    if rt is not None and plain_t > 0:
                        rs = _fmt_ext128_ratio(float(rt) / plain_t)
                        ratio_tex.append(f"{rs}$\\times$")
                        ratio_md.append(f"{rs}x")
                    else:
                        ratio_tex.append("--")
                        ratio_md.append("—")

                nmae = None if is_plain else base_m.get("nmae")
                if nmae is None:
                    nmae_tex = "--"
                    nmae_md = "—"
                else:
                    ns = sci(nmae)
                    if emit_macros:
                        macro(f"ExtBert{dev_macro}{macro_sys}Nmae", ns)
                    if not math.isfinite(float(nmae)) or float(nmae) >= 0.05:
                        nmae_tex = f"\\textbf{{{ns}}}"
                        nmae_md = f"**{ns}**"
                    else:
                        nmae_tex = ns
                        nmae_md = ns

                tex_cells = (
                    [tex_lbl, key_s, off_s, rds_s, comm_s]
                    + lat_tex
                    + ratio_tex
                    + [nmae_tex]
                )
                md_cells = (
                    [md_lbl, key_md, off_md, rds_md, comm_md]
                    + lat_md
                    + ratio_md
                    + [nmae_md]
                )
                tex_rows.append(" & ".join(tex_cells) + r" \\")
                md_rows.append("| " + " | ".join(md_cells) + " |")

            colspec = "@{}" + "".join(tex_cols) + "@{}"
            header = " & ".join(tex_hdr) + " \\\\\n\\midrule\n"
            tex = tabular(colspec, header + "\n".join(tex_rows) + "\n")
            write(os.path.join(TABLES, out_name), tex)
            return "\n".join(md_rows)

        md_by_dev[dev_tag] = _render_ext128(
            _EXT128_SYSTEMS, f"ext128_{dev_tag}.tex", emit_macros=True
        )
        _render_ext128(
            _STEP_EXT128_SYSTEMS,
            f"step_ext128_{dev_tag}.tex",
            emit_macros=False,
        )

        # Direct comparison ratios against PriX Step for prose macros.
        step_m = merged_mpc.get("step") or {}
        for ext_key, ext_macro in (
            ("sigma_official", "Sigma"),
            ("fusefss_official", "Fusefss"),
            ("curl_official", "Curl"),
            ("shaft_official", "Shaft"),
            ("crypten_official", "Crypten"),
        ):
            ext_m = merged_mpc.get(ext_key) or {}
            for p in prof_cols:
                st = ((by_prof.get(p) or {}).get("step") or {}).get("time_s")
                et = ((by_prof.get(p) or {}).get(ext_key) or {}).get("time_s")
                r_s = _fmt_ratio_x(et, st)
                if r_s is not None:
                    macro(
                        f"ExtBert{dev_macro}{ext_macro}VsStep{prof_macro[p]}X",
                        r_s,
                    )
            if ext_key in (
                "curl_official",
                "shaft_official",
                "crypten_official",
            ):
                r_c = _fmt_ratio_x(
                    ext_m.get("online_gb_1p"), step_m.get("online_gb_1p")
                )
                if r_c is not None:
                    macro(f"ExtBert{dev_macro}{ext_macro}VsStepCommX", r_c)
        sig_m = merged_mpc.get("sigma_official") or {}
        for name, num, den in (
            (
                "SigmaVsStepOffX",
                sig_m.get("time_offline_s"),
                step_m.get("time_offline_s"),
            ),
            ("SigmaVsStepRoundsX", sig_m.get("rounds"), step_m.get("rounds")),
            ("SigmaVsStepNmaeX", sig_m.get("nmae"), step_m.get("nmae")),
        ):
            r_v = _fmt_ratio_x(num, den)
            if r_v is not None:
                macro(f"ExtBert{dev_macro}{name}", r_v)
        if sig_m.get("key_gb_1p") and step_m.get("key_gb_1p"):
            pct = 100.0 * (
                1.0 - float(step_m["key_gb_1p"]) / float(sig_m["key_gb_1p"])
            )
            macro(f"ExtBert{dev_macro}StepVsSigmaKeyPct", f"{pct:.0f}")

    return md_by_dev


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
    gpu_path = (
        args.gpu
        or (
            sorted(glob.glob(os.path.join(RES, "gpu_*.json")), key=_cand_rank)
            or [None]
        )[-1]
    )
    tag_file = {
        "cpu": os.path.basename(cpu_path) if cpu_path else "?",
        "gpu": os.path.basename(gpu_path) if gpu_path else "?",
    }
    cpu = json.load(open(cpu_path)) if cpu_path else None
    gpu = json.load(open(gpu_path)) if gpu_path else None
    for obj, path in ((cpu, cpu_path), (gpu, gpu_path)):
        if obj is not None and path:
            _LOADED_FROM[id(obj)] = os.path.relpath(path, HERE)

    crypten_tables(cpu, "cpu")
    gpu_ok = crypten_tables(gpu, "gpu")
    if gpu and gpu_ok:
        macro("CryptenGpuName", gpu_label(gpu, "gpu_model"))
    acc_md = accuracy_table(load("accuracy_sweep.json"))
    fss_cpu = load("fss_modes_cpu.json")
    fss_cpu_on = _load_matching_online(fss_cpu, "fss_modes_cpu_online.json")
    net_runs = {p: load(f"fss_net_{p}_cpu.json") for p, _ in NET_PROFILES}
    fss_md = fss_tables(
        fss_cpu,
        fss_cpu_on,
        net_runs=net_runs if all(net_runs.values()) else None,
    )
    fss_ablation_table(load("fss_ablation_cpu.json"))
    docs_bench = os.path.join(ROOT, "docs", "benchmarks.md")
    if fss_md:
        replace_block(
            docs_bench, "fss_bert_base", "\n".join(fss_md.splitlines()[:-1])
        )
        replace_block(
            docs_bench,
            "fss_sublayers",
            md_fss_sublayers(fss_cpu),
        )
    for d, tag in ((cpu, "cpu"), (gpu, "gpu")):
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
    prg_table()
    attribution_table()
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
    ring_md = ring_sweep_tables(load("ring_sweep.json"))
    if ring_md:
        replace_block(docs_bench, "ring_sweep", ring_md)
    fss_gpu = load("fss_modes_gpu.json")
    fss_gpu_on = (
        _load_matching_online(fss_gpu, "fss_modes_gpu_online.json")
        if fss_gpu
        else load("fss_modes_gpu_online.json")
    )
    fss_gpu_md = md_fss_gpu(
        fss_gpu,
        fss_cpu,
        fss_gpu_on,
        fss_cpu_on,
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
        write_provenance()
    fss_tpu = load("fss_modes_tpu.json")
    if fss_tpu and guard("fig:tpu_inline", variant_entries(fss_tpu)):
        prov_row(
            "fig:pareto / fig:systems (TPU)",
            "benchmark_fss_modes.py --device tpu",
            fss_tpu,
            fallback_file="results/fss_modes_tpu.json",
        )
        for k, _ in NET_VARIANTS:
            tm = (fss_tpu.get(k) or {}).get("models", {}).get("bert_base")
            if not (isinstance(tm, dict) and tm.get("block_time_s")):
                continue
            tpu_t = float(tm["block_time_s"])
            K = k.replace("_", " ").title().replace(" ", "")
            macro(f"TpuBertBase{K}BlockTimeS", f"{tpu_t:.2f}")
            cm = (
                ((fss_cpu or {}).get(k) or {})
                .get("models", {})
                .get("bert_base")
            )
            if isinstance(cm, dict) and cm.get("block_time_s") and tpu_t > 0:
                macro(
                    f"TpuBertBase{K}SpeedupX",
                    f"{float(cm['block_time_s']) / tpu_t:.1f}",
                )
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
    tput_tpu = load("throughput_tpu.json")
    if tput_cpu:
        tput_pre_md, tput_dec_md = throughput_tables(
            tput_cpu,
            name="throughput_cpu.json",
            extra_backends=[
                ("gpu", "Gpu", "cuda", "throughput_gpu.json", tput_gpu),
                ("tpu", "Tpu", "tpu", "throughput_tpu.json", tput_tpu),
            ],
        )
    else:
        primary = tput_gpu or tput_tpu
        p_name = "throughput_gpu.json" if tput_gpu else "throughput_tpu.json"
        extras = (
            [("tpu", "Tpu", "tpu", "throughput_tpu.json", tput_tpu)]
            if tput_gpu and tput_tpu
            else []
        )
        tput_pre_md, tput_dec_md = throughput_tables(
            primary, name=p_name, extra_backends=extras
        )
    if tput_pre_md:
        replace_block(docs_bench, "throughput_prefill", tput_pre_md)
    if tput_dec_md:
        replace_block(docs_bench, "throughput_decode", tput_dec_md)
    multidevice_tables()
    hardware_tables()
    compile_tables()
    glue_tables()
    range_study_tables()
    llm_fidelity_tables()
    step_checkpoint_table()
    baseline_tables()
    fss_baseline_tables()
    decomp_external_table()
    ext128_provenance_check()
    ext128_md = ext128_tables()
    if ext128_md.get("cpu"):
        replace_block(docs_bench, "ext128_cpu", ext128_md["cpu"])
    pareto_d = load("fss_pareto_cpu.json")
    if pareto_d and guard("fig:pareto", variant_entries(pareto_d)):
        prov_row(
            "fig:pareto",
            "benchmark_fss_modes.py --variants <sweep>",
            pareto_d,
        )
    pareto_gpu_d = load("fss_pareto_gpu_online.json") or load(
        "fss_pareto_gpu.json"
    )
    if pareto_gpu_d and guard(
        "fig:pareto (GPU)", variant_entries(pareto_gpu_d)
    ):
        prov_row(
            "fig:pareto (GPU)",
            "benchmark_fss_modes.py --device cuda --online-only "
            "--variants <sweep>",
            pareto_gpu_d,
        )
    rw_pareto_d = load("real_weights_pareto_cpu.json")
    if rw_pareto_d:
        rw_p_entries = [
            (f"{m}:{v}", r.get("_env") or env_of(rw_pareto_d))
            for m, layers in rw_pareto_d.items()
            if not m.startswith("_") and isinstance(layers, dict)
            for e in layers.values()
            if isinstance(e, dict)
            for v, r in e.get("variants", {}).items()
        ]
        if guard("fig:pareto (real weights)", rw_p_entries):
            prov_row(
                "fig:pareto (Qwen3 L6)",
                "real_weights.py --models qwen3_06b --variants <sweep>",
                rw_pareto_d,
                entries=rw_p_entries,
            )
            q6 = (
                (rw_pareto_d.get("qwen3_06b") or {})
                .get("6", {})
                .get("variants", {})
            )
            curl_nmaes = [
                float(r["nmae"])
                for k, r in q6.items()
                if (k == "curl" or k.startswith("curl@"))
                and isinstance(r, dict)
                and r.get("nmae") is not None
            ]
            step_nmaes = [
                float(r["nmae"])
                for k, r in q6.items()
                if (k == "step" or k.startswith("step@"))
                and isinstance(r, dict)
                and r.get("nmae") is not None
            ]
            if curl_nmaes:
                macro("RwParetoQwenCurlMinNmae", f"{min(curl_nmaes):.2f}")
                macro("RwParetoQwenCurlMaxNmae", f"{max(curl_nmaes):.2f}")
            if step_nmaes:
                macro("RwParetoQwenStepMinNmae", f"{min(step_nmaes):.4f}")
                macro("RwParetoQwenStepMaxNmae", f"{max(step_nmaes):.4f}")
            st0 = q6.get("step")
            c3 = q6.get("curl@+3")
            if isinstance(st0, dict) and isinstance(c3, dict):
                if st0.get("time_s") is not None:
                    macro("RwParetoQwenStepDefaultS", f"{st0['time_s']:.1f}")
                if st0.get("nmae") is not None:
                    macro("RwParetoQwenStepDefaultNmae", f"{st0['nmae']:.4f}")
                if c3.get("time_s") is not None:
                    macro("RwParetoQwenCurlMaxResS", f"{c3['time_s']:.1f}")
                if c3.get("nmae") is not None:
                    macro("RwParetoQwenCurlMaxResNmae", f"{c3['nmae']:.2f}")
                if st0.get("nmae") and c3.get("nmae"):
                    macro(
                        "RwParetoQwenCurlMaxResVsStepX",
                        f"{c3['nmae'] / st0['nmae']:.0f}",
                    )
            sp0 = q6.get("spline")
            if not isinstance(sp0, dict):
                rw_cpu = load("real_weights_cpu.json")
                sp0 = (
                    ((rw_cpu or {}).get("qwen3_06b") or {})
                    .get("6", {})
                    .get("variants", {})
                    .get("spline")
                )
            if isinstance(sp0, dict):
                if sp0.get("time_s") is not None:
                    macro("RwParetoQwenSplineDefaultS", f"{sp0['time_s']:.1f}")
                if sp0.get("nmae") is not None:
                    macro(
                        "RwParetoQwenSplineDefaultNmae",
                        f"{sp0['nmae']:.4f}",
                    )
                if sp0.get("nmae") and isinstance(c3, dict) and c3.get("nmae"):
                    macro(
                        "RwParetoQwenCurlMaxResVsSplineX",
                        f"{c3['nmae'] / sp0['nmae']:.0f}",
                    )
    audit_macros()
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

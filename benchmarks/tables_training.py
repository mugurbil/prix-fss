#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Training table and convergence-curve data from benchmark_training.py.

  render(results)
      LaTeX rows for `tabular(COLSPEC, ...)`, header first; column order is
      explicit in the header.
  render_tabular(results, ...)
      Complete \begin{tabular}...\end{tabular}.
  render_md(results, ...)
      The same table in Markdown (docs).
  macros(results)
      {macro_name: value} for paper/tables/macros.
  curves(results)
      {model: {system: {step, epoch, train_loss, test_acc}}}.

Model labels come from the result (`label`, derived from the model definitions
by benchmark_training.model_label). `provenance.assert_consistent` is applied
to every PriX result (one code version, one config per row, cryptographic
PRG); a result without its `_env` record raises ProvenanceError.
"""

import json
import os
import sys

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import provenance  # noqa: E402

MODEL_ORDER = ("logreg", "mlp", "lenet")
_FAMILY = {"logreg": "LogReg", "mlp": "MLP", "lenet": ""}
SYSTEMS = ("prix", "plaintext", "crypten")

COLSPEC = "lrrrrrr"
HEADER = (
    "Model",
    "PriX acc (\\%)",
    "Plaintext acc (\\%)",
    "CrypTen acc (\\%)",
    "PriX s/step",
    "CrypTen s/step",
    "Speedup (CrypTen / PriX)",
)
HEADER_MD = (
    "Model",
    "PriX acc (%)",
    "Plaintext acc (%)",
    "CrypTen acc (%)",
    "PriX s/step",
    "CrypTen s/step",
    "Speedup (CrypTen / PriX)",
)


def _load(results):
    if isinstance(results, (str, os.PathLike)):
        with open(results) as f:
            return json.load(f)
    return results


def _models(d):
    seen = [
        m
        for m in MODEL_ORDER
        if m in d.get("prix", {})
        or m in d.get("plaintext", {})
        or m in (d.get("crypten") or {})
    ]
    return seen


def label(d, model):
    """Return the human-readable architecture label for `model`."""
    for s in SYSTEMS:
        r = (d.get(s) or {}).get(model)
        if isinstance(r, dict) and r.get("label"):
            return r["label"]
    lab = (d.get("_meta", {}).get("models") or {}).get(model)
    return lab or model


def _tex(s):
    return s.replace("→", "$\\to$").replace("×", "$\\times$")


def display_name(d, model, tex=True):
    """Return the formatted display name for `model` (LaTeX or Markdown)."""
    lab = label(d, model)
    fam = _FAMILY.get(model, model)
    s = f"{fam} ({lab})" if fam else lab
    return _tex(s) if tex else s


def _acc(r):
    if not isinstance(r, dict):
        return None
    return r.get("test_acc")


def _time(r):
    if not isinstance(r, dict):
        return None
    return r.get("time_s") or r.get("train_step_time_s")


def check(d):
    """Assert provenance consistency over PriX results in a training file."""
    entries = [
        (f"prix/{k}", v.get("_env"))
        for k, v in (d.get("prix") or {}).items()
        if isinstance(v, dict) and not k.startswith("_")
    ]
    if not entries:
        return None
    if any(e is None for _, e in entries):
        raise provenance.ProvenanceError(
            "[tab:training] result without a per-result _env; "
            "rerun benchmark_training.py"
        )
    return provenance.assert_consistent(entries, "tab:training")


def rows(d):
    """Extract (model, prix_acc, plain_acc, crypten_acc, prix_s, crypten_s)."""
    p, pl = d.get("prix") or {}, d.get("plaintext") or {}
    c = d.get("crypten") or {}
    out = []
    for m in _models(d):
        pr = p.get(m)
        out.append(
            (
                m,
                _acc(pr),
                _acc(pl.get(m)),
                _acc(c.get(m)),
                _time(pr),
                _time(c.get(m)),
            )
        )
    return out


def _f_acc(a):
    return "--" if a is None else f"{100 * a:.2f}"


def _f_s(t):
    return "--" if not t else f"{t:.3f}"


def _f_sp(pt, ct, tex=True):
    if not (pt and ct):
        return "--" if tex else "n/a"
    return f"{ct / pt:.2f}$\\times$" if tex else f"{ct / pt:.2f}x"


def render(results):
    r"""Render LaTeX rows (header, \midrule, model rows) for `tabular`."""
    d = _load(results)
    check(d)
    lines = [" & ".join(HEADER) + " \\\\", "\\midrule"]
    for m, pa, pla, ca, pt, ct in rows(d):
        lines.append(
            " & ".join(
                [
                    display_name(d, m),
                    _f_acc(pa),
                    _f_acc(pla),
                    _f_acc(ca),
                    _f_s(pt),
                    _f_s(ct),
                    _f_sp(pt, ct),
                ]
            )
            + " \\\\"
        )
    tb = (d.get("prix") or {}).get("tiny_bert_block")
    if isinstance(tb, dict) and tb.get("time_s"):
        lines.append(
            f"Tiny BERT block ($L={tb.get('seq_len')}, d={tb.get('d_model')}$) "
            f"& -- & -- & -- & {tb['time_s']:.3f} & -- & -- \\\\"
        )
    return "\n".join(lines) + "\n"


def render_tabular(results):
    """Render a complete LaTeX tabular environment for training results."""
    body = render(results)
    return (
        "\\begin{tabular}{"
        + COLSPEC
        + "}\n\\toprule\n"
        + body
        + "\\bottomrule\n\\end{tabular}\n"
    )


def render_md(results):
    """Render the training results table in Markdown."""
    d = _load(results)
    check(d)
    hdr = HEADER_MD
    md = ["| " + " | ".join(hdr) + " |", "|---|" + "---:|" * (len(hdr) - 1)]
    for m, pa, pla, ca, pt, ct in rows(d):
        md.append(
            "| "
            + " | ".join(
                [
                    display_name(d, m, tex=False),
                    _f_acc(pa),
                    _f_acc(pla),
                    _f_acc(ca),
                    _f_s(pt),
                    _f_s(ct),
                    _f_sp(pt, ct, tex=False),
                ]
            )
            + " |"
        )
    return "\n".join(md)


def macros(results):
    """Build LaTeX macro dictionary for training timings and accuracies."""
    d = _load(results)
    out = {}
    p, c = d.get("prix") or {}, d.get("crypten") or {}
    for m, pa, pla, ca, pt, ct in rows(d):
        tag = f"Train{m.title()}"
        po = (p.get(m) or {}).get("online_time_s")
        if pt:
            out[f"{tag}PrixS"] = f"{pt:.3f}"
        if po:
            out[f"{tag}PrixOnlineS"] = f"{po:.3f}"
        if ct:
            out[f"{tag}CryptenS"] = f"{ct:.3f}"
            if pt:
                out[f"{tag}SpX"] = f"{ct / pt:.2f}"
            if po:
                out[f"{tag}SpOnlineX"] = f"{ct / po:.2f}"
        for key, a in (("PrixAcc", pa), ("PlainAcc", pla), ("CryptenAcc", ca)):
            if a is not None:
                out[f"{tag}{key}"] = f"{100 * a:.2f}"
    tb = p.get("tiny_bert_block")
    if isinstance(tb, dict) and tb.get("time_s"):
        out["TrainTinyBertPrixS"] = f"{tb['time_s']:.3f}"
    del c
    return out


def curves(results):
    """Extract per-model, per-system training convergence series."""
    d = _load(results)
    out = {}
    for m in _models(d):
        entry = {"label": label(d, m)}
        for s in SYSTEMS:
            r = (d.get(s) or {}).get(m)
            if not isinstance(r, dict) or not r.get("curve"):
                continue
            cv = r["curve"]
            entry[s] = {
                k: [pt.get(k) for pt in cv]
                for k in ("step", "epoch", "train_loss", "test_acc")
            }
        out[m] = entry
    return out


def plot_curves(results, path, metric="test_acc"):
    """Optional matplotlib figure: one panel per model, one line per system."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cv = curves(results)
    fig, axes = plt.subplots(
        1, max(1, len(cv)), figsize=(4 * max(1, len(cv)), 3), squeeze=False
    )
    for ax, (_m, e) in zip(axes[0], cv.items(), strict=True):
        for s in SYSTEMS:
            if s in e:
                xs = [
                    x
                    for x, y in zip(e[s]["epoch"], e[s][metric], strict=True)
                    if y is not None
                ]
                ys = [y for y in e[s][metric] if y is not None]
                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    ms=3,
                    label={
                        "prix": "PriX",
                        "plaintext": "Plaintext",
                        "crypten": "CrypTen",
                    }[s],
                )
        ax.set_title(e["label"])
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric.replace("_", " "))
        ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


FINETUNE_MODE_ORDER = (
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
FINETUNE_MODE_NAMES = {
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
FINETUNE_COLSPEC = "lllrrrrrrrr"
FINETUNE_STEP_COLSPEC = "llrrrrrrrr"
FINETUNE_HEADER = (
    "Model",
    "Regime",
    "Preset",
    "MPC acc (\\%)",
    "Plain acc (\\%)",
    "Rounds",
    "Online MB",
    "Key GB",
    "s/step",
    "Peak tok/min",
    "Pipe $\\times$",
)
FINETUNE_STEP_HEADER = (
    "Model",
    "Regime",
    "MPC acc (\\%)",
    "Plain acc (\\%)",
    "Rounds",
    "Online MB",
    "Key GB",
    "s/step",
    "Peak tok/min",
    "Pipe $\\times$",
)
FINETUNE_HEADER_MD = (
    "Model",
    "Regime",
    "Preset",
    "MPC acc (%)",
    "Plain acc (%)",
    "Rounds",
    "Online MB (1P)",
    "Key GB (1P)",
    "s/step",
    "Peak tok/min",
    "Pipe speedup",
)


def finetune_entries(d):
    """Collect `(mode_key, _env)` across PriX fine-tuning results."""
    entries = []
    for mode, me in ((d or {}).get("prix") or {}).items():
        if mode.startswith("_") or not isinstance(me, dict):
            continue
        entries.append((mode, me.get("_env")))
        for mod_dict in (me.get("models") or {}).values():
            if not isinstance(mod_dict, dict):
                continue
            for reg_res in mod_dict.values():
                if isinstance(reg_res, dict):
                    entries.append((mode, reg_res.get("_env")))
    return entries


def check_finetune(d):
    """Assert provenance consistency over PriX fine-tuning results."""
    entries = finetune_entries(d)
    if not entries:
        return None
    if any(e is None for _, e in entries):
        raise provenance.ProvenanceError(
            "[tab:training_finetune] result without a per-result _env; "
            "rerun benchmark_finetuning.py"
        )
    return provenance.assert_consistent(entries, "tab:training_finetune")


def _finetune_rows(d, exclude_modes=(), include_modes=None):
    excl = set(exclude_modes or ())
    incl = set(include_modes) if include_modes is not None else None
    prix_d = (d or {}).get("prix") or {}
    plain_d = (d or {}).get("plaintext") or {}
    modes = [
        m
        for m in FINETUNE_MODE_ORDER
        if m in prix_d and m not in excl and (incl is None or m in incl)
    ] + [
        m
        for m in prix_d
        if not m.startswith("_")
        and m not in FINETUNE_MODE_ORDER
        and m not in excl
        and (incl is None or m in incl)
    ]
    models_seen = []
    for m in modes:
        for m_name in prix_d[m].get("models") or {}:
            if m_name not in models_seen:
                models_seen.append(m_name)

    rows = []
    for m_name in models_seen:
        for regime in ("lora", "full"):
            plain_acc = ((plain_d.get(m_name) or {}).get(regime) or {}).get(
                "test_acc"
            )
            for mode in modes:
                r = ((prix_d[mode].get("models") or {}).get(m_name) or {}).get(
                    regime
                )
                if not isinstance(r, dict):
                    continue
                rows.append((m_name, regime, mode, r, plain_acc))
    return rows


def render_finetune(
    results, exclude_modes=(), include_modes=None, omit_preset_col=False
):
    """Render LaTeX rows for `training_finetune.tex`."""
    d = _load(results)
    check_finetune(d)
    rows = _finetune_rows(
        d, exclude_modes=exclude_modes, include_modes=include_modes
    )
    if not rows:
        return ""
    hdr = FINETUNE_STEP_HEADER if omit_preset_col else FINETUNE_HEADER
    lines = [" & ".join(hdr) + " \\\\", "\\midrule"]
    for m_name, regime, mode, r, plain_acc in rows:
        m_tex = m_name.replace("_", "\\_")
        reg_lbl = "LoRA" if regime == "lora" else "Full"
        rds = f"{int(r['rounds']):,}" if r.get("rounds") is not None else "--"
        mb = (
            f"{r['online_bytes_1p'] / 1e6:.1f}"
            if r.get("online_bytes_1p") is not None
            else "--"
        )
        kgb = (
            f"{r['key_bytes_1p_l128'] / 1e9:.1f}"
            if r.get("key_bytes_1p_l128") is not None
            else "--"
        )
        tpm = (
            f"{r['peak_tokens_per_min']:,.0f}"
            if r.get("peak_tokens_per_min")
            else "--"
        )
        px = (
            f"{r['pipeline_speedup']:.2f}$\\times$"
            if r.get("pipeline_speedup")
            else "--"
        )
        cells = [f"\\texttt{{{m_tex}}}", reg_lbl]
        if not omit_preset_col:
            cells.append(FINETUNE_MODE_NAMES.get(mode, mode))
        cells.extend(
            [
                _f_acc(r.get("test_acc")),
                _f_acc(plain_acc),
                rds,
                mb,
                kgb,
                _f_s(r.get("time_s")),
                tpm,
                px,
            ]
        )
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def render_finetune_md(results):
    """Render Markdown table for `docs/benchmarks.md` §3.2."""
    d = _load(results)
    check_finetune(d)
    rows = _finetune_rows(d)
    if not rows:
        return ""
    hdr = FINETUNE_HEADER_MD
    md = ["| " + " | ".join(hdr) + " |", "|---|---|---|" + "---:|" * 8]
    for m_name, regime, mode, r, plain_acc in rows:
        reg_lbl = "LoRA" if regime == "lora" else "Full"
        rds = f"{int(r['rounds']):,}" if r.get("rounds") is not None else "--"
        mb = (
            f"{r['online_bytes_1p'] / 1e6:.1f}"
            if r.get("online_bytes_1p") is not None
            else "--"
        )
        kgb = (
            f"{r['key_bytes_1p_l128'] / 1e9:.1f}"
            if r.get("key_bytes_1p_l128") is not None
            else "--"
        )
        tpm = (
            f"**{r['peak_tokens_per_min']:,.1f}**"
            if r.get("peak_tokens_per_min")
            else "--"
        )
        px = (
            f"{r['pipeline_speedup']:.2f}x"
            if r.get("pipeline_speedup")
            else "--"
        )
        md.append(
            "| "
            + " | ".join(
                [
                    f"`{m_name}`",
                    reg_lbl,
                    FINETUNE_MODE_NAMES.get(mode, mode),
                    _f_acc(r.get("test_acc")),
                    _f_acc(plain_acc),
                    rds,
                    mb,
                    kgb,
                    _f_s(r.get("time_s")),
                    tpm,
                    px,
                ]
            )
            + " |"
        )
    return "\n".join(md)


def finetune_macros(results):
    """Build LaTeX macro dictionary for Transformer fine-tuning results."""
    d = _load(results)
    out = {}
    by_key = {}
    for m_name, regime, mode, r, _ in _finetune_rows(d):
        by_key[(m_name, regime, mode)] = r
        m_tag = "".join(p.capitalize() for p in m_name.split("_") if p)
        tag = f"Ft{m_tag}{regime.capitalize()}{mode.capitalize()}"
        if r.get("test_acc") is not None:
            out[f"{tag}Acc"] = _f_acc(r["test_acc"])
        if r.get("rounds") is not None:
            out[f"{tag}Rounds"] = f"{int(r['rounds']):,}"
        if r.get("key_bytes_1p_l128") is not None:
            out[f"{tag}KeyGB"] = f"{r['key_bytes_1p_l128'] / 1e9:.1f}"
        if r.get("peak_tokens_per_min"):
            out[f"{tag}TokMin"] = f"{r['peak_tokens_per_min']:,.0f}"
        if r.get("time_s"):
            out[f"{tag}StepS"] = f"{r['time_s']:.3f}"
        if r.get("pipeline_speedup"):
            out[f"{tag}PipeX"] = f"{r['pipeline_speedup']:.2f}"

    # Headline fine-tuning macros (prefer bert_small, else tiny_bert)
    pref_model = (
        "bert_small"
        if any(m == "bert_small" for m, _, _ in by_key)
        else "tiny_bert"
    )
    if by_key:
        p_tex = pref_model.replace("_", "\\_")
        out["FtModel"] = f"\\texttt{{{p_tex}}}"
        net_names = {
            "local": "loopback",
            "lan": "LAN",
            "lan1g": "1G LAN",
            "wan": "WAN",
        }
        first_r = next(
            (r for _, _, _, r, _ in _finetune_rows(d) if isinstance(r, dict)),
            {},
        )
        net_key = (
            first_r.get("net")
            or ((d.get("_meta") or {}).get("args") or {}).get("net")
            or "wan"
        )
        out["FtNet"] = net_names.get(net_key, str(net_key))
    for mode in ("spline", "sigma", "step", "crypten"):
        m_cap = mode.capitalize()
        for regime in ("lora", "full"):
            r = by_key.get((pref_model, regime, mode))
            if not r:
                continue
            r_cap = regime.capitalize()
            if r.get("test_acc") is not None:
                out[f"Ft{m_cap}{r_cap}Acc"] = _f_acc(r["test_acc"])
            if r.get("rounds") is not None:
                out[f"Ft{m_cap}{r_cap}Rounds"] = f"{int(r['rounds']):,}"
            if r.get("key_bytes_1p_l128") is not None:
                out[f"Ft{m_cap}{r_cap}KeyGB"] = (
                    f"{r['key_bytes_1p_l128'] / 1e9:.1f}"
                )
            if r.get("peak_tokens_per_min"):
                out[f"Ft{m_cap}{r_cap}TokMin"] = (
                    f"{r['peak_tokens_per_min']:,.0f}"
                )
            if r.get("pipeline_speedup"):
                out[f"Ft{m_cap}{r_cap}PipeX"] = f"{r['pipeline_speedup']:.2f}"
    r_lora = by_key.get((pref_model, "lora", "spline"))
    r_full = by_key.get((pref_model, "full", "spline"))
    if (
        r_lora
        and r_full
        and r_lora.get("online_bytes_1p")
        and r_full.get("online_bytes_1p")
    ):
        out["FtLoraVsFullOnlineX"] = (
            f"{r_full['online_bytes_1p'] / r_lora['online_bytes_1p']:.1f}"
        )
    for mode in ("step", "crypten"):
        r_m = by_key.get((pref_model, "lora", mode))
        m_cap = mode.capitalize()
        if (
            r_lora
            and r_m
            and r_lora.get("online_bytes_1p")
            and r_m.get("online_bytes_1p")
        ):
            out[f"Ft{m_cap}VsSplineOnlineX"] = (
                f"{r_m['online_bytes_1p'] / r_lora['online_bytes_1p']:.1f}"
            )
        if (
            r_lora
            and r_m
            and r_lora.get("key_bytes_1p_l128")
            and r_m.get("key_bytes_1p_l128")
        ):
            out[f"FtSplineVs{m_cap}KeyX"] = (
                f"{r_lora['key_bytes_1p_l128'] / r_m['key_bytes_1p_l128']:.1f}"
            )
    r_sig_lora = by_key.get((pref_model, "lora", "sigma"))
    r_step_lora = by_key.get((pref_model, "lora", "step"))
    if (
        r_sig_lora
        and r_step_lora
        and r_sig_lora.get("key_bytes_1p_l128")
        and r_step_lora.get("key_bytes_1p_l128")
    ):
        r_key = (
            r_sig_lora["key_bytes_1p_l128"] / r_step_lora["key_bytes_1p_l128"]
        )
        out["FtSigmaVsStepKeyX"] = f"{r_key:.1f}"
    if (
        r_sig_lora
        and r_step_lora
        and r_sig_lora.get("online_bytes_1p")
        and r_step_lora.get("online_bytes_1p")
    ):
        r_on = r_step_lora["online_bytes_1p"] / r_sig_lora["online_bytes_1p"]
        out["FtStepVsSigmaOnlineX"] = (
            f"{r_on:.2f}" if r_on < 1.05 else f"{r_on:.1f}"
        )
    for mode in ("sigma", "step", "crypten"):
        rl = by_key.get((pref_model, "lora", mode))
        rf = by_key.get((pref_model, "full", mode))
        if (
            rl
            and rf
            and rl.get("online_bytes_1p")
            and rf.get("online_bytes_1p")
        ):
            m_cap = mode.capitalize()
            out[f"Ft{m_cap}LoraVsFullOnlineX"] = (
                f"{rf['online_bytes_1p'] / rl['online_bytes_1p']:.1f}"
            )
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    print(render_tabular(a.results))
    print(render_md(a.results))
    if a.plot:
        print(plot_curves(a.results, a.plot))

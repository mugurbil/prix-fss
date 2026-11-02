#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Training table and convergence-curve data from benchmark_training.py.

(Audit 2027, #11.)

  render(results, allow_insecure_prg=False)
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
to every PriX result (one code version, one config per row, cryptographic PRG
unless allow_insecure_prg).

Legacy files (pre-audit schema: no per-result `_env`, accuracy on the 64
training examples) raise ProvenanceError unless `allow_legacy=True`; their
accuracy columns are then marked as training-set accuracy.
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
_LEGACY_LABELS = {
    "logreg": "784→10",
    "mlp": "784→128→128→10",
    "lenet": "LeNet 1×28×28→10",
}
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


def _is_legacy(d):
    p = d.get("prix", {})
    return any(
        isinstance(v, dict) and "train_acc" in v and "_env" not in v
        for v in p.values()
    )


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
    return lab or _LEGACY_LABELS.get(model, model)


def _tex(s):
    return s.replace("→", "$\\to$").replace("×", "$\\times$")


def display_name(d, model, tex=True):
    """Return the formatted display name for `model` (LaTeX or Markdown)."""
    lab = label(d, model)
    fam = _FAMILY.get(model, model)
    s = f"{fam} ({lab})" if fam else lab
    return _tex(s) if tex else s


def _acc(r, legacy, plain=False):
    if not isinstance(r, dict):
        return None
    if legacy:
        return r.get("plain_train_acc" if plain else "train_acc")
    return r.get("test_acc")


def _time(r):
    if not isinstance(r, dict):
        return None
    return r.get("time_s") or r.get("train_step_time_s")


def check(d, allow_insecure_prg=False, allow_legacy=False):
    """Assert provenance consistency over PriX results in a training file."""
    entries = [
        (f"prix/{k}", v.get("_env"))
        for k, v in (d.get("prix") or {}).items()
        if isinstance(v, dict) and not k.startswith("_")
    ]
    if not entries:
        return None
    legacy = _is_legacy(d)
    if legacy and not allow_legacy:
        raise provenance.ProvenanceError(
            "[tab:training] legacy result file "
            "(no per-result _env; accuracy on 64 training examples); "
            "rerun benchmark_training.py"
        )
    return provenance.assert_consistent(
        entries,
        "tab:training",
        allow_insecure_prg=allow_insecure_prg,
        allow_mixed=legacy,
    )


def rows(d, legacy=None):
    """Extract (model, prix_acc, plain_acc, crypten_acc, prix_s, crypten_s)."""
    legacy = _is_legacy(d) if legacy is None else legacy
    p, pl = d.get("prix") or {}, d.get("plaintext") or {}
    c = d.get("crypten") or {}
    out = []
    for m in _models(d):
        pr = p.get(m)
        plain = (
            _acc(pl.get(m), False) if not legacy else _acc(pr, True, plain=True)
        )
        out.append(
            (
                m,
                _acc(pr, legacy),
                plain,
                _acc(c.get(m), False),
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


def render(results, allow_insecure_prg=False, allow_legacy=False):
    r"""Render LaTeX rows (header, \midrule, model rows) for `tabular`."""
    d = _load(results)
    check(d, allow_insecure_prg, allow_legacy)
    legacy = _is_legacy(d)
    hdr = list(HEADER)
    if legacy:
        hdr[1:4] = [h.replace("acc", "train acc") for h in hdr[1:4]]
    lines = [" & ".join(hdr) + " \\\\", "\\midrule"]
    for m, pa, pla, ca, pt, ct in rows(d, legacy):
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


def render_tabular(results, allow_insecure_prg=False, allow_legacy=False):
    """Render a complete LaTeX tabular environment for training results."""
    body = render(results, allow_insecure_prg, allow_legacy)
    return (
        "\\begin{tabular}{"
        + COLSPEC
        + "}\n\\toprule\n"
        + body
        + "\\bottomrule\n\\end{tabular}\n"
    )


def render_md(results, allow_insecure_prg=False, allow_legacy=False):
    """Render the training results table in Markdown."""
    d = _load(results)
    check(d, allow_insecure_prg, allow_legacy)
    legacy = _is_legacy(d)
    hdr = list(HEADER_MD)
    if legacy:
        hdr[1:4] = [h.replace("acc", "train acc") for h in hdr[1:4]]
    md = ["| " + " | ".join(hdr) + " |", "|---|" + "---:|" * (len(hdr) - 1)]
    for m, pa, pla, ca, pt, ct in rows(d, legacy):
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
    legacy = _is_legacy(d)
    out = {}
    p, c = d.get("prix") or {}, d.get("crypten") or {}
    for m, pa, pla, ca, pt, ct in rows(d, legacy):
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
            if a is not None and not legacy:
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


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--allow-insecure-prg", action="store_true")
    ap.add_argument("--allow-legacy", action="store_true")
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    print(render_tabular(a.results, a.allow_insecure_prg, a.allow_legacy))
    print(render_md(a.results, a.allow_insecure_prg, a.allow_legacy))
    if a.plot:
        print(plot_curves(a.results, a.plot))

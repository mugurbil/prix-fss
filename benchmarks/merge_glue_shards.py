#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Merge per-shard result files of `benchmark_glue.py --out-dir DIR`.

(Audit 2027, study 2.)

For every (model, sample tag, seq_len, variant[, repeat]) group it:
  - checks that the shards are 0..K-1 of ONE K, cover disjoint rows, and come
    from ONE code version (provenance.code_id) and ONE resolved config
    (cfg_hash); refuses otherwise unless --allow-mixed,
  - concatenates labels / fp32 reference logits / MPC logits and recomputes
    accuracy, F1, MPC-vs-plaintext agreement, finite fraction, logit MAE /
    NMAE, Wilson 95% CIs (accuracy, plaintext accuracy, agreement) and an
    exact McNemar test (two-sided binomial test on the discordant pairs) of
    MPC correctness vs plaintext correctness,
  - sums the per-layer error accumulators (`layer_acc`) and derives
    layer_mae_all, layer_bias_all, layer_nmae_all, layer_cls_mae.

Usage:
  python benchmarks/merge_glue_shards.py benchmarks/results/glue_full/*.json
  python benchmarks/merge_glue_shards.py \
      --in-dir benchmarks/results/glue_full \
      --out benchmarks/results/glue_full_<cpu>.json

The statistics helpers (wilson_ci, mcnemar_exact, f1_binary,
classification_metrics, layer_*) are pure numpy and are also used by
benchmark_glue.py for its per-shard summaries.
"""

import argparse
import datetime
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

Z95 = 1.959963984540054
LAYER_FIELDS = (
    "sum_abs",
    "sum_signed",
    "sum_absref",
    "count",
    "cls_sum_abs",
    "cls_sum_signed",
    "cls_sum_absref",
    "cls_count",
    "nonfinite",
)


# ----------------------------------------------------------------- statistics
def wilson_ci(k, n, z=Z95):
    """Wilson score interval for k/n; returns (nan, nan) when n == 0."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value for discordant pairs (b, c)."""
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return float(min(1.0, 2.0 * tail))


def f1_binary(preds, labels):
    """Compute binary F1 score from predictions and ground-truth labels."""
    preds, labels = np.asarray(preds), np.asarray(labels)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def _ci(k, n):
    lo, hi = wilson_ci(k, n)
    return [lo, hi]


def classification_metrics(
    labels, ref_logits, mpc_logits, kind="bert", num_labels=None
):
    """Compute accuracy, agreement, and logit-error metrics vs fp32 logits.

    When `kind == "vit"`, `labels` are ignored (no ground truth; finding #17):
    only agreement metrics are reported and task_acc / plaintext_acc are None.
    """
    ref_logits = np.asarray(ref_logits, dtype=np.float64)
    mpc_logits = np.asarray(mpc_logits, dtype=np.float64)
    n = int(len(ref_logits))
    finite = (
        np.all(np.isfinite(mpc_logits), axis=-1) if n else np.zeros(0, bool)
    )
    plain_preds = np.argmax(ref_logits, axis=-1) if n else np.zeros(0, np.int64)
    mpc_preds = (
        np.where(
            finite,
            np.argmax(
                np.nan_to_num(mpc_logits, nan=-1e9, posinf=1e30, neginf=-1e30),
                axis=-1,
            ),
            -1,
        )
        if n
        else np.zeros(0, np.int64)
    )
    agree_k = int(np.sum(mpc_preds == plain_preds))
    all_finite = bool(np.all(finite))
    err = np.abs(mpc_logits - ref_logits)
    out = {
        "n_samples": n,
        "agreement": agree_k / n if n else float("nan"),
        "agreement_k": agree_k,
        "agreement_ci95": _ci(agree_k, n),
        "finite_frac": float(np.mean(finite)) if n else float("nan"),
        "logit_mae": float(np.mean(err))
        if (n and all_finite)
        else float("nan"),
        "logit_nmae": float(
            np.mean(err) / max(np.mean(np.abs(ref_logits)), 1e-12)
        )
        if (n and all_finite)
        else float("nan"),
        "logit_max_err": float(np.max(err))
        if (n and all_finite)
        else float("nan"),
    }
    if kind == "vit":
        top5 = (
            np.argsort(np.nan_to_num(mpc_logits, nan=-1e9), axis=-1)[:, -5:]
            if n
            else np.zeros((0, 5), np.int64)
        )
        out.update(
            {
                "top5_agreement": float(
                    np.mean([plain_preds[i] in top5[i] for i in range(n)])
                )
                if n
                else float("nan"),
                "task_acc": None,
                "plaintext_acc": None,
                "labels_source": (
                    "none (agreement with argmax of the fp32 logits; "
                    "no ImageNet labels loaded)"
                ),
            }
        )
        return out
    labels = np.asarray(labels, dtype=np.int64)
    plain_ok, mpc_ok = plain_preds == labels, mpc_preds == labels
    k_plain, k_mpc = int(plain_ok.sum()), int(mpc_ok.sum())
    b = int(np.sum(plain_ok & ~mpc_ok))  # plaintext right, MPC wrong
    c = int(np.sum(~plain_ok & mpc_ok))  # plaintext wrong, MPC right
    out.update(
        {
            "plaintext_acc": k_plain / n if n else float("nan"),
            "plaintext_acc_ci95": _ci(k_plain, n),
            "task_acc": k_mpc / n if n else float("nan"),
            "task_acc_ci95": _ci(k_mpc, n),
            "acc_delta": (k_mpc - k_plain) / n if n else float("nan"),
            "plaintext_correct_k": k_plain,
            "task_correct_k": k_mpc,
            "mcnemar_b_plain_only": b,
            "mcnemar_c_mpc_only": c,
            "mcnemar_p": mcnemar_exact(b, c),
        }
    )
    if (num_labels or int(ref_logits.shape[-1] if n else 0)) == 2:
        out["plaintext_f1"] = f1_binary(plain_preds, labels)
        out["task_f1"] = f1_binary(mpc_preds, labels)
    return out


# ----------------------------------------------------- per-layer accumulators
def layer_acc_new(n_layers):
    """Initialize empty per-layer error accumulators for `n_layers`."""
    return {k: [0.0] * n_layers for k in LAYER_FIELDS} | {
        "max_abs": [0.0] * n_layers
    }


def layer_acc_update(acc, layer, h_got, h_ref, mask=None):
    """Add one batch of hidden states (b, T, d) for `layer`."""
    h_got = np.asarray(h_got, dtype=np.float64)
    h_ref = np.asarray(h_ref, dtype=np.float64)
    d = h_got - h_ref
    m = (
        np.ones(d.shape[:2], bool)
        if mask is None
        else np.asarray(mask).astype(bool)
    )
    m3 = np.broadcast_to(m[..., None], d.shape)
    fin = np.isfinite(d)
    sel = m3 & fin
    acc["nonfinite"][layer] += float(np.sum(m3 & ~fin))
    acc["sum_abs"][layer] += float(np.abs(d[sel]).sum())
    acc["sum_signed"][layer] += float(d[sel].sum())
    acc["sum_absref"][layer] += float(np.abs(h_ref[sel]).sum())
    acc["count"][layer] += float(sel.sum())
    if sel.any():
        acc["max_abs"][layer] = max(
            acc["max_abs"][layer], float(np.abs(d[sel]).max())
        )
    dc, rc, fc = (
        d[:, 0],
        h_ref[:, 0],
        fin[:, 0],
    )  # CLS / first token (always a real token)
    acc["cls_sum_abs"][layer] += float(np.abs(dc[fc]).sum())
    acc["cls_sum_signed"][layer] += float(dc[fc].sum())
    acc["cls_sum_absref"][layer] += float(np.abs(rc[fc]).sum())
    acc["cls_count"][layer] += float(fc.sum())
    return acc


def layer_acc_sum(accs):
    """Sum per-layer error accumulators across shards."""
    accs = [a for a in accs if a]
    if not accs:
        return None
    n = len(accs[0]["sum_abs"])
    out = layer_acc_new(n)
    for a in accs:
        if len(a["sum_abs"]) != n:
            raise ValueError("layer accumulators with different layer counts")
        for k in LAYER_FIELDS:
            out[k] = [
                x + y for x, y in zip(out[k], a.get(k, [0.0] * n), strict=True)
            ]
        out["max_abs"] = [
            max(x, y)
            for x, y in zip(
                out["max_abs"], a.get("max_abs", [0.0] * n), strict=True
            )
        ]
    return out


def layer_fields(acc):
    """Compute per-layer MAE, bias, NMAE, and CLS metrics from sums."""
    if not acc:
        return {}

    def div(a, b):
        return [
            float(x / y) if y else float("nan")
            for x, y in zip(a, b, strict=True)
        ]

    tot = [c + nf for c, nf in zip(acc["count"], acc["nonfinite"], strict=True)]
    return {
        "layer_mae_all": div(acc["sum_abs"], acc["count"]),
        "layer_bias_all": div(acc["sum_signed"], acc["count"]),
        "layer_nmae_all": div(acc["sum_abs"], acc["sum_absref"]),
        "layer_max_abs_all": list(acc["max_abs"]),
        "layer_cls_mae": div(acc["cls_sum_abs"], acc["cls_count"]),
        "layer_cls_bias": div(acc["cls_sum_signed"], acc["cls_count"]),
        "layer_cls_nmae": div(acc["cls_sum_abs"], acc["cls_sum_absref"]),
        "layer_nonfinite_frac": div(acc["nonfinite"], tot),
    }


# -------------------------------------------------------------------- merging
class MergeError(RuntimeError):
    """Raised when GLUE shard files cannot be merged consistently."""


def group_key(doc):
    """Return the grouping key tuple for a shard document."""
    return (
        doc["model"],
        doc["sample_tag"],
        int(doc["seq_len"]),
        doc["variant"],
        int(doc.get("repeat", 0)),
    )


def run_tag(model, stag, seq):
    """Format the run tag string for a model, sample tag, and seq length."""
    return f"{model}_{stag}_s{seq}"


def merge_group(docs, allow_mixed=False):
    """Merge shard documents of one (model, sample, seq, variant, repeat)."""
    import provenance

    docs = sorted(docs, key=lambda d: d["shard"]["index"])
    ks = {d["shard"]["num_shards"] for d in docs}
    idx = [d["shard"]["index"] for d in docs]
    name = "/".join(map(str, group_key(docs[0])))
    if len(ks) != 1:
        raise MergeError(
            f"{name}: shards from different --num-shards {sorted(ks)}"
        )
    k = ks.pop()
    if idx != list(range(k)):
        raise MergeError(
            f"{name}: have shards {idx}, need 0..{k - 1} exactly once"
        )
    errs = [d for d in docs if "error" in d.get("result", {})]
    if errs:
        failed_idx = [d["shard"]["index"] for d in errs]
        first_err = errs[0]["result"]["error"]
        raise MergeError(f"{name}: shard(s) {failed_idx} failed: {first_err}")
    rows = [r for d in docs for r in d["rows"]]
    if len(set(rows)) != len(rows):
        raise MergeError(f"{name}: shards overlap")
    envs = [d["result"].get("_env") or {} for d in docs]
    codes = {provenance.code_id(e) for e in envs}
    hashes = {e.get("cfg_hash") for e in envs}
    for field in ("batch_size", "calib", "per_layer_all", "n_total"):
        vals = {json.dumps(d.get(field), sort_keys=True) for d in docs}
        if len(vals) > 1 and not allow_mixed:
            raise MergeError(
                f"{name}: shards disagree on {field}: {sorted(vals)}"
            )
    if (
        len(codes) > 1 or len(hashes) > 1 or None in hashes
    ) and not allow_mixed:
        raise MergeError(
            f"{name}: shards from different code versions {sorted(codes)} or "
            f"config hashes {sorted(map(str, hashes))} "
            "(rerun, or pass --allow-mixed)"
        )
    if docs[0].get("n_total") is not None and len(rows) != docs[0]["n_total"]:
        raise MergeError(
            f"{name}: merged {len(rows)} rows, expected {docs[0]['n_total']}"
        )
    labels = (
        np.concatenate([np.asarray(d["labels"], dtype=np.int64) for d in docs])
        if docs[0].get("labels") is not None
        else None
    )
    ref = np.concatenate(
        [np.asarray(d["ref_logits"], dtype=np.float64) for d in docs]
    )
    mpc = np.concatenate(
        [np.asarray(d["mpc_logits"], dtype=np.float64) for d in docs]
    )
    kind = docs[0].get("kind", "bert")
    res = classification_metrics(
        labels, ref, mpc, kind=kind, num_labels=docs[0].get("num_labels")
    )
    acc = layer_acc_sum([d["result"].get("layer_acc") for d in docs])
    res.update(layer_fields(acc))
    res["layer_acc"] = acc
    r0 = docs[0]["result"]
    for f in (
        "layer_mae",
        "layer_nmae",
        "norm_prescale_bits",
        "rounds_per_batch",
        "online_bytes_1p_batch",
        "online_mb_per_sample",
        "plaintext_rel_err",
        "title",
        "calib",
    ):
        if f in r0:
            res[f] = r0[f]
    t = sum(float(d["result"].get("total_time_s", 0.0)) for d in docs)
    computed = sum(
        int(
            d["result"].get("computed_samples", d["result"].get("n_samples", 0))
        )
        for d in docs
    )
    res.update(
        {
            "batch_size": docs[0].get("batch_size"),
            "num_shards": k,
            "total_time_s_sum": t,
            "computed_samples": computed,
            "time_per_sample_s": t / computed if computed else float("nan"),
            "wall_time_s_max_shard": max(
                float(d["result"].get("total_time_s", 0.0)) for d in docs
            ),
            "resumed_batches": sum(
                int(d["result"].get("resumed_batches", 0)) for d in docs
            ),
            "_env": envs[0],
            "_shard_envs": [
                {
                    "shard": d["shard"]["index"],
                    "code": provenance.code_id(e),
                    "cfg_hash": e.get("cfg_hash"),
                    "host": e.get("host"),
                    "timestamp": e.get("timestamp"),
                    "affinity": e.get("affinity"),
                    "loadavg": e.get("loadavg"),
                    "PRIX_PIN_CORES": e.get("PRIX_PIN_CORES"),
                    "XLA_FLAGS": e.get("XLA_FLAGS"),
                }
                for d, e in zip(docs, envs, strict=True)
            ],
        }
    )
    if len(codes) > 1 or len(hashes) > 1:
        res["_mixed_provenance"] = {
            "codes": sorted(codes),
            "cfg_hashes": sorted(map(str, hashes)),
        }
    return res, labels, ref, rows


def merge(paths, allow_mixed=False):
    """Load and merge GLUE shard JSON files into a single summary dict."""
    groups = {}
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        if "shard" not in d or "variant" not in d:
            continue
        groups.setdefault(group_key(d), []).append(d)
    if not groups:
        raise MergeError("no shard files found")
    out = {
        "_meta": {
            "merged_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"
            ),
            "n_files": len(paths),
            "note": "per-variant provenance in variants[v]._env / _shard_envs",
        },
        "runs": {},
    }
    for key in sorted(groups):
        model, stag, seq, variant, rep = key
        docs = groups[key]
        res, labels, ref, rows = merge_group(docs, allow_mixed=allow_mixed)
        tag = run_tag(model, stag, seq)
        d0 = sorted(docs, key=lambda d: d["shard"]["index"])[0]
        entry = out["runs"].setdefault(
            tag,
            {
                "model": model,
                "sample_tag": stag,
                "seq_len": seq,
                "kind": d0.get("kind", "bert"),
                "sample": d0.get("sample"),
                "seed": d0.get("seed"),
                "split": d0.get("split", "validation"),
                "n_samples": len(rows),
                "meta": d0.get("meta"),
                "variants": {},
            },
        )
        if (
            "plaintext" not in entry
        ):  # the fp32 reference, identical for every variant
            if entry["kind"] == "vit":
                entry["plaintext"] = {"n_samples": len(rows), "task_acc": None}
            else:
                pp = np.argmax(ref, axis=-1)
                kp = int(np.sum(pp == labels))
                entry["plaintext"] = {
                    "n_samples": len(rows),
                    "acc": kp / len(rows),
                    "acc_ci95": _ci(kp, len(rows)),
                }
                if ref.shape[-1] == 2:
                    entry["plaintext"]["f1"] = f1_binary(pp, labels)
        vkey = variant if rep == 0 else f"{variant}#rep{rep}"
        entry["variants"][vkey] = res
    return out


def main():
    """Run the GLUE shard merger CLI."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "files",
        nargs="*",
        help="shard JSON files (default: all *.json in --in-dir)",
    )
    ap.add_argument(
        "--in-dir", default=os.path.join(HERE, "results", "glue_full")
    )
    ap.add_argument(
        "--out", default=None, help="default: results/glue_full_<cpu_slug>.json"
    )
    ap.add_argument(
        "--allow-mixed",
        action="store_true",
        help="merge shards from different code/config versions",
    )
    args = ap.parse_args()
    import provenance

    paths = args.files or sorted(glob.glob(os.path.join(args.in_dir, "*.json")))
    out_path = args.out or os.path.join(
        HERE, "results", f"glue_full_{provenance.cpu_slug()}.json"
    )
    doc = merge(paths, allow_mixed=args.allow_mixed)
    doc["_meta"]["cpu_slug"] = provenance.cpu_slug()
    doc["_meta"]["inputs"] = [os.path.relpath(p, HERE) for p in paths]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1)
    for tag, e in doc["runs"].items():
        pt = e["plaintext"]
        print(f"{tag}: n={e['n_samples']}  plaintext acc={pt.get('acc')}")
        for v, r in e["variants"].items():
            acc = r.get("task_acc")
            ci = r.get("task_acc_ci95") or [float("nan")] * 2
            last = (r.get("layer_nmae_all") or [float("nan")])[-1]
            acc_str = f"{acc:.4f}" if acc is not None else "  -   "
            print(
                f"  {v:16s} acc={acc_str} [{ci[0]:.3f},{ci[1]:.3f}]  "
                f"agree={r['agreement']:.4f}  "
                f"mcnemar_p={r.get('mcnemar_p', float('nan')):.3g}  "
                f"L_final_nmae={last:.4g}  shards={r['num_shards']}"
            )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
End-to-end downstream task accuracy and multi-layer error propagation benchmark for PriX.

Evaluates full 2-layer and 12-layer fine-tuned Hugging Face models across all PriX presets:
  - bert_tiny_sst2 : M-FAC/bert-tiny-finetuned-sst2 on SST-2 validation (2 layers, d=128)
  - bert_base_sst2 : textattack/bert-base-uncased-SST-2 on SST-2 validation (12 layers, d=768)
  - bert_base_mrpc : textattack/bert-base-uncased-MRPC on MRPC validation (12 layers, d=768)
  - bert_base_mnli : textattack/bert-base-uncased-MNLI on MNLI-matched validation (12 layers, d=768)
  - vit_b16        : google/vit-base-patch16-224 full 12-layer image classification (12 layers, d=768)

Tracks both:
  1. Downstream task metrics: Classification Accuracy, F1 score, Top-1 Agreement with FP32, Logit MAE/NMAE.
  2. Layer-by-layer error trajectory: Hidden-state MAE and NMAE after every layer l = 1..L.

Usage:
  JAX_PLATFORMS=cpu .venv/bin/python3 benchmarks/benchmark_glue.py --models bert_tiny_sst2 --max-samples 64
  JAX_PLATFORMS=cpu .venv/bin/python3 benchmarks/benchmark_glue.py --models bert_base_sst2,bert_base_mrpc --max-samples 0
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import prix  # noqa: E402
import prix.nn as nn  # noqa: E402
from prix.config import cfg  # noqa: E402
from benchmark_fss_modes import EXTRA_OVERRIDES, VARIANTS  # noqa: E402
from examples.llms.models import modern  # noqa: E402
from examples.llms.models.bert import BertForSequenceClassification  # noqa: E402
from examples.llms.models.hf_weights import (  # noqa: E402
    GLUE_MODELS,
    load_bert_classifier,
    load_glue_dataset,
    load_vit_classifier,
    set_weights,
)

ALL_VARIANTS = {k: v[:3] for k, v in VARIANTS.items()}
ALL_VARIANTS.update({"poly": ("poly", None, None), "crypten": ("crypten", None, None)})
DEFAULT_VARIANTS = ["default", "wave_det", "sigma", "sigma_ext", "curl", "shaft", "poly", "crypten"]


def _f1_binary(preds, labels):
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def _extract_weights(model):
    return {k: np.asarray(v, dtype=np.float32) for k, v in model.named_parameters()}


def _prepare_model_bundle(model_name, max_samples, seq_len):
    """Loads checkpoint and dataset once in the parent process and verifies plaintext parity."""
    import torch

    if model_name == "vit_b16":
        n_imgs = max_samples if (max_samples and max_samples > 0) else 64
        prix_model, x_emb, ref_logits, ref_hs, meta = load_vit_classifier(n_images=n_imgs)
        v_logits, v_hs = prix_model(x_emb[: min(4, n_imgs)], return_hidden_states=True)
        plain_rel = float(
            np.max(np.abs(np.asarray(v_logits, dtype=np.float64) - ref_logits[: min(4, n_imgs)]))
            / np.max(np.abs(ref_logits[: min(4, n_imgs)]))
        )
        labels = np.argmax(ref_logits, axis=-1).astype(np.int64)
        return {
            "kind": "vit",
            "model_name": model_name,
            "meta": meta,
            "weights": _extract_weights(prix_model),
            "raw_embeddings": x_emb,
            "attention_mask": None,
            "labels": labels,
            "ref_logits": ref_logits.astype(np.float64),
            "ref_hs_first": [h.astype(np.float64) for h in ref_hs],
            "plain_rel_err": plain_rel,
        }

    prix_model, tok, hf_model, meta = load_bert_classifier(model_name)
    df, cols = load_glue_dataset(meta["task"], max_samples=max_samples if (max_samples and max_samples > 0) else None)
    if len(cols) == 1:
        enc = tok(
            df[cols[0]].tolist(),
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="pt",
        )
    else:
        enc = tok(
            df[cols[0]].tolist(),
            df[cols[1]].tolist(),
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="pt",
        )

    ids = enc["input_ids"].numpy()
    tt = enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])).numpy()
    am = enc["attention_mask"].numpy()
    labels = df["label"].to_numpy(dtype=np.int64)

    ref_logits_list = []
    ref_hs_first = None
    bs_ref = 32
    with torch.no_grad():
        for i in range(0, len(ids), bs_ref):
            sub_enc = {k: v[i : i + bs_ref] for k, v in enc.items()}
            out = hf_model(**sub_enc, output_hidden_states=(i == 0))
            lg = out.logits.numpy()
            if meta["label_perm"] is not None:
                lg = lg[:, list(meta["label_perm"])]
            ref_logits_list.append(lg)
            if i == 0:
                ref_hs_first = [ out.hidden_states[layer_idx + 1].numpy().astype(np.float64) for layer_idx in range(meta["n_layers"]) ]
    ref_logits = np.concatenate(ref_logits_list, axis=0).astype(np.float64)
    del hf_model

    raw_emb = np.asarray(prix_model.compute_raw_embeddings(ids, tt), dtype=np.float32)
    check_n = min(4, len(ids))
    p_logits, _ = prix_model.forward_from_embeddings(
        raw_emb[:check_n], attention_mask=am[:check_n], return_hidden_states=True
    )
    plain_rel = float(
        np.max(np.abs(np.asarray(p_logits, dtype=np.float64) - ref_logits[:check_n]))
        / np.max(np.abs(ref_logits[:check_n]))
    )
    return {
        "kind": "bert",
        "model_name": model_name,
        "meta": meta,
        "weights": _extract_weights(prix_model),
        "raw_embeddings": raw_emb,
        "attention_mask": am,
        "labels": labels,
        "ref_logits": ref_logits,
        "ref_hs_first": ref_hs_first,
        "plain_rel_err": plain_rel,
    }


def _build_from_bundle(bundle):
    meta = bundle["meta"]
    if bundle["kind"] == "vit":
        mdl = modern.ViTClassifier(n_layers=meta["n_layers"], eps=meta["eps"])
    else:
        mdl = BertForSequenceClassification(
            vocab_size=30522,
            emb_size=meta["hidden_size"],
            seq_len=512,
            n_heads=meta["n_heads"],
            n_layers=meta["n_layers"],
            num_labels=meta["num_labels"],
            eps=meta["eps"],
        )
    set_weights(mdl, bundle["weights"])
    return mdl


def worker(args):
    bundle, variant, batch_size = args
    mode, lut, trunc = ALL_VARIANTS[variant]
    prix.set_mode(mode)
    if lut is not None:
        cfg.encoder.lut_indexing = lut
    if trunc is not None:
        cfg.encoder.truncation = trunc
    for k, v in EXTRA_OVERRIDES.get(variant, {}).items():
        setattr(cfg, k, v)

    mdl = _build_from_bundle(bundle)
    raw_emb = bundle["raw_embeddings"]
    am = bundle["attention_mask"]
    labels = bundle["labels"]
    ref_logits = bundle["ref_logits"]
    ref_hs_first = bundle["ref_hs_first"]
    n_total = len(raw_emb)
    b0 = min(batch_size, n_total)

    if bundle["kind"] == "vit":
        prescale = {
            k: v[1]
            for k, v in nn.calibrate_norm_prescale(mdl, raw_emb[:b0]).items()
            if v[1] > 0
        }
    else:
        prescale = {
            k: v[1]
            for k, v in nn.calibrate_norm_prescale(
                mdl, raw_emb[:b0], None, am[:b0]
            ).items()
            if v[1] > 0
        }

    mdl.encrypt()
    c = prix.comm.get()
    c.set_verbosity(True)

    mpc_logits_list = []
    layer_mae = None
    layer_nmae = None
    rounds_first = 0
    bytes_first = 0.0
    t_start = time.perf_counter()

    try:
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            xb = prix.array(raw_emb[start:end], src=0)
            amb = am[start:end] if am is not None else None
            is_first = start == 0
            if is_first:
                c.reset_communication_stats()

            if bundle["kind"] == "vit":
                out = mdl(xb, return_hidden_states=is_first)
            else:
                out = mdl.forward_from_embeddings(xb, attention_mask=amb, return_hidden_states=is_first)

            if is_first:
                logits_enc, hs_enc = out
                rounds_first = int(c.comm_rounds)
                bytes_first = float(c.comm_bytes)
                layer_mae = []
                layer_nmae = []
                for l_idx, h_enc in enumerate(hs_enc):
                    h_got = np.asarray(h_enc.reconstruct(), dtype=np.float64)
                    h_ref = ref_hs_first[l_idx][: (end - start)]
                    err_l = np.abs(h_got - h_ref)
                    layer_mae.append(float(err_l.mean()))
                    layer_nmae.append(float(err_l.mean() / max(np.abs(h_ref).mean(), 1e-12)))
            else:
                logits_enc = out

            logits_got = np.asarray(logits_enc.reconstruct(), dtype=np.float64)
            mpc_logits_list.append(logits_got)

        total_time_s = time.perf_counter() - t_start
        mpc_logits = np.concatenate(mpc_logits_list, axis=0)
        finite_mask = np.all(np.isfinite(mpc_logits), axis=-1)
        finite_frac = float(np.mean(finite_mask))

        plain_preds = np.argmax(ref_logits, axis=-1)
        mpc_preds = np.where(finite_mask, np.argmax(np.nan_to_num(mpc_logits, nan=-1e9), axis=-1), -1)

        plain_acc = float(np.mean(plain_preds == labels))
        task_acc = float(np.mean(mpc_preds == labels))
        agreement = float(np.mean(mpc_preds == plain_preds))

        err_logits = np.abs(mpc_logits - ref_logits)
        logit_mae = float(np.mean(err_logits)) if np.all(finite_mask) else float("nan")
        logit_nmae = (
            float(np.mean(err_logits) / max(np.mean(np.abs(ref_logits)), 1e-12))
            if np.all(finite_mask)
            else float("nan")
        )
        logit_max_err = float(np.max(err_logits)) if np.all(finite_mask) else float("nan")

        res = {
            "n_samples": int(n_total),
            "batch_size": int(batch_size),
            "plaintext_acc": plain_acc,
            "task_acc": task_acc,
            "acc_delta": float(task_acc - plain_acc),
            "agreement": agreement,
            "finite_frac": finite_frac,
            "logit_mae": logit_mae,
            "logit_nmae": logit_nmae,
            "logit_max_err": logit_max_err,
            "layer_mae": layer_mae,
            "layer_nmae": layer_nmae,
            "total_time_s": float(total_time_s),
            "time_per_sample_s": float(total_time_s / max(n_total, 1)),
            "rounds_per_batch": int(rounds_first),
            "online_bytes_1p_batch": float(bytes_first),
            "online_mb_per_sample": float(bytes_first / max(b0, 1) / 1e6),
            "plaintext_rel_err": float(bundle["plain_rel_err"]),
            "norm_prescale_bits": prescale,
        }
        if bundle["meta"].get("num_labels") == 2 and bundle["kind"] == "bert":
            res["plaintext_f1"] = _f1_binary(plain_preds, labels)
            res["task_f1"] = _f1_binary(mpc_preds, labels)
        if bundle["kind"] == "vit":
            top5_mpc = np.argsort(np.nan_to_num(mpc_logits, nan=-1e9), axis=-1)[:, -5:]
            res["top5_agreement"] = float(
                np.mean([plain_preds[i] in top5_mpc[i] for i in range(n_total)])
            )
        return res
    except Exception as e:  # noqa: BLE001
        return {
            "error": f"{type(e).__name__}: {e}"[:300],
            "n_samples": int(n_total),
            "total_time_s": float(time.perf_counter() - t_start),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--models",
        default="bert_tiny_sst2,bert_base_sst2,bert_base_mrpc,bert_base_mnli,vit_b16",
        help="Comma-separated list of models to evaluate",
    )
    ap.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help="Comma-separated list of PriX presets",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=128,
        help="Number of validation examples to evaluate (0 for full validation split)",
    )
    ap.add_argument("--batch-size", type=int, default=16, help="Batch size per MPC forward pass")
    ap.add_argument("--seq-len", type=int, default=64, help="Sequence length for BERT tasks")
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "glue_cpu.json"),
        help="Output JSON path (merged incrementally)",
    )
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out) as f:
            doc = json.load(f)
    else:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        doc = {
            "_meta": {
                "git": git,
                "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "platform": platform.platform(),
                "python": platform.python_version(),
            },
            "runs": {},
        }

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    for mname in models:
        tag = f"{mname}_n{args.max_samples if args.max_samples > 0 else 'full'}_s{args.seq_len if mname != 'vit_b16' else 197}"
        existing_variants = doc.get("runs", {}).get(tag, {}).get("variants", {})
        todo_variants = [v for v in variants if v not in existing_variants or "error" in existing_variants[v]]
        if not todo_variants:
            print(f"\n=== Skipping {tag} (all {len(variants)} variants already in {args.out}) ===", flush=True)
            continue
        print(f"\n=== Preparing {mname} (max_samples={args.max_samples}, seq_len={args.seq_len}) ===", flush=True)
        bundle = _prepare_model_bundle(mname, args.max_samples, args.seq_len)
        print(
            f"  Loaded {bundle['meta'].get('repo')}: N={len(bundle['raw_embeddings'])}, "
            f"plaintext_rel_err={bundle['plain_rel_err']:.2e}",
            flush=True,
        )
        entry = doc["runs"].setdefault(
            tag,
            {
                "model": mname,
                "meta": bundle["meta"],
                "seq_len": args.seq_len if mname != "vit_b16" else 197,
                "n_samples": len(bundle["raw_embeddings"]),
                "plaintext_rel_err": bundle["plain_rel_err"],
                "variants": {},
            },
        )
        for v in variants:
            if v in entry["variants"] and "error" not in entry["variants"][v]:
                res = entry["variants"][v]
                l1 = res["layer_nmae"][0] if res.get("layer_nmae") else float("nan")
                l_end = res["layer_nmae"][-1] if res.get("layer_nmae") else float("nan")
                print(
                    f"  {v:14s} [cached] acc={res['task_acc']*100:5.1f}% (plain {res['plaintext_acc']*100:5.1f}%)  "
                    f"agree={res['agreement']*100:5.1f}%  logit_nmae={res['logit_nmae']:.4f}  "
                    f"L1->L{len(res['layer_nmae'])}_nmae={l1:.4f}->{l_end:.4f}  "
                    f"r={res['rounds_per_batch']}  {res['total_time_s']:.1f}s",
                    flush=True,
                )
                continue
            res = prix.run(worker, (bundle, v, args.batch_size), world_size=2)
            entry["variants"][v] = res
            if "error" in res:
                print(f"  {v:14s} ERROR: {res['error']}", flush=True)
            else:
                l1 = res["layer_nmae"][0] if res.get("layer_nmae") else float("nan")
                l_end = res["layer_nmae"][-1] if res.get("layer_nmae") else float("nan")
                print(
                    f"  {v:14s} acc={res['task_acc']*100:5.1f}% (plain {res['plaintext_acc']*100:5.1f}%)  "
                    f"agree={res['agreement']*100:5.1f}%  logit_nmae={res['logit_nmae']:.4f}  "
                    f"L1->L{len(res['layer_nmae'])}_nmae={l1:.4f}->{l_end:.4f}  "
                    f"r={res['rounds_per_batch']}  {res['total_time_s']:.1f}s",
                    flush=True,
                )
            with open(args.out, "w") as f:
                json.dump(doc, f, indent=2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end downstream accuracy and multi-layer error benchmark for PriX.

Evaluates full 2-layer and 12-layer fine-tuned Hugging Face models across all
PriX presets:
  - bert_tiny_sst2 : M-FAC/bert-tiny-finetuned-sst2 on SST-2 validation
                     (2 layers, d=128)
  - bert_base_sst2 : textattack/bert-base-uncased-SST-2 on SST-2 validation
                     (12 layers, d=768)
  - bert_base_mrpc : textattack/bert-base-uncased-MRPC on MRPC validation
  - bert_base_rte  : textattack/bert-base-uncased-RTE on RTE validation (277
                     examples; the plaintext model is near 73%, so many
                     examples have small logit margins)
                     (12 layers, d=768)
  - bert_base_mnli : textattack/bert-base-uncased-MNLI on MNLI-matched
                     validation (12 layers, d=768)
  - vit_b16        : google/vit-base-patch16-224 full 12-layer image
                     classification (12 layers, d=768)

Tracks both:
  1. Downstream task metrics: accuracy (+ Wilson 95% CI), F1, top-1 agreement
     with FP32 (+ CI), exact McNemar test of MPC vs plaintext correctness,
     logit MAE/NMAE.
  2. Layer-by-layer error trajectory: hidden-state MAE / NMAE after every
     layer l = 1..L on the first batch (`layer_mae`, `layer_nmae`), and with
     --per-layer-all accumulated over EVERY batch (`layer_mae_all`,
     `layer_bias_all` (signed mean error = drift), `layer_nmae_all`,
     `layer_cls_mae`, ...; real tokens only, i.e. attention-mask weighted).

ViT has no ground-truth labels here (crops of one COCO image): it reports
`agreement` / `top5_agreement` only; `task_acc` / `plaintext_acc` are None.

Sampling: `--max-samples N --sample
{head,random,stratified} --seed S` picks the evaluated examples from the
validation split (`--max-samples 0` = the full split). The CLI default is
`stratified` (seeded, exact label proportions); `head` takes the first N rows
(not representative).

Sharding / resuming: `--shard-index i --num-shards K` evaluates the
contiguous slice [i*N/K, (i+1)*N/K) of the sampled split. With `--out-dir DIR`
each (model, variant, shard) is written to
DIR/{model}_{variant}_s{seq}_{sampletag}_shard{i}of{K}.json (merge with
merge_glue_shards.py). After every batch the MPC logits and per-layer sums are
appended to a `.ckpt.jsonl` sidecar; a rerun skips the batches already present,
but only when the run key (code version + resolved cfg hash +
model/variant/sample/shard/batch/calibration settings) matches; stale sidecars
are set aside. Without --out-dir, results are merged into --out with the same
per-batch resume.

Calibration: the LayerNorm prescale is a public parameter,
so it is calibrated on `--calib-n` examples of the TRAIN split (for ViT on
crops of a different COCO image), never on the evaluated examples.

Provenance: every variant result carries `_env` =
provenance.variant_env(...) computed in the party after the preset was applied.

Usage:
  JAX_PLATFORMS=cpu .venv/bin/python3 benchmarks/benchmark_glue.py \
      --models bert_tiny_sst2 --max-samples 64
  JAX_PLATFORMS=cpu .venv/bin/python3 benchmarks/benchmark_glue.py \
      --models bert_base_mrpc --max-samples 0 --variants default,sigma \
      --per-layer-all --shard-index 0 --num-shards 4 \
      --out-dir benchmarks/results/glue_full
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from benchmark_fss_modes import all_variant_keys  # noqa: E402
from benchmark_fss_modes import apply_variant  # noqa: E402
from merge_glue_shards import classification_metrics  # noqa: E402
from merge_glue_shards import layer_acc_new  # noqa: E402
from merge_glue_shards import layer_acc_update  # noqa: E402
from merge_glue_shards import layer_fields  # noqa: E402
from model_registry import CALIB_IMAGE_URL  # noqa: E402
from model_registry import GLUE_MODELS  # noqa: E402
from model_registry import load_bert_classifier  # noqa: E402
from model_registry import load_glue_dataset  # noqa: E402
from model_registry import load_vit_eval_batch  # noqa: E402
from model_registry import sample_tag  # noqa: E402
from model_registry import set_weights  # noqa: E402
import provenance  # noqa: E402

import prix  # noqa: E402
from prix.models import modern  # noqa: E402
from prix.models.bert import BertForSequenceClassification  # noqa: E402
import prix.nn as nn  # noqa: E402

DEFAULT_VARIANTS = [
    "spline",
    "wave",
    "grotto",
    "sigma",
    "fusefss",
    "step",
    "curl",
    "shaft",
    "poly",
    "crypten",
]
CACHE_DIR = os.path.join(HERE, "results", "cache", "glue")
VIT_DEFAULT_N = 64
KEY_VERSION = 2  # bump when the checkpoint record format changes


def _extract_weights(model):
    return {
        k: np.asarray(v, dtype=np.float32) for k, v in model.named_parameters()
    }


# --------------------------------------------------------------- pure helpers
def shard_bounds(n, index, num_shards):
    """Return [start, end) slice for shard `index` of `num_shards`."""
    if not 0 <= index < num_shards:
        raise ValueError(f"shard index {index} not in [0, {num_shards})")
    return index * n // num_shards, (index + 1) * n // num_shards


def file_stem(model, variant, seq, stag, index, num_shards, repeat=0):
    """Format output/checkpoint file stem for a shard and repeat."""
    rep = f"_rep{repeat}" if repeat else ""
    return f"{model}_{variant}_s{seq}_{stag}_shard{index}of{num_shards}{rep}"


def run_key(fields):
    """Return sha256 resume key over JSON of `fields` (with code + cfg_hash)."""
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, default=str).encode()
    ).hexdigest()[:20]


def key_fields(env, job):
    """Collect all fields that must match for checkpoint reuse."""
    return {
        "v": KEY_VERSION,
        "code": provenance.code_id(env),
        "cfg_hash": env.get("cfg_hash"),
        **{
            k: job[k]
            for k in (
                "model",
                "variant",
                "seq_len",
                "sample_tag",
                "shard",
                "batch_size",
                "calib",
                "per_layer_all",
                "repeat",
                "rows_sha",
                "bucket",
            )
        },
    }


def read_checkpoint(path):
    """Read (header or None, {start: record}) from a sidecar JSONL file."""
    header, recs = None, {}
    if not path or not os.path.exists(path):
        return header, recs
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a crash mid-write
            if "_header" in r:
                header, recs = (
                    r["_header"],
                    {},
                )  # records belong to the latest header
            elif "start" in r:
                recs[int(r["start"])] = r
    return header, recs


def _append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _rows_sha(rows):
    return hashlib.sha256(
        np.asarray(rows, dtype=np.int64).tobytes()
    ).hexdigest()[:16]


# ------------------------------------------------------------- data + caching
def _atomic_savez(path, **arrs):
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def _atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _bert_from_meta(meta):
    return BertForSequenceClassification(
        vocab_size=int(meta.get("vocab_size", 30522)),
        emb_size=meta["hidden_size"],
        seq_len=int(meta.get("max_position_embeddings", 512)),
        n_heads=meta["n_heads"],
        n_layers=meta["n_layers"],
        num_labels=meta["num_labels"],
        eps=meta["eps"],
    )


def _load_bert_cached(model_name, cache_dir):
    """Load or cache (weights, meta, tokenizer, hf_model or None) for BERT."""
    from transformers import AutoTokenizer

    repo = GLUE_MODELS[model_name][0]
    wpath = os.path.join(cache_dir, f"{model_name}_weights.npz")
    mpath = os.path.join(cache_dir, f"{model_name}_meta.json")
    if os.path.exists(wpath) and os.path.exists(mpath):
        with open(mpath) as f:
            meta = json.load(f)
        with np.load(wpath) as z:
            weights = {k: z[k] for k in z.files}
        return weights, meta, AutoTokenizer.from_pretrained(repo), None
    prix_model, tok, hf_model, meta = load_bert_classifier(model_name)
    cfg = hf_model.config
    meta = {
        **meta,
        "vocab_size": int(cfg.vocab_size),
        "max_position_embeddings": int(cfg.max_position_embeddings),
        "label_perm": list(meta["label_perm"])
        if meta["label_perm"] is not None
        else None,
    }
    weights = _extract_weights(prix_model)
    os.makedirs(cache_dir, exist_ok=True)
    _atomic_savez(wpath, **weights)
    _atomic_json(mpath, meta)
    return weights, meta, tok, hf_model


def _tokenize(tok, df, cols, seq_len):
    import torch

    texts = [df[c].tolist() for c in cols]
    enc = tok(
        *texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )
    ids = enc["input_ids"].numpy()
    tt = enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])).numpy()
    am = enc["attention_mask"].numpy()
    return ids, tt, am


def _hf_logits(hf_model, ids, tt, am, label_perm, bs=32):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            lg = hf_model(
                input_ids=torch.as_tensor(ids[i : i + bs]),
                token_type_ids=torch.as_tensor(tt[i : i + bs]),
                attention_mask=torch.as_tensor(am[i : i + bs]),
            ).logits.numpy()
            if label_perm is not None:
                lg = lg[:, list(label_perm)]
            out.append(lg)
    return (
        np.concatenate(out, 0).astype(np.float64) if out else np.zeros((0, 2))
    )


def _calib_tag(calib_split, calib_n, calib_seed):
    return {"split": calib_split, "n": int(calib_n), "seed": int(calib_seed)}


def load_subset_file(path):
    """Load a baselines/subsets/*.json evaluation subset."""
    from baselines.common import glue_task

    return glue_task.load_subset(path)


def prepare_bundle(
    model_name,
    max_samples,
    seq_len,
    sample="stratified",
    seed=0,
    shard_index=0,
    num_shards=1,
    calib_split="train",
    calib_n=64,
    calib_seed=0,
    cache_dir=CACHE_DIR,
    subset=None,
):
    """Load checkpoint and data for one evaluation shard.

    Cached under `cache_dir`: PriX weights per model; tokenization, labels,
    rows and fp32 reference logits per (model, seq, sample tag, shard);
    calibration tokens per (model, seq, calib split/n/seed). Returns the
    bundle dict passed to the party workers.
    """
    os.makedirs(cache_dir, exist_ok=True)
    calib = _calib_tag(calib_split, calib_n, calib_seed)
    if model_name == "vit_b16":
        n_imgs = (
            max_samples if (max_samples and max_samples > 0) else VIT_DEFAULT_N
        )
        prix_model, x_emb, ref_logits, _ref_hs, meta = load_vit_eval_batch(
            n_images=n_imgs
        )
        s, e = shard_bounds(n_imgs, shard_index, num_shards)
        chk = min(4, n_imgs)
        v_logits = prix_model(x_emb[:chk])
        plain_rel = float(
            np.max(np.abs(np.asarray(v_logits, np.float64) - ref_logits[:chk]))
            / np.max(np.abs(ref_logits[:chk]))
        )
        calib_emb = None
        if calib is not None:
            _, calib_emb, _, _, cmeta = load_vit_eval_batch(
                n_images=calib_n, image_url=CALIB_IMAGE_URL
            )
            calib = {**calib, "split": "calib_image", "source": cmeta["source"]}
        return {
            "kind": "vit",
            "model_name": model_name,
            "meta": meta,
            "weights": _extract_weights(prix_model),
            "raw_embeddings": x_emb[s:e],
            "attention_mask": None,
            "labels": None,
            "ref_logits": ref_logits[s:e].astype(np.float64),
            "rows": list(range(s, e)),
            "n_total": n_imgs,
            "sample_tag": f"n{n_imgs}",
            "plain_rel_err": plain_rel,
            "calib_embeddings": calib_emb,
            "calib_attention_mask": None,
            "calib": calib,
        }

    weights, meta, tok, hf_model = _load_bert_cached(model_name, cache_dir)
    df, cols = load_glue_dataset(meta["task"])
    n_full = len(df)
    stag = sample_tag(
        n_full,
        max_samples if (max_samples and max_samples > 0) else None,
        sample,
        seed,
    )
    if subset is not None:
        if subset["task"] != meta["task"]:
            raise SystemExit(
                f"--subset-file {subset['name']} is a {subset['task']} subset; "
                f"{model_name} is {meta['task']}"
            )
        if int(subset["split_size"]) != n_full:
            raise SystemExit(
                f"--subset-file {subset['name']}: split has {n_full} rows, "
                f"subset expects {subset['split_size']}"
            )
        stag = subset["name"]
    dpath = os.path.join(
        cache_dir,
        f"{model_name}_s{seq_len}_{stag}_shard{shard_index}of{num_shards}.npz",
    )
    if os.path.exists(dpath):
        with np.load(dpath) as z:
            d = {k: z[k] for k in z.files}
    else:
        if subset is not None:
            # Exactly the baselines' examples, in subset order; the token
            # digest proves PriX tokenizes them like SHAFT / PUMA / SIGMA.
            from baselines.common import glue_task

            df, cols = load_glue_dataset(meta["task"])
            df = df.iloc[list(subset["indices"])].reset_index(drop=True)
            if df["row"].tolist() != list(subset["indices"]) or df[
                "label"
            ].tolist() != list(subset["labels"]):
                raise RuntimeError(
                    f"subset {subset['name']}: rows/labels mismatch split"
                )
            glue_task.check_token_digest(
                subset, seq_len, *_tokenize(tok, df, cols, seq_len), strict=True
            )
        else:
            df, cols = load_glue_dataset(
                meta["task"],
                max_samples=max_samples
                if (max_samples and max_samples > 0)
                else None,
                sample=sample,
                seed=seed,
            )
        n_total = len(df)
        s, e = shard_bounds(n_total, shard_index, num_shards)
        df = df.iloc[s:e].reset_index(drop=True)
        ids, tt, am = _tokenize(tok, df, cols, seq_len)
        if hf_model is None:
            _, _, hf_model, _ = load_bert_classifier(model_name)
        d = {
            "ids": ids,
            "tt": tt,
            "am": am,
            "labels": df["label"].to_numpy(np.int64),
            "rows": df["row"].to_numpy(np.int64),
            "ref_logits": _hf_logits(hf_model, ids, tt, am, meta["label_perm"]),
            "n_total": np.int64(n_total),
        }
        _atomic_savez(dpath, **d)
    cal = None
    if calib is not None:
        cpath = os.path.join(
            cache_dir,
            f"{model_name}_s{seq_len}_calib_{calib_split}_"
            f"n{calib_n}_seed{calib_seed}.npz",
        )
        if os.path.exists(cpath):
            with np.load(cpath) as z:
                cal = {k: z[k] for k in z.files}
        else:
            cdf, ccols = load_glue_dataset(
                meta["task"],
                max_samples=calib_n,
                sample="stratified",
                seed=calib_seed,
                split=calib_split,
            )
            cids, ctt, cam = _tokenize(tok, cdf, ccols, seq_len)
            cal = {
                "ids": cids,
                "tt": ctt,
                "am": cam,
                "rows": cdf["row"].to_numpy(np.int64),
            }
            _atomic_savez(cpath, **cal)
    del hf_model

    prix_model = _bert_from_meta(meta)
    set_weights(prix_model, weights)
    raw_emb = (
        np.asarray(
            prix_model.compute_raw_embeddings(d["ids"], d["tt"]),
            dtype=np.float32,
        )
        if len(d["ids"])
        else np.zeros((0, seq_len, meta["hidden_size"]), np.float32)
    )
    chk = min(4, len(raw_emb))
    plain_rel = float("nan")
    if chk:
        p_logits = prix_model.forward_from_embeddings(
            raw_emb[:chk], attention_mask=d["am"][:chk]
        )
        plain_rel = float(
            np.max(
                np.abs(np.asarray(p_logits, np.float64) - d["ref_logits"][:chk])
            )
            / np.max(np.abs(d["ref_logits"][:chk]))
        )
    calib_emb = calib_am = None
    if cal is not None:
        calib_emb = np.asarray(
            prix_model.compute_raw_embeddings(cal["ids"], cal["tt"]),
            dtype=np.float32,
        )
        calib_am = cal["am"]
        calib = {**calib, "rows_sha": _rows_sha(cal["rows"])}
    return {
        "kind": "bert",
        "model_name": model_name,
        "meta": meta,
        "weights": weights,
        "raw_embeddings": raw_emb,
        "attention_mask": d["am"],
        "labels": d["labels"],
        "ref_logits": d["ref_logits"],
        "rows": [int(r) for r in d["rows"]],
        "n_total": int(d["n_total"]),
        "sample_tag": stag,
        "plain_rel_err": plain_rel,
        "calib_embeddings": calib_emb,
        "calib_attention_mask": calib_am,
        "calib": calib,
    }


def _build_from_bundle(bundle):
    meta = bundle["meta"]
    if bundle["kind"] == "vit":
        mdl = modern.ViTClassifier(n_layers=meta["n_layers"], eps=meta["eps"])
    else:
        mdl = _bert_from_meta(meta)
    set_weights(mdl, bundle["weights"])
    return mdl


# --------------------------------------------------------------- party worker
def _forward(mdl, kind, x, am, hs):
    if kind == "vit":
        return mdl(x, return_hidden_states=hs)
    return mdl.forward_from_embeddings(
        x, attention_mask=am, return_hidden_states=hs
    )


def length_order(bundle, bucket):
    """Row order of the batches: by real token count when bucketing, else None.

    Sorting within the shard groups examples of similar length, so trimming
    each batch to its own bucket drops most of the padding. A stable sort
    keeps the order deterministic for resume.
    """
    am = bundle.get("attention_mask")
    if not bucket or am is None or bundle["kind"] != "bert":
        return None
    return np.argsort(np.asarray(am).sum(axis=1), kind="stable")


def batch_rows(bundle, start, end, bucket, order):
    """Return (row indices, sequence width) of batch [start, end).

    With `bucket` > 0 the batch covers rows order[start:end] and is trimmed to
    the smallest multiple of `bucket` (at most the padded length) that holds
    its longest example. Tokenization pads on the right, so only positions
    the attention mask already excludes are dropped.
    """
    full = bundle["raw_embeddings"].shape[1]
    if order is None:
        return np.arange(start, end), full
    idx = order[start:end]
    longest = int(np.asarray(bundle["attention_mask"])[idx].sum(axis=1).max())
    width = min(full, -(-max(longest, 1) // bucket) * bucket)
    return idx, width


def _batch_compute(
    mdl,
    ref_mdl,
    bundle,
    start,
    end,
    c,
    per_layer_all,
    mpc_forward=None,
    bucket=0,
    order=None,
):
    """Run one MPC batch and return its checkpoint record."""
    kind = bundle["kind"]
    idx, width = batch_rows(bundle, start, end, bucket, order)
    xb_np = bundle["raw_embeddings"][idx][:, :width]
    am = bundle["attention_mask"]
    amb = am[idx][:, :width] if am is not None else None
    need_hs = per_layer_all or start == 0
    t0 = time.perf_counter()
    c.reset_communication_stats()
    if mpc_forward is not None:  # test hook
        logits_got, hs_got = mpc_forward(start, end, need_hs)
        rounds, nbytes = 0, 0.0
    else:
        xb = prix.array(xb_np, src=0)
        out = _forward(mdl, kind, xb, amb, need_hs)
        rounds, nbytes = int(c.comm_rounds), float(c.comm_bytes)
        logits_enc, hs_enc = out if need_hs else (out, None)
        logits_got = np.asarray(logits_enc.reconstruct(), dtype=np.float64)
        hs_got = (
            [np.asarray(h.reconstruct(), dtype=np.float64) for h in hs_enc]
            if need_hs
            else None
        )
    rec = {
        "start": int(start),
        "end": int(end),
        "width": int(xb_np.shape[1]),
        "logits": logits_got.tolist(),
        "rounds": rounds,
        "bytes": nbytes,
        "time_s": time.perf_counter() - t0,
    }
    if need_hs:
        import jax

        with jax.default_device(jax.devices("cpu")[0]):
            ref_logits, ref_hs = _forward(
                ref_mdl, kind, xb_np, amb, True
            )  # plaintext fp32 reference
        ref_hs = [np.asarray(h, dtype=np.float64) for h in ref_hs]
        hf = bundle["ref_logits"][idx]
        rec["ref_model_vs_hf_rel"] = float(
            np.max(np.abs(np.asarray(ref_logits, np.float64) - hf))
            / max(np.max(np.abs(hf)), 1e-12)
        )
        if start == 0:  # first-batch fields (all tokens, unmasked)
            rec["layer_mae_first"] = [
                float(np.abs(g - r).mean())
                for g, r in zip(hs_got, ref_hs, strict=True)
            ]
            rec["layer_nmae_first"] = [
                float(np.abs(g - r).mean() / max(np.abs(r).mean(), 1e-12))
                for g, r in zip(hs_got, ref_hs, strict=True)
            ]
        if per_layer_all:
            acc = layer_acc_new(len(ref_hs))
            for li, (g, r) in enumerate(zip(hs_got, ref_hs, strict=True)):
                layer_acc_update(acc, li, g, r, amb)
            rec["layer_acc"] = acc
    return rec


def run_batches(job, mdl, ref_mdl, c, done, ckpt_path, write, mpc_forward=None):
    """Loop over shard batches, reusing `done` records in order."""
    bundle, bs = job["bundle"], job["batch_size"]
    bucket = job.get("bucket", 0)
    order = length_order(bundle, bucket)
    n = len(bundle["raw_embeddings"])
    recs = []
    for start in range(0, n, bs):
        end = min(start + bs, n)
        if start in done:
            recs.append({**done[start], "_resumed": True})
            continue
        rec = _batch_compute(
            mdl,
            ref_mdl,
            bundle,
            start,
            end,
            c,
            job["per_layer_all"],
            mpc_forward,
            bucket,
            order,
        )
        if write and ckpt_path:
            _append_jsonl(ckpt_path, rec)
        recs.append(rec)
        if write or (
            ckpt_path is None
            and mpc_forward is None
            and prix.comm.get().get_rank() == 0
        ):
            sh_idx = job["shard"]["index"]
            sh_num = job["shard"]["num_shards"]
            print(
                f"    [{job['variant']} shard {sh_idx}/{sh_num}] "
                f"batch {start}:{end} L={rec['width']} "
                f"{rec['time_s']:.1f}s",
                flush=True,
            )
    return recs


def summarize(job, recs, prescale, env, wall_s):
    """Aggregate batch checkpoint records into shard summary metrics."""
    bundle = job["bundle"]
    mpc_logits = (
        np.concatenate(
            [np.asarray(r["logits"], dtype=np.float64) for r in recs], 0
        )
        if recs
        else np.zeros(
            (
                0,
                bundle["ref_logits"].shape[-1]
                if len(bundle["ref_logits"])
                else 2,
            )
        )
    )
    order = length_order(bundle, job.get("bucket", 0))
    if order is not None:
        # batches ran in length order; put the logits back in row order
        if len(mpc_logits) != len(order):
            raise RuntimeError(
                f"{len(mpc_logits)} logits for {len(order)} length-ordered rows"
            )
        unsorted = np.empty_like(mpc_logits)
        unsorted[order] = mpc_logits
        mpc_logits = unsorted
    res = classification_metrics(
        bundle["labels"],
        bundle["ref_logits"],
        mpc_logits,
        kind=bundle["kind"],
        num_labels=bundle["meta"].get("num_labels"),
    )
    computed = [r for r in recs if not r.get("_resumed")]
    first = recs[0] if recs else {}
    rounds = [r["rounds"] for r in recs if r.get("rounds")]
    acc = None
    if job["per_layer_all"]:
        from merge_glue_shards import layer_acc_sum

        acc = layer_acc_sum([r.get("layer_acc") for r in recs])
    res.update(
        {
            "batch_size": int(job["batch_size"]),
            "length_bucket": int(job.get("bucket", 0)),
            "layer_mae": first.get("layer_mae_first"),
            "layer_nmae": first.get("layer_nmae_first"),
            "total_time_s": float(sum(r["time_s"] for r in computed)),
            "wall_time_s": float(wall_s),
            "computed_samples": int(
                sum(r["end"] - r["start"] for r in computed)
            ),
            "resumed_batches": int(len(recs) - len(computed)),
            "rounds_per_batch": int(np.median(rounds))
            if rounds
            else int(first.get("rounds", 0)),
            "online_bytes_1p_batch": float(first.get("bytes", 0.0)),
            "online_mb_per_sample": float(
                first.get("bytes", 0.0)
                / max(first.get("end", 1) - first.get("start", 0), 1)
                / 1e6
            ),
            "plaintext_rel_err": float(bundle["plain_rel_err"]),
            "ref_model_vs_hf_rel_max": max(
                [r.get("ref_model_vs_hf_rel", 0.0) for r in recs] or [0.0]
            ),
            "norm_prescale_bits": prescale,
            "calib": job["calib"],
            "per_layer_all": bool(job["per_layer_all"]),
            "layer_stats": (
                "real tokens (attention mask), plaintext PriX fp32 "
                "reference from the same weights"
            ),
            "title": job.get("title"),
        }
    )
    res["time_per_sample_s"] = res["total_time_s"] / max(
        res["computed_samples"], 1
    )
    if acc is not None:
        res.update(layer_fields(acc))
        res["layer_acc"] = acc
    res["_env"] = env
    res["_run_key"] = job.get("_run_key")
    return res, mpc_logits


def worker(job):
    """Party entry point (a `make_job` dict)."""
    bundle = job["bundle"]
    t_wall = time.perf_counter()
    c = prix.comm.get()
    rank = c.get_rank()
    try:
        title = apply_variant(
            job["variant"], fss_prg=job.get("fss_prg"), prng=job.get("prng")
        )
        job["title"] = title
        env = provenance.variant_env(extra={**job["env_extra"], "title": title})
        key = run_key(key_fields(env, job))
        job["_run_key"] = key
        env["run_key"] = key
        header, prior = job.get("prior") or (None, {})
        valid = header is not None and header.get("key") == key
        n = len(bundle["raw_embeddings"])
        starts = list(range(0, n, job["batch_size"]))
        mask = np.array(
            [1.0 if (valid and s in prior) else 0.0 for s in starts] or [0.0]
        )
        # rank 0's view of sidecar decides for both parties (one opening)
        mask = np.asarray(prix.array(mask, src=0).reconstruct()) > 0.5
        done = {
            s: prior[s]
            for s, m in zip(starts, mask, strict=False)
            if m and s in prior
        }
        if len(done) != int(mask[: len(starts)].sum()):
            raise RuntimeError("checkpoint view differs between parties")
        if (
            valid
            and len(done) == len(starts)
            and header.get("prescale") is not None
        ):
            prescale = header["prescale"]
            recs = [{**done[s], "_resumed": True} for s in starts]
            res, mpc_logits = summarize(
                job, recs, prescale, env, time.perf_counter() - t_wall
            )
            return {"result": res, "mpc_logits": mpc_logits.tolist()}

        mdl = _build_from_bundle(bundle)
        ref_mdl = _build_from_bundle(
            bundle
        )  # stays plaintext: fp32 reference hidden states
        if bundle.get("calib_embeddings") is None:
            raise ValueError("bundle has no calibration data")
        cx, cam = (
            bundle["calib_embeddings"],
            bundle.get("calib_attention_mask"),
        )
        import jax

        args = (cx,) if bundle["kind"] == "vit" else (cx, None, cam)
        with jax.default_device(jax.devices("cpu")[0]):
            prescale = {
                k: v[1]
                for k, v in nn.calibrate_norm_prescale(mdl, *args).items()
                if v[1] > 0
            }
        if (
            valid
            and header.get("prescale") is not None
            and header["prescale"] != prescale
        ):
            raise RuntimeError(
                f"prescale {prescale} differs from checkpoint's "
                f"{header['prescale']}"
            )
        ckpt = job.get("ckpt_path")
        write = rank == 0 and bool(ckpt)
        if write and not valid:
            if os.path.exists(ckpt):
                os.replace(ckpt, f"{ckpt}.stale-{int(time.time())}")
            _append_jsonl(
                ckpt,
                {
                    "_header": {
                        "key": key,
                        "fields": key_fields(env, job),
                        "prescale": prescale,
                        "code": provenance.code_id(env),
                        "cfg_hash": env.get("cfg_hash"),
                    }
                },
            )
        mdl.make_private()
        c.set_verbosity(True)
        recs = run_batches(job, mdl, ref_mdl, c, done, ckpt, write)
        res, mpc_logits = summarize(
            job, recs, prescale, env, time.perf_counter() - t_wall
        )
        return {"result": res, "mpc_logits": mpc_logits.tolist()}
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        return {
            "result": {
                "error": f"{type(e).__name__}: {e}"[:300],
                "n_samples": len(bundle["raw_embeddings"]),
                "total_time_s": float(time.perf_counter() - t_wall),
            },
            "mpc_logits": None,
        }


def make_job(
    bundle,
    variant,
    batch_size,
    per_layer_all=False,
    shard=(0, 1),
    repeat=0,
    seq_len=None,
    sample=None,
    seed=None,
    ckpt_path=None,
    fss_prg=None,
    prng=None,
    bucket=0,
):
    """Construct a worker job dictionary from a data bundle and options.

    `bucket` > 0 runs batches in length order, each trimmed to a multiple of
    `bucket` tokens (see `batch_rows`); 0 pads every batch to `seq_len`.
    """
    shard = {"index": int(shard[0]), "num_shards": int(shard[1])}
    seq = seq_len if bundle["kind"] != "vit" else 197
    job = {
        "bundle": bundle,
        "variant": variant,
        "batch_size": int(batch_size),
        "per_layer_all": bool(per_layer_all),
        "model": bundle["model_name"],
        "seq_len": seq,
        "sample_tag": bundle.get("sample_tag"),
        "shard": shard,
        "calib": bundle.get("calib"),
        "repeat": int(repeat),
        "rows_sha": _rows_sha(bundle.get("rows", [])),
        "ckpt_path": ckpt_path,
        "fss_prg": fss_prg,
        "prng": prng,
        "bucket": int(bucket) if bundle["kind"] == "bert" else 0,
    }
    job["env_extra"] = {
        "model": job["model"],
        "variant": variant,
        "seq_len": seq,
        "sample": sample,
        "seed": seed,
        "sample_tag": job["sample_tag"],
        "shard": shard,
        "batch_size": job["batch_size"],
        "length_bucket": job["bucket"],
        "calib": job["calib"],
        "per_layer_all": job["per_layer_all"],
        "repeat": job["repeat"],
        "n_shard": len(bundle["raw_embeddings"]),
        "n_total": bundle.get("n_total"),
    }
    job["prior"] = read_checkpoint(ckpt_path)
    return job


def _print_res(v, res, cached=False):
    if "error" in res:
        print(f"  {v:16s} ERROR: {res['error']}", flush=True)
        return
    lm = res.get("layer_nmae_all") or res.get("layer_nmae") or []
    l1, le = (lm[0], lm[-1]) if lm else (float("nan"), float("nan"))
    acc = res.get("task_acc")
    accs = (
        f"acc={acc * 100:5.1f}% (plain {res['plaintext_acc'] * 100:5.1f}%)  "
        if acc is not None
        else ""
    )
    tag_resumed = "[resumed] " if cached else ""
    print(
        f"  {v:16s} {tag_resumed}{accs}agree={res['agreement'] * 100:5.1f}%  "
        f"logit_nmae={res['logit_nmae']:.4f}  "
        f"L1->L{len(lm)}_nmae={l1:.4f}->{le:.4f}  "
        f"r={res['rounds_per_batch']}  "
        f"{res['total_time_s']:.1f}s "
        f"(+{res['resumed_batches']} resumed batches)",
        flush=True,
    )


def main():
    """Run the GLUE and ViT end-to-end accuracy benchmark CLI."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--models",
        default=(
            "bert_tiny_sst2,bert_base_sst2,bert_base_mrpc,"
            "bert_base_mnli,vit_b16"
        ),
        help="Comma-separated list of models to evaluate",
    )
    ap.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help=(
            "Comma-separated list of PriX presets/variants "
            f"(any of {', '.join(all_variant_keys())})"
        ),
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=128,
        help=(
            "Number of validation examples to evaluate "
            "(0 for the full validation split)"
        ),
    )
    ap.add_argument(
        "--sample",
        choices=["head", "random", "stratified"],
        default="stratified",
        help=(
            "How --max-samples examples are chosen "
            "(head = first N, not representative)"
        ),
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the random / stratified sample",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size per MPC forward pass",
    )
    ap.add_argument(
        "--seq-len",
        type=int,
        default=64,
        help="Sequence length for BERT tasks (truncation)",
    )
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help=(
            "Evaluate the contiguous slice [i*N/K, (i+1)*N/K) "
            "of the sampled split"
        ),
    )
    ap.add_argument(
        "--repeats",
        type=int,
        default=1,
        help=(
            "Independent MPC repetitions (fresh MPC randomness each; "
            "repeat r>0 gets suffix _rep{r})"
        ),
    )
    ap.add_argument(
        "--per-layer-all",
        action="store_true",
        help=(
            "Hidden-state error stats over EVERY batch (layer_mae_all, "
            "layer_bias_all, layer_nmae_all, layer_cls_mae)"
        ),
    )
    ap.add_argument(
        "--length-bucket",
        type=int,
        default=0,
        help=(
            "run each shard's batches in token-length order and trim each "
            "batch to the next multiple of this many tokens (0: pad every "
            "batch to --seq-len)"
        ),
    )
    ap.add_argument("--calib-n", type=int, default=64)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument(
        "--fss-prg",
        default=None,
        help=(
            "FSS PRG override passed to apply_variant "
            "(e.g. aes128, chacha, auto)"
        ),
    )
    ap.add_argument(
        "--prng",
        default=None,
        help="Beaver/mask PRNG override passed to apply_variant (e.g. aes128)",
    )
    ap.add_argument(
        "--subset-file",
        default=None,
        help=(
            "Evaluate exactly the examples of a baselines/subsets/<name>.json "
            "file (or its name), the set the SHAFT/PUMA/SIGMA drivers use; "
            "checks the split sha256 and the token digest. Overrides "
            "--max-samples/--sample/--seed; BERT models of subset's task only"
        ),
    )
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Sharded layout: one JSON per (model, variant, shard) + "
            ".ckpt.jsonl sidecars"
        ),
    )
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "glue_cpu.json"),
        help="Merged output JSON (used when --out-dir is not given)",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=48 * 3600,
        help=(
            "Per-worker session and TCP socket timeout in seconds "
            "(default: 48 h; > 600 also overrides TCPCommunicator._TIMEOUT_S)"
        ),
    )
    args = ap.parse_args()
    # Cost benchmark: explicit opt-in to the simulated dealer.
    provenance.use_simulated_dealer()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in all_variant_keys()]
    if unknown:
        raise SystemExit(
            f"unknown variants {unknown}; choose from {all_variant_keys()}"
        )
    shard = (args.shard_index, args.num_shards)
    shard_bounds(1, *shard)  # validates
    subset = load_subset_file(args.subset_file) if args.subset_file else None
    if subset is not None:
        args.sample, args.max_samples, args.seed = (
            subset["method"],
            int(subset["n"]),
            subset.get("seed") or 0,
        )

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        doc = None
        ckpt_dir = args.out_dir
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        doc = (
            json.load(open(args.out))
            if os.path.exists(args.out)
            else {"runs": {}}
        )
        doc.setdefault("runs", {})
        ckpt_dir = os.path.abspath(args.out) + ".ckpt"
        os.makedirs(ckpt_dir, exist_ok=True)

    for mname in models:
        print(
            f"\n=== Preparing {mname} (max_samples={args.max_samples}, "
            f"sample={args.sample}, seed={args.seed}, seq_len={args.seq_len}, "
            f"shard {args.shard_index}/{args.num_shards}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        bundle = prepare_bundle(
            mname,
            args.max_samples,
            args.seq_len,
            args.sample,
            args.seed,
            args.shard_index,
            args.num_shards,
            "train",
            args.calib_n,
            args.calib_seed,
            args.cache_dir,
            subset=subset,
        )
        if subset is not None:
            bundle["meta"] = {
                **bundle["meta"],
                "subset_file": subset["name"],
                "subset_split_sha256": subset["split_sha256"],
                "subset_token_sha256": (subset.get("token_sha256") or {}).get(
                    str(args.seq_len)
                ),
            }
        seq = args.seq_len if mname != "vit_b16" else 197
        stag = bundle["sample_tag"]
        n_shard = len(bundle["raw_embeddings"])
        print(
            f"  {bundle['meta'].get('repo')}: N_total={bundle['n_total']} "
            f"shard N={n_shard} tag={stag} "
            f"plaintext_rel_err={bundle['plain_rel_err']:.2e} "
            f"calib={bundle['calib']} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        for v in variants:
            for rep in range(args.repeats):
                stem = file_stem(
                    mname, v, seq, stag, args.shard_index, args.num_shards, rep
                )
                ckpt = os.path.join(ckpt_dir, stem + ".ckpt.jsonl")
                job = make_job(
                    bundle,
                    v,
                    args.batch_size,
                    args.per_layer_all,
                    shard,
                    rep,
                    args.seq_len,
                    args.sample,
                    args.seed,
                    ckpt,
                    args.fss_prg,
                    args.prng,
                    args.length_bucket,
                )
                out = prix.run(worker, job, world_size=2, timeout=args.timeout)
                res = out["result"]
                _print_res(
                    v if not rep else f"{v}#rep{rep}",
                    res,
                    cached=res.get("resumed_batches", 0) > 0,
                )
                if args.out_dir:
                    sdoc = {
                        "model": mname,
                        "variant": v,
                        "repeat": rep,
                        "kind": bundle["kind"],
                        "seq_len": seq,
                        "sample": args.sample,
                        "seed": args.seed,
                        "sample_tag": stag,
                        "split": "validation",
                        "shard": {
                            "index": args.shard_index,
                            "num_shards": args.num_shards,
                        },
                        "n_total": bundle["n_total"],
                        "batch_size": args.batch_size,
                        "calib": bundle["calib"],
                        "per_layer_all": bool(args.per_layer_all),
                        "num_labels": bundle["meta"].get("num_labels"),
                        "meta": bundle["meta"],
                        "rows": bundle["rows"],
                        "labels": None
                        if bundle["labels"] is None
                        else [int(x) for x in bundle["labels"]],
                        "ref_logits": np.asarray(bundle["ref_logits"]).tolist(),
                        "mpc_logits": out["mpc_logits"],
                        "result": res,
                    }
                    path = os.path.join(args.out_dir, stem + ".json")
                    _atomic_json(path, sdoc)
                else:
                    tag = f"{mname}_{stag}_s{seq}_bs{args.batch_size}" + (
                        f"_shard{args.shard_index}of{args.num_shards}"
                        if args.num_shards > 1
                        else ""
                    )
                    entry = doc["runs"].setdefault(
                        tag,
                        {
                            "model": mname,
                            "meta": bundle["meta"],
                            "seq_len": seq,
                            "sample": args.sample,
                            "seed": args.seed,
                            "sample_tag": stag,
                            "n_samples": len(bundle["raw_embeddings"]),
                            "plaintext_rel_err": bundle["plain_rel_err"],
                            "variants": {},
                        },
                    )
                    entry["variants"][v if not rep else f"{v}#rep{rep}"] = res
                    _atomic_json(args.out, doc)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Export a Hugging Face BERT-base checkpoint to SIGMA's binary format.

SIGMA (GPU-MPC/experiments/sigma) builds its BERT in sytorch (``bert.h``) and,
as released, runs it on all-zero weights and an all-zero input
(``net->zero()``, ``input.zero()`` in ``sigma.cu``): the artifact measures
latency/communication only.  sytorch can load real weights with
``SytorchModule::load(file)`` (``ext/sytorch/include/sytorch/module.h``): a flat
little-endian float32 file consumed in *execution order*:

  [CORRECTNESS=1 only] embedding LayerNorm      A=gamma[768], B=beta[768]
  per layer l = 0..11:
    _MHADummy  (qkvconcat)  wQKV[768, 2304] = [Wq^T | Wk^T | Wv^T]
                            (row-major, x @ W), bQKV[2304],
                            wProj[768, 768] = Wo^T, bProj[768]
    LayerNorm  ln0          gamma, beta          (attention.output.LayerNorm)
    FC  up                  W1^T [768, 3072], b1 (intermediate.dense)
    FC  down                W2^T [3072, 768], b2 (output.dense)
    LayerNorm  ln1          gamma, beta          (output.LayerNorm)

Weights are encoded by sytorch as ``T(w * 2^scale)``, biases as
``T(b * 2^(2*scale))`` with SIGMA's ``scale = 12`` and ``bw = 50`` for
bert-base.

GPUBERT ends at the last LayerNorm: there is no pooler/classifier in MPC and
**no attention mask** (``attnMask = "none"``), so padded positions are attended
to.  This script therefore also writes ``head.npz`` (pooler + classifier,
applied in plaintext to the revealed CLS state) and the input embeddings
``word + position + token_type`` (what ``CORRECTNESS=1`` feeds to the embedding
LayerNorm).  ``--verify`` re-implements the sytorch layout in numpy (float64,
no fixed point), runs it on the exported files and compares with the Hugging
Face model evaluated with an all-ones attention mask (the only semantics SIGMA's
BERT supports); it checks the export, not SIGMA itself.

Usage (any venv with torch + transformers, e.g. PriX's):
  python baselines/sigma/export_sigma_weights.py \
      --subset sst2_head_n4 --seq-len 128 --verify
"""

import argparse
import hashlib
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASELINES, "common"))

import glue_task as gt  # noqa: E402
import numpy as np  # noqa: E402

SIGMA_SCALE = 12
SIGMA_BW = 50


def sytorch_layout(sd, n_layers=12, with_emb_ln=True):
    """Return (name, float32 array) pairs in sytorch load() order."""

    def get_f32(k):
        return np.asarray(sd[k], dtype=np.float32)

    out = []
    if with_emb_ln:
        out += [
            ("emb_ln.A", get_f32("bert.embeddings.LayerNorm.weight")),
            ("emb_ln.B", get_f32("bert.embeddings.LayerNorm.bias")),
        ]
    for layer_idx in range(n_layers):
        p = f"bert.encoder.layer.{layer_idx}."
        wq, wk, wv = (
            get_f32(p + f"attention.self.{n}.weight").T
            for n in ("query", "key", "value")
        )
        bq, bk, bv = (
            get_f32(p + f"attention.self.{n}.bias")
            for n in ("query", "key", "value")
        )
        out += [
            (f"l{layer_idx}.mha.wQKV", np.concatenate([wq, wk, wv], axis=1)),
            (f"l{layer_idx}.mha.bQKV", np.concatenate([bq, bk, bv])),
            (
                f"l{layer_idx}.mha.wProj",
                get_f32(p + "attention.output.dense.weight").T,
            ),
            (
                f"l{layer_idx}.mha.bProj",
                get_f32(p + "attention.output.dense.bias"),
            ),
            (
                f"l{layer_idx}.ln0.A",
                get_f32(p + "attention.output.LayerNorm.weight"),
            ),
            (
                f"l{layer_idx}.ln0.B",
                get_f32(p + "attention.output.LayerNorm.bias"),
            ),
            (
                f"l{layer_idx}.ffn.up.W",
                get_f32(p + "intermediate.dense.weight").T,
            ),
            (f"l{layer_idx}.ffn.up.b", get_f32(p + "intermediate.dense.bias")),
            (f"l{layer_idx}.ffn.down.W", get_f32(p + "output.dense.weight").T),
            (f"l{layer_idx}.ffn.down.b", get_f32(p + "output.dense.bias")),
            (f"l{layer_idx}.ln1.A", get_f32(p + "output.LayerNorm.weight")),
            (f"l{layer_idx}.ln1.B", get_f32(p + "output.LayerNorm.bias")),
        ]
    return out


def read_layout(path, n_layers=12, d=768, ff=3072, with_emb_ln=True):
    """Read back sytorch_layout tensors from a flat little-endian file."""
    flat = np.fromfile(path, dtype="<f4")
    shapes = []
    if with_emb_ln:
        shapes += [("emb_ln.A", (d,)), ("emb_ln.B", (d,))]
    for layer_idx in range(n_layers):
        shapes += [
            (f"l{layer_idx}.mha.wQKV", (d, 3 * d)),
            (f"l{layer_idx}.mha.bQKV", (3 * d,)),
            (f"l{layer_idx}.mha.wProj", (d, d)),
            (f"l{layer_idx}.mha.bProj", (d,)),
            (f"l{layer_idx}.ln0.A", (d,)),
            (f"l{layer_idx}.ln0.B", (d,)),
            (f"l{layer_idx}.ffn.up.W", (d, ff)),
            (f"l{layer_idx}.ffn.up.b", (ff,)),
            (f"l{layer_idx}.ffn.down.W", (ff, d)),
            (f"l{layer_idx}.ffn.down.b", (d,)),
            (f"l{layer_idx}.ln1.A", (d,)),
            (f"l{layer_idx}.ln1.B", (d,)),
        ]
    out, i = {}, 0
    for name, shp in shapes:
        n = int(np.prod(shp))
        out[name] = flat[i : i + n].reshape(shp).astype(np.float64)
        i += n
    if i != flat.size:
        raise ValueError(f"{path}: consumed {i} of {flat.size} floats")
    return out


def _ln(x, a, b, eps=1e-12):
    """Apply LayerNorm over the last axis."""
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * a + b


def _gelu(x):
    """Compute exact Gaussian Error Linear Unit."""
    from math import sqrt

    from scipy.special import erf  # noqa: WPS433

    return 0.5 * x * (1 + erf(x / sqrt(2)))


def sigma_bert_forward(w, x_emb, n_layers=12, n_heads=12):
    """Run float reference of GPUBERT(CORRECTNESS=1) on x_emb[L, d]."""
    h = _ln(x_emb, w["emb_ln.A"], w["emb_ln.B"])
    L, d = h.shape
    dh = d // n_heads
    for layer_idx in range(n_layers):
        qkv = h @ w[f"l{layer_idx}.mha.wQKV"] + w[f"l{layer_idx}.mha.bQKV"]
        q, k, v = (
            qkv[:, i * d : (i + 1) * d]
            .reshape(L, n_heads, dh)
            .transpose(1, 0, 2)
            for i in range(3)
        )
        s = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        att = (s @ v).transpose(1, 0, 2).reshape(L, d)
        a = att @ w[f"l{layer_idx}.mha.wProj"] + w[f"l{layer_idx}.mha.bProj"]
        h = _ln(a + h, w[f"l{layer_idx}.ln0.A"], w[f"l{layer_idx}.ln0.B"])
        f = (
            _gelu(h @ w[f"l{layer_idx}.ffn.up.W"] + w[f"l{layer_idx}.ffn.up.b"])
            @ w[f"l{layer_idx}.ffn.down.W"]
            + w[f"l{layer_idx}.ffn.down.b"]
        )
        h = _ln(f + h, w[f"l{layer_idx}.ln1.A"], w[f"l{layer_idx}.ln1.B"])
    return h


def head_logits(head, h_cls):
    """Apply pooler and classification head to the CLS hidden state."""
    pooled = np.tanh(h_cls @ head["pooler_W"] + head["pooler_b"])
    return pooled @ head["cls_W"] + head["cls_b"]


def main(argv=None):
    """Parse CLI arguments, export SIGMA weights, and optionally verify."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--subset", required=True)
    ap.add_argument(
        "--seq-len",
        type=int,
        default=128,
        help="SIGMA supports powers of two only",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="default baselines/runs/sigma/<model>_s<seq>",
    )
    ap.add_argument(
        "--no-emb-ln",
        action="store_true",
        help="layout for the default build (CORRECTNESS=0)",
    )
    ap.add_argument(
        "--verify",
        type=int,
        nargs="?",
        const=2,
        default=0,
        metavar="K",
        help="numpy-check the export on the first K examples (default 2)",
    )
    args = ap.parse_args(argv)
    if args.seq_len & (args.seq_len - 1):
        raise SystemExit("SIGMA only supports power-of-two sequence lengths")

    import torch
    from transformers import AutoModelForSequenceClassification
    from transformers import AutoTokenizer

    sub = gt.load_subset(args.subset)
    model_name = sub["model"]
    repo = gt.GLUE_MODELS[model_name][0]
    mdir = gt.resolve_model_dir(repo)
    out_dir = args.out_dir or os.path.join(
        BASELINES, "runs", "sigma", f"{model_name}_s{args.seq_len}"
    )
    os.makedirs(out_dir, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        mdir, torch_dtype=torch.float32
    ).eval()
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    layout = sytorch_layout(sd, with_emb_ln=not args.no_emb_ln)
    wpath = os.path.join(out_dir, "weights.dat")
    with open(wpath, "wb") as f:
        for _, arr in layout:
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    head = {
        "pooler_W": sd["bert.pooler.dense.weight"].T.astype(np.float32),
        "pooler_b": sd["bert.pooler.dense.bias"].astype(np.float32),
        "cls_W": sd["classifier.weight"].T.astype(np.float32),
        "cls_b": sd["classifier.bias"].astype(np.float32),
    }
    np.savez(os.path.join(out_dir, "head.npz"), **head)

    tok = AutoTokenizer.from_pretrained(mdir)
    a, b, labels = gt.subset_texts(sub)
    ids, tt, am = gt.tokenize(tok, a, b, args.seq_len)
    tok_ok = gt.check_token_digest(sub, args.seq_len, ids, tt, am, strict=False)
    with torch.no_grad():
        emb = model.bert.embeddings
        pos = torch.arange(args.seq_len).unsqueeze(0)
        raw = (
            (
                emb.word_embeddings(torch.from_numpy(ids))
                + emb.position_embeddings(pos)
                + emb.token_type_embeddings(torch.from_numpy(tt))
            )
            .numpy()
            .astype("<f4")
        )
    # [n, L, 768] float32, one sequence per SIGMA run
    raw.tofile(os.path.join(out_dir, "inputs.dat"))
    np.save(os.path.join(out_dir, "attention_mask.npy"), am)

    meta = {
        "model": model_name,
        "repo": repo,
        "subset": sub["name"],
        "indices": sub["indices"],
        "labels": [int(x) for x in labels],
        "seq_len": args.seq_len,
        "n": int(len(ids)),
        "sigma_scale": SIGMA_SCALE,
        "sigma_bw": SIGMA_BW,
        "with_emb_ln": not args.no_emb_ln,
        "layout": [[n, list(x.shape)] for n, x in layout],
        "n_floats": int(sum(x.size for _, x in layout)),
        "weights_sha256": hashlib.sha256(open(wpath, "rb").read()).hexdigest(),
        "token_digest_ok": bool(tok_ok),
        "label_perm": gt.GLUE_MODELS[model_name][3],
        "pad_fraction": float(1 - am.mean()),
        "caveat": (
            "SIGMA's BERT has no attention mask; "
            "padded positions are attended to."
        ),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    size_mib = os.path.getsize(wpath) / 2**20
    print(
        f"[sigma-export] {wpath}: {meta['n_floats']} floats "
        f"({size_mib:.1f} MiB); inputs {raw.shape}; "
        f"pad fraction {meta['pad_fraction']:.2f}"
    )

    if args.verify:
        if args.no_emb_ln:
            raise SystemExit(
                "--verify needs the CORRECTNESS=1 layout (embedding LN)"
            )
        w = read_layout(wpath)
        k = min(args.verify, len(ids))
        errs, agree = [], 0
        for i in range(k):
            h = sigma_bert_forward(w, raw[i].astype(np.float64))
            lg = head_logits(
                {kk: v.astype(np.float64) for kk, v in head.items()}, h[0]
            )
            with torch.no_grad():
                ref = model(
                    input_ids=torch.from_numpy(ids[i : i + 1]),
                    token_type_ids=torch.from_numpy(tt[i : i + 1]),
                    attention_mask=torch.ones_like(
                        torch.from_numpy(am[i : i + 1])
                    ),
                ).logits.numpy()[0]
            errs.append(
                float(
                    np.max(np.abs(lg - ref)) / max(np.max(np.abs(ref)), 1e-12)
                )
            )
            agree += int(np.argmax(lg) == np.argmax(ref))
        print(
            f"[sigma-export] verify on {k} examples: "
            f"max rel logit err {max(errs):.2e}, argmax agreement {agree}/{k}"
        )
        meta["verify"] = {"k": k, "max_rel_err": max(errs), "agree": agree}
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        if max(errs) > 1e-4:
            raise SystemExit("export verification FAILED")


if __name__ == "__main__":
    main()

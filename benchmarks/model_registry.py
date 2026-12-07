#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark model registries, evaluation fixtures, and HF reference runners.

Holds study-specific data (fixed English evaluation/calibration passages, COCO
image URLs, GLUE dataset sampling, WikiText-2 windowing, and benchmark block
registries) separately from the core ``prix.models`` library.
"""

import dataclasses
import gc
import hashlib
import io
import json
import os
import subprocess
import sys
import urllib.request

import numpy as np

from prix.models import hf
from prix.models import inkling
from prix.models import modern
from prix.models import moe
from prix.models.hf import BASE_CONFIGS
from prix.models.hf import GEMMA
from prix.models.hf import GLUE_MODELS
from prix.models.hf import INKLING_REPOS
from prix.models.hf import MOE_REPOS
from prix.models.hf import REPOS
from prix.models.hf import build_block
from prix.models.hf import dtype_kw
from prix.models.hf import extract_decoder_layer_weights
from prix.models.hf import extract_vit_layer_weights
from prix.models.hf import fetch_safetensors_slices
from prix.models.hf import inkling_config
from prix.models.hf import load_bert_classifier
from prix.models.hf import moe_config
from prix.models.hf import read_safetensors_keys
from prix.models.hf import set_weights
from prix.models.hf import to_numpy
import prix.nn as nn

# ---------------------------------------------------------------------------
# Benchmark block registries (random-weight latency / scaling studies)
# ---------------------------------------------------------------------------
# Overrides populated by benchmark_fss_modes CLI flags (e.g. routing/topk).
BENCH_OVERRIDES = {}


def _moonlight_stack(n=1):
    """Build 1 MoE layer (layer 1) for n == 1, or layers 0..n-1 for n > 1."""
    c = dataclasses.replace(
        moe.MOONLIGHT_16B, expert_chunk=16, **BENCH_OVERRIDES
    )
    if n == 1:
        return nn.Sequential(moe.MoEBlock(c, layer=1))
    return nn.Sequential(*[moe.MoEBlock(c, layer=i) for i in range(n)])


def _inkling_mini_sliding(n=1):
    """Build 1 sliding MoE layer (layer 1) or the full 24-layer looped stack."""
    c = dataclasses.replace(
        inkling.INKLING2_MINI, expert_chunk=16, **BENCH_OVERRIDES
    )
    if n == 1:
        return inkling.InklingDecoderLayer(c, layer_idx=1)
    return inkling.InklingTextModel(c)


def _inkling_mini_full_attn(n=1):
    """Build 1 full-attention MoE layer (layer 5, dynamic sconv + AttnRes)."""
    c = dataclasses.replace(
        inkling.INKLING2_MINI, expert_chunk=16, **BENCH_OVERRIDES
    )
    if n == 1:
        return inkling.InklingDecoderLayer(c, layer_idx=5)
    return inkling.InklingTextModel(c)


def _inkling_tiny_loop(n=1):
    """Build the tiny looped Inkling model (8 physical -> 16 logical layers)."""
    del n
    c = dataclasses.replace(inkling.TINY_INKLING, **BENCH_OVERRIDES)
    return inkling.InklingTextModel(c)


# name -> (factory(n_layers), d_model, default seq_len, full_layers, label)
MODERN_BLOCKS = {
    "gemma3_270m": (
        lambda n=1: modern.DecoderStack(modern.GEMMA3_270M, n),
        640,
        128,
        18,
        "Gemma 3 270M",
    ),
    "gemma2_2b": (
        lambda n=1: modern.DecoderStack(modern.GEMMA2_2B, n),
        2304,
        128,
        26,
        "Gemma 2 2B",
    ),
    "qwen3_06b": (
        lambda n=1: modern.DecoderStack(modern.QWEN3_06B, n),
        1024,
        128,
        28,
        "Qwen3 0.6B",
    ),
    "qwen3_8b": (
        lambda n=1: modern.DecoderStack(modern.QWEN3_8B, n),
        4096,
        128,
        36,
        "Qwen3 8B",
    ),
    "qwen3_8b_8": (
        lambda n=1: modern.DecoderStack(modern.QWEN3_8B, n),
        4096,
        8,
        36,
        "Qwen3 8B (8 tokens)",
    ),
    "smollm2_135m": (
        lambda n=1: modern.DecoderStack(modern.SMOLLM2_135M, n),
        576,
        128,
        30,
        "SmolLM2 135M",
    ),
    "vit_b16": (
        lambda n=1: nn.Sequential(*[modern.ViTBlock() for _ in range(n)]),
        768,
        197,
        12,
        "ViT-B/16 (SigLIP-B/16 tower)",
    ),
    "moonlight_moe": (
        _moonlight_stack,
        2048,
        32,
        moe.MOONLIGHT_16B.n_layers,
        "Moonlight 16B-A3B (27 layers: 1 dense + 26 MoE)",
    ),
    "inkling2_mini": (
        _inkling_mini_sliding,
        inkling.INKLING2_MINI.dim,
        32,
        inkling.INKLING2_MINI.total_n_layers,
        "Inkling 2 Mini (24 phys / 48 logical looped, 128x MoE sliding blk)",
    ),
    "inkling2_mini_full_attn": (
        _inkling_mini_full_attn,
        inkling.INKLING2_MINI.dim,
        32,
        inkling.INKLING2_MINI.total_n_layers,
        "Inkling 2 Mini (24 phys / 48 logical looped, 128x MoE full-attn blk)",
    ),
    "inkling2_tiny_loop": (
        _inkling_tiny_loop,
        inkling.TINY_INKLING.dim,
        16,
        1,
        "Tiny Inkling looped stack (8 phys / 16 logical layers)",
    ),
}

LAYER_PLAN = {
    "moonlight_moe": {
        "n_layers": moe.MOONLIGHT_16B.n_layers,
        "n_dense_layers": moe.MOONLIGHT_16B.first_k_dense,
        "n_moe_layers": (
            moe.MOONLIGHT_16B.n_layers - moe.MOONLIGHT_16B.first_k_dense
        ),
    },
    "inkling2_mini": {
        "n_layers": inkling.INKLING2_MINI.total_n_layers,
        "n_physical_layers": inkling.INKLING2_MINI.n_layers,
        "n_logical_layers": inkling.INKLING2_MINI.total_n_layers,
        "n_moe_layers": inkling.INKLING2_MINI.total_n_layers,
        "n_sliding_logical": 40,
        "n_full_logical": 8,
        "loop_num_passes": inkling.INKLING2_MINI.loop_num_passes,
    },
    "inkling2_mini_full_attn": {
        "n_layers": inkling.INKLING2_MINI.total_n_layers,
        "n_physical_layers": inkling.INKLING2_MINI.n_layers,
        "n_logical_layers": inkling.INKLING2_MINI.total_n_layers,
        "n_moe_layers": inkling.INKLING2_MINI.total_n_layers,
        "n_sliding_logical": 40,
        "n_full_logical": 8,
        "loop_num_passes": inkling.INKLING2_MINI.loop_num_passes,
    },
}

MODEL_NOTES = {
    "inkling2_mini": (
        "Inkling-2-Mini has 24 physical layers (layers 6..17 looped 3x = 48 "
        "logical layers: 40 sliding + 8 full attention, all 128-expert MoE); "
        "the measured block is one sliding-attention MoE layer (layer 1) "
        "extrapolated over 48 logical layer applications (cross-pass message "
        "gates and dynamic full-attention convs excluded)"
    ),
    "inkling2_mini_full_attn": (
        "Inkling-2-Mini full-attention MoE layer (layer 5: dynamic K/V short "
        "convs + 3-query Block AttnRes + 128-expert soft-capped MoE); "
        "extrapolated over 48 logical layers for comparison"
    ),
}

# ---------------------------------------------------------------------------
# Fixed evaluation & calibration fixtures
# ---------------------------------------------------------------------------
TEXT = (
    "Secure multi-party computation lets several parties compute a function "
    "of their private inputs without revealing those inputs to each other. In "
    "private inference, one party holds the weights of a neural network and "
    "another holds the input, such as a medical record or a confidential "
    "document. Transformers are hard to evaluate this way because of their "
    "nonlinear layers: softmax, layer normalization and activation functions "
    "such as GELU and SiLU. Researchers have proposed polynomial "
    "approximations, Fourier series, wavelet look-up tables and function "
    "secret sharing to make these layers cheaper, each with a different "
    "balance of rounds, communication and accuracy. The river ran past the "
    "old mill, and the children counted the boats until the sun went down "
    "behind the hills."
)
# Two cats; the standard HF docs example.
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"

# Calibration inputs. The norm prescale is a PUBLIC parameter, so it must be
# derived from data disjoint from the private evaluation input: a different
# English passage (no sentence shared with TEXT) and a different COCO val2017
# image (a brown bear in the grass instead of two cats).
CALIB_TEXT = (
    "The committee met on a rainy Tuesday morning to review the annual "
    "budget of the public library. Several members argued that the reading "
    "rooms needed new lighting and that the children's section should stay "
    "open later in the evening. Others pointed out that the roof had leaked "
    "twice during the winter and that repairs would have to come first. After "
    "a long discussion about priorities, costs and volunteers, they agreed to "
    "ask the city council for a small increase and to hold a book sale in "
    "the spring. A cold wind blew through the market square while the baker "
    "arranged fresh loaves in the window, and a dog slept in the doorway of "
    "the closed bicycle shop across the street."
)
# A brown bear; disjoint from IMAGE_URL.
CALIB_IMAGE_URL = "http://images.cocodataset.org/val2017/000000000285.jpg"

WIKITEXT = (
    "Salesforce/wikitext",
    "wikitext-2-raw-v1/test-00000-of-00001.parquet",
)
_LM_NAMES = ("qwen3_06b", "smollm2_135m")

GLUE_DATASETS = {
    "sst2": ("SetFit/sst2", "dev.jsonl", ("text",)),
    "mrpc": ("SetFit/mrpc", "validation.jsonl", ("text1", "text2")),
    "rte": ("SetFit/rte", "validation.jsonl", ("text1", "text2")),
    "mnli": ("SetFit/mnli", "validation_matched.jsonl", ("text1", "text2")),
}
GLUE_TRAIN_FILE = "train.jsonl"
SAMPLE_MODES = ("head", "random", "stratified")


def _decoder_inputs(tok, seq_len, text=None):
    ids = tok(
        TEXT if text is None else text, return_tensors="pt", verbose=False
    )["input_ids"]
    while (
        ids.shape[1] < seq_len
    ):  # repeat the passage if it is shorter than seq_len
        import torch

        ids = torch.cat([ids, ids[:, 1:]], dim=1)
    return ids[:, :seq_len]


def _text_tag(text):
    if text is None or text == TEXT:
        return "TEXT"
    if text == CALIB_TEXT:
        return "CALIB_TEXT"
    return "text:sha256:" + hashlib.sha256(text.encode()).hexdigest()[:12]


def load_image(url, timeout=30):
    """Return ``(PIL image, source)``; a smooth synthetic image offline."""
    from PIL import Image

    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            img = Image.open(io.BytesIO(resp.read())).convert("RGB")
        return img, url
    except Exception:  # noqa: BLE001
        yy, xx = np.mgrid[0:224, 0:224]
        if url is None or url == IMAGE_URL:
            img = Image.fromarray(
                (
                    127
                    + 120
                    * np.stack(
                        [
                            np.sin(xx / 17),
                            np.cos(yy / 23),
                            np.sin((xx + yy) / 31),
                        ],
                        -1,
                    )
                ).astype(np.uint8)
            )
            return img, "synthetic"
        # Different synthetic pattern so calibration images stay disjoint.
        img = Image.fromarray(
            (
                127
                + 120
                * np.stack(
                    [
                        np.cos(xx / 13),
                        np.sin(yy / 29),
                        np.cos((xx - yy) / 19),
                    ],
                    -1,
                )
            ).astype(np.uint8)
        )
        return img, "synthetic_calib"


# ---------------------------------------------------------------------------
# GLUE & WikiText-2 sampling helpers
# ---------------------------------------------------------------------------
def _stratified_counts(label_counts, n):
    """Compute exact-n proportional allocation by largest remainder."""
    total = sum(label_counts.values())
    quotas = {k: n * c / total for k, c in label_counts.items()}
    counts = {k: min(int(q), label_counts[k]) for k, q in quotas.items()}
    rest = n - sum(counts.values())
    order = sorted(
        label_counts, key=lambda k: (-(quotas[k] - int(quotas[k])), str(k))
    )
    while rest > 0:
        progressed = False
        for k in order:
            if rest > 0 and counts[k] < label_counts[k]:
                counts[k] += 1
                rest -= 1
                progressed = True
        if not progressed:
            break
    return counts


def sample_frame(
    df, max_samples=None, sample="head", seed=0, label_col="label"
):
    """Select a deterministic subset of ``df`` with a ``row`` index column."""
    if sample not in SAMPLE_MODES:
        raise ValueError(
            f"sample must be one of {SAMPLE_MODES}, got {sample!r}"
        )
    df = df.reset_index(drop=True)
    df.insert(0, "row", np.arange(len(df), dtype=np.int64))
    if not max_samples or max_samples >= len(df):
        return df
    n = int(max_samples)
    if sample == "head":
        out = df.iloc[:n]
    elif sample == "random":
        out = df.sample(n=n, random_state=seed).sort_values("row")
    else:
        counts = _stratified_counts(df[label_col].value_counts().to_dict(), n)
        parts = [
            g.sample(n=counts[k], random_state=seed)
            for k, g in df.groupby(label_col, sort=True)
            if counts.get(k)
        ]
        out = (
            parts[0].iloc[:0]
            if not parts
            else __import__("pandas").concat(parts).sort_values("row")
        )
    return out.reset_index(drop=True)


def sample_tag(n_total, max_samples=None, sample="head", seed=0):
    """Return short tag for file names / cache keys (e.g. 'n1000strat0')."""
    if not max_samples or max_samples >= n_total:
        return "full"
    return (
        f"n{int(max_samples)}"
        + {
            "head": "head",
            "random": f"rand{seed}",
            "stratified": f"strat{seed}",
        }[sample]
    )


def load_glue_dataset(
    task, max_samples=None, sample="head", seed=0, split="validation"
):
    """Load a GLUE split for ``task`` from SetFit and apply ``sample_frame``."""
    from huggingface_hub import hf_hub_download
    import pandas as pd

    if task not in GLUE_DATASETS:
        raise ValueError(
            f"Unknown GLUE task {task!r}. Choose from {list(GLUE_DATASETS)}"
        )
    if split not in ("validation", "train"):
        raise ValueError(
            f"split must be 'validation' or 'train', got {split!r}"
        )
    ds_repo, fname, text_cols = GLUE_DATASETS[task]
    path = hf_hub_download(
        ds_repo,
        fname if split == "validation" else GLUE_TRAIN_FILE,
        repo_type="dataset",
    )
    df = pd.read_json(path, lines=True)
    return sample_frame(df, max_samples, sample=sample, seed=seed), text_cols


def eval_token_windows(tok, seq_len, n_seq, source="wikitext"):
    """Return ``n_seq`` disjoint windows of ``seq_len`` token ids."""
    import torch

    if source == "builtin":
        ids = _decoder_inputs(tok, seq_len * n_seq)[0]
    elif source == "wikitext":
        from huggingface_hub import hf_hub_download
        import pandas as pd

        path = hf_hub_download(WIKITEXT[0], WIKITEXT[1], repo_type="dataset")
        text = "\n\n".join(pd.read_parquet(path)["text"])
        ids = tok(text, return_tensors="pt", verbose=False)["input_ids"][0]
    else:
        raise ValueError(f"unknown token source {source!r}")
    if ids.shape[0] < seq_len * n_seq:
        raise ValueError(
            f"{source}: {ids.shape[0]} tokens < {n_seq} x {seq_len}"
        )
    return [
        torch.as_tensor(ids[i * seq_len : (i + 1) * seq_len]).reshape(1, -1)
        for i in range(n_seq)
    ]


# ---------------------------------------------------------------------------
# Reference-activation checkpoint runners (benchmarks only)
# ---------------------------------------------------------------------------
def load_layer(name, layer, seq_len=128, text=None, image_url=None):
    """Return ``(weights, x, y_ref, meta)`` for one layer of ``name``."""
    import torch

    repo = REPOS[name]
    with torch.no_grad():
        if name == "vit_b16":
            from transformers import ViTImageProcessor
            from transformers import ViTModel

            model = ViTModel.from_pretrained(
                repo, attn_implementation="eager", **dtype_kw(torch.float32)
            ).eval()
            proc = ViTImageProcessor.from_pretrained(repo)
            url = IMAGE_URL if image_url is None else image_url
            img, source = load_image(url)
            hs = model(
                **proc(images=img, return_tensors="pt"),
                output_hidden_states=True,
            ).hidden_states
            layers = (
                model.layers
                if hasattr(model, "layers")
                else model.encoder.layer
            )
            w = extract_vit_layer_weights(layers[layer])
            meta = {
                "repo": repo,
                "layer": layer,
                "input": source,
                "eps": float(model.config.layer_norm_eps),
            }
        else:
            from transformers import AutoModelForCausalLM
            from transformers import AutoTokenizer

            model = AutoModelForCausalLM.from_pretrained(
                repo, attn_implementation="eager", **dtype_kw(torch.float32)
            ).eval()
            tok = AutoTokenizer.from_pretrained(repo)
            ids = _decoder_inputs(tok, seq_len, text)
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            hc = (
                model.config.get_text_config()
                if hasattr(model.config, "get_text_config")
                else model.config
            )
            w, meta = extract_decoder_layer_weights(model, hc, name, layer)
            meta["input"] = _text_tag(text)
        weights = {k: to_numpy(v) for k, v in w.items()}
        x, y = to_numpy(hs[layer]), to_numpy(hs[layer + 1])
    meta["n_layers_model"] = len(hs) - 1
    del model
    return weights, x, y, meta


def load_decoder_lm(name, seq_len=128, n_seq=1, source="wikitext"):
    """Return every layer of decoder LM ``name`` and plaintext references."""
    import torch
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer

    if name in GEMMA or name not in BASE_CONFIGS:
        raise ValueError(f"load_decoder_lm supports {_LM_NAMES}, not {name!r}")
    repo = REPOS[name]
    with torch.no_grad():
        model = AutoModelForCausalLM.from_pretrained(
            repo, attn_implementation="eager", **dtype_kw(torch.float32)
        ).eval()
        tok = AutoTokenizer.from_pretrained(repo)
        hc = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        n_layers = len(model.model.layers)
        layers = []
        for i in range(n_layers):
            w, meta = extract_decoder_layer_weights(model, hc, name, i)
            meta["input"] = source
            layers.append(({k: to_numpy(v) for k, v in w.items()}, meta))
        head = {
            "norm.weight": to_numpy(model.model.norm.weight),
            "lm_head.weight": to_numpy(model.lm_head.weight),
            "norm_eps": float(getattr(hc, "rms_norm_eps", 1e-6)),
            "repo": repo,
        }
        outs = []

        def hook(_mod, _inp, out):
            outs.append(to_numpy(out[0] if isinstance(out, tuple) else out))

        handles = [
            lay.register_forward_hook(hook) for lay in model.model.layers
        ]
        refs = []
        for ids in eval_token_windows(tok, seq_len, n_seq, source):
            outs.clear()
            res = model(input_ids=ids, output_hidden_states=True)
            refs.append(
                {
                    "ids": ids[0].numpy(),
                    "x": to_numpy(res.hidden_states[0]),
                    "hidden": list(outs),
                    "logits": to_numpy(res.logits),
                }
            )
        for h in handles:
            h.remove()
        cal_ids = _decoder_inputs(tok, seq_len, CALIB_TEXT)
        cal = to_numpy(
            model(input_ids=cal_ids, output_hidden_states=True).hidden_states[0]
        )
    del model
    return layers, head, refs, cal


def load_vit_eval_batch(
    repo="google/vit-base-patch16-224", n_images=16, image_url=None
):
    """Load ViT classifier and compute reference logits on deterministic crops.

    Returns ``(prix_model, x_embeddings, ref_logits, ref_hidden_states, meta)``.
    There are NO ground-truth labels: agreement against ``argmax(ref_logits)``
    measures MPC-vs-plaintext fidelity.
    """
    from PIL import Image
    import torch

    prix_model, proc, hf_model, base_meta = hf.load_vit_classifier(repo)
    url = IMAGE_URL if image_url is None else image_url
    base_img, source = load_image(url, timeout=15)

    imgs = []
    w_img, h_img = base_img.size
    for idx in range(n_images):
        if idx == 0:
            imgs.append(base_img)
        elif idx == 1:
            imgs.append(base_img.transpose(Image.FLIP_LEFT_RIGHT))
        else:
            frac = 0.65 + 0.30 * ((idx % 7) / 6.0)
            cw, ch = int(w_img * frac), int(h_img * frac)
            ox = int((w_img - cw) * ((idx * 37) % 11) / 10.0)
            oy = int((h_img - ch) * ((idx * 53) % 11) / 10.0)
            crop = base_img.crop((ox, oy, ox + cw, oy + ch)).resize((224, 224))
            if idx % 2 == 1:
                crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
            imgs.append(crop)

    n_layers = base_meta["n_layers"]
    with torch.no_grad():
        px = proc(images=imgs, return_tensors="pt")["pixel_values"]
        out = hf_model(pixel_values=px, output_hidden_states=True)
        hs = out.hidden_states
        x_emb = to_numpy(hs[0])
        ref_logits = to_numpy(out.logits)
        ref_hs = [to_numpy(hs[i + 1]) for i in range(n_layers)]

    meta = {
        **base_meta,
        "source": source,
        "n_images": n_images,
    }
    del hf_model
    return prix_model, x_emb, ref_logits, ref_hs, meta


def _hf_moe_layer(hc, layer, sd, prefix):
    """Build a ``DeepseekV3DecoderLayer`` from per-expert checkpoint tensors."""
    import torch
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3DecoderLayer,
    )

    L = DeepseekV3DecoderLayer(hc, layer).eval()
    own = {}
    E = hc.n_routed_experts
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue
        name = k[len(prefix) :]
        if ".experts." in name:
            continue
        own[name] = v
    if layer >= hc.first_k_dense_replace:
        gate = [
            sd[f"{prefix}mlp.experts.{e}.gate_proj.weight"] for e in range(E)
        ]
        up = [sd[f"{prefix}mlp.experts.{e}.up_proj.weight"] for e in range(E)]
        down = [
            sd[f"{prefix}mlp.experts.{e}.down_proj.weight"] for e in range(E)
        ]
        own["mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat([g, u], 0) for g, u in zip(gate, up, strict=True)]
        )
        own["mlp.experts.down_proj"] = torch.stack(down)
    own = {
        k: v for k, v in own.items() if not k.endswith("rotary_emb.inv_freq")
    }
    missing, unexpected = L.load_state_dict(own, strict=False)
    missing = [m for m in missing if "rotary" not in m]
    if missing or unexpected:
        raise ValueError(
            f"layer {layer}: missing {missing}, unexpected {unexpected}"
        )
    L._experts_implementation = "eager"
    return L


def load_moe_layer(name, layer, seq_len=32, text=None, trust_remote_code=False):
    """Load one DeepSeek-V3-family MoE layer and compute reference states."""
    from huggingface_hub import hf_hub_download
    import torch
    from transformers import AutoTokenizer
    from transformers import DeepseekV3Config
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3RotaryEmbedding,
    )

    repo = MOE_REPOS[name]
    c = moe_config(name)
    with open(hf_hub_download(repo, "config.json")) as f:
        raw = json.load(f)
    raw = {
        k: v
        for k, v in raw.items()
        if k not in ("auto_map", "architectures", "quantization_config")
    }
    try:
        hc = DeepseekV3Config(**raw)
    except TypeError:
        hc = moe.hf_config(c)
    hc._attn_implementation = "eager"
    hc._experts_implementation = "eager"
    with open(hf_hub_download(repo, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    keys = ["model.embed_tokens.weight"] + [
        k
        for k in wm
        if any(k.startswith(f"model.layers.{i}.") for i in range(layer + 1))
        and not k.endswith("weight_scale_inv")
    ]
    sd = read_safetensors_keys(repo, keys, wm)
    tok = AutoTokenizer.from_pretrained(
        repo, trust_remote_code=trust_remote_code
    )
    ids = _decoder_inputs(tok, seq_len, text)
    with torch.no_grad():
        h = torch.nn.functional.embedding(ids, sd["model.embed_tokens.weight"])
        pos = torch.arange(ids.shape[1])[None]
        cos, sin = DeepseekV3RotaryEmbedding(hc)(h, pos)
        t = ids.shape[1]
        mask = torch.full((t, t), float("-inf")).triu(1)[None, None]
        for i in range(layer + 1):
            L = _hf_moe_layer(hc, i, sd, f"model.layers.{i}.")
            x = h
            h = L(
                h,
                attention_mask=mask,
                position_embeddings=(cos, sin),
                position_ids=pos,
            )
            h = h[0] if isinstance(h, tuple) else h
            if i < layer:
                del L
    prefix = f"model.layers.{layer}."
    lsd = {
        k[len(prefix) :]: v.numpy()
        for k, v in sd.items()
        if k.startswith(prefix)
    }
    weights = moe.hf_layer_weights(lsd, c)
    n_total = int(
        raw.get(
            "num_hidden_layers", getattr(hc, "num_hidden_layers", c.n_layers)
        )
    )
    n_dense = int(
        raw.get(
            "first_k_dense_replace",
            getattr(hc, "first_k_dense_replace", c.first_k_dense),
        )
    )
    freq = int(raw.get("moe_layer_freq", 1) or 1)
    n_moe = sum(1 for i in range(n_dense, n_total) if i % freq == 0)
    meta = {
        "repo": repo,
        "layer": layer,
        "input": _text_tag(text),
        "seq_len": int(ids.shape[1]),
        "dense": layer < c.first_k_dense,
        "n_layers_total": n_total,
        "n_dense_layers": n_dense,
        "n_moe_layers": n_moe,
    }
    return weights, to_numpy(x), to_numpy(h), meta


def load_inkling_layer(name, layer, seq_len=16, text=None, lazy_experts=False):
    """Load one layer of ``thinkingmachines/Inkling-2-Mini`` via HTTP range."""
    from huggingface_hub import hf_hub_download
    import torch
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopFullDecoderLayer,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopRMSNorm,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopSlidingDecoderLayer,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        get_relative_distance,
    )

    repo = INKLING_REPOS[name]
    c = inkling_config(name)
    if not (0 <= layer < c.loop_start):
        raise ValueError(
            f"load_inkling_layer currently supports prelude layers "
            f"0..{c.loop_start - 1} (got {layer})"
        )

    hc = inkling.hf_config(c)
    hc._attn_implementation = "eager"
    hc._experts_implementation = "eager"

    with open(hf_hub_download(repo, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    shard = wm["model.llm.embed.weight"]
    tok = AutoTokenizer.from_pretrained(repo)
    ids = _decoder_inputs(tok, seq_len, text)
    row_list = ids[0].tolist()

    emb_sd = fetch_safetensors_slices(
        repo,
        shard,
        ["model.llm.embed_norm.weight"],
        embed_rows=("model.llm.embed.weight", row_list),
    )
    with torch.no_grad():
        emb_norm = Inkling2LoopRMSNorm(c.dim, eps=c.norm_eps).eval()
        emb_norm.weight.copy_(emb_sd["model.llm.embed_norm.weight"].float())
        h = emb_norm(emb_sd["model.llm.embed.weight"].float().unsqueeze(0))
        del emb_sd, emb_norm

        t = ids.shape[1]
        pos = torch.arange(t)[None]
        rel_dist = get_relative_distance(h, None, is_sliding=False)
        dist_mat = pos[0][:, None] - pos[0][None, :]
        full_mask = torch.where(dist_mat >= 0, 0.0, float("-inf"))[None, None]
        swa_mask = torch.where(
            (dist_mat >= 0) & (dist_mat < c.sliding_window),
            0.0,
            float("-inf"),
        )[None, None]

        block_states = h.new_zeros(1, t, 0, c.dim)
        target_hf_sd = None
        expert_files = None
        for i in range(layer + 1):
            lkeys = [k for k in wm if k.startswith(f"model.llm.layers.{i}.")]
            lkeys.append(f"model.llm.attn_res.mlp_queries.{i}")
            if i > 0:
                lkeys.append(f"model.llm.attn_res.attn_queries.{i - 1}")
            by_shard: dict[str, list[str]] = {}
            for k in lkeys:
                by_shard.setdefault(wm[k], []).append(k)
            raw_sd, raw_files = {}, {}
            for sh_name, skeys in by_shard.items():
                sd_part, files_part = fetch_safetensors_slices(
                    repo, sh_name, skeys, return_files=True
                )
                raw_sd.update(sd_part)
                raw_files.update(files_part)
            hf_sd = inkling.checkpoint_layer_to_hf(raw_sd, c, i)
            del raw_sd

            is_sliding = c.resolved_layer_types()[i] == "hybrid_sliding"
            cls = (
                Inkling2LoopSlidingDecoderLayer
                if is_sliding
                else Inkling2LoopFullDecoderLayer
            )
            mod = cls(hc, i).eval()
            missing, unexpected = mod.load_state_dict(hf_sd, strict=True)
            if missing or unexpected:
                raise ValueError(
                    f"layer {i}: missing={missing}, unexpected={unexpected}"
                )
            x = h
            bs_in = block_states
            h = mod(
                h,
                block_states,
                attention_mask=swa_mask if is_sliding else full_mask,
                relative_distance=rel_dist,
                position_ids=pos,
            )
            if mod.is_block_boundary:
                block_states = torch.cat(
                    [block_states, x.unsqueeze(-2)], dim=-2
                )
            if i == layer:
                ep = f"model.llm.layers.{i}.mlp.experts."
                expert_files = {
                    k[len(ep) :]: v
                    for k, v in raw_files.items()
                    if k.startswith(ep)
                }
                if lazy_experts:
                    target_hf_sd = {
                        k: v.numpy()
                        for k, v in hf_sd.items()
                        if not k.startswith("mlp.experts.")
                    }
                else:
                    target_hf_sd = {k: v.numpy() for k, v in hf_sd.items()}
            del mod, hf_sd
            gc.collect()

    weights = inkling.hf_layer_weights(target_hf_sd, c, layer)
    del target_hf_sd
    gc.collect()
    meta = {
        "repo": repo,
        "layer": layer,
        "input": _text_tag(text),
        "seq_len": int(ids.shape[1]),
        "is_sliding": c.resolved_layer_types()[layer] == "hybrid_sliding",
        "block_states": to_numpy(bs_in) if bs_in.shape[-2] > 0 else None,
        "expert_files": expert_files if lazy_experts else None,
        "n_layers_physical": c.n_layers,
        "n_layers_logical": c.total_n_layers,
        "n_layers_total": c.total_n_layers,
        "n_moe_layers": c.total_n_layers,
    }
    return weights, to_numpy(x), to_numpy(h), meta


BENCHMARK_CHECKPOINTS = {
    # name: (repo, kind, layer_start, layer_end, seq_len, eps)
    "bert_base": (
        "textattack/bert-base-uncased-SST-2",
        "bert",
        6,
        7,
        128,
        1e-12,
    ),
    "bert_base_16": (
        "textattack/bert-base-uncased-SST-2",
        "bert",
        6,
        7,
        16,
        1e-12,
    ),
    "bert_base_full": (
        "textattack/bert-base-uncased-SST-2",
        "bert_full",
        0,
        12,
        128,
        1e-12,
    ),
    "bert_tiny": (
        "M-FAC/bert-tiny-finetuned-sst2",
        "bert_full",
        0,
        2,
        128,
        1e-12,
    ),
    "bert_tiny_16": (
        "M-FAC/bert-tiny-finetuned-sst2",
        "bert_full",
        0,
        2,
        16,
        1e-12,
    ),
    "bert_large": (
        "google-bert/bert-large-uncased",
        "bert",
        12,
        13,
        128,
        1e-12,
    ),
    "gpt2_16": ("openai-community/gpt2", "gpt2", 6, 7, 16, 1e-5),
    "gpt2_64": ("openai-community/gpt2", "gpt2", 6, 7, 64, 1e-5),
    "gpt2_128": ("openai-community/gpt2", "gpt2", 6, 7, 128, 1e-5),
    "gemma3_270m": (REPOS["gemma3_270m"], "modern", 6, 7, 128, None),
    "gemma2_2b": (REPOS["gemma2_2b"], "modern", 6, 7, 128, None),
    "qwen3_06b": (REPOS["qwen3_06b"], "modern", 6, 7, 128, None),
    "smollm2_135m": (REPOS["smollm2_135m"], "modern", 6, 7, 128, None),
    "vit_b16": (REPOS["vit_b16"], "modern", 6, 7, 197, None),
}


def has_benchmark_checkpoint(mname):
    """Return True if ``mname`` maps to a real HF benchmark checkpoint."""
    return mname in BENCHMARK_CHECKPOINTS


def checkpoint_cache_path(mname):
    """Return the path to the `.npz` cache file for ``mname``."""
    cache_dir = os.environ.get(
        "PRIX_CHECKPOINT_CACHE_DIR",
        os.path.expanduser("~/.cache/prix/checkpoints"),
    )
    return os.path.join(cache_dir, f"{mname}_v1.npz")


def _bert_token_ids(tok, seq_len, text):
    """Tokenize ``text`` as ``[CLS] + tokens[:seq_len-2] + [SEP]``."""
    import torch

    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("tokenizer produced empty token list")
    need = max(0, int(seq_len) - 2)
    while len(ids) < need:
        ids = ids + ids
    seq = [tok.cls_token_id] + ids[:need] + [tok.sep_token_id]
    return torch.tensor([seq], dtype=torch.long)


def _extract_bert_layer(lay, prefix):
    """Extract one HF BertLayer weights as float32 `(out, in)` numpy arrays."""
    sa = lay.attention.self
    ao = lay.attention.output
    im = lay.intermediate
    oo = lay.output
    return {
        f"{prefix}q_w": to_numpy(sa.query.weight),
        f"{prefix}q_b": to_numpy(sa.query.bias),
        f"{prefix}k_w": to_numpy(sa.key.weight),
        f"{prefix}k_b": to_numpy(sa.key.bias),
        f"{prefix}v_w": to_numpy(sa.value.weight),
        f"{prefix}v_b": to_numpy(sa.value.bias),
        f"{prefix}o_w": to_numpy(ao.dense.weight),
        f"{prefix}o_b": to_numpy(ao.dense.bias),
        f"{prefix}ln1_w": to_numpy(ao.LayerNorm.weight),
        f"{prefix}ln1_b": to_numpy(ao.LayerNorm.bias),
        f"{prefix}fc1_w": to_numpy(im.dense.weight),
        f"{prefix}fc1_b": to_numpy(im.dense.bias),
        f"{prefix}fc2_w": to_numpy(oo.dense.weight),
        f"{prefix}fc2_b": to_numpy(oo.dense.bias),
        f"{prefix}ln2_w": to_numpy(oo.LayerNorm.weight),
        f"{prefix}ln2_b": to_numpy(oo.LayerNorm.bias),
    }


def _extract_gpt2_layer(lay, prefix):
    """Extract one HF GPT2Block's weights with `(out, in)` linear layout."""
    return {
        f"{prefix}ln1_w": to_numpy(lay.ln_1.weight),
        f"{prefix}ln1_b": to_numpy(lay.ln_1.bias),
        f"{prefix}c_attn_w": to_numpy(lay.attn.c_attn.weight.T),
        f"{prefix}c_attn_b": to_numpy(lay.attn.c_attn.bias),
        f"{prefix}c_proj_w": to_numpy(lay.attn.c_proj.weight.T),
        f"{prefix}c_proj_b": to_numpy(lay.attn.c_proj.bias),
        f"{prefix}ln2_w": to_numpy(lay.ln_2.weight),
        f"{prefix}ln2_b": to_numpy(lay.ln_2.bias),
        f"{prefix}mlp_fc_w": to_numpy(lay.mlp.c_fc.weight.T),
        f"{prefix}mlp_fc_b": to_numpy(lay.mlp.c_fc.bias),
        f"{prefix}mlp_proj_w": to_numpy(lay.mlp.c_proj.weight.T),
        f"{prefix}mlp_proj_b": to_numpy(lay.mlp.c_proj.bias),
    }


def _assign_prix_linear(lin, w, b):
    """Copy numpy `(out, in)` weight and `(out,)` bias into `nn.Linear`."""
    import jax.numpy as jnp

    lin.set_parameter("weight", jnp.asarray(w, dtype=jnp.float32))
    if b is not None and "bias" in lin._parameters:
        lin.set_parameter("bias", jnp.asarray(b, dtype=jnp.float32))


def _assign_prix_ln(ln, w, b, eps):
    """Copy numpy weight, bias, and eps into `nn.LayerNorm`."""
    import jax.numpy as jnp

    ln.eps = float(eps)
    ln.set_parameter("weight", jnp.asarray(w, dtype=jnp.float32))
    if b is not None and "bias" in ln._parameters:
        ln.set_parameter("bias", jnp.asarray(b, dtype=jnp.float32))


def apply_checkpoint_weights(module, ckpt):
    """Load extracted benchmark checkpoint weights into a PriX module."""
    meta = ckpt["meta"]
    kind = meta["kind"]
    weights = ckpt["weights"]
    eps = meta.get("eps")
    if kind == "modern":
        target = module
        if hasattr(module, "layers") and len(module.layers) == 1:
            target = module.layers[0]
        elif isinstance(module, nn.Sequential) and len(module) == 1:
            target = module[0]
        set_weights(target, weights)
        if (
            eps is not None
            and hasattr(target, "ln1")
            and hasattr(target, "ln2")
        ):
            target.ln1.eps = float(eps)
            target.ln2.eps = float(eps)
        return module

    n_blocks = int(meta["layer_end"]) - int(meta["layer_start"])
    if kind in ("bert", "bert_full"):
        if hasattr(module, "encoder") and hasattr(module.encoder, "layer"):
            if len(module.encoder.layer) != n_blocks:
                raise ValueError(
                    f"Expected {n_blocks} BERT layers, got "
                    f"{len(module.encoder.layer)}"
                )
            for idx in range(n_blocks):
                pfx = f"l{idx}_"
                lay = module.encoder.layer[idx]
                sa = lay.attention.self
                _assign_prix_linear(
                    sa.query, weights[f"{pfx}q_w"], weights[f"{pfx}q_b"]
                )
                _assign_prix_linear(
                    sa.key, weights[f"{pfx}k_w"], weights[f"{pfx}k_b"]
                )
                _assign_prix_linear(
                    sa.value, weights[f"{pfx}v_w"], weights[f"{pfx}v_b"]
                )
                _assign_prix_linear(
                    lay.attention.output.dense,
                    weights[f"{pfx}o_w"],
                    weights[f"{pfx}o_b"],
                )
                _assign_prix_ln(
                    lay.attention.output.LayerNorm,
                    weights[f"{pfx}ln1_w"],
                    weights[f"{pfx}ln1_b"],
                    eps,
                )
                _assign_prix_linear(
                    lay.intermediate.dense,
                    weights[f"{pfx}fc1_w"],
                    weights[f"{pfx}fc1_b"],
                )
                _assign_prix_linear(
                    lay.output.dense,
                    weights[f"{pfx}fc2_w"],
                    weights[f"{pfx}fc2_b"],
                )
                _assign_prix_ln(
                    lay.output.LayerNorm,
                    weights[f"{pfx}ln2_w"],
                    weights[f"{pfx}ln2_b"],
                    eps,
                )
            return module

        blocks = list(module) if isinstance(module, nn.Sequential) else [module]
        if len(blocks) != n_blocks:
            raise ValueError(
                f"expected {n_blocks} BERT block(s), got {len(blocks)}"
            )
        for idx, blk in enumerate(blocks):
            pfx = f"l{idx}_"
            _assign_prix_linear(
                blk.attn.q_proj, weights[f"{pfx}q_w"], weights[f"{pfx}q_b"]
            )
            _assign_prix_linear(
                blk.attn.k_proj, weights[f"{pfx}k_w"], weights[f"{pfx}k_b"]
            )
            _assign_prix_linear(
                blk.attn.v_proj, weights[f"{pfx}v_w"], weights[f"{pfx}v_b"]
            )
            _assign_prix_linear(
                blk.attn.out_proj, weights[f"{pfx}o_w"], weights[f"{pfx}o_b"]
            )
            _assign_prix_ln(
                blk.ln1, weights[f"{pfx}ln1_w"], weights[f"{pfx}ln1_b"], eps
            )
            _assign_prix_linear(
                blk.fc1, weights[f"{pfx}fc1_w"], weights[f"{pfx}fc1_b"]
            )
            _assign_prix_linear(
                blk.fc2, weights[f"{pfx}fc2_w"], weights[f"{pfx}fc2_b"]
            )
            _assign_prix_ln(
                blk.ln2, weights[f"{pfx}ln2_w"], weights[f"{pfx}ln2_b"], eps
            )
        return module

    if kind == "gpt2":
        if hasattr(module, "transformer") and hasattr(module.transformer, "h"):
            blocks = list(module.transformer.h)
        elif isinstance(module, nn.Sequential):
            blocks = list(module)
        else:
            blocks = [module]
        if len(blocks) != n_blocks:
            raise ValueError(
                f"expected {n_blocks} GPT-2 block(s), got {len(blocks)}"
            )
        for idx, blk in enumerate(blocks):
            pfx = f"l{idx}_"
            _assign_prix_ln(
                blk.ln_1, weights[f"{pfx}ln1_w"], weights[f"{pfx}ln1_b"], eps
            )
            _assign_prix_linear(
                blk.attn.c_attn,
                weights[f"{pfx}c_attn_w"],
                weights[f"{pfx}c_attn_b"],
            )
            _assign_prix_linear(
                blk.attn.c_proj,
                weights[f"{pfx}c_proj_w"],
                weights[f"{pfx}c_proj_b"],
            )
            _assign_prix_ln(
                blk.ln_2, weights[f"{pfx}ln2_w"], weights[f"{pfx}ln2_b"], eps
            )
            _assign_prix_linear(
                blk.mlp.c_fc,
                weights[f"{pfx}mlp_fc_w"],
                weights[f"{pfx}mlp_fc_b"],
            )
            _assign_prix_linear(
                blk.mlp.c_proj,
                weights[f"{pfx}mlp_proj_w"],
                weights[f"{pfx}mlp_proj_b"],
            )
        return module

    raise ValueError(f"unsupported checkpoint kind {kind!r}")


def _copy_torch_param(tensor, arr):
    import torch

    src = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    with torch.no_grad():
        if tuple(tensor.shape) != tuple(src.shape):
            raise ValueError(
                f"PyTorch shape {tuple(tensor.shape)} != checkpoint "
                f"{tuple(src.shape)}"
            )
        tensor.data.copy_(src.to(dtype=tensor.dtype, device=tensor.device))


def apply_checkpoint_weights_pytorch(module, ckpt):
    """Load extracted checkpoint weights into a PyTorch Curl/SHAFT model."""
    meta = ckpt["meta"]
    kind = meta["kind"]
    weights = ckpt["weights"]
    eps = float(meta["eps"])
    n_blocks = int(meta["layer_end"]) - int(meta["layer_start"])

    if kind in ("bert", "bert_full"):
        if len(module.encoder.layer) != n_blocks:
            raise ValueError(
                f"Expected {n_blocks} BERT layers, got "
                f"{len(module.encoder.layer)}"
            )
        for idx in range(n_blocks):
            pfx = f"l{idx}_"
            lay = module.encoder.layer[idx]
            sa = lay.attention.self
            for lin, wk, bk in (
                (sa.query, "q_w", "q_b"),
                (sa.key, "k_w", "k_b"),
                (sa.value, "v_w", "v_b"),
                (lay.attention.output.dense, "o_w", "o_b"),
                (lay.intermediate.dense, "fc1_w", "fc1_b"),
                (lay.output.dense, "fc2_w", "fc2_b"),
            ):
                _copy_torch_param(lin.weight, weights[f"{pfx}{wk}"])
                _copy_torch_param(lin.bias, weights[f"{pfx}{bk}"])
            for ln, wk, bk in (
                (lay.attention.output.LayerNorm, "ln1_w", "ln1_b"),
                (lay.output.LayerNorm, "ln2_w", "ln2_b"),
            ):
                ln.eps = eps
                _copy_torch_param(ln.weight, weights[f"{pfx}{wk}"])
                _copy_torch_param(ln.bias, weights[f"{pfx}{bk}"])
        return module

    if kind == "gpt2":
        seq = module.transformer.h
        blocks = (
            list(seq)
            if hasattr(seq, "__iter__")
            else list(seq._modules.values())
        )
        if len(blocks) != n_blocks:
            raise ValueError(
                f"expected {n_blocks} GPT-2 block(s), got {len(blocks)}"
            )
        for idx, blk in enumerate(blocks):
            pfx = f"l{idx}_"
            # Curl's GPTLinear stores (in, out) because forward runs x @ W.
            for lin, wk, bk in (
                (blk.attn.c_attn, "c_attn_w", "c_attn_b"),
                (blk.attn.c_proj, "c_proj_w", "c_proj_b"),
                (blk.mlp.c_fc, "mlp_fc_w", "mlp_fc_b"),
                (blk.mlp.c_proj, "mlp_proj_w", "mlp_proj_b"),
            ):
                _copy_torch_param(lin.weight, weights[f"{pfx}{wk}"].T)
                _copy_torch_param(lin.bias, weights[f"{pfx}{bk}"])
            for ln, wk, bk in (
                (blk.ln_1, "ln1_w", "ln1_b"),
                (blk.ln_2, "ln2_w", "ln2_b"),
            ):
                ln.eps = eps
                _copy_torch_param(ln.weight, weights[f"{pfx}{wk}"])
                _copy_torch_param(ln.bias, weights[f"{pfx}{bk}"])
        return module

    raise ValueError(f"unsupported PyTorch checkpoint kind {kind!r}")


def pack_sytorch_weights(ckpt):
    """Pack checkpoint weights in `bench_sigma_cpu.cpp` node order.

    Returns ``(layers, flat_f32)`` matching ``SigmaCpuBackend`` and
    ``run_sigma_cpu._eval_transformer_ref``.
    """
    meta = ckpt["meta"]
    kind = meta["kind"]
    w = ckpt["weights"]
    n_blocks = int(meta["layer_end"]) - int(meta["layer_start"])
    layers = []
    flat = []
    for idx in range(n_blocks):
        pfx = f"l{idx}_"
        if kind == "gpt2":
            layer = {
                "c_attn_w": np.ascontiguousarray(
                    w[f"{pfx}c_attn_w"].T, dtype=np.float32
                ),
                "c_attn_b": np.ascontiguousarray(
                    w[f"{pfx}c_attn_b"], dtype=np.float32
                ),
                "c_proj_w": np.ascontiguousarray(
                    w[f"{pfx}c_proj_w"].T, dtype=np.float32
                ),
                "c_proj_b": np.ascontiguousarray(
                    w[f"{pfx}c_proj_b"], dtype=np.float32
                ),
                "ln0_a": np.ascontiguousarray(
                    w[f"{pfx}ln1_w"], dtype=np.float32
                ),
                "ln0_b": np.ascontiguousarray(
                    w[f"{pfx}ln1_b"], dtype=np.float32
                ),
                "up_w": np.ascontiguousarray(
                    w[f"{pfx}mlp_fc_w"].T, dtype=np.float32
                ),
                "up_b": np.ascontiguousarray(
                    w[f"{pfx}mlp_fc_b"], dtype=np.float32
                ),
                "down_w": np.ascontiguousarray(
                    w[f"{pfx}mlp_proj_w"].T, dtype=np.float32
                ),
                "down_b": np.ascontiguousarray(
                    w[f"{pfx}mlp_proj_b"], dtype=np.float32
                ),
                "ln1_a": np.ascontiguousarray(
                    w[f"{pfx}ln2_w"], dtype=np.float32
                ),
                "ln1_b": np.ascontiguousarray(
                    w[f"{pfx}ln2_b"], dtype=np.float32
                ),
            }
            seq_arrs = [
                layer["ln0_a"],
                layer["ln0_b"],
                layer["c_attn_w"],
                layer["c_attn_b"],
                layer["c_proj_w"],
                layer["c_proj_b"],
                layer["ln1_a"],
                layer["ln1_b"],
                layer["up_w"],
                layer["up_b"],
                layer["down_w"],
                layer["down_b"],
            ]
        elif kind in ("bert", "bert_full"):
            c_attn_w = np.concatenate(
                [w[f"{pfx}q_w"].T, w[f"{pfx}k_w"].T, w[f"{pfx}v_w"].T],
                axis=1,
            )
            c_attn_b = np.concatenate(
                [w[f"{pfx}q_b"], w[f"{pfx}k_b"], w[f"{pfx}v_b"]],
                axis=0,
            )
            layer = {
                "c_attn_w": np.ascontiguousarray(c_attn_w, dtype=np.float32),
                "c_attn_b": np.ascontiguousarray(c_attn_b, dtype=np.float32),
                "c_proj_w": np.ascontiguousarray(
                    w[f"{pfx}o_w"].T, dtype=np.float32
                ),
                "c_proj_b": np.ascontiguousarray(
                    w[f"{pfx}o_b"], dtype=np.float32
                ),
                "ln0_a": np.ascontiguousarray(
                    w[f"{pfx}ln1_w"], dtype=np.float32
                ),
                "ln0_b": np.ascontiguousarray(
                    w[f"{pfx}ln1_b"], dtype=np.float32
                ),
                "up_w": np.ascontiguousarray(
                    w[f"{pfx}fc1_w"].T, dtype=np.float32
                ),
                "up_b": np.ascontiguousarray(
                    w[f"{pfx}fc1_b"], dtype=np.float32
                ),
                "down_w": np.ascontiguousarray(
                    w[f"{pfx}fc2_w"].T, dtype=np.float32
                ),
                "down_b": np.ascontiguousarray(
                    w[f"{pfx}fc2_b"], dtype=np.float32
                ),
                "ln1_a": np.ascontiguousarray(
                    w[f"{pfx}ln2_w"], dtype=np.float32
                ),
                "ln1_b": np.ascontiguousarray(
                    w[f"{pfx}ln2_b"], dtype=np.float32
                ),
            }
            seq_arrs = [
                layer["c_attn_w"],
                layer["c_attn_b"],
                layer["c_proj_w"],
                layer["c_proj_b"],
                layer["ln0_a"],
                layer["ln0_b"],
                layer["up_w"],
                layer["up_b"],
                layer["down_w"],
                layer["down_b"],
                layer["ln1_a"],
                layer["ln1_b"],
            ]
        else:
            raise ValueError(f"pack_sytorch_weights: unsupported kind {kind!r}")
        layers.append(layer)
        for arr in seq_arrs:
            flat.append(np.ascontiguousarray(arr, dtype="<f4").ravel())
    return layers, np.concatenate(flat)


def _verify_plaintext_parity(mname, ckpt):
    """Verify PriX plaintext module reproduces HF `y_ref` within < 2e-5."""
    import jax

    from prix.models.gpt import GPTBlock

    meta = ckpt["meta"]
    kind = meta["kind"]
    if kind == "modern":
        blk = build_block(mname, meta)
        set_weights(blk, ckpt["weights"])
    elif kind == "gpt2":
        blk = GPTBlock(
            int(meta["d_model"]),
            int(meta["n_heads"]),
            approximate_gelu=True,
        )
        apply_checkpoint_weights(blk, ckpt)
    else:
        from benchmark_fss_modes import TransformerBlock

        d = int(meta["d_model"])
        h = int(meta["n_heads"])
        ffn = int(meta["ffn_dim"])
        eps = float(meta["eps"])
        n_blocks = int(meta["layer_end"]) - int(meta["layer_start"])
        if n_blocks == 1:
            blk = TransformerBlock(d, h, ffn, eps=eps)
        else:
            blk = nn.Sequential(
                *[TransformerBlock(d, h, ffn, eps=eps) for _ in range(n_blocks)]
            )
        apply_checkpoint_weights(blk, ckpt)

    with jax.default_device(jax.devices("cpu")[0]):
        plain = np.asarray(blk(ckpt["x"]), dtype=np.float64)
    y_ref = ckpt["y_ref"]
    rel = float(np.abs(plain - y_ref).max() / max(np.abs(y_ref).max(), 1e-12))
    if rel > 2e-5:
        raise ValueError(
            f"{mname}: plaintext parity error {rel:.2e} exceeds 2e-5"
        )


def build_benchmark_checkpoint(mname):
    """Extract, verify (< 2e-5 vs HF), and atomically cache ``mname``."""
    repo, kind, layer_start, layer_end, seq_len, eps = BENCHMARK_CHECKPOINTS[
        mname
    ]
    import torch

    weights = {}
    sublayers = {}
    with torch.no_grad():
        if kind == "modern":
            w, x, y_ref, layer_meta = load_layer(
                mname, layer_start, seq_len=seq_len
            )
            _, x_cal, _, _ = load_layer(
                mname,
                layer_start,
                seq_len=seq_len,
                text=CALIB_TEXT,
                image_url=CALIB_IMAGE_URL,
            )
            weights = w
            meta = {
                **layer_meta,
                "kind": kind,
                "model_name": mname,
                "layer_start": layer_start,
                "layer_end": layer_end,
                "seq_len": int(x.shape[1]),
                "d_model": int(x.shape[2]),
                "n_layers_in_model": int(layer_meta["n_layers_model"]),
                "text_tag": _text_tag(TEXT),
                "calib_tag": _text_tag(CALIB_TEXT),
            }
        elif kind in ("bert", "bert_full"):
            from transformers import AutoModel
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(repo)
            model = AutoModel.from_pretrained(
                repo, attn_implementation="eager", **dtype_kw(torch.float32)
            ).eval()
            ids = _bert_token_ids(tok, seq_len, TEXT)
            cal_ids = _bert_token_ids(tok, seq_len, CALIB_TEXT)
            tt = torch.zeros_like(ids)
            am = torch.ones_like(ids)
            hs = model(
                input_ids=ids,
                token_type_ids=tt,
                attention_mask=am,
                output_hidden_states=True,
            ).hidden_states
            hs_cal = model(
                input_ids=cal_ids,
                token_type_ids=tt,
                attention_mask=am,
                output_hidden_states=True,
            ).hidden_states
            x = to_numpy(hs[layer_start])
            y_ref = to_numpy(hs[layer_end]).astype(np.float64)
            x_cal = to_numpy(hs_cal[layer_start])
            for idx, li in enumerate(range(layer_start, layer_end)):
                weights.update(
                    _extract_bert_layer(model.encoder.layer[li], f"l{idx}_")
                )
            cfg = model.config
            eps_val = float(getattr(cfg, "layer_norm_eps", eps))
            meta = {
                "repo": repo,
                "kind": kind,
                "model_name": mname,
                "layer_start": layer_start,
                "layer_end": layer_end,
                "seq_len": int(seq_len),
                "d_model": int(cfg.hidden_size),
                "n_heads": int(cfg.num_attention_heads),
                "ffn_dim": int(cfg.intermediate_size),
                "eps": eps_val,
                "n_layers_in_model": int(cfg.num_hidden_layers),
                "text_tag": _text_tag(TEXT),
                "calib_tag": _text_tag(CALIB_TEXT),
            }
            if mname == "bert_base":
                lay = model.encoder.layer[layer_start]
                sa = lay.attention.self
                n_h = int(cfg.num_attention_heads)
                hd = int(cfg.hidden_size) // n_h

                def _split_attn_scores(t_x):
                    q = sa.query(t_x).view(1, seq_len, n_h, hd).transpose(1, 2)
                    k = sa.key(t_x).view(1, seq_len, n_h, hd).transpose(1, 2)
                    v = sa.value(t_x).view(1, seq_len, n_h, hd).transpose(1, 2)
                    sc = torch.matmul(q, k.transpose(-2, -1)) * (hd**-0.5)
                    pr = torch.softmax(sc, dim=-1)
                    ct = (
                        torch.matmul(pr, v)
                        .transpose(1, 2)
                        .reshape(1, seq_len, int(cfg.hidden_size))
                    )
                    ln_in = lay.attention.output.dense(ct) + t_x
                    return sc, ln_in

                sc, ln_in = _split_attn_scores(hs[layer_start])
                _, ln_cal = _split_attn_scores(hs_cal[layer_start])
                ln1_out = lay.attention.output.LayerNorm(ln_in)
                gelu_in = lay.intermediate.dense(ln1_out)
                sublayers = {
                    "sub_softmax_in": to_numpy(sc),
                    "sub_ln_in": to_numpy(ln_in),
                    "sub_ln_cal": to_numpy(ln_cal),
                    "sub_ln_w": to_numpy(lay.attention.output.LayerNorm.weight),
                    "sub_ln_b": to_numpy(lay.attention.output.LayerNorm.bias),
                    "sub_gelu_in": to_numpy(gelu_in),
                }
            del model
        elif kind == "gpt2":
            from transformers import AutoModel
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(repo)
            model = AutoModel.from_pretrained(
                repo, attn_implementation="eager", **dtype_kw(torch.float32)
            ).eval()
            ids = _decoder_inputs(tok, seq_len, TEXT)
            cal_ids = _decoder_inputs(tok, seq_len, CALIB_TEXT)
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            hs_cal = model(
                input_ids=cal_ids, output_hidden_states=True
            ).hidden_states
            x = to_numpy(hs[layer_start])
            y_ref = to_numpy(hs[layer_end]).astype(np.float64)
            x_cal = to_numpy(hs_cal[layer_start])
            for idx, li in enumerate(range(layer_start, layer_end)):
                weights.update(_extract_gpt2_layer(model.h[li], f"l{idx}_"))
            cfg = model.config
            eps_val = float(getattr(cfg, "layer_norm_epsilon", eps))
            meta = {
                "repo": repo,
                "kind": kind,
                "model_name": mname,
                "layer_start": layer_start,
                "layer_end": layer_end,
                "seq_len": int(seq_len),
                "d_model": int(cfg.n_embd),
                "n_heads": int(cfg.n_head),
                "ffn_dim": int(4 * cfg.n_embd),
                "eps": eps_val,
                "n_layers_in_model": int(cfg.n_layer),
                "text_tag": _text_tag(TEXT),
                "calib_tag": _text_tag(CALIB_TEXT),
            }
            del model
        else:
            raise ValueError(f"unknown checkpoint kind {kind!r}")

    ckpt = {
        "weights": weights,
        "x": np.asarray(x, dtype=np.float32),
        "x_cal": np.asarray(x_cal, dtype=np.float32),
        "y_ref": np.asarray(y_ref, dtype=np.float64),
        "meta": meta,
        "sublayers": sublayers,
    }
    _verify_plaintext_parity(mname, ckpt)

    path = checkpoint_cache_path(mname)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_dict = {
        "x": ckpt["x"],
        "x_cal": ckpt["x_cal"],
        "y_ref": ckpt["y_ref"],
        "meta_json": np.array(json.dumps(meta)),
    }
    for k, v in weights.items():
        save_dict[f"w__{k}"] = np.asarray(v, dtype=np.float32)
    for k, v in sublayers.items():
        save_dict[k] = np.asarray(v, dtype=np.float32)
    tmp = f"{path}.tmp.{os.getpid()}.npz"
    try:
        np.savez(tmp, **save_dict)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return ckpt


def ensure_benchmark_checkpoints(mnames):
    """Ensure every checkpoint in ``mnames`` is cached in a helper process.

    Runs any missing extractions in a short-lived subprocess so the parent
    benchmark driver never imports ``torch`` or ``jax`` before ``prix.run``.
    """
    missing = []
    seen = set()
    for raw_name in mnames:
        if not raw_name or raw_name in seen:
            continue
        seen.add(raw_name)
        if has_benchmark_checkpoint(raw_name) and not os.path.exists(
            checkpoint_cache_path(raw_name)
        ):
            missing.append(raw_name)
    if not missing:
        return
    bench_dir = os.path.dirname(os.path.abspath(__file__))
    repo_dir = os.path.dirname(bench_dir)
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            f"sys.path.insert(0, {repo_dir!r}); "
            f"sys.path.insert(0, {bench_dir!r}); "
            "import model_registry as mr; "
            "[mr.build_benchmark_checkpoint(m) for m in sys.argv[1:]]"
        ),
        *missing,
    ]
    env = os.environ.copy()
    env.setdefault("JAX_PLATFORMS", "cpu")
    subprocess.run(cmd, check=True, env=env)


def load_benchmark_checkpoint(mname):
    """Load cached NumPy weights, inputs, and FP64 reference for ``mname``."""
    if not has_benchmark_checkpoint(mname):
        raise ValueError(f"unknown benchmark checkpoint {mname!r}")
    path = checkpoint_cache_path(mname)
    if not os.path.exists(path):
        ensure_benchmark_checkpoints([mname])
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"].item()))
        weights = {}
        sublayers = {}
        for k in f.files:
            if k.startswith("w__"):
                weights[k[3:]] = np.asarray(f[k], dtype=np.float32)
            elif k.startswith("sub_"):
                sublayers[k] = np.asarray(f[k], dtype=np.float32)
        return {
            "weights": weights,
            "x": np.asarray(f["x"], dtype=np.float32),
            "x_cal": np.asarray(f["x_cal"], dtype=np.float32),
            "y_ref": np.asarray(f["y_ref"], dtype=np.float64),
            "meta": meta,
            "sublayers": sublayers,
        }


__all__ = [
    "BASE_CONFIGS",
    "BENCHMARK_CHECKPOINTS",
    "BENCH_OVERRIDES",
    "CALIB_IMAGE_URL",
    "CALIB_TEXT",
    "GEMMA",
    "GLUE_DATASETS",
    "GLUE_MODELS",
    "GLUE_TRAIN_FILE",
    "IMAGE_URL",
    "INKLING_REPOS",
    "LAYER_PLAN",
    "MODEL_NOTES",
    "MODERN_BLOCKS",
    "MOE_REPOS",
    "REPOS",
    "SAMPLE_MODES",
    "TEXT",
    "WIKITEXT",
    "apply_checkpoint_weights",
    "apply_checkpoint_weights_pytorch",
    "build_benchmark_checkpoint",
    "build_block",
    "checkpoint_cache_path",
    "dtype_kw",
    "ensure_benchmark_checkpoints",
    "eval_token_windows",
    "has_benchmark_checkpoint",
    "load_benchmark_checkpoint",
    "load_bert_classifier",
    "load_decoder_lm",
    "load_glue_dataset",
    "load_image",
    "load_inkling_layer",
    "load_layer",
    "load_moe_layer",
    "load_vit_eval_batch",
    "pack_sytorch_weights",
    "sample_frame",
    "sample_tag",
    "set_weights",
]

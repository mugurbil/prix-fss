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


__all__ = [
    "BASE_CONFIGS",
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
    "build_block",
    "dtype_kw",
    "eval_token_windows",
    "load_bert_classifier",
    "load_decoder_lm",
    "load_glue_dataset",
    "load_image",
    "load_inkling_layer",
    "load_layer",
    "load_moe_layer",
    "load_vit_eval_batch",
    "sample_frame",
    "sample_tag",
    "set_weights",
]

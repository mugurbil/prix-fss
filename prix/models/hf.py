#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hugging Face checkpoint weight loading for PriX models.

Provides weight-mapping and safetensors utilities for loading released Hugging
Face checkpoints into ``prix.models`` modules. Optional third-party libraries
(``torch``, ``transformers``, ``huggingface_hub``, ``safetensors``) are
imported lazily so ``prix`` has no hard dependency on them.
"""

import dataclasses
import json
import os
import secrets
import struct
import urllib.request

from prix.models import modern

REPOS = {
    "gemma3_270m": "google/gemma-3-270m",
    "gemma2_2b": "google/gemma-2-2b",
    "qwen3_06b": "Qwen/Qwen3-0.6B",
    "smollm2_135m": "HuggingFaceTB/SmolLM2-135M",
    "vit_b16": "google/vit-base-patch16-224",
}
BASE_CONFIGS = {
    "gemma3_270m": modern.GEMMA3_270M,
    "gemma2_2b": modern.GEMMA2_2B,
    "qwen3_06b": modern.QWEN3_06B,
    "smollm2_135m": modern.SMOLLM2_135M,
}
GEMMA = ("gemma3_270m", "gemma2_2b")

MOE_REPOS = {
    "moonlight_16b": "moonshotai/Moonlight-16B-A3B-Instruct",
    "kimi_k2": "moonshotai/Kimi-K2-Instruct",
}
INKLING_REPOS = {
    "inkling2_mini": "thinkingmachines/Inkling-2-Mini",
}

GLUE_MODELS = {
    "bert_tiny_sst2": ("M-FAC/bert-tiny-finetuned-sst2", "sst2", 2, None),
    "bert_base_sst2": ("textattack/bert-base-uncased-SST-2", "sst2", 2, None),
    "bert_base_mrpc": ("textattack/bert-base-uncased-MRPC", "mrpc", 2, None),
    "bert_base_rte": ("textattack/bert-base-uncased-RTE", "rte", 2, None),
    "bert_base_mnli": (
        "textattack/bert-base-uncased-MNLI",
        "mnli",
        3,
        (1, 2, 0),
    ),
}


def to_numpy(tensor):
    """Detach a PyTorch tensor to a float32 CPU NumPy array."""
    return tensor.detach().to("cpu").float().numpy()


def dtype_kw(dt):
    """Return ``from_pretrained`` dtype kwarg for transformers 4.x and >= 5."""
    import transformers

    key = (
        "dtype"
        if int(transformers.__version__.split(".")[0]) >= 5
        else "torch_dtype"
    )
    return {key: dt}


def moe_config(name):
    """Return the ``MoEConfig`` for a known MoE checkpoint name."""
    from prix.models import moe

    return {"moonlight_16b": moe.MOONLIGHT_16B, "kimi_k2": moe.KIMI_K2}[name]


def inkling_config(name):
    """Return the ``InklingConfig`` for a known Inkling checkpoint name."""
    from prix.models import inkling

    return {"inkling2_mini": inkling.INKLING2_MINI}[name]


def build_block(name, meta):
    """Build the ``prix.models.modern`` block for ``name`` from ``meta``."""
    if name == "vit_b16":
        return modern.ViTBlock(eps=meta["eps"])
    c = dataclasses.replace(
        BASE_CONFIGS[name],
        rope_theta=meta["rope_theta"],
        norm_eps=meta["norm_eps"],
    )
    return modern.DecoderBlock(c)


def set_weights(block, weights):
    """Copy ``weights`` (dotted parameter path -> array) into ``block``."""
    import jax.numpy as jnp

    for path, arr in weights.items():
        *mods, pname = path.split(".")
        mod = block
        for m in mods:
            mod = mod[int(m)] if m.isdigit() else getattr(mod, m)
        old = mod._parameters[pname]
        if tuple(old.shape) != tuple(arr.shape):
            raise ValueError(
                f"{path}: checkpoint shape {arr.shape} != "
                f"block shape {tuple(old.shape)}"
            )
        mod.set_parameter(pname, jnp.asarray(arr, dtype=jnp.float32))
    return block


def extract_decoder_layer_weights(model, hc, name, layer):
    """Extract ``(weights, meta)`` of decoder layer ``layer`` from HF ``model``.

    ``weights`` maps ``modern.DecoderBlock`` parameter paths to PyTorch
    tensors; ``hc`` is the text config.
    """
    repo = REPOS[name]
    lay = model.model.layers[layer]
    off = 1.0 if name in GEMMA else 0.0  # Gemma RMSNorm scales by (1 + w)
    a, m = lay.self_attn, lay.mlp
    w = {
        "attn_norm.weight": lay.input_layernorm.weight + off,
        "attn.wq.weight": a.q_proj.weight,
        "attn.wk.weight": a.k_proj.weight,
        "attn.wv.weight": a.v_proj.weight,
        "attn.wo.weight": a.o_proj.weight,
        "mlp.gate.weight": m.gate_proj.weight,
        "mlp.up.weight": m.up_proj.weight,
        "mlp.down.weight": m.down_proj.weight,
    }
    if hasattr(a, "q_norm"):
        w["attn.q_norm.weight"] = a.q_norm.weight + off
        w["attn.k_norm.weight"] = a.k_norm.weight + off
    if name in GEMMA:
        w["attn_post_norm.weight"] = lay.post_attention_layernorm.weight + off
        w["mlp_norm.weight"] = lay.pre_feedforward_layernorm.weight + off
        w["mlp_post_norm.weight"] = lay.post_feedforward_layernorm.weight + off
    else:
        w["mlp_norm.weight"] = lay.post_attention_layernorm.weight

    layer_types = getattr(hc, "layer_types", None) or None
    ltype = layer_types[layer] if layer_types else "full_attention"
    rp = getattr(hc, "rope_parameters", None)  # transformers >= 5
    if isinstance(rp, dict) and ltype in rp and isinstance(rp[ltype], dict):
        rope = float(rp[ltype]["rope_theta"])  # per-layer-type (Gemma 3)
    elif isinstance(rp, dict) and "rope_theta" in rp:
        rope = float(rp["rope_theta"])
    elif getattr(hc, "rope_theta", None) is not None:  # transformers 4.x
        rope = float(hc.rope_theta)
        if name == "gemma3_270m" and ltype == "sliding_attention":
            rope = float(getattr(hc, "rope_local_base_freq", 10000.0))
    else:
        raise ValueError(f"{repo}: cannot find rope_theta in the config")
    meta = {
        "repo": repo,
        "layer": layer,
        "rope_theta": rope,
        "norm_eps": float(getattr(hc, "rms_norm_eps", 1e-6)),
        "layer_type": ltype,
        "sliding_window": getattr(hc, "sliding_window", None),
    }
    return w, meta


def extract_vit_layer_weights(lay, prefix=""):
    """Extract ``ViTBlock`` weights from a transformers 4.x or 5+ ViT layer."""
    if hasattr(lay, "mlp"):  # transformers >= 5
        at, fc1, fc2 = lay.attention, lay.mlp.fc1, lay.mlp.fc2
        q, k, v, o = at.q_proj, at.k_proj, at.v_proj, at.o_proj
    else:  # transformers 4.x
        at = lay.attention
        q, k, v, o = (
            at.attention.query,
            at.attention.key,
            at.attention.value,
            at.output.dense,
        )
        fc1, fc2 = lay.intermediate.dense, lay.output.dense
    return {
        prefix + "ln1.weight": lay.layernorm_before.weight,
        prefix + "ln1.bias": lay.layernorm_before.bias,
        prefix + "attn.q_proj.weight": q.weight,
        prefix + "attn.q_proj.bias": q.bias,
        prefix + "attn.k_proj.weight": k.weight,
        prefix + "attn.k_proj.bias": k.bias,
        prefix + "attn.v_proj.weight": v.weight,
        prefix + "attn.v_proj.bias": v.bias,
        prefix + "attn.out_proj.weight": o.weight,
        prefix + "attn.out_proj.bias": o.bias,
        prefix + "ln2.weight": lay.layernorm_after.weight,
        prefix + "ln2.bias": lay.layernorm_after.bias,
        prefix + "fc1.weight": fc1.weight,
        prefix + "fc1.bias": fc1.bias,
        prefix + "fc2.weight": fc2.weight,
        prefix + "fc2.bias": fc2.bias,
    }


def load_bert_classifier(name_or_repo):
    """Load a fine-tuned HF ``BertForSequenceClassification`` into PriX.

    Returns ``(prix_model, tokenizer, hf_model, meta)``.
    """
    import torch
    from transformers import AutoModelForSequenceClassification
    from transformers import AutoTokenizer

    from prix.models.bert import BertForSequenceClassification

    if name_or_repo in GLUE_MODELS:
        repo, task, num_labels, label_perm = GLUE_MODELS[name_or_repo]
    else:
        repo, task, num_labels, label_perm = name_or_repo, None, None, None

    tok = AutoTokenizer.from_pretrained(repo)
    hf_model = AutoModelForSequenceClassification.from_pretrained(
        repo, **dtype_kw(torch.float32)
    ).eval()
    cfg = hf_model.config
    n_labels = int(num_labels if num_labels is not None else cfg.num_labels)
    prix_model = BertForSequenceClassification(
        vocab_size=int(cfg.vocab_size),
        emb_size=int(cfg.hidden_size),
        seq_len=int(cfg.max_position_embeddings),
        n_heads=int(cfg.num_attention_heads),
        n_layers=int(cfg.num_hidden_layers),
        num_labels=n_labels,
        eps=float(cfg.layer_norm_eps),
    )

    sd = hf_model.state_dict()
    weights = {}
    for k, v in sd.items():
        if k == "bert.embeddings.position_ids":
            continue
        arr = to_numpy(v)
        if label_perm is not None and k in (
            "classifier.weight",
            "classifier.bias",
        ):
            arr = arr[list(label_perm)]
        weights[k] = arr

    set_weights(prix_model, weights)
    meta = {
        "name": name_or_repo,
        "repo": repo,
        "task": task,
        "num_labels": n_labels,
        "n_layers": int(cfg.num_hidden_layers),
        "hidden_size": int(cfg.hidden_size),
        "n_heads": int(cfg.num_attention_heads),
        "eps": float(cfg.layer_norm_eps),
        "label_perm": label_perm,
    }
    return prix_model, tok, hf_model, meta


def load_vit_classifier(repo="google/vit-base-patch16-224"):
    """Load a Hugging Face ``ViTForImageClassification`` into ``ViTClassifier``.

    Returns ``(prix_model, processor, hf_model, meta)``.
    """
    import torch
    from transformers import ViTForImageClassification
    from transformers import ViTImageProcessor

    hf_model = ViTForImageClassification.from_pretrained(
        repo, attn_implementation="eager", **dtype_kw(torch.float32)
    ).eval()
    proc = ViTImageProcessor.from_pretrained(repo)
    eps = float(hf_model.config.layer_norm_eps)
    n_layers = int(hf_model.config.num_hidden_layers)
    prix_model = modern.ViTClassifier(
        dim=int(hf_model.config.hidden_size),
        n_heads=int(hf_model.config.num_attention_heads),
        ffn_dim=int(hf_model.config.intermediate_size),
        n_layers=n_layers,
        num_labels=int(hf_model.config.num_labels),
        eps=eps,
    )

    vit = hf_model.vit
    layers = vit.layers if hasattr(vit, "layers") else vit.encoder.layer
    w = {}
    for i in range(n_layers):
        for k, v in extract_vit_layer_weights(
            layers[i], prefix=f"layers.{i}."
        ).items():
            w[k] = to_numpy(v)
    w["layernorm.weight"] = to_numpy(vit.layernorm.weight)
    w["layernorm.bias"] = to_numpy(vit.layernorm.bias)
    w["classifier.weight"] = to_numpy(hf_model.classifier.weight)
    w["classifier.bias"] = to_numpy(hf_model.classifier.bias)
    set_weights(prix_model, w)

    meta = {
        "repo": repo,
        "n_layers": n_layers,
        "eps": eps,
    }
    return prix_model, proc, hf_model, meta


def read_safetensors_keys(repo, keys, weight_map):
    """Read ``keys`` from checkpoint shards, dequantizing FP8 blocks."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    import torch

    out, by_file = {}, {}
    for k in keys:
        by_file.setdefault(weight_map[k], []).append(k)
    for fname, ks in sorted(by_file.items()):
        with safe_open(hf_hub_download(repo, fname), framework="pt") as f:
            names = set(f.keys())
            for k in ks:
                t = f.get_tensor(k)
                sk = k[: -len("weight")] + "weight_scale_inv"
                if (
                    t.dtype == torch.float8_e4m3fn and sk in names
                ):  # 128x128 block scales (Kimi K2)
                    s = f.get_tensor(sk).float()
                    s = s.repeat_interleave(128, 0)[
                        : t.shape[0]
                    ].repeat_interleave(128, 1)[:, : t.shape[1]]
                    t = t.float() * s
                out[k] = t.float()
    return out


def _safetensors_dtype(code):
    import torch

    return {
        "F32": (torch.float32, 4),
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
        "U8": (torch.uint8, 1),
        "I8": (torch.int8, 1),
        "F8_E4M3": (torch.float8_e4m3fn, 1),
    }[code]


def _range_get(url, start, end, token=None):
    """Fetch inclusive byte range ``[start, end]`` from ``url``."""
    expected = int(end) - int(start) + 1
    if expected <= 0:
        raise ValueError(f"invalid byte range [{start}, {end}]")
    hdrs = {"Range": f"bytes={start}-{end}"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=300) as resp:
        status = getattr(resp, "status", 206)
        raw = resp.read()
    if status != 206 and not (status == 200 and start == 0):
        raise OSError(
            f"HTTP Range request to {url!r} returned status {status} "
            f"(expected 206)"
        )
    if len(raw) != expected:
        raise OSError(
            f"HTTP Range request [{start}, {end}] returned {len(raw)} bytes "
            f"(expected {expected})"
        )
    return raw


def _safetensors_header(repo, filename, cache_dir, token=None):
    """Return ``(data_base_offset, header_dict)`` cached under ``cache_dir``."""
    from huggingface_hub import hf_hub_url

    os.makedirs(cache_dir, exist_ok=True)
    hdr_path = os.path.join(cache_dir, f"{filename}.header.json")
    if os.path.exists(hdr_path):
        with open(hdr_path) as f:
            d = json.load(f)
        return int(d["base"]), d["meta"]
    url = hf_hub_url(repo, filename)
    hdr_len = struct.unpack("<Q", _range_get(url, 0, 7, token=token))[0]
    meta = json.loads(_range_get(url, 8, 8 + hdr_len - 1, token=token))
    base = 8 + hdr_len
    tmp = f"{hdr_path}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    with open(tmp, "w") as f:
        json.dump({"base": base, "meta": meta}, f)
    os.replace(tmp, hdr_path)
    return base, meta


def fetch_safetensors_slices(
    repo, filename, keys, embed_rows=None, cache_dir=None, return_files=False
):
    """Stream selected tensors (and optional embed rows) via HTTP Range.

    Avoids downloading a multi-GB single-file checkpoint when loading one
    layer. Fetched tensors are cached in ``cache_dir`` (default
    ``~/.cache/prix/hf_slices/<repo>/``) with atomic temp files so concurrent
    processes cannot clobber each other. When ``return_files=True``, returns
    ``(tensors, file_descriptors)``.
    """
    from huggingface_hub import get_token
    from huggingface_hub import hf_hub_url
    from huggingface_hub import try_to_load_from_cache
    from safetensors import safe_open
    import torch

    local = try_to_load_from_cache(repo, filename)
    if isinstance(local, str) and os.path.exists(local):
        out, files = {}, {}
        with safe_open(local, framework="pt") as f:
            for k in keys:
                t = f.get_tensor(k)
                out[k] = t
                files[k] = {
                    "safetensors": True,
                    "path": local,
                    "key": k,
                    "shape": list(t.shape),
                }
            if embed_rows is not None:
                ek, rows = embed_rows
                out[ek] = f.get_slice(ek)[rows]
        return (out, files) if return_files else out

    if cache_dir is None:
        slug = repo.replace("/", "__")
        cache_dir = os.path.expanduser(f"~/.cache/prix/hf_slices/{slug}")
    token = get_token()
    base, meta = _safetensors_header(repo, filename, cache_dir, token=token)
    url = hf_hub_url(repo, filename)
    out, files = {}, {}

    for k in keys:
        info = meta[k]
        dt, _ = _safetensors_dtype(info["dtype"])
        start, end = info["data_offsets"]
        safe_name = k.replace("/", "_") + ".bin"
        cpath = os.path.join(cache_dir, safe_name)
        if os.path.exists(cpath) and os.path.getsize(cpath) == (end - start):
            with open(cpath, "rb") as f:
                raw = f.read()
        else:
            raw = _range_get(url, base + start, base + end - 1, token=token)
            tmp = f"{cpath}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
            try:
                with open(tmp, "wb") as f:
                    f.write(raw)
                os.replace(tmp, cpath)
            except Exception:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
        files[k] = {
            "safetensors": False,
            "path": cpath,
            "shape": list(info["shape"]),
            "dtype": info["dtype"],
        }
        out[k] = (
            torch.frombuffer(bytearray(raw), dtype=dt)
            .reshape(info["shape"])
            .clone()
        )

    if embed_rows is not None:
        ek, rows = embed_rows
        info = meta[ek]
        dt, itemsize = _safetensors_dtype(info["dtype"])
        row_bytes = int(info["shape"][1]) * itemsize
        start0 = base + info["data_offsets"][0]
        uniq = sorted({int(r) for r in rows})
        row_map = {}
        for r in uniq:
            r0 = start0 + r * row_bytes
            raw = _range_get(url, r0, r0 + row_bytes - 1, token=token)
            row_map[r] = (
                torch.frombuffer(bytearray(raw), dtype=dt)
                .reshape(info["shape"][1])
                .clone()
            )
        out[ek] = torch.stack([row_map[int(r)] for r in rows], dim=0)

    return (out, files) if return_files else out

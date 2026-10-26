#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Loads one layer of a released Hugging Face checkpoint into the matching `modern.py` block and
returns that layer's real input / output hidden states, computed by `transformers` on real data
(a fixed English passage, or a COCO image for ViT). Requires `torch`, `transformers` and, for the
gated Gemma checkpoints, a Hugging Face login with the license accepted.

    from examples.llms.models.hf_weights import load_layer
    weights, x, y_ref, meta = load_layer("qwen3_06b", layer=6, seq_len=128)
    blk = build_block("qwen3_06b", meta); set_weights(blk, weights)
"""

import dataclasses

import numpy as np

from examples.llms.models import modern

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

TEXT = (
    "Secure multi-party computation lets several parties compute a function of their private inputs "
    "without revealing those inputs to each other. In private inference, one party holds the weights of a "
    "neural network and another holds the input, such as a medical record or a confidential document. "
    "Transformers are hard to evaluate this way because of their nonlinear layers: softmax, layer "
    "normalization and activation functions such as GELU and SiLU. Researchers have proposed polynomial "
    "approximations, Fourier series, wavelet look-up tables and function secret sharing to make these "
    "layers cheaper, each with a different balance of rounds, communication and accuracy. The river ran "
    "past the old mill, and the children counted the boats until the sun went down behind the hills."
)
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"  # two cats; the standard HF docs example


def _np(t):
    return t.detach().to("cpu").float().numpy()


def _decoder_inputs(tok, seq_len):
    ids = tok(TEXT, return_tensors="pt")["input_ids"]
    while ids.shape[1] < seq_len:  # repeat the passage if it is shorter than seq_len
        import torch

        ids = torch.cat([ids, ids[:, 1:]], dim=1)
    return ids[:, :seq_len]


def load_layer(name, layer, seq_len=128):
    """Returns (weights: dict path -> np.ndarray, x, y_ref, meta) for one layer of `name`."""
    import torch

    repo = REPOS[name]
    with torch.no_grad():
        if name == "vit_b16":
            from transformers import ViTImageProcessor, ViTModel

            model = ViTModel.from_pretrained(repo, torch_dtype=torch.float32, attn_implementation="eager").eval()
            proc = ViTImageProcessor.from_pretrained(repo)
            try:
                import io
                import urllib.request

                from PIL import Image

                img = Image.open(io.BytesIO(urllib.request.urlopen(IMAGE_URL, timeout=30).read())).convert("RGB")
                source = IMAGE_URL
            except Exception:  # noqa: BLE001  (offline: fall back to a smooth synthetic image)
                from PIL import Image

                yy, xx = np.mgrid[0:224, 0:224]
                img = Image.fromarray((127 + 120 * np.stack([np.sin(xx / 17), np.cos(yy / 23), np.sin((xx + yy) / 31)], -1)).astype(np.uint8))
                source = "synthetic"
            hs = model(**proc(images=img, return_tensors="pt"), output_hidden_states=True).hidden_states
            if hasattr(model, "layers"):  # transformers >= 5
                lay = model.layers[layer]
                at, fc1, fc2 = lay.attention, lay.mlp.fc1, lay.mlp.fc2
                q, k, v, o = at.q_proj, at.k_proj, at.v_proj, at.o_proj
            else:  # transformers 4.x
                lay = model.encoder.layer[layer]
                at = lay.attention
                q, k, v, o = at.attention.query, at.attention.key, at.attention.value, at.output.dense
                fc1, fc2 = lay.intermediate.dense, lay.output.dense
            w = {
                "ln1.weight": lay.layernorm_before.weight, "ln1.bias": lay.layernorm_before.bias,
                "attn.q_proj.weight": q.weight, "attn.q_proj.bias": q.bias,
                "attn.k_proj.weight": k.weight, "attn.k_proj.bias": k.bias,
                "attn.v_proj.weight": v.weight, "attn.v_proj.bias": v.bias,
                "attn.out_proj.weight": o.weight, "attn.out_proj.bias": o.bias,
                "ln2.weight": lay.layernorm_after.weight, "ln2.bias": lay.layernorm_after.bias,
                "fc1.weight": fc1.weight, "fc1.bias": fc1.bias,
                "fc2.weight": fc2.weight, "fc2.bias": fc2.bias,
            }
            meta = {"repo": repo, "layer": layer, "input": source, "eps": float(model.config.layer_norm_eps)}
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32, attn_implementation="eager").eval()
            tok = AutoTokenizer.from_pretrained(repo)
            ids = _decoder_inputs(tok, seq_len)
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            hc = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
            lay = model.model.layers[layer]
            off = 1.0 if name in GEMMA else 0.0  # Gemma RMSNorm scales by (1 + w)
            a, m = lay.self_attn, lay.mlp
            w = {
                "attn_norm.weight": lay.input_layernorm.weight + off,
                "attn.wq.weight": a.q_proj.weight, "attn.wk.weight": a.k_proj.weight,
                "attn.wv.weight": a.v_proj.weight, "attn.wo.weight": a.o_proj.weight,
                "mlp.gate.weight": m.gate_proj.weight, "mlp.up.weight": m.up_proj.weight, "mlp.down.weight": m.down_proj.weight,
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
            meta = {"repo": repo, "layer": layer, "input": "TEXT", "rope_theta": rope,
                    "norm_eps": float(getattr(hc, "rms_norm_eps", 1e-6)),
                    "layer_type": ltype,
                    "sliding_window": getattr(hc, "sliding_window", None)}
        weights = {k: _np(v) for k, v in w.items()}
        x, y = _np(hs[layer]), _np(hs[layer + 1])
    meta["n_layers_model"] = len(hs) - 1
    del model
    return weights, x, y, meta


def build_block(name, meta):
    """The `modern.py` block for `name` with per-layer settings from `meta` (random weights)."""
    if name == "vit_b16":
        return modern.ViTBlock(eps=meta["eps"])
    c = dataclasses.replace(BASE_CONFIGS[name], rope_theta=meta["rope_theta"], norm_eps=meta["norm_eps"])
    return modern.DecoderBlock(c)


def set_weights(block, weights):
    """Copies `weights` (dotted path -> array) into `block`, checking every shape."""
    import jax.numpy as jnp

    for path, arr in weights.items():
        *mods, pname = path.split(".")
        mod = block
        for m in mods:
            mod = getattr(mod, m)
        old = mod._parameters[pname]
        if tuple(old.shape) != tuple(arr.shape):
            raise ValueError(f"{path}: checkpoint shape {arr.shape} != block shape {tuple(old.shape)}")
        mod.set_parameter(pname, jnp.asarray(arr, dtype=jnp.float32))
    return block


# ----------------------------------------------------------------------------- MoE (DeepSeek-V3 family)
MOE_REPOS = {"moonlight_16b": "moonshotai/Moonlight-16B-A3B-Instruct", "kimi_k2": "moonshotai/Kimi-K2-Instruct"}


def _moe_cfg(name):
    from examples.llms.models import moe

    return {"moonlight_16b": moe.MOONLIGHT_16B, "kimi_k2": moe.KIMI_K2}[name]


def _read_tensors(repo, keys, weight_map):
    """Reads `keys` from the checkpoint shards (downloaded on demand), dequantizing FP8 blocks."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    out, by_file = {}, {}
    for k in keys:
        by_file.setdefault(weight_map[k], []).append(k)
    for fname, ks in sorted(by_file.items()):
        with safe_open(hf_hub_download(repo, fname), framework="pt") as f:
            names = set(f.keys())
            for k in ks:
                t = f.get_tensor(k)
                sk = k[: -len("weight")] + "weight_scale_inv"
                if t.dtype == torch.float8_e4m3fn and sk in names:  # 128x128 block scales (Kimi K2)
                    s = f.get_tensor(sk).float()
                    s = s.repeat_interleave(128, 0)[: t.shape[0]].repeat_interleave(128, 1)[:, : t.shape[1]]
                    t = t.float() * s
                out[k] = t.float()
    return out


def _hf_layer(hc, layer, sd, prefix):
    """A transformers DeepseekV3DecoderLayer loaded from per-expert checkpoint tensors."""
    import torch
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3DecoderLayer

    L = DeepseekV3DecoderLayer(hc, layer).eval()
    own = {}
    E = hc.n_routed_experts
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue
        name = k[len(prefix):]
        if ".experts." in name:
            continue
        own[name] = v
    if layer >= hc.first_k_dense_replace:
        gate = [sd[f"{prefix}mlp.experts.{e}.gate_proj.weight"] for e in range(E)]
        up = [sd[f"{prefix}mlp.experts.{e}.up_proj.weight"] for e in range(E)]
        down = [sd[f"{prefix}mlp.experts.{e}.down_proj.weight"] for e in range(E)]
        own["mlp.experts.gate_up_proj"] = torch.stack([torch.cat([g, u], 0) for g, u in zip(gate, up)])
        own["mlp.experts.down_proj"] = torch.stack(down)
    own = {k: v for k, v in own.items() if not k.endswith("rotary_emb.inv_freq")}
    missing, unexpected = L.load_state_dict(own, strict=False)
    missing = [m for m in missing if "rotary" not in m]
    if missing or unexpected:
        raise ValueError(f"layer {layer}: missing {missing}, unexpected {unexpected}")
    L._experts_implementation = "eager"
    return L


def load_moe_layer(name, layer, seq_len=32):
    """
    (weights: MoEBlock path -> np.ndarray, x, y_ref, meta) for layer `layer` of a DeepSeek-V3-family
    checkpoint (Moonlight, Kimi K2). Only the shards with the embeddings and layers 0..layer are
    downloaded; the input hidden state is computed by running the embeddings and the earlier layers
    with transformers' DeepseekV3DecoderLayer on the same English passage as the other models.
    """
    import json

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, DeepseekV3Config
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3RotaryEmbedding

    from examples.llms.models import moe

    repo = MOE_REPOS[name]
    c = _moe_cfg(name)
    raw = json.load(open(hf_hub_download(repo, "config.json")))
    raw = {k: v for k, v in raw.items() if k not in ("auto_map", "architectures", "quantization_config")}
    try:
        hc = DeepseekV3Config(**raw)
    except TypeError:
        hc = moe.hf_config(c)
    hc._attn_implementation = "eager"
    hc._experts_implementation = "eager"
    wm = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))["weight_map"]
    keys = ["model.embed_tokens.weight"] + [k for k in wm if any(k.startswith(f"model.layers.{i}.") for i in range(layer + 1))
                                             and not k.endswith("weight_scale_inv")]
    sd = _read_tensors(repo, keys, wm)
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    ids = _decoder_inputs(tok, seq_len)
    with torch.no_grad():
        h = torch.nn.functional.embedding(ids, sd["model.embed_tokens.weight"])
        pos = torch.arange(ids.shape[1])[None]
        cos, sin = DeepseekV3RotaryEmbedding(hc)(h, pos)
        t = ids.shape[1]
        mask = torch.full((t, t), float("-inf")).triu(1)[None, None]
        for i in range(layer + 1):
            L = _hf_layer(hc, i, sd, f"model.layers.{i}.")
            x = h
            h = L(h, attention_mask=mask, position_embeddings=(cos, sin), position_ids=pos)
            h = h[0] if isinstance(h, tuple) else h
            if i < layer:
                del L
    prefix = f"model.layers.{layer}."
    lsd = {k[len(prefix):]: v.numpy() for k, v in sd.items() if k.startswith(prefix)}
    weights = moe.hf_layer_weights(lsd, c)
    meta = {"repo": repo, "layer": layer, "input": "TEXT", "seq_len": int(ids.shape[1]),
            "dense": layer < c.first_k_dense}
    return weights, _np(x), _np(h), meta

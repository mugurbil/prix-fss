#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Mixture-of-experts decoder blocks with multi-head latent attention.

Implements the DeepSeek-V3 architecture used by Kimi K2 and Moonlight. One
block = RMSNorm -> MLA -> residual -> RMSNorm -> MoE (or a dense SwiGLU MLP for
the first `first_k_dense` layers) -> residual, written once for plaintext JAX
arrays and secret-shared `prix.Array`s (see `prix.nn.MLAttention` and
`prix.nn.MoE`).

Expert routing is oblivious by default: the top-k choice stays secret and every
expert runs on every token (`prix.nn.MoE`). Dimensions come from the released
Hugging Face configs.
"""

import dataclasses
from dataclasses import dataclass
import math

import numpy as np

from examples.llms.models.modern import DecoderConfig
from examples.llms.models.modern import GatedMLP
import prix.nn as nn


@dataclass
class MoEConfig:
    """Hyperparameters for a DeepSeek-V3 style MoE decoder."""

    name: str
    dim: int
    n_heads: int
    kv_lora_rank: int
    qk_nope_dim: int
    qk_rope_dim: int
    v_dim: int
    q_lora_rank: int | None
    n_experts: int
    top_k: int
    moe_ffn_dim: int
    n_shared: int
    dense_ffn_dim: int
    first_k_dense: int
    n_layers: int
    routed_scale: float
    rope_theta: float = 50000.0
    norm_eps: float = 1e-6
    yarn: dict | None = (
        None  # transformers rope_scaling dict for YaRN (Kimi K2)
    )
    routing: str = "oblivious"
    topk_method: str = "pairwise"
    expert_chunk: int | None = None
    max_len: int = 4096


MOONLIGHT_16B = MoEConfig(
    "Moonlight 16B-A3B",
    dim=2048,
    n_heads=16,
    kv_lora_rank=512,
    qk_nope_dim=128,
    qk_rope_dim=64,
    v_dim=128,
    q_lora_rank=None,
    n_experts=64,
    top_k=6,
    moe_ffn_dim=1408,
    n_shared=2,
    dense_ffn_dim=11264,
    first_k_dense=1,
    n_layers=27,
    routed_scale=2.446,
    norm_eps=1e-5,
)
KIMI_K2 = MoEConfig(
    "Kimi K2",
    dim=7168,
    n_heads=64,
    kv_lora_rank=512,
    qk_nope_dim=128,
    qk_rope_dim=64,
    v_dim=128,
    q_lora_rank=1536,
    n_experts=384,
    top_k=8,
    moe_ffn_dim=2048,
    n_shared=1,
    dense_ffn_dim=18432,
    first_k_dense=1,
    n_layers=61,
    routed_scale=2.827,
    yarn={
        "type": "yarn",
        "factor": 32.0,
        "beta_fast": 1.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
    },
)
TINY_MOE = MoEConfig(
    "tiny MoE",
    dim=16,
    n_heads=2,
    kv_lora_rank=8,
    qk_nope_dim=4,
    qk_rope_dim=4,
    v_dim=4,
    q_lora_rank=None,
    n_experts=8,
    top_k=2,
    moe_ffn_dim=8,
    n_shared=1,
    dense_ffn_dim=24,
    first_k_dense=1,
    n_layers=2,
    routed_scale=2.0,
    norm_eps=1e-5,
    max_len=64,
)


def _yarn_find_dim(n_rot, dim, base, max_pos):
    return (dim * math.log(max_pos / (n_rot * 2 * math.pi))) / (
        2 * math.log(base)
    )


def yarn_rope(c: MoEConfig):
    """Compute ``(inv_freq, softmax_scale)`` for ``c.yarn``."""
    d, base, y = c.qk_rope_dim, c.rope_theta, c.yarn
    qk = c.qk_nope_dim + c.qk_rope_dim
    if not y:
        return None, qk**-0.5
    factor, orig = y["factor"], y["original_max_position_embeddings"]
    pos = base ** (np.arange(0, d, 2, dtype=np.float64) / d)
    extra, inter = 1.0 / pos, 1.0 / (factor * pos)
    low = max(
        math.floor(_yarn_find_dim(y.get("beta_fast", 32), d, base, orig)), 0
    )
    high = min(
        math.ceil(_yarn_find_dim(y.get("beta_slow", 1), d, base, orig)), d - 1
    )
    ramp = np.clip(
        (np.arange(d // 2, dtype=np.float64) - low) / max(high - low, 1e-3),
        0,
        1,
    )
    extra_factor = 1 - ramp
    inv = inter * (1 - extra_factor) + extra * extra_factor
    ms = y.get("mscale_all_dim", 0)
    scale = qk**-0.5
    if ms:
        m = 0.1 * ms * math.log(factor) + 1.0
        scale *= m * m
    return inv, scale


class MoEBlock(nn.Module):
    """DeepSeek-V3 decoder block with MLA and MoE (or dense FFN)."""

    def __init__(self, c: MoEConfig, layer=None):
        super().__init__()
        self.c = c
        inv, scale = yarn_rope(c)
        self.attn_norm = nn.RMSNorm(c.dim, c.norm_eps)
        self.attn = nn.MLAttention(
            c.dim,
            c.n_heads,
            c.kv_lora_rank,
            c.qk_nope_dim,
            c.qk_rope_dim,
            c.v_dim,
            q_lora_rank=c.q_lora_rank,
            rope_theta=c.rope_theta,
            inv_freq=inv,
            softmax_scale=scale,
            norm_eps=c.norm_eps,
            max_len=c.max_len,
        )
        self.mlp_norm = nn.RMSNorm(c.dim, c.norm_eps)
        self.dense = layer is not None and layer < c.first_k_dense
        if self.dense:
            self.mlp = GatedMLP(
                DecoderConfig(
                    c.name, c.dim, c.n_heads, c.n_heads, 1, c.dense_ffn_dim, 1
                )
            )
        else:
            self.mlp = nn.MoE(
                c.dim,
                c.n_experts,
                c.top_k,
                c.moe_ffn_dim,
                n_shared=c.n_shared,
                routed_scale=c.routed_scale,
                routing=c.routing,
                topk_method=c.topk_method,
                expert_chunk=c.expert_chunk,
            )

    def forward(self, x):
        """Run pre-norm MLA and MoE/dense MLP residual sublayers."""
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


def hf_layer_weights(sd, c: MoEConfig, prefix=""):
    """Map one ``DeepseekV3DecoderLayer`` state dict to ``MoEBlock`` paths.

    Supports both stacked ``experts.gate_up_proj`` (transformers >= 5) and
    per-expert checkpoint keys. ``sd`` maps names (after ``prefix``) to numpy
    arrays.
    """

    def get_tensor(k):
        return sd[prefix + k]

    def has_tensor(k):
        return (prefix + k) in sd

    w = {
        "attn_norm.weight": get_tensor("input_layernorm.weight"),
        "mlp_norm.weight": get_tensor("post_attention_layernorm.weight"),
    }
    a = "self_attn."
    for k in (
        ["q_proj"] if c.q_lora_rank is None else ["q_a_proj", "q_b_proj"]
    ) + ["kv_a_proj_with_mqa", "kv_b_proj", "o_proj"]:
        w[f"attn.{k}.weight"] = get_tensor(a + k + ".weight")
    if c.q_lora_rank is not None:
        w["attn.q_a_layernorm.weight"] = get_tensor(a + "q_a_layernorm.weight")
    w["attn.kv_a_layernorm.weight"] = get_tensor(a + "kv_a_layernorm.weight")
    if has_tensor("mlp.gate_proj.weight"):  # dense layer
        w.update(
            {
                "mlp.gate.weight": get_tensor("mlp.gate_proj.weight"),
                "mlp.up.weight": get_tensor("mlp.up_proj.weight"),
                "mlp.down.weight": get_tensor("mlp.down_proj.weight"),
            }
        )
        return w
    w["mlp.gate.weight"] = get_tensor("mlp.gate.weight")
    w["mlp.e_score_correction_bias"] = get_tensor(
        "mlp.gate.e_score_correction_bias"
    )
    f = c.moe_ffn_dim
    if has_tensor("mlp.experts.gate_up_proj"):
        gu, dn = (
            get_tensor("mlp.experts.gate_up_proj"),
            get_tensor("mlp.experts.down_proj"),
        )  # (E, 2f, d), (E, d, f)
        w["mlp.w_gate"] = np.transpose(gu[:, :f, :], (0, 2, 1))
        w["mlp.w_up"] = np.transpose(gu[:, f:, :], (0, 2, 1))
        w["mlp.w_down"] = np.transpose(dn, (0, 2, 1))
    else:
        E = c.n_experts
        w["mlp.w_gate"] = np.stack(
            [
                get_tensor(f"mlp.experts.{e}.gate_proj.weight").T
                for e in range(E)
            ]
        )
        w["mlp.w_up"] = np.stack(
            [get_tensor(f"mlp.experts.{e}.up_proj.weight").T for e in range(E)]
        )
        w["mlp.w_down"] = np.stack(
            [
                get_tensor(f"mlp.experts.{e}.down_proj.weight").T
                for e in range(E)
            ]
        )
    w["mlp.shared_gate.weight"] = get_tensor(
        "mlp.shared_experts.gate_proj.weight"
    )
    w["mlp.shared_up.weight"] = get_tensor("mlp.shared_experts.up_proj.weight")
    w["mlp.shared_down.weight"] = get_tensor(
        "mlp.shared_experts.down_proj.weight"
    )
    return w


def hf_config(c: MoEConfig, n_layers=None):
    """Build a transformers ``DeepseekV3Config`` with ``c``'s dimensions."""
    from transformers import DeepseekV3Config

    kw = dict(
        hidden_size=c.dim,
        num_attention_heads=c.n_heads,
        num_key_value_heads=c.n_heads,
        kv_lora_rank=c.kv_lora_rank,
        q_lora_rank=c.q_lora_rank,
        qk_nope_head_dim=c.qk_nope_dim,
        qk_rope_head_dim=c.qk_rope_dim,
        v_head_dim=c.v_dim,
        n_routed_experts=c.n_experts,
        num_experts_per_tok=c.top_k,
        moe_intermediate_size=c.moe_ffn_dim,
        n_shared_experts=c.n_shared,
        intermediate_size=c.dense_ffn_dim,
        first_k_dense_replace=c.first_k_dense,
        num_hidden_layers=n_layers or c.n_layers,
        routed_scaling_factor=c.routed_scale,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        rms_norm_eps=c.norm_eps,
        vocab_size=128,
        max_position_embeddings=c.max_len,
        hidden_act="silu",
        attention_bias=False,
        rope_interleave=True,
    )
    rp = {"rope_type": "default", "rope_theta": c.rope_theta}
    if c.yarn:
        rp = {
            "rope_type": "yarn",
            "rope_theta": c.rope_theta,
            **{k: v for k, v in c.yarn.items() if k != "type"},
        }
    try:
        return DeepseekV3Config(rope_parameters=rp, **kw)
    except TypeError:  # transformers 4.x
        return DeepseekV3Config(
            rope_theta=c.rope_theta, rope_scaling=c.yarn, **kw
        )


def tiny(**overrides):
    """Return a copy of ``TINY_MOE`` with ``overrides`` applied."""
    return dataclasses.replace(TINY_MOE, **overrides)


# Benchmark registry (random weights; real checkpoints go through
# hf_weights.load_moe_layer). Kimi K2 is not registered: one MoE layer is
# 16.9 B weights, which does not fit as random float32 parameters here.
# e.g. {"routing": "revealed", "topk_method": "argmax"} from benchmark flags.
BENCH_OVERRIDES = {}


def _moonlight_stack(n=1):
    """Build 1 MoE layer (layer 1) for n == 1, or layers 0..n-1 for n > 1."""
    c = dataclasses.replace(MOONLIGHT_16B, expert_chunk=16, **BENCH_OVERRIDES)
    if n == 1:
        return nn.Sequential(MoEBlock(c, layer=1))
    return nn.Sequential(*[MoEBlock(c, layer=i) for i in range(n)])


# Layer composition of the registered models: Moonlight-16B-A3B has 27 layers,
# 1 dense (layer 0, first_k_dense = 1) + 26 MoE. One measured block is an MoE
# layer, so extrapolated totals cover the 26 MoE layers; `<model>_full` runs all
# 27 layers.
LAYER_PLAN = {
    "moonlight_moe": {
        "n_layers": MOONLIGHT_16B.n_layers,
        "n_dense_layers": MOONLIGHT_16B.first_k_dense,
        "n_moe_layers": MOONLIGHT_16B.n_layers - MOONLIGHT_16B.first_k_dense,
    }
}


def register(blocks):
    """Register MoE blocks in the benchmark block registry."""
    blocks["moonlight_moe"] = (
        _moonlight_stack,
        2048,
        32,
        MOONLIGHT_16B.n_layers,
        "Moonlight 16B-A3B (27 layers: 1 dense + 26 MoE)",
    )
    return blocks

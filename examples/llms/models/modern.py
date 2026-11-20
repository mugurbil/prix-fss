#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Single Transformer blocks of 2024-2025 open models.

Written once for both plaintext JAX arrays (the accuracy reference) and
secret-shared `prix.Array`s.

Each block follows the corresponding Hugging Face implementation; the
dimensions are those of the released checkpoints (see `MODERN_BLOCKS`). What
each one adds to the protocol study:

  - `Gemma3Block`     (Gemma 3 270M): GeGLU MLP, QK-norm, pre- and post-sublayer
                      RMSNorms.
  - `Gemma2Block`     (Gemma 2 2B):   attention-logit softcapping
                      `c * tanh(x / c)` (c = 50).
  - `Qwen3Block`      (Qwen3 0.6B):   grouped-query attention with per-head
                      QK-norm.
  - `LlamaStyleBlock` (SmolLM2 135M): Llama architecture (GQA, RoPE, SwiGLU),
                      small enough to run all 30 layers end to end.
  - `ViTBlock`        (ViT-B/16, also the SigLIP-B/16 vision tower): pre-LN
                      encoder, 197 tokens.

The plaintext path matches the Hugging Face layers exactly (RoPE in the
half-split `rotate_half` layout, GELU-tanh where the model uses it, Gemma's
`(1 + w)` RMSNorm scale folded into the loaded weight; `hf_weights.py` loads
checkpoints). Under MPC, GELU-tanh is evaluated with PriX's GELU approximation
of the exact GELU; the two functions differ by <= 3e-4, which is part of the
reported error against the real model.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.nn as nn


# ---------------------------------------------------------------------------
# Dual-mode ops
# ---------------------------------------------------------------------------
def _private(x):
    return isinstance(x, prix.Array)


def _reshape(x, *shape):
    return x.reshape(*shape) if _private(x) else jnp.reshape(x, shape)


def _swap(x, a, b):
    return x.transpose(a, b) if _private(x) else jnp.swapaxes(x, a, b)


def _act(x, name):
    if _private(x):
        return getattr(x, "gelu" if name == "gelu_tanh" else name)()
    nn.observe_activation_input("gelu" if name == "gelu_tanh" else name, x)
    if name == "gelu":
        return jax.nn.gelu(x, approximate=False)
    if name == "gelu_tanh":
        return jax.nn.gelu(x, approximate=True)
    if name == "silu":
        return jax.nn.silu(x)
    if name == "tanh":
        return jnp.tanh(x)
    raise ValueError(name)


def _softmax(x):
    return x.softmax(dim=-1) if _private(x) else jax.nn.softmax(x, axis=-1)


# exp(-1024) = 0, and |x| stays far inside the 48-bit FSS comparison range.
_MASK_VALUE = -1024.0


def _causal(scores):
    """Apply public causal mask on (b, h, t, t) scores.

    Masked logits get a public additive -1024 (-128 under CrypTen's `limit` exp,
    see `prix.nn.module.causal_mask_value`).
    """
    t = scores.shape[-1]
    mask = jnp.where(
        jnp.tril(jnp.ones((t, t), dtype=bool)),
        0.0,
        nn.module.causal_mask_value(),
    ).astype(jnp.float32)
    return scores + mask


def _causal_softmax(scores):
    """Apply causal softmax on (b, h, t, t) scores with a public mask."""
    t = scores.shape[-1]
    keep = jnp.tril(jnp.ones((t, t), dtype=bool))
    if _private(scores):
        return scores.softmax(dim=-1, mask=keep)
    return jax.nn.softmax(jnp.where(keep, scores, -jnp.inf), axis=-1)


def _repeat_kv(x, n_rep):
    """(b, t, kv, d) -> (b, t, kv * n_rep, d)."""
    if n_rep == 1:
        return x
    b, t, kv, d = x.shape
    if _private(x):
        return (
            x[:, :, :, None, :]
            .expand(b, t, kv, n_rep, d)
            .reshape(b, t, kv * n_rep, d)
        )
    return jnp.repeat(x, n_rep, axis=2)


def _rope_tables(head_dim, max_len, theta):
    inv = 1.0 / (
        theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    )
    ang = np.outer(np.arange(max_len, dtype=np.float64), inv)
    return jnp.asarray(np.cos(ang), jnp.float32), jnp.asarray(
        np.sin(ang), jnp.float32
    )


def _rope(x, cos, sin):
    """Apply Hugging Face half-split RoPE on (b, t, h, d)."""
    b, t, h, d = x.shape
    c, s = cos[:t, None, :], sin[:t, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    if _private(x):
        return prix.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


# ---------------------------------------------------------------------------
# Decoder blocks
# ---------------------------------------------------------------------------
@dataclass
class DecoderConfig:
    """Hyperparameters for modern decoder blocks (Gemma, Qwen, Llama)."""

    name: str
    dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_dim: int
    n_layers: int
    act: str = (
        "silu"  # gate activation: silu (SwiGLU), gelu or gelu_tanh (GeGLU)
    )
    qk_norm: bool = False  # Qwen3 / Gemma 3
    sandwich_norm: bool = False  # Gemma 2/3: post-attention & post-MLP norms
    softcap: float = 0.0  # Gemma 2: attention logit softcapping
    query_scale: float = 0.0  # 0 -> head_dim ** -0.5
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    max_len: int = 4096


class DecoderAttention(nn.Module):
    """Grouped-query causal attention with optional QK-norm and softcapping."""

    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.c = c
        self.n_rep = c.n_heads // c.n_kv_heads
        self.wq = nn.Linear(c.dim, c.n_heads * c.head_dim, bias=False)
        self.wk = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=False)
        self.wv = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=False)
        self.wo = nn.Linear(c.n_heads * c.head_dim, c.dim, bias=False)
        if c.qk_norm:
            self.q_norm = nn.RMSNorm(c.head_dim, c.norm_eps)
            self.k_norm = nn.RMSNorm(c.head_dim, c.norm_eps)
        self.cos, self.sin = _rope_tables(c.head_dim, c.max_len, c.rope_theta)

    def forward(self, x):
        """Compute grouped-query causal self-attention."""
        c = self.c
        b, t, _ = x.shape
        q = _reshape(self.wq(x), b, t, c.n_heads, c.head_dim)
        k = _reshape(self.wk(x), b, t, c.n_kv_heads, c.head_dim)
        v = _reshape(self.wv(x), b, t, c.n_kv_heads, c.head_dim)
        if c.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = _rope(q, self.cos, self.sin), _rope(k, self.cos, self.sin)
        k, v = _repeat_kv(k, self.n_rep), _repeat_kv(v, self.n_rep)
        q, k, v = _swap(q, 1, 2), _swap(k, 1, 2), _swap(v, 1, 2)  # (b, h, t, d)
        q_scale = c.query_scale or c.head_dim**-0.5
        kt = _swap(k, 2, 3)
        if c.softcap:
            eff_scale = q_scale / c.softcap
            scores = (
                q.matmul(kt, scale=eff_scale)
                if isinstance(q, prix.Array)
                else (q @ kt) * eff_scale
            )
            scores = _act(scores, "tanh") * c.softcap
        else:
            scores = (
                q.matmul(kt, scale=q_scale)
                if isinstance(q, prix.Array)
                else (q @ kt) * q_scale
            )
        p = _causal_softmax(scores)
        out = _reshape(_swap(p @ v, 1, 2), b, t, c.n_heads * c.head_dim)
        return self.wo(out)


class GatedMLP(nn.Module):
    """SwiGLU / GeGLU gated feed-forward network."""

    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.act = c.act
        self.gate = nn.Linear(c.dim, c.ffn_dim, bias=False)
        self.up = nn.Linear(c.dim, c.ffn_dim, bias=False)
        self.down = nn.Linear(c.ffn_dim, c.dim, bias=False)

    def forward(self, x):
        """Apply gated activation and down-projection."""
        return self.down(_act(self.gate(x), self.act) * self.up(x))


class DecoderBlock(nn.Module):
    """Pre-norm decoder block with optional sandwich norms (Gemma 2/3)."""

    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.c = c
        self.attn_norm = nn.RMSNorm(c.dim, c.norm_eps)
        self.attn = DecoderAttention(c)
        self.mlp_norm = nn.RMSNorm(c.dim, c.norm_eps)
        self.mlp = GatedMLP(c)
        if c.sandwich_norm:
            self.attn_post_norm = nn.RMSNorm(c.dim, c.norm_eps)
            self.mlp_post_norm = nn.RMSNorm(c.dim, c.norm_eps)

    def forward(self, x):
        """Run attention and gated MLP residual sublayers."""
        h = self.attn(self.attn_norm(x))
        if self.c.sandwich_norm:
            h = self.attn_post_norm(h)
        x = x + h
        h = self.mlp(self.mlp_norm(x))
        if self.c.sandwich_norm:
            h = self.mlp_post_norm(h)
        return x + h


class DecoderStack(nn.Module):
    """Stack of ``n_layers`` identical ``DecoderBlock`` modules."""

    def __init__(self, c: DecoderConfig, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([DecoderBlock(c) for _ in range(n_layers)])

    def forward(self, x):
        """Run all decoder blocks sequentially."""
        for layer in self.layers:
            x = layer(x)
        return x


# Dimensions from the released Hugging Face configs.
GEMMA3_270M = DecoderConfig(
    "Gemma 3 270M",
    dim=640,
    n_heads=4,
    n_kv_heads=1,
    head_dim=256,
    ffn_dim=2048,
    n_layers=18,
    act="gelu_tanh",
    qk_norm=True,
    sandwich_norm=True,
    query_scale=256**-0.5,
    rope_theta=1e6,
)
GEMMA2_2B = DecoderConfig(
    "Gemma 2 2B",
    dim=2304,
    n_heads=8,
    n_kv_heads=4,
    head_dim=256,
    ffn_dim=9216,
    n_layers=26,
    act="gelu_tanh",
    sandwich_norm=True,
    softcap=50.0,
    query_scale=256**-0.5,
)
QWEN3_06B = DecoderConfig(
    "Qwen3 0.6B",
    dim=1024,
    n_heads=16,
    n_kv_heads=8,
    head_dim=128,
    ffn_dim=3072,
    n_layers=28,
    qk_norm=True,
    rope_theta=1e6,
)
QWEN3_8B = DecoderConfig(
    "Qwen3 8B",
    dim=4096,
    n_heads=32,
    n_kv_heads=8,
    head_dim=128,
    ffn_dim=12288,
    n_layers=36,
    qk_norm=True,
    rope_theta=1e6,
)
SMOLLM2_135M = DecoderConfig(
    "SmolLM2 135M",
    dim=576,
    n_heads=9,
    n_kv_heads=3,
    head_dim=64,
    ffn_dim=1536,
    n_layers=30,
    rope_theta=1e5,
    norm_eps=1e-5,
)


# ---------------------------------------------------------------------------
# Encoder block
# ---------------------------------------------------------------------------
class ViTBlock(nn.Module):
    """Pre-LN encoder block (ViT-B/16 and SigLIP-B/16 vision tower)."""

    def __init__(self, dim=768, n_heads=12, ffn_dim=3072, eps=1e-12):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=eps)
        self.attn = nn.MultiheadAttention(dim, n_heads)
        self.ln2 = nn.LayerNorm(dim, eps=eps)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x):
        """Run pre-LN self-attention and GELU MLP residual sublayers."""
        h = self.ln1(x)
        x = x + self.attn(h, h, h)
        return x + self.fc2(_act(self.fc1(self.ln2(x)), "gelu"))


class ViTClassifier(nn.Module):
    """Full 12-layer ViT-B/16 image classifier."""

    def __init__(
        self,
        dim=768,
        n_heads=12,
        ffn_dim=3072,
        n_layers=12,
        num_labels=1000,
        eps=1e-12,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [ViTBlock(dim, n_heads, ffn_dim, eps=eps) for _ in range(n_layers)]
        )
        self.layernorm = nn.LayerNorm(dim, eps=eps)
        self.classifier = nn.Linear(dim, num_labels)

    def forward(self, x, return_hidden_states=False):
        """Run ViT encoder stack, final LayerNorm, and classification head."""
        hidden_states = []
        for layer in self.layers:
            x = layer(x)
            if return_hidden_states:
                hidden_states.append(x)
        normed = self.layernorm(x)
        cls_token = normed[:, 0]
        logits = self.classifier(cls_token)
        if return_hidden_states:
            return logits, hidden_states
        return logits


# name -> (factory(n_layers), d_model, default seq_len, full_layers, label)
MODERN_BLOCKS = {
    "gemma3_270m": (
        lambda n=1: DecoderStack(GEMMA3_270M, n),
        640,
        128,
        18,
        "Gemma 3 270M",
    ),
    "gemma2_2b": (
        lambda n=1: DecoderStack(GEMMA2_2B, n),
        2304,
        128,
        26,
        "Gemma 2 2B",
    ),
    "qwen3_06b": (
        lambda n=1: DecoderStack(QWEN3_06B, n),
        1024,
        128,
        28,
        "Qwen3 0.6B",
    ),
    "qwen3_8b": (
        lambda n=1: DecoderStack(QWEN3_8B, n),
        4096,
        128,
        36,
        "Qwen3 8B",
    ),
    "qwen3_8b_8": (
        lambda n=1: DecoderStack(QWEN3_8B, n),
        4096,
        8,
        36,
        "Qwen3 8B (8 tokens)",
    ),
    "smollm2_135m": (
        lambda n=1: DecoderStack(SMOLLM2_135M, n),
        576,
        128,
        30,
        "SmolLM2 135M",
    ),
    "vit_b16": (
        lambda n=1: nn.Sequential(*[ViTBlock() for _ in range(n)]),
        768,
        197,
        12,
        "ViT-B/16 (SigLIP-B/16 tower)",
    ),
}

#!/usr/bin/env python3
"""Private Llama model implementation for PriX."""

from dataclasses import dataclass

import jax.numpy as jnp

import prix
import prix.nn as nn


@dataclass
class LlamaConfig:
    """Hyperparameters for a Llama decoder model."""

    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    multiple_of: int
    ffn_dim_multiplier: float
    norm_eps: float
    rope_theta: float
    head_dim: int
    max_seq_len: int
    use_scaled_rope: bool


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, norm_eps, norm_weights_size):
        super().__init__()
        self.norm_eps = norm_eps
        self.norm_weights = nn.Parameter(
            jnp.ones(norm_weights_size, dtype=jnp.float32)
        )

    def forward(self, tensor):
        """Normalize ``tensor`` over the last dimension."""
        return (
            tensor
            * (tensor.pow(2).mean(-1, keepdim=True) + self.norm_eps).inv_sqrt()
        ) * self.norm_weights(None)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for queries and keys."""

    def __init__(self, rope_theta, head_dim, max_seq_len):
        super().__init__()
        self.rope_theta = rope_theta
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.register_buffer("freqs_cis", self.calculate_rope_frequencies())

    def calculate_rope_frequencies(self):
        """Precompute cosine and sine RoPE frequency table."""
        freqs = 1.0 / (
            self.rope_theta
            ** (
                jnp.arange(0, self.head_dim, 2)[: (self.head_dim // 2)].astype(
                    jnp.float32
                )
                / self.head_dim
            )
        )
        t = jnp.arange(self.max_seq_len, dtype=jnp.float32)
        freqs = jnp.outer(t, freqs)
        freqs_cis = jnp.stack([jnp.cos(freqs), jnp.sin(freqs)], axis=-1)
        return freqs_cis

    def forward(self, q):
        """Apply rotary position embeddings to ``q``."""
        q_split = q.view(*q.shape[:-1], -1, 2)
        a = q_split[..., 0]
        b = q_split[..., 1]
        seq_len = q.size(1)
        c = self.freqs_cis[:seq_len, None, :, 0]
        d = self.freqs_cis[:seq_len, None, :, 1]

        q_rotated = prix.stack([a * c - b * d, b * c + a * d], dim=-1)
        q_rotated = q_rotated.view(q.size())
        return q_rotated


def repeat_kv(x, n_rep):
    """Repeat key/value heads ``n_rep`` times for grouped-query attention."""
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim)
        .reshape(batch_size, seq_len, n_kv_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    """Grouped-query causal self-attention with optional KV cache."""

    def __init__(self, config, cache=False):
        super().__init__()
        self.inner_dim = config.dim // config.n_heads
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.wq = nn.Linear(
            config.dim, config.n_heads * self.inner_dim, bias=False
        )
        self.wk = nn.Linear(
            config.dim, config.n_kv_heads * self.inner_dim, bias=False
        )
        self.wv = nn.Linear(
            config.dim, config.n_kv_heads * self.inner_dim, bias=False
        )
        self.wo = nn.Linear(
            config.n_heads * self.inner_dim, config.dim, bias=False
        )

        self.rope = RotaryEmbedding(
            config.rope_theta, config.head_dim, config.max_seq_len
        )

        self.cache = cache
        if cache:
            self.cache_k = nn.Parameter(jnp.array([], dtype=jnp.float32))
            self.cache_v = nn.Parameter(jnp.array([], dtype=jnp.float32))

    def forward(self, x):
        """Compute grouped-query causal self-attention."""
        batch_size, seq_len, _ = x.shape

        xq, xk, xv = nn.coalesced_linear(x, (self.wq, self.wk, self.wv))

        xq = xq.view(batch_size, seq_len, self.n_heads, self.inner_dim)
        xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.inner_dim)
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.inner_dim)

        xq = self.rope(xq)
        xk = self.rope(xk)

        if self.cache:
            if self.cache_k.data is None or self.cache_k.data.numel() == 0:
                self.cache_k.data = xk
                self.cache_v.data = xv
            else:
                self.cache_k.data = prix.cat([self.cache_k.data, xk], dim=1)
                self.cache_v.data = prix.cat([self.cache_v.data, xv], dim=1)

            xk = self.cache_k.data
            xv = self.cache_v.data

        keys = repeat_kv(xk, self.n_rep)
        values = repeat_kv(xv, self.n_rep)

        xq = xq.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        scale = self.inner_dim**-0.5
        kt = keys.transpose(2, 3)
        scores = (
            xq.matmul(kt, scale=scale)
            if isinstance(xq, prix.Array)
            else xq.matmul(kt) * scale
        )
        q_len, k_len = scores.shape[-2], scores.shape[-1]
        # Causal mask (query i is position k_len - q_len + i; with a KV cache
        # q_len may be 1).
        keep = jnp.arange(k_len)[None, :] <= (
            jnp.arange(q_len)[:, None] + (k_len - q_len)
        )
        scores = scores.softmax(dim=-1, mask=keep)

        output = scores.matmul(values)
        output = output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return self.wo(output)


class FeedForward(nn.Module):
    """SwiGLU feed-forward network for a Llama block."""

    def __init__(self, config):
        super().__init__()
        self.rms = RMSNorm(config.norm_eps, config.dim)
        hidden_dim = 4 * config.dim
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = int(config.ffn_dim_multiplier * hidden_dim)
        hidden_dim = config.multiple_of * (
            (hidden_dim + config.multiple_of - 1) // config.multiple_of
        )
        self.w1 = nn.Linear(config.dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, config.dim, bias=False)
        self.w3 = nn.Linear(config.dim, hidden_dim, bias=False)

    def forward(self, x):
        """Apply SwiGLU MLP transformation."""
        gate, x_v = nn.coalesced_linear(x, (self.w1, self.w3))
        swish = gate.silu()
        x = swish * x_v
        x = self.w2(x)
        return x


class Transformer(nn.Module):
    """Pre-norm Llama decoder block."""

    def __init__(self, config, cache=False):
        super().__init__()
        self.attn_norm = RMSNorm(config.norm_eps, config.dim)
        self.attention = Attention(config, cache)
        self.ffn_norm = RMSNorm(config.norm_eps, config.dim)
        self.ffn = FeedForward(config)

    def forward(self, x):
        """Run attention and SwiGLU FFN residual sublayers."""
        h = self.attn_norm(x)
        h = self.attention(h)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Llama(nn.Module):
    """Llama decoder model with optional embeddings and output projection."""

    def __init__(
        self,
        embed_dim,
        head_dim,
        n_layers,
        n_kv_heads,
        vocab_size,
        multiple_of,
        ffn_dim_multiplier,
        seq_len,
        full=False,
        cache=False,
    ):
        super().__init__()
        self.full = full
        self.embed_dim, self.head_dim = embed_dim, head_dim
        self.config = LlamaConfig(
            self.embed_dim,
            n_layers,
            self.head_dim,
            n_kv_heads,
            vocab_size,
            multiple_of,
            ffn_dim_multiplier,
            1e-05,
            500000.0,
            self.embed_dim // self.head_dim,
            seq_len,
            True,
        )
        self.layers = nn.ModuleList(
            [
                Transformer(self.config, cache)
                for _ in range(self.config.n_layers)
            ]
        )
        if full:
            self.embedding = nn.Embedding(
                self.config.vocab_size, self.config.dim
            )
            self.output = nn.Linear(
                self.config.dim, self.config.vocab_size, bias=False
            )

    def forward(self, x):
        """Run Llama decoder stack and optional LM head."""
        if self.full:
            x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        if self.full:
            x = self.output(x)
        return x


class Llama1B(Llama):
    """Llama 1B model configuration."""

    def __init__(self, seq_len, full=False, cache=False):
        super().__init__(
            embed_dim=2048,
            head_dim=32,
            n_layers=16,
            n_kv_heads=8,
            vocab_size=128256,
            multiple_of=256,
            ffn_dim_multiplier=1.5,
            seq_len=seq_len,
            full=full,
            cache=cache,
        )


class Llama8B(Llama):
    """Llama 8B model configuration."""

    def __init__(self, seq_len, full=False, cache=False):
        super().__init__(
            embed_dim=4096,
            head_dim=32,
            n_layers=32,
            n_kv_heads=8,
            vocab_size=128256,
            multiple_of=1024,
            ffn_dim_multiplier=1.3,
            seq_len=seq_len,
            full=full,
            cache=cache,
        )

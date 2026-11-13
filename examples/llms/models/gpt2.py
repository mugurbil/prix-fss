#!/usr/bin/env python3
"""Private GPT-2 model implementation for PriX."""

import math

import jax
import jax.numpy as jnp

import prix
import prix.nn as nn
from prix.nn.module import _next_init_key


class GPTLinear(nn.Module):
    """Linear layer with uniform Xavier-style initialization."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        bound = 1.0 / math.sqrt(max(1, in_features))
        w = jax.random.uniform(
            _next_init_key(),
            (in_features, out_features),
            dtype=jnp.float32,
            minval=-bound,
            maxval=bound,
        )
        self.register_parameter("weight", w, requires_grad=False)
        if bias:
            b = jax.random.uniform(
                _next_init_key(),
                (out_features,),
                dtype=jnp.float32,
                minval=-bound,
                maxval=bound,
            )
            self.register_parameter("bias", b)

    def forward(self, x):
        """Apply linear projection and optional bias."""
        output = x.matmul(self.weight)
        if hasattr(self, "bias") and "bias" in self._parameters:
            output = output.add(self.bias)
        return output


class Attention(nn.Module):
    """Multi-head causal self-attention layer."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            "invalid heads and embedding dimension"
        )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.search_dim = embed_dim // num_heads

        self.c_attn = GPTLinear(embed_dim, 3 * embed_dim)
        self.c_proj = GPTLinear(embed_dim, embed_dim)

    def forward(self, x, mask=True):
        """Compute multi-head self-attention with optional causal mask."""
        batch_size = x.shape[0]
        seq_len = x.shape[1]

        query, key, value = self.c_attn(x).split(self.embed_dim, dim=2)
        query = query.reshape(
            batch_size, seq_len, self.num_heads, self.search_dim
        ).transpose(1, 2)
        key = key.reshape(
            batch_size, seq_len, self.num_heads, self.search_dim
        ).permute(0, 2, 3, 1)
        value = value.reshape(
            batch_size, seq_len, self.num_heads, self.search_dim
        ).transpose(1, 2)

        scale = query.size(-1) ** -0.5
        attn = (
            query.matmul(key, scale=scale)
            if isinstance(query, prix.Array)
            else query.matmul(key) * scale
        )
        keep = (
            jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool)) if mask else None
        )
        attn = attn.softmax(dim=-1, mask=keep)

        y = (
            attn.matmul(value)
            .transpose(1, 2)
            .reshape(batch_size, seq_len, self.embed_dim)
        )
        y = self.c_proj(y)
        return y


class GPTMLP(nn.Module):
    """Feed-forward network for a GPT block."""

    def __init__(self, embed_dim):
        super().__init__()
        self.c_fc = GPTLinear(embed_dim, embed_dim * 4)
        self.gelu = nn.GELU()
        self.c_proj = GPTLinear(embed_dim * 4, embed_dim)

    def forward(self, x):
        """Apply two-layer GELU feed-forward network."""
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class GPTBlock(nn.Module):
    """Pre-norm Transformer decoder block for GPT."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.ln_2 = nn.LayerNorm(embed_dim)
        self.attn = Attention(embed_dim, num_heads)
        self.mlp = GPTMLP(embed_dim)

    def forward(self, x):
        """Run self-attention and MLP residual sublayers."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    """Stack of GPT decoder blocks with optional embeddings and final norm."""

    def __init__(
        self, embed_dim, num_heads, num_blocks, vocab_size, seq_len, full
    ):
        super().__init__()
        self.full = full
        self.embed_dim = embed_dim
        self.h = nn.Sequential(
            *[GPTBlock(embed_dim, num_heads) for _ in range(num_blocks)]
        )
        if full:
            self.wte = nn.Embedding(vocab_size, embed_dim)
            self.wpe = nn.Embedding(seq_len, embed_dim)
            self.ln_f = nn.LayerNorm(embed_dim)

    def forward(self, x, target=None):
        """Compute hidden states for token IDs or input embeddings."""
        if self.full:
            tok_embedding = self.wte(x)
            pos_embedding = self.wpe.weight[: x.size()[1], :].reshape(
                1, x.size()[1], -1
            )
            x = tok_embedding + pos_embedding
        x = self.h(x)
        if self.full:
            x = self.ln_f(x)
        return x


class GPT(nn.Module):
    """GPT decoder model with optional language modeling head."""

    def __init__(
        self, embed_dim, num_heads, num_blocks, vocab_size, seq_len, full=True
    ):
        super().__init__()
        self.full = full
        self.embed_dim = embed_dim
        self.transformer = Transformer(
            embed_dim, num_heads, num_blocks, vocab_size, seq_len, full
        )
        if full:
            self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, x, target=None):
        """Run Transformer backbone and optional LM head."""
        x = self.transformer(x, target)
        if self.full:
            x = self.lm_head(x)
        return x


class GPT2(GPT):
    """GPT-2 small (12 layers, 768 hidden size)."""

    def __init__(self, seq_len, full=True):
        super().__init__(
            embed_dim=768,
            num_heads=12,
            num_blocks=12,
            vocab_size=50257,
            seq_len=seq_len,
            full=full,
        )


class GPT2LMHead(GPT):
    """GPT-2 small with full language modeling head."""

    def __init__(self, seq_len=1024):
        super().__init__(
            embed_dim=768,
            num_heads=12,
            num_blocks=12,
            vocab_size=50257,
            seq_len=seq_len,
        )

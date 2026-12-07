#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private GPT-2 model implementation for PriX.

Written once for both plaintext JAX arrays and secret-shared ``prix.Array``s.
"""

import jax
import jax.numpy as jnp

import prix
import prix.nn as nn


class Attention(nn.Module):
    """Multi-head causal self-attention layer."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.c_attn = nn.Linear(embed_dim, 3 * embed_dim)
        self.c_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, mask=True):
        """Compute multi-head self-attention with optional causal mask."""
        batch_size, seq_len, _ = x.shape
        qkv = self.c_attn(x)
        is_private = isinstance(qkv, prix.Array)

        if is_private:
            query, key, value = qkv.split(self.embed_dim, dim=2)
            query = query.reshape(
                batch_size, seq_len, self.num_heads, self.head_dim
            ).transpose(1, 2)
            key = key.reshape(
                batch_size, seq_len, self.num_heads, self.head_dim
            ).permute(0, 2, 3, 1)
            value = value.reshape(
                batch_size, seq_len, self.num_heads, self.head_dim
            ).transpose(1, 2)
        else:
            query, key, value = jnp.split(qkv, 3, axis=2)
            query = jnp.swapaxes(
                jnp.reshape(
                    query, (batch_size, seq_len, self.num_heads, self.head_dim)
                ),
                1,
                2,
            )
            key = jnp.transpose(
                jnp.reshape(
                    key, (batch_size, seq_len, self.num_heads, self.head_dim)
                ),
                (0, 2, 3, 1),
            )
            value = jnp.swapaxes(
                jnp.reshape(
                    value, (batch_size, seq_len, self.num_heads, self.head_dim)
                ),
                1,
                2,
            )

        scale = self.head_dim**-0.5
        keep = (
            jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool)) if mask else None
        )
        if is_private:
            attn = query.matmul(key, scale=scale)
            attn = attn.softmax(dim=-1, mask=keep)
            y = (
                attn.matmul(value)
                .transpose(1, 2)
                .reshape(batch_size, seq_len, self.embed_dim)
            )
        else:
            attn = jnp.matmul(query, key) * scale
            if keep is not None:
                attn = jnp.where(keep, attn, -jnp.inf)
            attn = jax.nn.softmax(attn, axis=-1)
            y = jnp.reshape(
                jnp.swapaxes(jnp.matmul(attn, value), 1, 2),
                (batch_size, seq_len, self.embed_dim),
            )
        return self.c_proj(y)


class GPTMLP(nn.Module):
    """Feed-forward network for a GPT block."""

    def __init__(self, embed_dim, approximate_gelu=False):
        super().__init__()
        self.c_fc = nn.Linear(embed_dim, embed_dim * 4)
        self.gelu = nn.GELU(approximate=approximate_gelu)
        self.c_proj = nn.Linear(embed_dim * 4, embed_dim)

    def forward(self, x):
        """Apply two-layer GELU feed-forward network."""
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class GPTBlock(nn.Module):
    """Pre-norm Transformer decoder block for GPT."""

    def __init__(self, embed_dim, num_heads, approximate_gelu=False):
        super().__init__()
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.ln_2 = nn.LayerNorm(embed_dim)
        self.attn = Attention(embed_dim, num_heads)
        self.mlp = GPTMLP(embed_dim, approximate_gelu=approximate_gelu)

    def forward(self, x):
        """Run self-attention and MLP residual sublayers."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    """Stack of GPT decoder blocks with optional embeddings and final norm."""

    def __init__(
        self,
        embed_dim,
        num_heads,
        num_blocks,
        vocab_size,
        seq_len,
        full,
        approximate_gelu=False,
    ):
        super().__init__()
        self.full = full
        self.embed_dim = embed_dim
        self.h = nn.Sequential(
            *[
                GPTBlock(
                    embed_dim, num_heads, approximate_gelu=approximate_gelu
                )
                for _ in range(num_blocks)
            ]
        )
        if full:
            self.wte = nn.Embedding(vocab_size, embed_dim)
            self.wpe = nn.Embedding(seq_len, embed_dim)
            self.ln_f = nn.LayerNorm(embed_dim)

    def forward(self, x, target=None):
        """Compute hidden states for token IDs or input embeddings."""
        if self.full:
            seq_len = x.shape[1]
            tok_embedding = self.wte(x)
            pos_embedding = self.wpe.weight[:seq_len, :].reshape(
                1, seq_len, self.embed_dim
            )
            x = tok_embedding + pos_embedding
        x = self.h(x)
        if self.full:
            x = self.ln_f(x)
        return x


class GPT(nn.Module):
    """GPT decoder model with optional language modeling head."""

    def __init__(
        self,
        embed_dim,
        num_heads,
        num_blocks,
        vocab_size,
        seq_len,
        full=True,
        approximate_gelu=False,
    ):
        super().__init__()
        self.full = full
        self.embed_dim = embed_dim
        self.transformer = Transformer(
            embed_dim,
            num_heads,
            num_blocks,
            vocab_size,
            seq_len,
            full,
            approximate_gelu=approximate_gelu,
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

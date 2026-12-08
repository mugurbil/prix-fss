#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private ModernBERT model implementation for PriX.

Written once for both plaintext JAX arrays and secret-shared ``prix.Array``s.
"""

import jax
import jax.numpy as jnp

import prix
import prix.nn as nn


def _is_private(x):
    return isinstance(x, prix.Array)


class ModernBertEmbeddings(nn.Module):
    """Token embedding and layer normalization for ModernBERT."""

    def __init__(self, vocab_size, hidden_size):
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size, bias=False)

    def forward(self, input_ids):
        """Embed ``input_ids`` and apply LayerNorm."""
        return self.norm(self.tok_embeddings(input_ids))


class ModernBertRotaryEmbedding(nn.Module):
    """Rotary Position Embedding for ModernBERT attention."""

    def __init__(self, dim, base):
        super().__init__()
        self.inv_freq = 1.0 / (
            base ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim)
        )

    def forward(self, x):
        """Compute cosine and sine rotary embeddings for ``x``'s length."""
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        position_ids_expanded = jnp.arange(0, seq_len, dtype=jnp.float32)[
            None, None, :
        ]
        inv_freq_expanded = jnp.broadcast_to(
            self.inv_freq[None, :, None],
            (batch_size, self.inv_freq.shape[0], 1),
        )
        freqs = jnp.swapaxes(inv_freq_expanded @ position_ids_expanded, 1, 2)
        emb = jnp.concatenate([freqs, freqs], axis=-1)
        return jnp.cos(emb), jnp.sin(emb)


def rotate_half(x):
    """Rotate half the hidden dims of ``x``."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    if _is_private(x):
        return prix.cat([-x2, x1], dim=-1)
    return jnp.concatenate([-x2, x1], axis=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Apply Rotary Position Embedding to query and key tensors."""
    cos = jnp.expand_dims(cos, axis=unsqueeze_dim)
    sin = jnp.expand_dims(sin, axis=unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class ModernBertAttention(nn.Module):
    """Alternating global and sliding-window local self-attention."""

    def __init__(self, hidden_size, n_heads, layer_id):
        super().__init__()
        self.local_attention = 128
        self.global_attn_every_n_layers = 3
        self.hidden_size = hidden_size
        self.layer_id = layer_id

        if self.layer_id % self.global_attn_every_n_layers != 0:
            base = 10_000
        else:
            base = 160_000

        self.n_heads = n_heads
        self.Wqkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.head_dim = hidden_size // n_heads
        self.rotary_emb = ModernBertRotaryEmbedding(self.head_dim, base)
        self.Wo = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states, attention_mask=None):
        """Compute global or local-window RoPE self-attention."""
        batch_size, seq_len, _ = hidden_states.shape
        qkv = self.Wqkv(hidden_states)
        cos, sin = self.rotary_emb(qkv)
        is_private = _is_private(qkv)

        if is_private:
            query, key, value = qkv.split(self.hidden_size, dim=2)
            query = query.reshape(
                batch_size, seq_len, self.n_heads, self.head_dim
            ).transpose(1, 2)
            key = key.reshape(
                batch_size, seq_len, self.n_heads, self.head_dim
            ).transpose(1, 2)
            value = value.reshape(
                batch_size, seq_len, self.n_heads, self.head_dim
            ).transpose(1, 2)
        else:
            query, key, value = jnp.split(qkv, 3, axis=2)
            query = jnp.swapaxes(
                jnp.reshape(
                    query, (batch_size, seq_len, self.n_heads, self.head_dim)
                ),
                1,
                2,
            )
            key = jnp.swapaxes(
                jnp.reshape(
                    key, (batch_size, seq_len, self.n_heads, self.head_dim)
                ),
                1,
                2,
            )
            value = jnp.swapaxes(
                jnp.reshape(
                    value, (batch_size, seq_len, self.n_heads, self.head_dim)
                ),
                1,
                2,
            )

        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        scale = self.head_dim**-0.5

        keep = None
        if self.layer_id % self.global_attn_every_n_layers != 0:
            rows = jnp.arange(seq_len)[:, None]
            keep = jnp.abs(rows - rows.T) <= self.local_attention // 2
        if attention_mask is not None:
            am = jnp.asarray(attention_mask)
            if am.dtype == jnp.bool_:
                pad_keep = am
            elif jnp.issubdtype(am.dtype, jnp.integer):
                pad_keep = am > 0
            else:
                pad_keep = am > -1e3
            if pad_keep.ndim == 2:
                pad_keep = pad_keep[:, None, None, :]
            keep = pad_keep if keep is None else (keep & pad_keep)

        if is_private:
            attn = query.matmul(key.transpose(2, 3), scale=scale)
            attn = attn.softmax(dim=-1, mask=keep)
            emb_rich = (
                attn.matmul(value)
                .transpose(1, 2)
                .reshape(batch_size, seq_len, self.hidden_size)
            )
        else:
            attn = jnp.matmul(query, jnp.swapaxes(key, 2, 3)) * scale
            if keep is not None:
                attn = jnp.where(keep, attn, -1e9)
            attn = jax.nn.softmax(attn, axis=-1)
            emb_rich = jnp.reshape(
                jnp.swapaxes(jnp.matmul(attn, value), 1, 2),
                (batch_size, seq_len, self.hidden_size),
            )
        return self.Wo(emb_rich)


class ModernBertMLP(nn.Module):
    """GeGLU feed-forward network for ModernBERT."""

    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.Wi = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.act = nn.GELU()
        self.Wo = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states):
        """Apply gated GELU feed-forward transformation."""
        proj = self.Wi(hidden_states)
        if _is_private(proj):
            input_state, gate = proj.chunk(2, dim=-1)
        else:
            input_state, gate = jnp.split(proj, 2, axis=-1)
        return self.Wo(self.act(input_state) * gate)


class ModernBertLayer(nn.Module):
    """Single ModernBERT encoder layer."""

    def __init__(self, hidden_size, intermediate_size, n_heads, layer_id):
        super().__init__()
        if layer_id == 0:
            self.attn_norm = nn.Identity()
        else:
            self.attn_norm = nn.LayerNorm(hidden_size, bias=False)
        self.attn = ModernBertAttention(hidden_size, n_heads, layer_id)
        self.mlp_norm = nn.LayerNorm(hidden_size, bias=False)
        self.mlp = ModernBertMLP(hidden_size, intermediate_size)

    def forward(self, hidden_states, attention_mask=None):
        """Run pre-norm attention and GeGLU MLP residual sublayers."""
        hidden_states = hidden_states + self.attn(
            self.attn_norm(hidden_states), attention_mask=attention_mask
        )
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))
        return hidden_states


class ModernBertModel(nn.Module):
    """ModernBERT encoder backbone."""

    def __init__(
        self,
        vocab_size,
        hidden_size,
        intermediate_size,
        seq_len,
        n_heads,
        n_layers,
        full=True,
    ):
        super().__init__()
        self.full = full
        self.embed_dim = hidden_size
        self.seq_len = seq_len
        if full:
            self.embeddings = ModernBertEmbeddings(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                ModernBertLayer(
                    hidden_size, intermediate_size, n_heads, layer_id
                )
                for layer_id in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_size, bias=False)

    def forward(self, input_ids, attention_mask=None):
        """Run ModernBERT encoder layers and final normalization."""
        hidden_states = self.embeddings(input_ids) if self.full else input_ids
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=attention_mask)
        return self.final_norm(hidden_states)


class ModernBertPredictionHead(nn.Module):
    """Dense + GELU + LayerNorm prediction head for ModernBERT."""

    def __init__(self, hidden_size, pool_cls=True):
        super().__init__()
        self.pool_cls = pool_cls
        self.dense = nn.Linear(hidden_size, hidden_size, bias=False)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(hidden_size, bias=False)

    def forward(self, hidden_states):
        """Apply optional CLS pooling, dense projection, GELU, and LayerNorm."""
        if self.pool_cls:
            hidden_states = hidden_states[:, 0]
        return self.norm(self.act(self.dense(hidden_states)))


class ModernBertForSequenceClassification(nn.Module):
    """ModernBERT encoder with a sequence classification head."""

    def __init__(
        self,
        vocab_size,
        hidden_size,
        intermediate_size,
        seq_len,
        n_heads,
        n_layers,
        num_labels=2,
    ):
        super().__init__()
        self.model = ModernBertModel(
            vocab_size,
            hidden_size,
            intermediate_size,
            seq_len,
            n_heads,
            n_layers,
        )
        self.head = ModernBertPredictionHead(hidden_size, pool_cls=True)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask=None):
        """Compute sequence classification logits for ``input_ids``."""
        hidden = self.model(input_ids, attention_mask=attention_mask)
        return self.classifier(self.head(hidden))


class ModernBertForTokenClassification(nn.Module):
    """ModernBERT encoder with a per-token classification head."""

    def __init__(
        self,
        vocab_size=50368,
        hidden_size=768,
        intermediate_size=1152,
        seq_len=8192,
        n_heads=12,
        n_layers=22,
        num_labels=2,
    ):
        super().__init__()
        self.model = ModernBertModel(
            vocab_size,
            hidden_size,
            intermediate_size,
            seq_len,
            n_heads,
            n_layers,
        )
        self.head = ModernBertPredictionHead(hidden_size, pool_cls=False)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask=None):
        """Compute per-token classification logits for ``input_ids``."""
        hidden = self.model(input_ids, attention_mask=attention_mask)
        return self.classifier(self.head(hidden))


class ModernBert(ModernBertModel):
    """ModernBERT-base configuration (22 layers, 768 hidden size)."""

    def __init__(self, seq_len, full=True):
        super().__init__(
            vocab_size=50368,
            hidden_size=768,
            intermediate_size=1152,
            seq_len=seq_len,
            n_heads=12,
            n_layers=22,
            full=full,
        )


class ModernBertLarge(ModernBertModel):
    """ModernBERT-large configuration (28 layers, 1024 hidden size)."""

    def __init__(self, seq_len, full=True):
        super().__init__(
            vocab_size=50368,
            hidden_size=1024,
            intermediate_size=2624,
            seq_len=seq_len,
            n_heads=16,
            n_layers=28,
            full=full,
        )


class ModernBertLargeForTokenClassification(ModernBertForTokenClassification):
    """ModernBERT-large token classification configuration."""

    def __init__(self, num_labels=2):
        super().__init__(
            vocab_size=50368,
            hidden_size=1024,
            intermediate_size=2624,
            seq_len=8192,
            n_heads=16,
            n_layers=28,
            num_labels=num_labels,
        )

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private BERT model implementations for PriX."""

import jax
import jax.numpy as jnp

import prix
import prix.nn as nn


def _keep_mask(attention_mask):
    """Convert a 1D/2D/4D attention mask into a boolean keep-mask."""
    if attention_mask is None:
        return None
    am = jnp.asarray(attention_mask)
    if am.ndim == 1:
        return (am > 0)[None, None, None, :]
    if am.ndim == 2:
        return (am > 0)[:, None, None, :]
    if am.dtype == jnp.bool_:
        return am
    if jnp.issubdtype(am.dtype, jnp.integer):
        return am > 0
    return am > -1e3


class BertEmbeddings(nn.Module):
    """Word, position, and token-type embeddings with LayerNorm."""

    def __init__(self, vocab_size, emb_size, max_seq_length, eps=1e-12):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, emb_size)
        self.position_embeddings = nn.Embedding(max_seq_length, emb_size)
        self.token_type_embeddings = nn.Embedding(2, emb_size)
        self.LayerNorm = nn.LayerNorm(emb_size, eps=eps)

    def compute_raw_embeddings(self, input_ids, token_type_ids=None):
        """Sum word, position, and token-type embeddings before LayerNorm."""
        seq_len = input_ids.shape[1]
        if token_type_ids is None:
            token_type_ids = jnp.zeros(input_ids.shape, dtype=jnp.int32)
        word_emb = self.word_embeddings(input_ids)
        pos_emb = self.position_embeddings.weight[:seq_len, :]
        type_emb = self.token_type_embeddings(token_type_ids)
        return word_emb + pos_emb + type_emb

    def forward(self, input_ids, token_type_ids=None):
        """Compute normalized BERT token embeddings."""
        emb = self.compute_raw_embeddings(input_ids, token_type_ids)
        emb = self.LayerNorm(emb)
        return emb


class BertSelfAttention(nn.Module):
    """Multi-head bidirectional self-attention for BERT."""

    def __init__(self, emb_size, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_size = emb_size // self.n_heads
        self.query = nn.Linear(emb_size, emb_size)
        self.key = nn.Linear(emb_size, emb_size)
        self.value = nn.Linear(emb_size, emb_size)

    def _split_heads(self, x, B, T):
        shape = (B, T, self.n_heads, self.head_size)
        if isinstance(x, prix.Array):
            return x.view(*shape).transpose(1, 2)
        return jnp.swapaxes(jnp.reshape(x, shape), 1, 2)

    def forward(self, emb, attention_mask=None):
        """Compute multi-head self-attention over ``emb``."""
        B, T, C = emb.shape
        q_lin, k_lin, v_lin = nn.coalesced_linear(
            emb, (self.query, self.key, self.value)
        )
        if (
            isinstance(q_lin, prix.Array)
            and isinstance(k_lin, prix.Array)
            and isinstance(v_lin, prix.Array)
        ):
            f = int(prix.cfg.encoder.precision_bits)
            if (
                int(q_lin.precision) > f
                and int(v_lin.precision) > f
                and f + int(k_lin.precision) <= 52
                and not isinstance(q_lin.device, jax.sharding.NamedSharding)
                and not isinstance(v_lin.device, jax.sharding.NamedSharding)
                and not (
                    prix.is_grad_enabled()
                    and (q_lin.requires_grad or v_lin.requires_grad)
                )
            ):
                from prix import protocols

                q_lin, v_lin = protocols._trunc_pr_batch(
                    [
                        (q_lin, int(q_lin.precision) - f),
                        (v_lin, int(v_lin.precision) - f),
                    ]
                )
                q_lin.precision = f
                v_lin.precision = f
        q = self._split_heads(q_lin, B, T)
        k = self._split_heads(k_lin, B, T)
        v = self._split_heads(v_lin, B, T)
        scale = self.head_size**-0.5
        keep = _keep_mask(attention_mask)

        if isinstance(q, prix.Array):
            weights = q.matmul(k.transpose(-2, -1), scale=scale)
            emb_rich = prix.approximations.softmax_matmul(weights, v, mask=keep)
            emb_rich = emb_rich.transpose(1, 2).reshape(B, T, C)
        else:
            weights = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) * scale
            if keep is not None:
                weights = jnp.where(keep, weights, -1e9)
            weights = jax.nn.softmax(weights, axis=-1)
            emb_rich = jnp.matmul(weights, v)
            emb_rich = jnp.reshape(jnp.swapaxes(emb_rich, 1, 2), (B, T, C))
        return emb_rich


class BertSelfOutput(nn.Module):
    """Output projection, residual connection, and LayerNorm for attention."""

    def __init__(self, emb_size, eps=1e-12):
        super().__init__()
        self.dense = nn.Linear(emb_size, emb_size)
        self.LayerNorm = nn.LayerNorm(emb_size, eps=eps)

    def forward(self, emb_rich, emb):
        """Project attention output and apply residual LayerNorm."""
        if isinstance(emb_rich, prix.Array):
            return nn.linear_residual_layernorm(
                self.dense, emb_rich, emb, self.LayerNorm
            )
        x = self.dense(emb_rich)
        x = x + emb
        out = self.LayerNorm(x)
        return out


class BertAttention(nn.Module):
    """BERT self-attention sublayer with output projection and LayerNorm."""

    def __init__(self, emb_size, n_heads, eps=1e-12):
        super().__init__()
        self.self = BertSelfAttention(emb_size, n_heads)
        self.output = BertSelfOutput(emb_size, eps=eps)

    def forward(self, emb, attention_mask=None):
        """Run self-attention and output residual normalization."""
        emb_rich = self.self(emb, attention_mask=attention_mask)
        out = self.output(emb_rich, emb)
        return out


class BertIntermediate(nn.Module):
    """Intermediate expansion linear + GELU layer in BERT FFN."""

    def __init__(self, emb_size):
        super().__init__()
        self.dense = nn.Linear(emb_size, 4 * emb_size)
        self.gelu = nn.GELU()

    def forward(self, att_out):
        """Expand hidden states and apply GELU."""
        x = self.dense(att_out)
        out = self.gelu(x)
        return out


class BertOutput(nn.Module):
    """Output projection, residual connection, and LayerNorm for BERT FFN."""

    def __init__(self, emb_size, eps=1e-12):
        super().__init__()
        self.dense = nn.Linear(4 * emb_size, emb_size)
        self.LayerNorm = nn.LayerNorm(emb_size, eps=eps)

    def forward(self, intermediate_out, att_out):
        """Project intermediate states and apply residual LayerNorm."""
        if isinstance(intermediate_out, prix.Array):
            return nn.linear_residual_layernorm(
                self.dense, intermediate_out, att_out, self.LayerNorm
            )
        x = self.dense(intermediate_out)
        x = x + att_out
        out = self.LayerNorm(x)
        return out


class BertLayer(nn.Module):
    """Single BERT Transformer encoder layer."""

    def __init__(self, emb_size, n_heads, eps=1e-12):
        super().__init__()
        self.attention = BertAttention(emb_size, n_heads, eps=eps)
        self.intermediate = BertIntermediate(emb_size)
        self.output = BertOutput(emb_size, eps=eps)

    def forward(self, emb, attention_mask=None):
        """Run attention and feed-forward sublayers."""
        att_out = self.attention(emb, attention_mask=attention_mask)
        intermediate_out = self.intermediate(att_out)
        out = self.output(intermediate_out, att_out)
        return out


class BertEncoder(nn.Module):
    """Stack of BERT Transformer encoder layers."""

    def __init__(self, emb_size, n_heads, n_layers, eps=1e-12):
        super().__init__()
        self.layer = nn.ModuleList(
            [BertLayer(emb_size, n_heads, eps=eps) for _ in range(n_layers)]
        )

    def forward(self, x, attention_mask=None, return_hidden_states=False):
        """Run all encoder layers and optionally return intermediate states."""
        hidden_states = []
        for layer in self.layer:
            x = layer(x, attention_mask=attention_mask)
            if return_hidden_states:
                hidden_states.append(x)
        if return_hidden_states:
            return x, hidden_states
        return x


class BertPooler(nn.Module):
    """CLS token pooling layer with linear projection and tanh."""

    def __init__(self, emb_size):
        super().__init__()
        self.dense = nn.Linear(emb_size, emb_size)
        self.tanh = nn.Tanh()

    def forward(self, encoder_out):
        """Pool the first token representation."""
        pool_first_token = encoder_out[:, 0]
        out = self.dense(pool_first_token)
        out = self.tanh(out)
        return out


class BertModel(nn.Module):
    """BERT encoder model with optional embeddings and pooler."""

    def __init__(
        self,
        vocab_size,
        emb_size,
        seq_len,
        n_heads,
        n_layers,
        full=True,
        eps=1e-12,
    ):
        super().__init__()
        self.full = full
        self.embed_dim = emb_size
        self.encoder = BertEncoder(emb_size, n_heads, n_layers, eps=eps)
        if full:
            self.embeddings = BertEmbeddings(
                vocab_size, emb_size, seq_len, eps=eps
            )
            self.pooler = BertPooler(emb_size)

    def forward_from_embeddings(
        self, raw_embeddings, attention_mask=None, return_hidden_states=False
    ):
        """Run embedding LayerNorm, encoder, and pooler from raw embeddings."""
        emb = (
            self.embeddings.LayerNorm(raw_embeddings)
            if self.full
            else raw_embeddings
        )
        enc_res = self.encoder(
            emb,
            attention_mask=attention_mask,
            return_hidden_states=return_hidden_states,
        )
        if return_hidden_states:
            out, hidden_states = enc_res
        else:
            out = enc_res
        if self.full:
            out = self.pooler(out)
        if return_hidden_states:
            return out, hidden_states
        return out

    def forward(
        self,
        input_ids,
        token_type_ids=None,
        attention_mask=None,
        return_hidden_states=False,
    ):
        """Run BERT embeddings, encoder, and optional pooler."""
        emb = (
            self.embeddings(input_ids, token_type_ids)
            if self.full
            else input_ids
        )
        enc_res = self.encoder(
            emb,
            attention_mask=attention_mask,
            return_hidden_states=return_hidden_states,
        )
        if return_hidden_states:
            out, hidden_states = enc_res
        else:
            out = enc_res
        if self.full:
            out = self.pooler(out)
        if return_hidden_states:
            return out, hidden_states
        return out


class BertForSequenceClassification(nn.Module):
    """BERT model with a sequence classification linear head."""

    def __init__(
        self,
        vocab_size,
        emb_size,
        seq_len,
        n_heads,
        n_layers,
        num_labels=2,
        eps=1e-12,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.bert = BertModel(
            vocab_size, emb_size, seq_len, n_heads, n_layers, full=True, eps=eps
        )
        self.classifier = nn.Linear(emb_size, num_labels)

    def compute_raw_embeddings(self, input_ids, token_type_ids=None):
        """Compute pre-LayerNorm summed token, position, and type embeddings."""
        return self.bert.embeddings.compute_raw_embeddings(
            input_ids, token_type_ids=token_type_ids
        )

    def forward_from_embeddings(
        self, raw_embeddings, attention_mask=None, return_hidden_states=False
    ):
        """Classify from pre-summed raw embeddings."""
        res = self.bert.forward_from_embeddings(
            raw_embeddings,
            attention_mask=attention_mask,
            return_hidden_states=return_hidden_states,
        )
        if return_hidden_states:
            pooled_out, hidden_states = res
            return self.classifier(pooled_out), hidden_states
        return self.classifier(res)

    def forward(
        self,
        input_ids,
        token_type_ids=None,
        attention_mask=None,
        return_hidden_states=False,
    ):
        """Compute classification logits from token IDs or raw embeddings."""
        if getattr(input_ids, "ndim", 2) == 3:
            return self.forward_from_embeddings(
                input_ids,
                attention_mask=attention_mask,
                return_hidden_states=return_hidden_states,
            )
        res = self.bert(
            input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
            return_hidden_states=return_hidden_states,
        )
        if return_hidden_states:
            pooled_out, hidden_states = res
            return self.classifier(pooled_out), hidden_states
        return self.classifier(res)


class BertTiny(BertModel):
    """BERT-tiny configuration (2 layers, 128 hidden size)."""

    def __init__(self, seq_len, full=True):
        super().__init__(
            emb_size=128,
            n_heads=2,
            n_layers=2,
            vocab_size=30522,
            seq_len=seq_len,
            full=full,
        )


class BertBase(BertModel):
    """BERT-base configuration (12 layers, 768 hidden size)."""

    def __init__(self, seq_len, full=True):
        super().__init__(
            emb_size=768,
            n_heads=12,
            n_layers=12,
            vocab_size=30522,
            seq_len=seq_len,
            full=full,
        )


class BertLarge(BertModel):
    """BERT-large configuration (24 layers, 1024 hidden size)."""

    def __init__(self, seq_len, full=True):
        super().__init__(
            emb_size=1024,
            n_heads=16,
            n_layers=24,
            vocab_size=30522,
            seq_len=seq_len,
            full=full,
        )


class BertTinyForSequenceClassification(BertForSequenceClassification):
    """BERT-tiny sequence classification model."""

    def __init__(self, vocab_size=30522, seq_len=512, num_labels=2, eps=1e-12):
        super().__init__(
            vocab_size=vocab_size,
            emb_size=128,
            seq_len=seq_len,
            n_heads=2,
            n_layers=2,
            num_labels=num_labels,
            eps=eps,
        )


class BertBaseForSequenceClassification(BertForSequenceClassification):
    """BERT-base sequence classification model."""

    def __init__(self, vocab_size=30522, seq_len=512, num_labels=2, eps=1e-12):
        super().__init__(
            vocab_size=vocab_size,
            emb_size=768,
            seq_len=seq_len,
            n_heads=12,
            n_layers=12,
            num_labels=num_labels,
            eps=eps,
        )


class BertLargeForSequenceClassification(BertForSequenceClassification):
    """BERT-large sequence classification model."""

    def __init__(self, vocab_size=28996, seq_len=512, num_labels=2, eps=1e-12):
        super().__init__(
            vocab_size=vocab_size,
            emb_size=1024,
            seq_len=seq_len,
            n_heads=16,
            n_layers=24,
            num_labels=num_labels,
            eps=eps,
        )

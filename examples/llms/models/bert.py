#!/usr/bin/env python3

import jax
import jax.numpy as jnp

import prix
import prix.nn as nn


def _keep_mask(attention_mask):
    """Converts a 1D/2D binary padding mask or 4D mask into a boolean keep-mask (B, 1, 1, T)."""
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
    def __init__(self, vocab_size, emb_size, max_seq_length, eps=1e-12):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, emb_size)
        self.position_embeddings = nn.Embedding(max_seq_length, emb_size)
        self.token_type_embeddings = nn.Embedding(2, emb_size)
        self.LayerNorm = nn.LayerNorm(emb_size, eps=eps)

    def compute_raw_embeddings(self, input_ids, token_type_ids=None):
        seq_len = input_ids.shape[1]
        if token_type_ids is None:
            if isinstance(input_ids, prix.Array):
                token_type_ids = input_ids
            else:
                token_type_ids = jnp.zeros_like(input_ids)
        word_emb = self.word_embeddings(input_ids)
        pos_emb = self.position_embeddings.weight[:seq_len, :]
        type_emb = self.token_type_embeddings(token_type_ids)
        return word_emb + pos_emb + type_emb

    def forward(self, input_ids, token_type_ids=None):
        emb = self.compute_raw_embeddings(input_ids, token_type_ids)
        emb = self.LayerNorm(emb)
        return emb


class BertSelfAttention(nn.Module):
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
        B, T, C = emb.shape
        q = self._split_heads(self.query(emb), B, T)
        k = self._split_heads(self.key(emb), B, T)
        v = self._split_heads(self.value(emb), B, T)
        scale = self.head_size**-0.5
        keep = _keep_mask(attention_mask)

        if isinstance(q, prix.Array):
            weights = q @ k.transpose(-2, -1) * scale
            weights = weights.softmax(dim=-1, mask=keep)
            emb_rich = weights @ v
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
    def __init__(self, emb_size, eps=1e-12):
        super().__init__()
        self.dense = nn.Linear(emb_size, emb_size)
        self.LayerNorm = nn.LayerNorm(emb_size, eps=eps)

    def forward(self, emb_rich, emb):
        x = self.dense(emb_rich)
        x = x + emb
        out = self.LayerNorm(x)
        return out


class BertAttention(nn.Module):
    def __init__(self, emb_size, n_heads, eps=1e-12):
        super().__init__()
        self.self = BertSelfAttention(emb_size, n_heads)
        self.output = BertSelfOutput(emb_size, eps=eps)

    def forward(self, emb, attention_mask=None):
        emb_rich = self.self(emb, attention_mask=attention_mask)
        out = self.output(emb_rich, emb)
        return out


class BertIntermediate(nn.Module):
    def __init__(self, emb_size):
        super().__init__()
        self.dense = nn.Linear(emb_size, 4 * emb_size)
        self.gelu = nn.GELU()

    def forward(self, att_out):
        x = self.dense(att_out)
        out = self.gelu(x)
        return out


class BertOutput(nn.Module):
    def __init__(self, emb_size, eps=1e-12):
        super().__init__()
        self.dense = nn.Linear(4 * emb_size, emb_size)
        self.LayerNorm = nn.LayerNorm(emb_size, eps=eps)

    def forward(self, intermediate_out, att_out):
        x = self.dense(intermediate_out)
        x = x + att_out
        out = self.LayerNorm(x)
        return out


class BertLayer(nn.Module):
    def __init__(self, emb_size, n_heads, eps=1e-12):
        super().__init__()
        self.attention = BertAttention(emb_size, n_heads, eps=eps)
        self.intermediate = BertIntermediate(emb_size)
        self.output = BertOutput(emb_size, eps=eps)

    def forward(self, emb, attention_mask=None):
        att_out = self.attention(emb, attention_mask=attention_mask)
        intermediate_out = self.intermediate(att_out)
        out = self.output(intermediate_out, att_out)
        return out


class BertEncoder(nn.Module):
    def __init__(self, emb_size, n_heads, n_layers, eps=1e-12):
        super().__init__()
        self.layer = nn.ModuleList(
            [BertLayer(emb_size, n_heads, eps=eps) for _ in range(n_layers)]
        )

    def forward(self, x, attention_mask=None, return_hidden_states=False):
        hidden_states = []
        for layer in self.layer:
            x = layer(x, attention_mask=attention_mask)
            if return_hidden_states:
                hidden_states.append(x)
        if return_hidden_states:
            return x, hidden_states
        return x


class BertPooler(nn.Module):
    def __init__(self, emb_size):
        super().__init__()
        self.dense = nn.Linear(emb_size, emb_size)
        self.tanh = nn.Tanh()

    def forward(self, encoder_out):
        pool_first_token = encoder_out[:, 0]
        out = self.dense(pool_first_token)
        out = self.tanh(out)
        return out


class BertModel(nn.Module):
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
        """Runs embeddings.LayerNorm + all encoder layers + pooler from pre-summed embeddings."""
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
        return self.bert.embeddings.compute_raw_embeddings(
            input_ids, token_type_ids=token_type_ids
        )

    def forward_from_embeddings(
        self, raw_embeddings, attention_mask=None, return_hidden_states=False
    ):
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

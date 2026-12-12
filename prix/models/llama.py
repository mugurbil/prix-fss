#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private Llama model implementation for PriX.

Written once for both plaintext JAX arrays and secret-shared ``prix.Array``s.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.nn as nn


def _is_private(x):
    return isinstance(x, prix.Array)


def _has_named_sharding(arr):
    return isinstance(
        getattr(arr, "device", None), jax.sharding.NamedSharding
    ) or isinstance(
        getattr(arr.share, "sharding", None), jax.sharding.NamedSharding
    )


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


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for queries and keys."""

    def __init__(self, rope_theta, head_dim, max_seq_len):
        super().__init__()
        self.rope_theta = rope_theta
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        # Sinusoidal RoPE frequencies are public; keep out of _buffers so
        # make_private() does not secret-share them into interactive products.
        self.freqs_cis = self.calculate_rope_frequencies()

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
        return jnp.stack([jnp.cos(freqs), jnp.sin(freqs)], axis=-1)

    @staticmethod
    def _apply_batched(rot_tensors, c, d, extra_trunc=()):
        """Compute private RoPE with one batched truncation across tensors."""
        from prix import protocols
        from prix.array import Array
        from prix.config import cfg
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode
        from prix.encoder import encode

        f = int(cfg.encoder.precision_bits)
        p_max = max(int(t.precision) for t in rot_tensors)
        f_rot = min(f, 47 - p_max)
        if f_rot < 12:
            to_norm = [
                (t, int(t.precision) - f)
                for t in (*rot_tensors, *extra_trunc)
                if _is_private(t) and int(t.precision) > f
            ]
            if to_norm:
                normed = protocols._trunc_pr_batch(to_norm)
                for o in normed:
                    o.precision = f
                it = iter(normed)
                rot_tensors = tuple(
                    next(it) if int(t.precision) > f else t for t in rot_tensors
                )
                extra_trunc = tuple(
                    next(it) if (_is_private(t) and int(t.precision) > f) else t
                    for t in extra_trunc
                )
            f_rot = f

        sym = is_symbolic_mode() or any(
            isinstance(t.share, _MetaShare) for t in rot_tensors
        )
        c_by_dev = {}
        batch = []
        rot_slots = []
        for t in rot_tensors:
            p_t = int(t.precision)
            p_out = p_t + f_rot
            if sym:
                raw_sh = _MetaShare(t.shape, np.int64)
            else:
                dev = t.device
                if dev not in c_by_dev:
                    c_by_dev[dev] = (
                        encode(c, precision=f_rot, device=dev),
                        encode(d, precision=f_rot, device=dev),
                    )
                c_enc, d_enc = c_by_dev[dev]
                sh = t.share.reshape(*t.shape[:-1], -1, 2)
                a_sh = sh[..., 0]
                b_sh = sh[..., 1]
                r0 = a_sh * c_enc - b_sh * d_enc
                r1 = b_sh * c_enc + a_sh * d_enc
                raw_sh = jnp.stack([r0, r1], axis=-1).reshape(t.shape)
            raw_arr = Array.from_shares(
                raw_sh, precision=p_out, device=t.device
            )
            rot_slots.append(len(batch))
            batch.append((raw_arr, p_out - f))

        extra_slots = []
        for v in extra_trunc:
            if _is_private(v) and int(v.precision) > f:
                extra_slots.append(len(batch))
                batch.append((v, int(v.precision) - f))
            else:
                extra_slots.append(None)

        outs = protocols._trunc_pr_batch(batch)
        res = []
        for slot in rot_slots:
            o = outs[slot]
            o.precision = f
            res.append(o)
        for v, slot in zip(extra_trunc, extra_slots, strict=True):
            if slot is None:
                res.append(v)
            else:
                o = outs[slot]
                o.precision = f
                res.append(o)
        return tuple(res)

    def _freqs_for(self, seq_len: int, start_pos: int):
        end_pos = start_pos + seq_len
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(
                f"RoPE range [{start_pos}, {end_pos}) exceeds "
                f"max_seq_len={self.max_seq_len}"
            )
        return (
            self.freqs_cis[start_pos:end_pos, None, :, 0],
            self.freqs_cis[start_pos:end_pos, None, :, 1],
        )

    @staticmethod
    def _can_batch_rope(*tensors) -> bool:
        from prix.config import cfg

        if int(cfg.encoder.precision_bits) <= 0:
            return False
        if any(
            not _is_private(t)
            or int(t.precision) <= 0
            or _has_named_sharding(t)
            for t in tensors
        ):
            return False
        if prix.is_grad_enabled() and any(
            getattr(t, "requires_grad", False) for t in tensors
        ):
            return False
        return True

    def forward(self, q, start_pos=0):
        """Apply rotary position embeddings starting at ``start_pos``."""
        c, d = self._freqs_for(q.shape[1], start_pos)
        if self._can_batch_rope(q):
            return self._apply_batched((q,), c, d)[0]
        if _is_private(q):
            q_split = q.view(*q.shape[:-1], -1, 2)
            a = q_split[..., 0]
            b = q_split[..., 1]
            q_rotated = prix.stack([a * c - b * d, b * c + a * d], dim=-1)
            return q_rotated.view(q.shape)
        q_split = jnp.reshape(q, (*q.shape[:-1], -1, 2))
        a = q_split[..., 0]
        b = q_split[..., 1]
        q_rotated = jnp.stack([a * c - b * d, b * c + a * d], axis=-1)
        return jnp.reshape(q_rotated, q.shape)

    def apply_pair(self, q, k, start_pos=0, extra_trunc=()):
        """Apply RoPE to ``(q, k)`` in one batched trunc (+ ``extra_trunc``)."""
        c, d = self._freqs_for(q.shape[1], start_pos)
        if (
            self._can_batch_rope(q, k)
            and not (
                prix.is_grad_enabled()
                and any(getattr(v, "requires_grad", False) for v in extra_trunc)
            )
            and not any(
                _is_private(v) and _has_named_sharding(v) for v in extra_trunc
            )
        ):
            return self._apply_batched((q, k), c, d, extra_trunc=extra_trunc)
        return (self.forward(q, start_pos), self.forward(k, start_pos)) + tuple(
            extra_trunc
        )


def repeat_kv(x, n_rep):
    """Repeat key/value heads ``n_rep`` times for grouped-query attention."""
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    if _is_private(x):
        return (
            x[:, :, :, None, :]
            .expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim)
            .reshape(batch_size, seq_len, n_kv_heads * n_rep, head_dim)
        )
    return jnp.repeat(x, n_rep, axis=2)


class Attention(nn.Module):
    """Grouped-query causal self-attention with optional KV cache."""

    def __init__(self, config, cache=False):
        super().__init__()
        self.head_dim = config.head_dim
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.wq = nn.Linear(
            config.dim, config.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(
            config.dim, config.n_kv_heads * self.head_dim, bias=False
        )
        self.wv = nn.Linear(
            config.dim, config.n_kv_heads * self.head_dim, bias=False
        )
        self.wo = nn.Linear(
            config.n_heads * self.head_dim, config.dim, bias=False
        )

        self.rope = RotaryEmbedding(
            config.rope_theta, config.head_dim, config.max_seq_len
        )

        self.cache = cache
        if cache:
            self.cache_k = None
            self.cache_v = None

    def reset_cache(self):
        """Clear cached keys and values."""
        if self.cache:
            self.cache_k = None
            self.cache_v = None

    def forward(self, x):
        """Compute grouped-query causal self-attention."""
        batch_size, seq_len, _ = x.shape
        xq, xk, xv = nn.coalesced_linear(x, (self.wq, self.wk, self.wv))
        is_private = _is_private(xq)

        if is_private:
            xq = xq.view(batch_size, seq_len, self.n_heads, self.head_dim)
            xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
            xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        else:
            xq = jnp.reshape(
                xq, (batch_size, seq_len, self.n_heads, self.head_dim)
            )
            xk = jnp.reshape(
                xk, (batch_size, seq_len, self.n_kv_heads, self.head_dim)
            )
            xv = jnp.reshape(
                xv, (batch_size, seq_len, self.n_kv_heads, self.head_dim)
            )

        start_pos = (
            int(self.cache_k.shape[1])
            if self.cache and self.cache_k is not None
            else 0
        )
        if is_private:
            xq, xk, xv = self.rope.apply_pair(
                xq, xk, start_pos=start_pos, extra_trunc=(xv,)
            )
        else:
            xq = self.rope(xq, start_pos=start_pos)
            xk = self.rope(xk, start_pos=start_pos)

        if self.cache:
            if self.cache_k is None:
                self.cache_k = xk
                self.cache_v = xv
            elif is_private:
                self.cache_k = prix.cat([self.cache_k, xk], dim=1)
                self.cache_v = prix.cat([self.cache_v, xv], dim=1)
            else:
                self.cache_k = jnp.concatenate([self.cache_k, xk], axis=1)
                self.cache_v = jnp.concatenate([self.cache_v, xv], axis=1)
            xk = self.cache_k
            xv = self.cache_v

        keys = repeat_kv(xk, self.n_rep)
        values = repeat_kv(xv, self.n_rep)

        scale = self.head_dim**-0.5
        if is_private:
            xq = xq.transpose(1, 2)
            keys = keys.transpose(1, 2)
            values = values.transpose(1, 2)
            scores = xq.matmul(keys.transpose(2, 3), scale=scale)
            q_len, k_len = scores.shape[-2], scores.shape[-1]
            keep = jnp.arange(k_len)[None, :] <= (
                jnp.arange(q_len)[:, None] + (k_len - q_len)
            )
            output = prix.approximations.softmax_matmul(
                scores, values, mask=keep
            )
            output = output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        else:
            xq = jnp.swapaxes(xq, 1, 2)
            keys = jnp.swapaxes(keys, 1, 2)
            values = jnp.swapaxes(values, 1, 2)
            scores = jnp.matmul(xq, jnp.swapaxes(keys, 2, 3)) * scale
            q_len, k_len = scores.shape[-2], scores.shape[-1]
            keep = jnp.arange(k_len)[None, :] <= (
                jnp.arange(q_len)[:, None] + (k_len - q_len)
            )
            scores = jax.nn.softmax(jnp.where(keep, scores, -jnp.inf), axis=-1)
            output = jnp.matmul(scores, values)
            output = jnp.reshape(
                jnp.swapaxes(output, 1, 2), (batch_size, seq_len, -1)
            )
        return self.wo(output)


class FeedForward(nn.Module):
    """SwiGLU feed-forward network for a Llama block."""

    def __init__(self, config):
        super().__init__()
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
        nn.observe_activation_input("silu", gate)
        if _is_private(gate):
            swish, x_v = prix.approximations.activations.gated_act_and_trunc_up(
                gate, x_v, "silu"
            )
        else:
            swish = jax.nn.silu(gate)
        return self.w2(swish * x_v)


class Transformer(nn.Module):
    """Pre-norm Llama decoder block."""

    def __init__(self, config, cache=False):
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.dim, config.norm_eps)
        self.attention = Attention(config, cache)
        self.ffn_norm = nn.RMSNorm(config.dim, config.norm_eps)
        self.ffn = FeedForward(config)

    def forward(self, x):
        """Run attention and SwiGLU FFN residual sublayers."""
        h = self.attention(self.attn_norm(x))
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Llama(nn.Module):
    """Llama decoder model with optional embeddings and output projection."""

    def __init__(
        self,
        embed_dim,
        n_heads,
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
        if embed_dim % n_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by "
                f"n_heads ({n_heads})"
            )
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by "
                f"n_kv_heads ({n_kv_heads})"
            )
        self.full = full
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.config = LlamaConfig(
            dim=self.embed_dim,
            n_layers=n_layers,
            n_heads=self.n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=vocab_size,
            multiple_of=multiple_of,
            ffn_dim_multiplier=ffn_dim_multiplier,
            norm_eps=1e-05,
            rope_theta=500000.0,
            head_dim=self.head_dim,
            max_seq_len=seq_len,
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
            self.norm = nn.RMSNorm(self.config.dim, self.config.norm_eps)
            self.output = nn.Linear(
                self.config.dim, self.config.vocab_size, bias=False
            )

    def reset_cache(self):
        """Clear KV caches on every decoder layer."""
        for layer in self.layers:
            layer.attention.reset_cache()

    def forward(self, x):
        """Run Llama decoder stack and optional final norm and LM head."""
        if self.full:
            x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        if self.full:
            x = self.output(self.norm(x))
        return x


class Llama1B(Llama):
    """Llama 1B model configuration."""

    def __init__(self, seq_len, full=False, cache=False):
        super().__init__(
            embed_dim=2048,
            n_heads=32,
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
            n_heads=32,
            n_layers=32,
            n_kv_heads=8,
            vocab_size=128256,
            multiple_of=1024,
            ffn_dim_multiplier=1.3,
            seq_len=seq_len,
            full=full,
            cache=cache,
        )

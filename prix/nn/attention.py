#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-head attention (`MultiheadAttention`, `MLAttention`) and RoPE."""

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.nn.base import Module
from prix.nn.linear import Linear
from prix.nn.linear import coalesced_linear
from prix.nn.norm import RMSNorm


class MultiheadAttention(Module):
    """Multi-head scaled dot-product attention over `(batch, seq, embed_dim)`.

    Supports standard MHA (`num_kv_heads=None`) and Grouped-Query Attention
    (GQA, `num_kv_heads < num_heads`), with optional explicit `head_dim`
    (e.g. Qwen3 where `num_heads * head_dim != embed_dim`). Mirrors
    ``torch.nn.MultiheadAttention`` with ``batch_first=True``, returning only
    the attention output. ``attn_mask`` must be a public additive mask
    broadcastable to ``(batch, num_heads, query_len, key_len)``. Dropout is
    not supported (inference only).
    """

    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.0,
        bias=True,
        batch_first=True,
        num_kv_heads=None,
        head_dim=None,
    ):
        super().__init__()
        if head_dim is None:
            if embed_dim % num_heads != 0:
                raise ValueError(
                    f"embed_dim ({embed_dim}) must be divisible by "
                    f"num_heads ({num_heads})"
                )
            self.head_dim = embed_dim // num_heads
        else:
            self.head_dim = int(head_dim)
        if not batch_first:
            raise NotImplementedError(
                "only batch_first=True (batch, seq, embed_dim) inputs are "
                "supported"
            )
        if dropout:
            raise NotImplementedError("attention dropout is not supported")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_kv_heads = (
            self.num_heads if num_kv_heads is None else int(num_kv_heads)
        )
        if self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = Linear(self.embed_dim, q_dim, bias=bias)
        self.k_proj = Linear(self.embed_dim, kv_dim, bias=bias)
        self.v_proj = Linear(self.embed_dim, kv_dim, bias=bias)
        self.out_proj = Linear(q_dim, self.embed_dim, bias=bias)

    def _split_heads(self, x, num_heads=None):
        b, t, _ = x.shape
        h = self.num_heads if num_heads is None else int(num_heads)
        shape = (b, t, h, self.head_dim)
        if isinstance(x, prix.Array):
            return x.reshape(*shape).transpose(1, 2)
        return jnp.swapaxes(jnp.reshape(x, shape), 1, 2)

    def _repeat_kv(self, x):
        if self.num_kv_groups == 1:
            return x
        if isinstance(x, prix.Array):
            b, kv_h, t, hd = x.shape
            return (
                x[:, :, None, :, :]
                .expand(b, kv_h, self.num_kv_groups, t, hd)
                .reshape(b, self.num_heads, t, hd)
            )
        return jnp.repeat(x, self.num_kv_groups, axis=1)

    def forward(self, query, key=None, value=None, attn_mask=None):
        """Computes multi-head attention over `(query, key, value)`."""
        same_qkv = (key is None or key is query) and (
            value is None or value is query or value is key
        )
        key = query if key is None else key
        value = key if value is None else value
        b, t, _ = query.shape
        if same_qkv:
            q_lin, k_lin, v_lin = coalesced_linear(
                query, (self.q_proj, self.k_proj, self.v_proj)
            )
        else:
            q_lin = self.q_proj(query)
            k_lin = self.k_proj(key)
            v_lin = self.v_proj(value)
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
        q = self._split_heads(q_lin, self.num_heads)
        k = self._repeat_kv(self._split_heads(k_lin, self.num_kv_heads))
        v = self._repeat_kv(self._split_heads(v_lin, self.num_kv_heads))
        scale = self.head_dim**-0.5
        q_dim = self.num_heads * self.head_dim
        if isinstance(q, prix.Array):
            scores = q.matmul(k.transpose(-2, -1), scale=scale)
            keep = None
            if attn_mask is not None:
                # Additive float mask: very negative entries (-inf, finfo.min,
                # -1e4, ...) mean "masked" and go to softmax's mask argument;
                # the finite rest is added.
                am = jnp.asarray(attn_mask, dtype=jnp.float32)
                keep = am > -1e3
                scores = scores + jnp.where(keep, am, 0.0)
            ctx = prix.approximations.softmax_matmul(scores, v, mask=keep)
            ctx = ctx.transpose(1, 2).reshape(b, t, q_dim)
        else:
            scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) * scale
            if attn_mask is not None:
                scores = scores + attn_mask
            ctx = jnp.matmul(jax.nn.softmax(scores, axis=-1), v)
            ctx = jnp.reshape(jnp.swapaxes(ctx, 1, 2), (b, t, q_dim))
        return self.out_proj(ctx)


def causal_mask_value():
    """Returns the public additive value for masked attention logits.

    Uses -1024 (exp(-1024) = 0, and small enough for 48-bit FSS comparisons),
    except with CrypTen's `limit` exp, (1 + x/2^n)^(2^n), whose base turns
    negative below x = -2^n: there it is -2^(n-1) (-128 at n = 8, still
    exp(-128) ~ 0).
    """
    from prix.config import cfg

    exp_cfg = getattr(cfg.functions, "exp", None)
    if exp_cfg is not None and getattr(exp_cfg, "method", None) == "limit":
        return -float(2 ** (int(getattr(exp_cfg, "iterations", 8)) - 1))
    return -1024.0


def _is_private(x):
    return isinstance(x, prix.Array)


def _rs(x, *shape):
    return x.reshape(*shape) if _is_private(x) else jnp.reshape(x, shape)


def _tp(x, a, b):
    return x.transpose(a, b) if _is_private(x) else jnp.swapaxes(x, a, b)


def _cat(xs, dim):
    return (
        prix.cat(xs, dim=dim)
        if _is_private(xs[0])
        else jnp.concatenate(xs, axis=dim)
    )


def rope_inv_freq(dim, theta):
    """Default RoPE inverse frequencies theta^(-2i/dim)."""
    return 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))


class MLAttention(Module):
    """Causal multi-head latent attention (DeepSeek-V2/V3, Kimi K2, Moonlight).

    Follows `transformers.DeepseekV3Attention` (parameter names included, so
    checkpoints load directly):

        q        = x W_q                  or  RMSNorm(x W_qa) W_qb (q_lora_rank)
        [c, k_r] = x W_kva; [k_n, v] = RMSNorm(c) W_kvb          (kv_lora_rank)
        q = [q_n, RoPE(q_r)],  k = [k_n, RoPE(k_r)] (one rotary key per token)
        out = softmax(q k^T * scale + causal) v W_o

    RoPE uses DeepSeek's interleaved pair layout (`rope_interleave=True`) by
    default. `inv_freq` overrides the rotary frequencies (e.g. YaRN, computed
    by the caller) and `softmax_scale` the attention scale (YaRN folds
    mscale^2 into it). Works on plaintext JAX arrays and on `prix.Array`.
    """

    def __init__(
        self,
        dim,
        n_heads,
        kv_lora_rank,
        qk_nope_dim,
        qk_rope_dim,
        v_dim,
        q_lora_rank=None,
        rope_theta=10000.0,
        rope_interleave=True,
        inv_freq=None,
        softmax_scale=None,
        norm_eps=1e-6,
        max_len=4096,
    ):
        super().__init__()
        self.n_heads, self.kv_lora_rank = n_heads, kv_lora_rank
        self.qk_nope_dim, self.qk_rope_dim, self.v_dim = (
            qk_nope_dim,
            qk_rope_dim,
            v_dim,
        )
        self.q_lora_rank, self.rope_interleave = q_lora_rank, rope_interleave
        qk = qk_nope_dim + qk_rope_dim
        if q_lora_rank is None:
            self.q_proj = Linear(dim, n_heads * qk, bias=False)
        else:
            self.q_a_proj = Linear(dim, q_lora_rank, bias=False)
            self.q_a_layernorm = RMSNorm(q_lora_rank, norm_eps)
            self.q_b_proj = Linear(q_lora_rank, n_heads * qk, bias=False)
        self.kv_a_proj_with_mqa = Linear(
            dim, kv_lora_rank + qk_rope_dim, bias=False
        )
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, norm_eps)
        self.kv_b_proj = Linear(
            kv_lora_rank, n_heads * (qk_nope_dim + v_dim), bias=False
        )
        self.o_proj = Linear(n_heads * v_dim, dim, bias=False)
        self.scale = (
            float(softmax_scale) if softmax_scale is not None else qk**-0.5
        )
        inv = np.asarray(
            inv_freq
            if inv_freq is not None
            else rope_inv_freq(qk_rope_dim, rope_theta),
            np.float64,
        )
        ang = np.outer(np.arange(max_len, dtype=np.float64), inv)
        object.__setattr__(self, "_cos", jnp.asarray(np.cos(ang), jnp.float32))
        object.__setattr__(self, "_sin", jnp.asarray(np.sin(ang), jnp.float32))

    def _rope(self, x):
        """Applies RoPE on `(b, h, t, d)`.

        Interleaved pairs become the half-split layout (a public permutation).
        """
        t, d = x.shape[-2], x.shape[-1]
        if self.rope_interleave:
            perm = np.concatenate([np.arange(0, d, 2), np.arange(1, d, 2)])
            x = x[..., perm]
        c, s = self._cos[:t], self._sin[:t]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        if _is_private(x) and not (x.requires_grad and prix.is_grad_enabled()):
            from prix.diagnostics.cost_model import _MetaShare
            from prix.encoder import encode

            f = int(prix.cfg.encoder.precision_bits)
            if x.precision > f and x.precision + f > 52:
                x = x.trunc_pr(62, x.precision - f)
                x.precision = f
                x1, x2 = x[..., : d // 2], x[..., d // 2 :]
            shift = x.precision if x.precision > f else f
            out_prec = f if (x.precision > f and f > 0) else x.precision
            if isinstance(x.share, _MetaShare):
                out_share = _MetaShare(x.shape, x.share.dtype)
            else:
                c_enc = encode(c, precision=f, device=x.device)
                s_enc = encode(s, precision=f, device=x.device)
                r1 = x1.share * c_enc - x2.share * s_enc
                r2 = x2.share * c_enc + x1.share * s_enc
                out_share = jnp.concatenate([r1, r2], axis=-1)
            out = prix.Array.from_shares(
                out_share,
                precision=out_prec,
                device=x.device,
            )
            return out.trunc_pr(62, shift) if shift > 0 else out
        return _cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    def forward(self, x):
        """Computes causal multi-head latent attention on `x`."""
        b, t, _ = x.shape
        h, dn, dr, dv = (
            self.n_heads,
            self.qk_nope_dim,
            self.qk_rope_dim,
            self.v_dim,
        )
        q = (
            self.q_proj(x)
            if self.q_lora_rank is None
            else self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        )
        q = _tp(_rs(q, b, t, h, dn + dr), 1, 2)  # (b, h, t, dn + dr)
        q_n, q_r = q[..., :dn], self._rope(q[..., dn:])
        ckv = self.kv_a_proj_with_mqa(x)  # (b, t, r + dr)
        c, k_r = ckv[..., : self.kv_lora_rank], ckv[..., self.kv_lora_rank :]
        k_r = self._rope(_rs(k_r, b, 1, t, dr))  # (b, 1, t, dr)
        kv = _tp(
            _rs(self.kv_b_proj(self.kv_a_layernorm(c)), b, t, h, dn + dv), 1, 2
        )
        k_n, v = kv[..., :dn], kv[..., dn:]
        # q k^T = q_n k_n^T + q_r k_r^T (the rotary key is shared by all heads:
        # broadcast over h)
        if _is_private(q_n):
            scores = q_n.matmul(_tp(k_n, 2, 3), scale=self.scale) + q_r.matmul(
                _tp(k_r, 2, 3), scale=self.scale
            )
        else:
            scores = (q_n @ _tp(k_n, 2, 3) + q_r @ _tp(k_r, 2, 3)) * self.scale
        keep = jnp.tril(jnp.ones((t, t), dtype=bool))
        if _is_private(scores):
            ctx = prix.approximations.softmax_matmul(scores, v, mask=keep)
        else:
            p = jax.nn.softmax(jnp.where(keep, scores, -jnp.inf), axis=-1)
            ctx = p @ v
        out = _rs(_tp(ctx, 1, 2), b, t, h * dv)
        return self.o_proj(out)

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Single Transformer blocks of 2024-2025 open models.

Written once for both plaintext JAX arrays (the accuracy reference) and
secret-shared ``prix.Array``s.

Each block follows the corresponding Hugging Face implementation; the
dimensions are those of the released checkpoints:

  - ``Gemma 3 270M``:  GeGLU MLP, QK-norm, pre- and post-sublayer RMSNorms.
  - ``Gemma 2 2B``:    attention-logit softcapping ``c * tanh(x / c)`` (c = 50).
  - ``Qwen3 0.6B/8B``: grouped-query attention with per-head QK-norm.
  - ``SmolLM2 135M``:  Llama architecture (GQA, RoPE, SwiGLU).
  - ``ViTBlock`` / ``ViTClassifier`` (ViT-B/16, SigLIP-B/16 vision tower):
                       pre-LN encoder.

The plaintext path matches the Hugging Face layers exactly (RoPE in the
half-split ``rotate_half`` layout, GELU-tanh where the model uses it, Gemma's
``(1 + w)`` RMSNorm scale folded into the loaded weight; ``prix.models.hf``
loads checkpoints). Under MPC, GELU-tanh is evaluated with PriX's GELU
approximation of the exact GELU; the two functions differ by <= 3e-4.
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


def _has_named_sharding(arr):
    return isinstance(
        getattr(arr, "device", None), jax.sharding.NamedSharding
    ) or isinstance(
        getattr(arr.share, "sharding", None), jax.sharding.NamedSharding
    )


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


def _causal_softmax(scores):
    """Apply causal softmax on (b, h, t, t) scores with a public mask."""
    t = scores.shape[-1]
    keep = jnp.tril(jnp.ones((t, t), dtype=bool))
    if _private(scores):
        return scores.softmax(dim=-1, mask=keep)
    return jax.nn.softmax(jnp.where(keep, scores, -jnp.inf), axis=-1)


def _repeat_kv(x, n_rep):
    """Repeat key/value heads: (b, t, kv, d) -> (b, t, kv * n_rep, d)."""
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


def _can_batch_rope(*tensors) -> bool:
    from prix.config import cfg

    if int(cfg.encoder.precision_bits) <= 0:
        return False
    if any(
        not _private(t) or int(t.precision) <= 0 or _has_named_sharding(t)
        for t in tensors
    ):
        return False
    if prix.is_grad_enabled() and any(
        getattr(t, "requires_grad", False) for t in tensors
    ):
        return False
    return True


def _apply_half_rope_batched(rot_tensors, cos, sin, extra_trunc=()):
    """Apply half-split RoPE to ``rot_tensors`` with one batched trunc."""
    from prix import protocols
    from prix.array import Array
    from prix.config import cfg
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.encoder import encode

    t = rot_tensors[0].shape[1]
    c, s = cos[:t, None, :], sin[:t, None, :]
    f = int(cfg.encoder.precision_bits)
    p_max = max(int(arr.precision) for arr in rot_tensors)
    f_rot = min(f, 47 - p_max)
    if f_rot < 12:
        to_norm = [
            (arr, int(arr.precision) - f)
            for arr in (*rot_tensors, *extra_trunc)
            if _private(arr) and int(arr.precision) > f
        ]
        if to_norm:
            normed = protocols._trunc_pr_batch(to_norm)
            for o in normed:
                o.precision = f
            it = iter(normed)
            rot_tensors = tuple(
                next(it) if int(arr.precision) > f else arr
                for arr in rot_tensors
            )
            extra_trunc = tuple(
                next(it) if (_private(arr) and int(arr.precision) > f) else arr
                for arr in extra_trunc
            )
        f_rot = f

    sym = is_symbolic_mode() or any(
        isinstance(arr.share, _MetaShare) for arr in rot_tensors
    )
    cs_by_dev = {}
    batch = []
    rot_slots = []
    for arr in rot_tensors:
        p_a = int(arr.precision)
        p_out = p_a + f_rot
        if sym:
            raw_sh = _MetaShare(arr.shape, np.int64)
        else:
            dev = arr.device
            if dev not in cs_by_dev:
                cs_by_dev[dev] = (
                    encode(c, precision=f_rot, device=dev),
                    encode(s, precision=f_rot, device=dev),
                )
            c_enc, s_enc = cs_by_dev[dev]
            d = arr.shape[-1]
            x1 = arr.share[..., : d // 2]
            x2 = arr.share[..., d // 2 :]
            raw_sh = jnp.concatenate(
                [x1 * c_enc - x2 * s_enc, x2 * c_enc + x1 * s_enc], axis=-1
            )
        raw_arr = Array.from_shares(raw_sh, precision=p_out, device=arr.device)
        rot_slots.append(len(batch))
        batch.append((raw_arr, p_out - f))

    extra_slots = []
    for v in extra_trunc:
        if _private(v) and int(v.precision) > f:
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


def _rope(x, cos, sin):
    """Apply Hugging Face half-split RoPE on (b, t, h, d)."""
    if _can_batch_rope(x):
        return _apply_half_rope_batched((x,), cos, sin)[0]
    _, t, _, d = x.shape
    c, s = cos[:t, None, :], sin[:t, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    if _private(x):
        return prix.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def _rope_pair(q, k, cos, sin, extra_trunc=()):
    """Apply half-split RoPE to ``(q, k)`` in one batched truncation."""
    if (
        _can_batch_rope(q, k)
        and not (
            prix.is_grad_enabled()
            and any(getattr(v, "requires_grad", False) for v in extra_trunc)
        )
        and not any(_private(v) and _has_named_sharding(v) for v in extra_trunc)
    ):
        return _apply_half_rope_batched(
            (q, k), cos, sin, extra_trunc=extra_trunc
        )
    return (_rope(q, cos, sin), _rope(k, cos, sin)) + tuple(extra_trunc)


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

    def _apply_qk_norm(self, q, k, v):
        c = self.c
        if _private(q) and _private(k) and not _has_named_sharding(q):
            from prix import protocols
            from prix.approximations import _prescale_bits
            from prix.approximations import _rms_normalize
            from prix.approximations import norm_prescale
            from prix.config import cfg

            wq = self.q_norm.weight
            wk = self.k_norm.weight
            need_grad = prix.is_grad_enabled() and (
                q.requires_grad
                or k.requires_grad
                or (isinstance(wq, prix.Array) and wq.requires_grad)
                or (isinstance(wk, prix.Array) and wk.requires_grad)
                or (_private(v) and v.requires_grad)
            )
            sharded_w = (
                isinstance(wq, prix.Array) and _has_named_sharding(wq)
            ) or (isinstance(wk, prix.Array) and _has_named_sharding(wk))
            f = int(cfg.encoder.precision_bits)
            s_q = _prescale_bits(self.q_norm.prescale_bits)
            s_k = _prescale_bits(self.k_norm.prescale_bits)
            if (
                not need_grad
                and not sharded_w
                and f > 0
                and self.q_norm.eps == self.k_norm.eps
                and s_q == s_k
            ):
                to_trunc = []
                tags = []
                for idx_t, arr in enumerate((q, k, v)):
                    if _private(arr) and int(arr.precision) > f:
                        to_trunc.append((arr, int(arr.precision) - f))
                        tags.append(idx_t)
                if to_trunc:
                    outs = protocols._trunc_pr_batch(to_trunc)
                    lst = [q, k, v]
                    for idx_t, o in zip(tags, outs, strict=True):
                        o.precision = f
                        lst[idx_t] = o
                    q, k, v = lst
                qk = prix.cat([q, k], dim=2)
                d = c.head_dim
                if _private(wq) and _private(wk):
                    wq_e = wq.view(1, 1, 1, d).expand(1, 1, c.n_heads, d)
                    wk_e = wk.view(1, 1, 1, d).expand(1, 1, c.n_kv_heads, d)
                    w_qk = prix.cat([wq_e, wk_e], dim=2)
                elif not _private(wq) and not _private(wk):
                    w_qk = jnp.concatenate(
                        [
                            jnp.broadcast_to(
                                jnp.asarray(wq).reshape(1, 1, 1, d),
                                (1, 1, c.n_heads, d),
                            ),
                            jnp.broadcast_to(
                                jnp.asarray(wk).reshape(1, 1, 1, d),
                                (1, 1, c.n_kv_heads, d),
                            ),
                        ],
                        axis=2,
                    )
                else:
                    return self.q_norm(q), self.k_norm(k), v
                qk_norm = _rms_normalize(
                    norm_prescale(qk, s_q), w_qk, self.q_norm.eps, s_q
                )
                qn, kn = qk_norm.split([c.n_heads, c.n_kv_heads], dim=2)
                return qn, kn, v
        return self.q_norm(q), self.k_norm(k), v

    def forward(self, x):
        """Compute grouped-query causal self-attention."""
        c = self.c
        b, t, _ = x.shape
        q, k, v = nn.coalesced_linear(x, (self.wq, self.wk, self.wv))
        q = _reshape(q, b, t, c.n_heads, c.head_dim)
        k = _reshape(k, b, t, c.n_kv_heads, c.head_dim)
        v = _reshape(v, b, t, c.n_kv_heads, c.head_dim)
        if c.qk_norm:
            q, k, v = self._apply_qk_norm(q, k, v)
        q, k, v = _rope_pair(q, k, self.cos, self.sin, extra_trunc=(v,))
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
        if _private(scores):
            keep = jnp.tril(jnp.ones((t, t), dtype=bool))
            ctx = prix.approximations.softmax_matmul(scores, v, mask=keep)
        else:
            p = _causal_softmax(scores)
            ctx = p @ v
        out = _reshape(_swap(ctx, 1, 2), b, t, c.n_heads * c.head_dim)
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
        gate, up = nn.coalesced_linear(x, (self.gate, self.up))
        if _private(gate):
            act_out, up = (
                prix.approximations.activations.gated_act_and_trunc_up(
                    gate, up, self.act
                )
            )
            return self.down(act_out * up)
        return self.down(_act(gate, self.act) * up)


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

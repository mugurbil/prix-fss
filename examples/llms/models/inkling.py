#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Thinking Machines Lab Inkling 2 Mini (`inkling2_loop`) for PriX.

Implements the `Inkling2LoopTextModel` architecture (looped sparse-MoE decoder
with Block Attention Residuals, learned relative position bias, per-token
attention sinks, static and dynamic short causal convolutions, L2 head
clipping, unweighted value RMSNorm, sigmoid-gated attention output, and
soft-capped SwiGLU MoE experts).

Written once for both plaintext JAX arrays (matching
`transformers.models.inkling2_loop.Inkling2LoopTextModel` to float32 round-off)
and secret-shared `prix.Array`s.
"""

import dataclasses
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.nn as nn
from prix.nn.activations import observe_activation_input
from prix.nn.base import _next_init_key
from prix.nn.norm import _observe_norm_input


# ---------------------------------------------------------------------------
# Dual-mode helpers
# ---------------------------------------------------------------------------
def _private(x):
    return isinstance(x, prix.Array)


def _rs(x, *shape):
    return x.reshape(*shape) if _private(x) else jnp.reshape(x, shape)


def _tp(x, a, b):
    return x.transpose(a, b) if _private(x) else jnp.swapaxes(x, a, b)


def _cat(xs, dim):
    return (
        prix.cat(xs, dim=dim)
        if _private(xs[0])
        else jnp.concatenate(xs, axis=dim)
    )


def _stack(xs, dim):
    return (
        prix.stack(xs, dim=dim) if _private(xs[0]) else jnp.stack(xs, axis=dim)
    )


def _tanh(x):
    if _private(x):
        return x.tanh()
    observe_activation_input("tanh", x)
    return jnp.tanh(x)


def _sigmoid(x):
    if _private(x):
        return x.sigmoid()
    observe_activation_input("sigmoid", x)
    return jax.nn.sigmoid(x)


def _softcap(x, cap):
    return _tanh(x * (1.0 / float(cap))) * float(cap)


def _softmax(x, dim=-1, mask=None):
    if _private(x):
        return x.softmax(dim=dim, mask=mask)
    if mask is not None:
        x = jnp.where(mask, x, -jnp.inf)
    return jax.nn.softmax(x, axis=dim)


def _repeat_kv(x, n_rep):
    """(b, kv, t, d) -> (b, kv * n_rep, t, d)."""
    if n_rep == 1:
        return x
    b, kv, t, d = x.shape
    if _private(x):
        return (
            x[:, :, None, :, :]
            .expand(b, kv, n_rep, t, d)
            .reshape(b, kv * n_rep, t, d)
        )
    return jnp.repeat(x, n_rep, axis=1)


def _causal_windows(x, k):
    """Build causal lag windows `(b, t, d, k)` where lag 0 is current token."""
    b, t, d = x.shape
    if _private(x):
        pad = x.new(jnp.zeros((b, k - 1, d), dtype=jnp.float32))
        padded = prix.cat([pad, x], dim=1)
        return _stack(
            [
                padded[:, (k - 1 - lag) : (k - 1 - lag + t), :]
                for lag in range(k)
            ],
            dim=-1,
        )
    padded = jnp.pad(x, ((0, 0), (k - 1, 0), (0, 0)))
    return jnp.stack(
        [padded[:, (k - 1 - lag) : (k - 1 - lag + t), :] for lag in range(k)],
        axis=-1,
    )


def _gather_rel_bias(rel_logits, idx, valid):
    """Locally index `rel_logits` `(b, h, t, eff)` by public `(t, t)` `idx`.

    Public indexing and public binary masking are strictly local on additive
    secret shares (0 MPC rounds).
    """
    idx_4d = jnp.asarray(idx, dtype=jnp.int32)[None, None, :, :]
    valid_4d = jnp.asarray(valid, dtype=bool)[None, None, :, :]
    if _private(rel_logits):
        idx_b = jnp.broadcast_to(idx_4d, rel_logits.shape[:2] + idx.shape)
        gathered = jnp.take_along_axis(rel_logits.share, idx_b, axis=-1)
        masked = jnp.where(valid_4d, gathered, jnp.int64(0))
        return prix.Array.from_shares(
            masked,
            precision=rel_logits.precision,
            device=rel_logits.device,
        )
    idx_b = jnp.broadcast_to(idx_4d, rel_logits.shape[:2] + idx.shape)
    gathered = jnp.take_along_axis(rel_logits, idx_b, axis=-1)
    return jnp.where(valid_4d, gathered, 0.0)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class InklingConfig:
    """Hyperparameters for Thinking Machines Lab `Inkling2Loop` text models."""

    name: str
    dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    swa_n_heads: int
    swa_n_kv_heads: int
    swa_head_dim: int
    sliding_window: int
    d_rel: int
    rel_extent: int
    n_experts: int
    top_k: int
    moe_ffn_dim: int
    route_scale: float
    n_layers: int
    n_layers_per_block: int
    loop_start: int
    loop_end: int
    loop_num_passes: int
    loop_gate_rank: int
    conv_kernel_size: int = 4
    qk_l2_clip: float = 22.627416997969522
    rel_l2_clip: float = 8.0
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    log_scaling_alpha: float = 0.1
    log_scaling_n_floor: int = 8192
    norm_eps: float = 1e-6
    layer_types: tuple[str, ...] | None = None
    routing: str = "oblivious"
    topk_method: str = "pairwise"
    expert_chunk: int | None = None
    expert_loader: object = None

    def resolved_layer_types(self) -> tuple[str, ...]:
        """Return per-layer attention type (`hybrid` or `hybrid_sliding`)."""
        if self.layer_types is not None:
            return tuple(self.layer_types)
        return tuple(
            "hybrid"
            if (i + 1) % self.n_layers_per_block == 0
            else "hybrid_sliding"
            for i in range(self.n_layers)
        )

    @property
    def total_n_layers(self) -> int:
        """Total logical decoder layer applications per forward pass."""
        loop_len = self.loop_end - self.loop_start
        return self.n_layers + (self.loop_num_passes - 1) * loop_len


# Dimensions from `thinkingmachines/Inkling-2-Mini` config.json.
INKLING2_MINI = InklingConfig(
    "Inkling 2 Mini",
    dim=2304,
    n_heads=24,
    n_kv_heads=8,
    head_dim=128,
    swa_n_heads=24,
    swa_n_kv_heads=8,
    swa_head_dim=128,
    sliding_window=1024,
    d_rel=16,
    rel_extent=1024,
    n_experts=128,
    top_k=8,
    moe_ffn_dim=1152,
    route_scale=8.0,
    n_layers=24,
    n_layers_per_block=6,
    loop_start=6,
    loop_end=18,
    loop_num_passes=3,
    loop_gate_rank=64,
)

# Tiny 8-physical / 16-logical looped model exercising every sublayer type
# (sliding, full, sliding-loop, full-loop, non-empty Block/Message AttnRes).
TINY_INKLING = InklingConfig(
    "tiny Inkling",
    dim=16,
    n_heads=4,
    n_kv_heads=2,
    head_dim=4,
    swa_n_heads=4,
    swa_n_kv_heads=2,
    swa_head_dim=4,
    sliding_window=6,
    d_rel=4,
    rel_extent=8,
    n_experts=4,
    top_k=2,
    moe_ffn_dim=8,
    route_scale=2.0,
    n_layers=8,
    n_layers_per_block=2,
    loop_start=2,
    loop_end=6,
    loop_num_passes=3,
    loop_gate_rank=4,
    qk_l2_clip=4.0,
    rel_l2_clip=2.0,
    log_scaling_n_floor=4,
)


def tiny(**overrides):
    """Return a copy of ``TINY_INKLING`` with ``overrides`` applied."""
    return dataclasses.replace(TINY_INKLING, **overrides)


# ---------------------------------------------------------------------------
# Normalization, clipping, short convolutions, and relative bias
# ---------------------------------------------------------------------------
class UnweightedRMSNorm(nn.Module):
    """RMSNorm without a learned scale parameter (`gamma = 1`)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.shape = (dim,)
        self.eps = eps
        self.prescale_bits = None

    def forward(self, x):
        """Apply unweighted RMS normalization along the last dimension."""
        if _private(x):
            from prix.approximations import _prescale_bits
            from prix.approximations import _rms_normalize
            from prix.approximations import norm_prescale

            s = _prescale_bits(self.prescale_bits)
            xs = norm_prescale(x, s)
            return _rms_normalize(xs, None, self.eps, s)
        _observe_norm_input(self, x)
        return x * jax.lax.rsqrt(
            jnp.mean(x * x, axis=-1, keepdims=True) + self.eps
        )


class L2Clip(nn.Module):
    """Scale each vector down to L2 norm `threshold` when longer."""

    def __init__(self, threshold, eps=1e-6):
        super().__init__()
        self.threshold = float(threshold)
        self.eps = float(eps)

    def forward(self, x):
        """Apply L2 norm clipping along the last dimension."""
        if _private(x):
            d = int(x.shape[-1])
            ms = x.square().mean(dim=-1, keepdim=True)
            inv_rms = (ms + 1e-12).inv_sqrt()
            ratio = inv_rms * (self.threshold / math.sqrt(d))
            scale = 1.0 - (1.0 - ratio).relu()
            return x * scale
        norm = jnp.sqrt(jnp.sum(x * x, axis=-1, keepdims=True))
        scale = jnp.minimum(1.0, self.threshold / (norm + self.eps))
        return x * scale


class ScaledL2Clip(nn.Module):
    """Per-head learned scale + L2 clipping + optional public log scaling."""

    def __init__(
        self,
        num_heads,
        head_dim,
        threshold,
        log_scaling=False,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=8192,
    ):
        super().__init__()
        self.register_parameter(
            "scale", jnp.ones((num_heads, head_dim), dtype=jnp.float32)
        )
        self.l2_clip = L2Clip(threshold)
        self.log_scaling = bool(log_scaling)
        self.log_scaling_alpha = float(log_scaling_alpha)
        self.log_scaling_n_floor = int(log_scaling_n_floor)

    def forward(self, x, pos_ids=None):
        """Scale `(b, t, h, d)`, clip L2 norm, and optionally log-scale."""
        out = self.l2_clip(x * self.scale)
        if self.log_scaling:
            t = x.shape[1]
            pos = (
                np.arange(t, dtype=np.float64)[None, :]
                if pos_ids is None
                else np.asarray(pos_ids, dtype=np.float64)
            )
            tau = 1.0 + self.log_scaling_alpha * np.log(
                np.maximum((pos + 1.0) / self.log_scaling_n_floor, 1.0)
            )
            if np.any(tau != 1.0):
                tau_j = jnp.asarray(tau, dtype=jnp.float32)[..., None, None]
                out = out * tau_j
        return out


class ShortConvolution(nn.Module):
    """Static causal depthwise 1D convolution with residual scaling.

    Implemented as a vectorized `k`-tap lag sum (1 Beaver round, avoiding any
    Python loop over channels). `weight` has shape `(dim, k)` in lag order
    (index 0 weights the current token).
    """

    def __init__(self, dim, kernel_size=4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        bound = 1.0 / math.sqrt(max(1, kernel_size))
        w = jax.random.uniform(
            _next_init_key(),
            (dim, kernel_size),
            dtype=jnp.float32,
            minval=-bound,
            maxval=bound,
        )
        self.register_parameter("weight", w)
        self._out_scale = 1.0 / math.sqrt(kernel_size + 1)

    def forward(self, x):
        """Apply `(causal_conv(x) + x) / sqrt(k + 1)` on `(b, t, d)`."""
        win = _causal_windows(x, self.kernel_size)
        conv = (
            (win * self.weight).sum(dim=-1)
            if _private(win)
            else jnp.sum(win * self.weight, axis=-1)
        )
        return (conv + x) * self._out_scale


class DynamicShortConvolution(nn.Module):
    """Causal short conv with static per-channel + dynamic per-head taps."""

    def __init__(self, dim, input_dim, num_heads, kernel_size=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.kernel_size = kernel_size
        self.register_parameter(
            "static_weight", jnp.zeros((kernel_size, dim), dtype=jnp.float32)
        )
        self.weight_proj = nn.Linear(
            input_dim, num_heads * kernel_size, bias=False
        )
        self._out_scale = 1.0 / math.sqrt(2 * kernel_size + 1)

    def forward(self, x, dynamic_input):
        """Apply dynamic causal short conv to `x` conditioned on input."""
        b, t, d = x.shape
        h, dh, k = self.num_heads, self.head_dim, self.kernel_size
        dyn_w = _rs(self.weight_proj(dynamic_input), b, t, h, 1, k)
        sw = _rs(_tp(self.static_weight, 0, 1), 1, 1, h, dh, k)
        weights = sw + dyn_w
        win = _rs(_causal_windows(x, k), b, t, h, dh, k)
        conv = (
            (win * weights).sum(dim=-1)
            if _private(win)
            else jnp.sum(win * weights, axis=-1)
        )
        conv = _rs(conv, b, t, d)
        return (conv + x) * self._out_scale


class RelativePositionBias(nn.Module):
    """Input-conditioned learned relative position bias (replaces RoPE)."""

    def __init__(self, c: InklingConfig, num_heads, rel_extent, log_scaling):
        super().__init__()
        self.num_heads = num_heads
        self.d_rel = c.d_rel
        self.rel_extent = rel_extent
        self.linear = nn.Linear(c.dim, num_heads * c.d_rel, bias=False)
        self.norm = ScaledL2Clip(
            num_heads,
            c.d_rel,
            c.rel_l2_clip,
            log_scaling=log_scaling,
            log_scaling_alpha=c.log_scaling_alpha,
            log_scaling_n_floor=c.log_scaling_n_floor,
        )
        bound = 1.0 / math.sqrt(max(1, c.d_rel))
        self.register_parameter(
            "proj",
            jax.random.uniform(
                _next_init_key(),
                (c.d_rel, rel_extent),
                dtype=jnp.float32,
                minval=-bound,
                maxval=bound,
            ),
        )

    def forward(self, x, pos_ids=None):
        """Return additive position bias `(b, h, t, t)`."""
        b, t, _ = x.shape
        rel_states = self.norm(
            _rs(self.linear(x), b, t, self.num_heads, self.d_rel),
            pos_ids=pos_ids,
        )
        eff = min(t, self.rel_extent)
        proj_eff = self.proj[:, :eff]
        rel_logits = _tp(rel_states @ proj_eff, 1, 2)  # (b, h, t, eff)
        pos = np.arange(t, dtype=np.int32)
        rel_dist = pos[:, None] - pos[None, :]
        valid = (rel_dist >= 0) & (rel_dist < self.rel_extent)
        idx = np.clip(rel_dist, 0, eff - 1)
        return _gather_rel_bias(rel_logits, idx, valid)


# ---------------------------------------------------------------------------
# Attention & Soft-capped MoE
# ---------------------------------------------------------------------------
class GatedOutputProjection(nn.Module):
    """Sigmoid-gated attention output projection."""

    def __init__(self, dim, num_heads, head_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.linear = nn.Linear(num_heads * head_dim, dim, bias=False)

    def forward(self, attn_output, hidden_states):
        """Gate `attn_output` by `sigmoid(gate_proj(hidden_states))`."""
        return self.linear(
            attn_output * _sigmoid(self.gate_proj(hidden_states))
        )


class InklingAttention(nn.Module):
    """Sliding or full causal attention with sinks, sconv, and rel bias."""

    def __init__(self, c: InklingConfig, is_sliding):
        super().__init__()
        self.c = c
        self.is_sliding = bool(is_sliding)
        self.n_heads = c.swa_n_heads if is_sliding else c.n_heads
        self.n_kv_heads = c.swa_n_kv_heads if is_sliding else c.n_kv_heads
        self.head_dim = c.swa_head_dim if is_sliding else c.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.sliding_window = c.sliding_window if is_sliding else None
        rel_extent = c.sliding_window if is_sliding else c.rel_extent
        self.scaling = self.head_dim**-0.5

        kv_dim = self.n_kv_heads * self.head_dim
        self.q_linear = nn.Linear(
            c.dim, self.n_heads * self.head_dim, bias=False
        )
        self.q_norm = ScaledL2Clip(
            self.n_heads,
            self.head_dim,
            c.qk_l2_clip,
            log_scaling=not is_sliding,
            log_scaling_alpha=c.log_scaling_alpha,
            log_scaling_n_floor=c.log_scaling_n_floor,
        )
        self.k_linear = nn.Linear(c.dim, kv_dim, bias=False)
        self.v_linear = nn.Linear(c.dim, kv_dim, bias=False)
        if is_sliding:
            self.k_sconv = ShortConvolution(kv_dim, c.conv_kernel_size)
            self.v_sconv = ShortConvolution(kv_dim, c.conv_kernel_size)
        else:
            self.k_sconv = DynamicShortConvolution(
                kv_dim, c.dim, self.n_kv_heads, c.conv_kernel_size
            )
            self.v_sconv = DynamicShortConvolution(
                kv_dim, c.dim, self.n_kv_heads, c.conv_kernel_size
            )
        self.k_norm = L2Clip(c.qk_l2_clip)
        self.v_norm = UnweightedRMSNorm(self.head_dim, eps=c.norm_eps)
        self.o_proj = GatedOutputProjection(c.dim, self.n_heads, self.head_dim)
        self.sink_proj = nn.Linear(c.dim, self.n_heads, bias=False)
        self.relative_position_bias = RelativePositionBias(
            c, self.n_heads, rel_extent, log_scaling=not is_sliding
        )

    def forward(self, q_in, k_in=None, v_in=None, pos_ids=None):
        """Run Inkling attention with optional separate K/V input streams."""
        if k_in is None:
            k_in = q_in
        if v_in is None:
            v_in = q_in
        b, t, _ = q_in.shape
        q = _tp(
            self.q_norm(
                _rs(self.q_linear(q_in), b, t, self.n_heads, self.head_dim),
                pos_ids=pos_ids,
            ),
            1,
            2,
        )
        k_proj = self.k_linear(k_in)
        v_proj = self.v_linear(v_in)
        if self.is_sliding:
            k_conv = self.k_sconv(k_proj)
            v_conv = self.v_sconv(v_proj)
        else:
            k_conv = self.k_sconv(k_proj, k_in)
            v_conv = self.v_sconv(v_proj, v_in)
        k = _tp(
            self.k_norm(_rs(k_conv, b, t, self.n_kv_heads, self.head_dim)),
            1,
            2,
        )
        v = _tp(
            self.v_norm(_rs(v_conv, b, t, self.n_kv_heads, self.head_dim)),
            1,
            2,
        )
        k = _repeat_kv(k, self.n_rep)
        v = _repeat_kv(v, self.n_rep)

        kt = _tp(k, 2, 3)
        scores = (
            q.matmul(kt, scale=self.scaling)
            if _private(q)
            else (q @ kt) * self.scaling
        )
        scores = scores + self.relative_position_bias(q_in, pos_ids=pos_ids)

        # Public causal (+ sliding window) mask with an always-kept sink column.
        pos = np.arange(t)
        dist = pos[:, None] - pos[None, :]
        keep = dist >= 0
        if self.sliding_window is not None:
            keep = keep & (dist < self.sliding_window)
        keep_sink = jnp.asarray(
            np.concatenate([keep, np.ones((t, 1), dtype=bool)], axis=-1)
        )

        sinks = _tp(self.sink_proj(q_in), 1, 2)[..., None]  # (b, h, t, 1)
        combined = _cat([scores, sinks], dim=-1)
        probs = _softmax(combined, dim=-1, mask=keep_sink)[..., :-1]
        out = _rs(_tp(probs @ v, 1, 2), b, t, self.n_heads * self.head_dim)
        return self.o_proj(out, q_in)


class InklingMoE(nn.MoE):
    """Inkling sparse MoE: sigmoid router + soft-capped SwiGLU experts."""

    def __init__(self, c: InklingConfig):
        super().__init__(
            c.dim,
            c.n_experts,
            c.top_k,
            c.moe_ffn_dim,
            n_shared=0,
            routed_scale=c.route_scale,
            norm_topk=True,
            routing=c.routing,
            topk_method=c.topk_method,
            expert_chunk=c.expert_chunk,
            expert_loader=c.expert_loader,
        )
        self.gate_softcap = float(c.mlp_gate_softcap)
        self.up_softcap = float(c.mlp_up_softcap)

    def make_private(self, mode=True, src=0):
        """Secret-share parameters and notify a lazy `expert_loader`."""
        super().make_private(mode=mode, src=src)
        if self.expert_loader is not None and hasattr(
            self.expert_loader, "make_private"
        ):
            self.expert_loader.make_private(mode=mode, src=src)
        return self

    def _activate(self, gate, up):
        """`softcap(gate, 4) * sigmoid(gate) * softcap(up, 25)`."""
        return (
            _softcap(gate, self.gate_softcap)
            * _sigmoid(gate)
            * _softcap(up, self.up_softcap)
        )


# ---------------------------------------------------------------------------
# Block Attention Residuals & Cross-Pass Looping
# ---------------------------------------------------------------------------
class BlockAttentionResidual(nn.Module):
    """Depth-wise softmax attention over previous block summaries."""

    def __init__(self, dim, num_queries=1, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.num_queries = num_queries
        shape = (dim,) if num_queries == 1 else (num_queries, dim)
        self.register_parameter("query", jnp.zeros(shape, dtype=jnp.float32))
        self.norm = UnweightedRMSNorm(dim, eps=eps)
        self.scaling = dim**-0.5

    def forward(self, block_states, partial):
        """Attend over `[block_states, partial]` and return `num_queries`."""
        part_u = partial[..., None, :]
        stacked = (
            part_u
            if block_states is None or block_states.shape[-2] == 0
            else _cat([block_states, part_u], dim=-2)
        )
        stacked = self.norm(stacked)  # (b, t, B, d)
        q_t = _tp(_rs(self.query, self.num_queries, self.dim), 0, 1)  # (d, Q)
        scores = (
            stacked.matmul(q_t, scale=self.scaling)
            if _private(stacked)
            else (stacked @ q_t) * self.scaling
        )  # (b, t, B, Q)
        weights = _softmax(_tp(scores, -2, -1), dim=-1)  # (b, t, Q, B)
        out = weights @ stacked  # (b, t, Q, d)
        return tuple(out[..., i, :] for i in range(self.num_queries))


class MessageAttentionResidual(nn.Module):
    """Retrieves 4 cross-pass messages (Q, K, V, MLP) for each loop layer."""

    def __init__(self, n_loop_layers, dim, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.register_parameter(
            "query",
            jnp.zeros((n_loop_layers, 4, dim), dtype=jnp.float32),
        )
        self.norm = UnweightedRMSNorm(dim, eps=eps)
        self.scaling = dim**-0.5

    def forward(self, block_states, partial, loop_layer_idx):
        """Return `(q_msg, k_msg, v_msg, mlp_msg)` for `loop_layer_idx`."""
        part_u = partial[..., None, :]
        stacked = (
            part_u
            if block_states is None or block_states.shape[-2] == 0
            else _cat([block_states, part_u], dim=-2)
        )
        stacked = self.norm(stacked)  # (b, t, B, d)
        q_t = _tp(self.query[loop_layer_idx], 0, 1)  # (d, 4)
        scores = (
            stacked.matmul(q_t, scale=self.scaling)
            if _private(stacked)
            else (stacked @ q_t) * self.scaling
        )
        weights = _softmax(_tp(scores, -2, -1), dim=-1)  # (b, t, 4, B)
        out = weights @ stacked  # (b, t, 4, d)
        return tuple(out[..., i, :] for i in range(4))


class MessageGate(nn.Module):
    """Low-rank cross-pass gate `(1 - fg) * h + mg * msg`."""

    def __init__(self, dim, gate_rank, eps=1e-6):
        super().__init__()
        self.norm = UnweightedRMSNorm(dim, eps=eps)
        self.down_proj = nn.Linear(2 * dim, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, dim, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, dim, bias=False)

    def forward(self, h, message):
        """Mix current hidden state `h` with cross-pass `message`."""
        cat_norm = _cat([self.norm(h), self.norm(message)], dim=-1)
        z = self.down_proj(cat_norm)
        fg = _tanh(self.forget_gate_proj(z))
        mg = _tanh(self.message_gate_proj(z))
        return (1.0 - fg) * h + mg * message


# ---------------------------------------------------------------------------
# Decoder layer & full looped text model
# ---------------------------------------------------------------------------
class InklingDecoderLayer(nn.Module):
    """One Inkling 2 Mini decoder layer (sliding or full, plain or looped)."""

    def __init__(self, c: InklingConfig, layer_idx):
        super().__init__()
        self.c = c
        self.layer_idx = layer_idx
        self.is_sliding = (
            c.resolved_layer_types()[layer_idx] == "hybrid_sliding"
        )
        self.is_loop_layer = c.loop_start <= layer_idx < c.loop_end
        self.is_block_boundary = (layer_idx % c.n_layers_per_block) == 0

        if layer_idx > 0:
            self.attention_input = BlockAttentionResidual(
                c.dim, num_queries=1 if self.is_sliding else 3, eps=c.norm_eps
            )
        else:
            self.attention_input = None
        self.mlp_input = BlockAttentionResidual(
            c.dim, num_queries=1, eps=c.norm_eps
        )
        self.self_attn = InklingAttention(c, is_sliding=self.is_sliding)
        self.mlp = InklingMoE(c)
        if self.is_sliding:
            self.input_layernorm = nn.RMSNorm(c.dim, c.norm_eps)
        else:
            self.q_input_layernorm = nn.RMSNorm(c.dim, c.norm_eps)
            self.k_input_layernorm = nn.RMSNorm(c.dim, c.norm_eps)
            self.v_input_layernorm = nn.RMSNorm(c.dim, c.norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(c.dim, c.norm_eps)
        self.post_attention_convolution = ShortConvolution(
            c.dim, c.conv_kernel_size
        )
        self.post_mlp_convolution = ShortConvolution(c.dim, c.conv_kernel_size)
        if self.is_loop_layer:
            self.q_message_gate = MessageGate(
                c.dim, c.loop_gate_rank, eps=c.norm_eps
            )
            self.k_message_gate = MessageGate(
                c.dim, c.loop_gate_rank, eps=c.norm_eps
            )
            self.v_message_gate = MessageGate(
                c.dim, c.loop_gate_rank, eps=c.norm_eps
            )
            self.mlp_message_gate = MessageGate(
                c.dim, c.loop_gate_rank, eps=c.norm_eps
            )

    def forward(self, x, block_states=None, messages=None, pos_ids=None):
        """Run one Inkling decoder layer.

        When called standalone as ``layer(x)`` (e.g. single-block benchmark),
        ``block_states`` defaults to ``x[..., None, :]`` for ``layer_idx > 0``
        so Block Attention Residuals exercise a 2-state depth softmax.
        """
        if block_states is None and self.layer_idx > 0:
            block_states = x[..., None, :]
        block_residual = x
        if self.is_sliding:
            h = (
                self.attention_input(block_states, x)[0]
                if self.attention_input is not None
                else x
            )
            if messages is None:
                q_h = k_h = v_h = self.input_layernorm(h)
            else:
                q_msg, k_msg, v_msg, mlp_msg = messages
                q_h = self.input_layernorm(self.q_message_gate(h, q_msg))
                k_h = self.input_layernorm(self.k_message_gate(h, k_msg))
                v_h = self.input_layernorm(self.v_message_gate(h, v_msg))
        else:
            if self.attention_input is None:
                q_h = k_h = v_h = x
            else:
                q_h, k_h, v_h = self.attention_input(block_states, x)
            if messages is not None:
                q_msg, k_msg, v_msg, mlp_msg = messages
                q_h = self.q_message_gate(q_h, q_msg)
                k_h = self.k_message_gate(k_h, k_msg)
                v_h = self.v_message_gate(v_h, v_msg)
            q_h = self.q_input_layernorm(q_h)
            k_h = self.k_input_layernorm(k_h)
            v_h = self.v_input_layernorm(v_h)

        h = self.self_attn(q_h, k_h, v_h, pos_ids=pos_ids)
        h = self.post_attention_convolution(h)

        if self.is_block_boundary:
            residual = h
            bs_mlp = (
                block_residual[..., None, :]
                if block_states is None or block_states.shape[-2] == 0
                else _cat([block_states, block_residual[..., None, :]], dim=-2)
            )
        else:
            residual = h = block_residual + h
            bs_mlp = block_states

        h = self.mlp_input(bs_mlp, h)[0]
        if messages is not None:
            h = self.mlp_message_gate(h, mlp_msg)
        h = self.mlp(self.post_attention_layernorm(h))
        h = self.post_mlp_convolution(h)
        return residual + h


class InklingTextModel(nn.Module):
    """Full looped Inkling 2 text backbone (prelude + looped core + coda)."""

    def __init__(self, c: InklingConfig):
        super().__init__()
        self.c = c
        self.layers = nn.ModuleList(
            [InklingDecoderLayer(c, i) for i in range(c.n_layers)]
        )
        self.message_input = MessageAttentionResidual(
            c.loop_end - c.loop_start, c.dim, eps=c.norm_eps
        )
        self.final_input = BlockAttentionResidual(
            c.dim, num_queries=1, eps=c.norm_eps
        )
        self.norm = nn.RMSNorm(c.dim, c.norm_eps)

    @staticmethod
    def _append_block(block_states, x):
        x_u = x[..., None, :]
        if block_states is None or block_states.shape[-2] == 0:
            return x_u
        return _cat([block_states, x_u], dim=-2)

    def forward(self, x, pos_ids=None):
        """Run prelude, `loop_num_passes` core passes, coda, and final norm."""
        c = self.c
        h = x
        block_states = None

        # Prelude
        for layer in self.layers[: c.loop_start]:
            new_h = layer(h, block_states, pos_ids=pos_ids)
            if layer.is_block_boundary:
                block_states = self._append_block(block_states, h)
            h = new_h

        pre_loop_h, pre_loop_bs = h, block_states
        num_pre_blocks = 0 if pre_loop_bs is None else pre_loop_bs.shape[-2]

        # Pass 0 over looped core (no cross-pass messages)
        for layer in self.layers[c.loop_start : c.loop_end]:
            new_h = layer(h, block_states, pos_ids=pos_ids)
            if layer.is_block_boundary:
                block_states = self._append_block(block_states, h)
            h = new_h

        # Remaining passes restart from pre-loop state with cross-pass messages
        for _ in range(1, c.loop_num_passes):
            prev_bs = block_states[..., num_pre_blocks + 1 :, :]
            prev_h = h
            h, block_states = pre_loop_h, pre_loop_bs
            for loop_idx, layer in enumerate(
                self.layers[c.loop_start : c.loop_end]
            ):
                msgs = self.message_input(prev_bs, prev_h, loop_idx)
                new_h = layer(h, block_states, messages=msgs, pos_ids=pos_ids)
                if layer.is_block_boundary:
                    block_states = self._append_block(block_states, h)
                h = new_h

        # Coda
        for layer in self.layers[c.loop_end :]:
            new_h = layer(h, block_states, pos_ids=pos_ids)
            if layer.is_block_boundary:
                block_states = self._append_block(block_states, h)
            h = new_h

        h = self.final_input(block_states, h)[0]
        return self.norm(h)


# ---------------------------------------------------------------------------
# Hugging Face transformers parity helpers
# ---------------------------------------------------------------------------
def hf_config(c: InklingConfig):
    """Build a `transformers.Inkling2LoopTextConfig` matching `c`."""
    from transformers.models.inkling2_loop.configuration_inkling2_loop import (
        Inkling2LoopTextConfig,
    )

    return Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        eos_token_id=None,
        hidden_size=c.dim,
        num_hidden_layers=c.n_layers,
        num_attention_heads=c.n_heads,
        num_key_value_heads=c.n_kv_heads,
        head_dim=c.head_dim,
        swa_num_attention_heads=c.swa_n_heads,
        swa_num_key_value_heads=c.swa_n_kv_heads,
        swa_head_dim=c.swa_head_dim,
        sliding_window_size=c.sliding_window,
        d_rel=c.d_rel,
        rel_extent=c.rel_extent,
        log_scaling_n_floor=c.log_scaling_n_floor,
        log_scaling_alpha=c.log_scaling_alpha,
        layer_types=list(c.resolved_layer_types()),
        rms_norm_eps=c.norm_eps,
        conv_kernel_size=c.conv_kernel_size,
        moe_intermediate_size=c.moe_ffn_dim,
        n_routed_experts=c.n_experts,
        num_experts_per_tok=c.top_k,
        route_scale=c.route_scale,
        qk_l2_clip_threshold=c.qk_l2_clip,
        rel_l2_clip_threshold=c.rel_l2_clip,
        n_layers_per_attn_res_block=c.n_layers_per_block,
        mlp_gate_softcap=c.mlp_gate_softcap,
        mlp_up_softcap=c.mlp_up_softcap,
        loop_layer_index_start=c.loop_start,
        loop_layer_index_end=c.loop_end,
        loop_num_passes=c.loop_num_passes,
        loop_gate_rank=c.loop_gate_rank,
    )


def _conv1d_to_lag(w):
    """Convert HF Conv1d `(D, 1, K)` weight to lag-ordered `(D, K)`."""
    return np.ascontiguousarray(w[:, 0, ::-1])


def hf_layer_weights(sd, c: InklingConfig, layer_idx, prefix=""):
    """Map one HF `Inkling2Loop*DecoderLayer` state dict to PriX paths."""

    def get(k):
        return sd[prefix + k]

    is_sliding = c.resolved_layer_types()[layer_idx] == "hybrid_sliding"
    is_loop = c.loop_start <= layer_idx < c.loop_end
    w = {
        "mlp_input.query": get("mlp_input.query"),
        "post_attention_layernorm.weight": get(
            "post_attention_layernorm.weight"
        ),
        "post_attention_convolution.weight": _conv1d_to_lag(
            get("post_attention_convolution.conv1d.weight")
        ),
        "post_mlp_convolution.weight": _conv1d_to_lag(
            get("post_mlp_convolution.conv1d.weight")
        ),
    }
    if layer_idx > 0:
        w["attention_input.query"] = get("attention_input.query")
    if is_sliding:
        w["input_layernorm.weight"] = get("input_layernorm.weight")
    else:
        for p in ("q", "k", "v"):
            w[f"{p}_input_layernorm.weight"] = get(
                f"{p}_input_layernorm.weight"
            )
    if is_loop:
        for g in ("q", "k", "v", "mlp"):
            for sub in ("down_proj", "forget_gate_proj", "message_gate_proj"):
                w[f"{g}_message_gate.{sub}.weight"] = get(
                    f"{g}_message_gate.{sub}.weight"
                )

    a = "self_attn."
    w.update(
        {
            "self_attn.q_linear.weight": get(a + "q_proj.linear.weight"),
            "self_attn.q_norm.scale": get(a + "q_proj.norm.scale"),
            "self_attn.k_linear.weight": get(a + "k_proj.linear.weight"),
            "self_attn.v_linear.weight": get(a + "v_proj.linear.weight"),
            "self_attn.o_proj.gate_proj.weight": get(
                a + "o_proj.gate_proj.weight"
            ),
            "self_attn.o_proj.linear.weight": get(a + "o_proj.linear.weight"),
            "self_attn.sink_proj.weight": get(a + "sink_proj.weight"),
            "self_attn.relative_position_bias.linear.weight": get(
                a + "relative_position_bias.linear.weight"
            ),
            "self_attn.relative_position_bias.norm.scale": get(
                a + "relative_position_bias.norm.scale"
            ),
            "self_attn.relative_position_bias.proj": get(
                a + "relative_position_bias.proj"
            ),
        }
    )
    if is_sliding:
        w["self_attn.k_sconv.weight"] = _conv1d_to_lag(
            get(a + "k_proj.sconv.conv1d.weight")
        )
        w["self_attn.v_sconv.weight"] = _conv1d_to_lag(
            get(a + "v_proj.sconv.conv1d.weight")
        )
    else:
        for kv in ("k", "v"):
            w[f"self_attn.{kv}_sconv.static_weight"] = get(
                a + f"{kv}_proj.sconv.static_weight"
            )
            w[f"self_attn.{kv}_sconv.weight_proj.weight"] = get(
                a + f"{kv}_proj.sconv.weight_proj.weight"
            )

    if (
        "mlp.experts.gate_up_proj" in sd
        or (prefix + "mlp.experts.gate_up_proj") in sd
    ):
        f = c.moe_ffn_dim
        gu = get("mlp.experts.gate_up_proj")  # (E, 2f, d)
        dn = get("mlp.experts.down_proj")  # (E, d, f)
        w["mlp.w_gate"] = np.transpose(gu[:, :f, :], (0, 2, 1))
        w["mlp.w_up"] = np.transpose(gu[:, f:, :], (0, 2, 1))
        w["mlp.w_down"] = np.transpose(dn, (0, 2, 1))
    w["mlp.gate.weight"] = get("mlp.gate.weight")
    w["mlp.e_score_correction_bias"] = get("mlp.gate.e_score_correction_bias")
    return w


def hf_model_weights(sd, c: InklingConfig, prefix=""):
    """Map a full HF `Inkling2LoopTextModel` state dict to PriX paths."""
    w = {
        "message_input.query": sd[prefix + "message_input.query"],
        "final_input.query": sd[prefix + "final_input.query"],
        "norm.weight": sd[prefix + "norm.weight"],
    }
    for i in range(c.n_layers):
        lw = hf_layer_weights(sd, c, i, prefix=f"{prefix}layers.{i}.")
        for k, v in lw.items():
            w[f"layers.{i}.{k}"] = v
    return w


_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def dequantize_experts(
    weight,
    scale,
    amax=None,
    outer_scale_denom=None,
    interleave=False,
    chunk=8,
):
    """Dequantize NVFP4 or MXFP8 Inkling-2-Mini expert tensors to float32.

    Matches `transformers.core_model_loading.Inkling2LoopDequantizeExperts`
    and (when `interleave=True`, for `w13_weight`) `Interleave(dim=1)`.
    """
    import torch

    with torch.no_grad():
        num_experts, rows = weight.shape[:2]
        cols = weight.shape[2] * 2 if amax is not None else weight.shape[2]
        out = torch.empty(num_experts, rows, cols, dtype=torch.float32)
        if amax is not None:
            e2m1 = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
            byte = torch.arange(256, dtype=torch.long)
            lut = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)
            efac = amax.float() / outer_scale_denom.float()
        for lo in range(0, num_experts, chunk):
            hi = min(lo + chunk, num_experts)
            sl = slice(lo, hi)
            bs = scale[sl].float()
            if amax is None:
                vals = weight[sl].float().view(*bs.shape, 32)
                vals = vals * torch.exp2(bs - 127.0)[..., None]
            else:
                codes = weight[sl].to(torch.uint8).long()
                vals = lut[codes].view(*bs.shape, 16) * bs[..., None]
                vals = vals * efac[sl, None, None, None]
            out[sl] = vals.reshape(-1, rows, cols)
        if interleave:
            out = (
                out.reshape(num_experts, rows // 2, 2, cols)
                .transpose(1, 2)
                .reshape(num_experts, rows, cols)
                .contiguous()
            )
    return out


def checkpoint_layer_to_hf(raw_sd, c: InklingConfig, layer_idx):
    """Convert raw `thinkingmachines/Inkling-2-Mini` layer tensors to HF keys.

    Accepts raw checkpoint tensors for layer `layer_idx` (`model.llm.layers.*`
    and `model.llm.attn_res.*`), dequantizes NVFP4/MXFP8 experts to float32,
    and returns a dict matching `Inkling2Loop*DecoderLayer.state_dict()`.
    """
    p = f"model.llm.layers.{layer_idx}."
    is_sliding = c.resolved_layer_types()[layer_idx] == "hybrid_sliding"
    is_loop = c.loop_start <= layer_idx < c.loop_end

    def get(k):
        return raw_sd[p + k].float()

    hf = {
        "mlp_input.query": raw_sd[
            f"model.llm.attn_res.mlp_queries.{layer_idx}"
        ].float(),
        "post_attention_layernorm.weight": get("mlp_norm.weight"),
        "post_attention_convolution.conv1d.weight": get("attn_sconv.weight"),
        "post_mlp_convolution.conv1d.weight": get("mlp_sconv.weight"),
        "self_attn.q_proj.linear.weight": get("attn.wq_du.weight"),
        "self_attn.q_proj.norm.scale": get("attn.q_l2_clip.scale"),
        "self_attn.k_proj.linear.weight": get("attn.wk_dv.weight"),
        "self_attn.v_proj.linear.weight": get("attn.wv_dv.weight"),
        "self_attn.o_proj.gate_proj.weight": get("attn.gate_attn.weight"),
        "self_attn.o_proj.linear.weight": get("attn.wo_ud.weight"),
        "self_attn.sink_proj.weight": get("attn.attn_sink_proj.weight"),
        "self_attn.relative_position_bias.linear.weight": get(
            "attn.wr_du.weight"
        ),
        "self_attn.relative_position_bias.norm.scale": get(
            "attn.rel_l2_clip.scale"
        ),
        "self_attn.relative_position_bias.proj": get(
            "attn.rel_logits_proj.proj"
        ),
        "mlp.gate.weight": get("mlp.gate.weight"),
        "mlp.gate.e_score_correction_bias": get("mlp.gate.bias"),
    }
    if layer_idx > 0:
        hf["attention_input.query"] = raw_sd[
            f"model.llm.attn_res.attn_queries.{layer_idx - 1}"
        ].float()
    if is_sliding:
        hf["input_layernorm.weight"] = get("attn_norm.weight")
        hf["self_attn.k_proj.sconv.conv1d.weight"] = get("attn.k_sconv.weight")
        hf["self_attn.v_proj.sconv.conv1d.weight"] = get("attn.v_sconv.weight")
    else:
        for qkv in ("q", "k", "v"):
            hf[f"{qkv}_input_layernorm.weight"] = get(
                f"{qkv}_input_norm.weight"
            )
        for kv in ("k", "v"):
            hf[f"self_attn.{kv}_proj.sconv.static_weight"] = get(
                f"attn.{kv}_sconv.static_w"
            )
            hf[f"self_attn.{kv}_proj.sconv.weight_proj.weight"] = get(
                f"attn.{kv}_sconv.weight_proj"
            )
    if is_loop:
        ctrl_map = (
            ("attn", "q"),
            ("k", "k"),
            ("v", "v"),
            ("mlp", "mlp"),
        )
        for src_g, dst_g in ctrl_map:
            hf[f"{dst_g}_message_gate.down_proj.weight"] = get(
                f"controllers.{src_g}.down_weight"
            )
            hf[f"{dst_g}_message_gate.forget_gate_proj.weight"] = get(
                f"controllers.{src_g}.forget_weight"
            )
            hf[f"{dst_g}_message_gate.message_gate_proj.weight"] = get(
                f"controllers.{src_g}.gain_weight"
            )

    ep = p + "mlp.experts."
    hf["mlp.experts.gate_up_proj"] = dequantize_experts(
        raw_sd[ep + "w13_weight"],
        raw_sd[ep + "w13_weight_scale"],
        amax=raw_sd.get(ep + "w13_weight_amax"),
        outer_scale_denom=raw_sd.get(ep + "w13_weight_outer_scale_denominator"),
        interleave=True,
    )
    hf["mlp.experts.down_proj"] = dequantize_experts(
        raw_sd[ep + "w2_weight"],
        raw_sd[ep + "w2_weight_scale"],
        amax=raw_sd.get(ep + "w2_weight_amax"),
        outer_scale_denom=raw_sd.get(ep + "w2_weight_outer_scale_denominator"),
        interleave=False,
    )
    return hf


class DiskExpertLoader:
    """Lazy disk-backed NVFP4/MXFP8 expert loader with PRG secret sharing.

    Streams only `hi - lo` experts at a time from cached raw safetensor slices
    so a 128-expert Inkling 2 Mini layer runs in ~1 GB per party instead of
    holding all 8.2 GB of int64 weight shares resident in RAM.

    When switched to private mode (`make_private(src=...)`), `src` sends one
    fresh 128-bit OS-entropy seed to each peer once during setup. On demand,
    each peer expands its share locally via PriX's agreed cryptographic PRG
    and `src` subtracts peers' PRG streams from the encoded plaintext chunk,
    attaching `_is_parameter=True` and `_plain_encoded` so static masked-weight
    linear triples remain faithful (0 online bytes for weights).
    """

    def __init__(self, expert_files, c: InklingConfig):
        self.expert_files = dict(expert_files)
        self.dim = c.dim
        self.ffn_dim = c.moe_ffn_dim
        self._private = False
        self._src = 0
        self._peer_keys = {}

    def _read_slice(self, name, lo, hi, slice_axis0=True):
        import torch

        desc = self.expert_files[name]
        if desc.get("safetensors"):
            from safetensors import safe_open

            with safe_open(desc["path"], framework="pt") as f:
                if slice_axis0:
                    return f.get_slice(desc["key"])[lo:hi]
                return f.get_tensor(desc["key"])
        dt_code = desc["dtype"]
        np_dt = {
            "F32": np.float32,
            "BF16": np.uint16,
            "F16": np.float16,
            "U8": np.uint8,
            "I8": np.int8,
            "F8_E4M3": np.uint8,
        }[dt_code]
        mm = np.memmap(
            desc["path"], dtype=np_dt, mode="r", shape=tuple(desc["shape"])
        )
        arr = np.array(mm[lo:hi] if slice_axis0 else mm, copy=True)
        t = torch.from_numpy(arr)
        if dt_code == "F8_E4M3":
            t = t.view(torch.float8_e4m3fn)
        elif dt_code == "BF16":
            t = t.view(torch.bfloat16)
        return t

    def _dequant_chunk(self, lo, hi):
        ef = self.expert_files
        gu = dequantize_experts(
            self._read_slice("w13_weight", lo, hi),
            self._read_slice("w13_weight_scale", lo, hi),
            amax=(
                self._read_slice("w13_weight_amax", lo, hi)
                if "w13_weight_amax" in ef
                else None
            ),
            outer_scale_denom=(
                self._read_slice(
                    "w13_weight_outer_scale_denominator",
                    lo,
                    hi,
                    slice_axis0=False,
                )
                if "w13_weight_outer_scale_denominator" in ef
                else None
            ),
            interleave=True,
        ).numpy()
        dn = dequantize_experts(
            self._read_slice("w2_weight", lo, hi),
            self._read_slice("w2_weight_scale", lo, hi),
            amax=(
                self._read_slice("w2_weight_amax", lo, hi)
                if "w2_weight_amax" in ef
                else None
            ),
            outer_scale_denom=(
                self._read_slice(
                    "w2_weight_outer_scale_denominator",
                    lo,
                    hi,
                    slice_axis0=False,
                )
                if "w2_weight_outer_scale_denominator" in ef
                else None
            ),
            interleave=False,
        ).numpy()
        f = self.ffn_dim
        wg = np.ascontiguousarray(np.transpose(gu[:, :f, :], (0, 2, 1)))
        wu = np.ascontiguousarray(np.transpose(gu[:, f:, :], (0, 2, 1)))
        wd = np.ascontiguousarray(np.transpose(dn, (0, 2, 1)))
        return wg, wu, wd

    def make_private(self, mode=True, src=0):
        """Establish 128-bit OS-entropy PRG keys once per peer."""
        import secrets

        from prix.random import seed_to_key

        if not mode:
            self._private = False
            self._peer_keys = {}
            return self
        c = prix.comm.get()
        rank = c.get_rank()
        ws = c.get_world_size()
        self._src = int(src)
        self._peer_keys = {}
        if rank == self._src:
            for r in range(ws):
                if r == self._src:
                    continue
                key = seed_to_key(secrets.randbits(128))
                c.send(jnp.asarray(key.view(np.int64)), dst=r)
                self._peer_keys[r] = key
        else:
            raw = np.asarray(c.recv(src=self._src), dtype=np.int64)
            self._peer_keys[rank] = raw.view(np.uint64).copy()
        self._private = True
        return self

    def __call__(self, lo, hi):
        """Return `(w_gate, w_up, w_down)` for experts `[lo:hi)`."""
        if not self._private:
            wg, wu, wd = self._dequant_chunk(lo, hi)
            return jnp.asarray(wg), jnp.asarray(wu), jnp.asarray(wd)

        from prix.config import cfg
        from prix.random import prng_tag
        from prix.random import stream_np

        f_bits = int(cfg.encoder.precision_bits)
        tag = prng_tag()
        c = prix.comm.get()
        rank = c.get_rank()
        n_e = hi - lo
        d, f = self.dim, self.ffn_dim
        shapes = ((n_e, d, f), (n_e, d, f), (n_e, f, d))
        stride = 3 * d * f
        base_off = lo * stride
        offs = (base_off, base_off + n_e * d * f, base_off + 2 * n_e * d * f)

        plains = self._dequant_chunk(lo, hi) if rank == self._src else None
        out = []
        for idx, (sh, off) in enumerate(zip(shapes, offs, strict=True)):
            if rank == self._src:
                w_enc = prix.encoder.encode(plains[idx], precision=f_bits)
                share = np.asarray(w_enc, dtype=np.int64).copy()
                for key in self._peer_keys.values():
                    r_sh = stream_np(tag, key, off, sh).view(np.int64)
                    share = share - r_sh
                arr = prix.Array.from_shares(
                    jnp.asarray(share, dtype=jnp.int64), precision=f_bits
                )
                arr._plain_encoded = w_enc
            else:
                key = self._peer_keys[rank]
                r_sh = stream_np(tag, key, off, sh).view(np.int64)
                arr = prix.Array.from_shares(
                    jnp.asarray(r_sh, dtype=jnp.int64), precision=f_bits
                )
                arr._plain_encoded = None
            arr._is_parameter = True
            arr._w_src = self._src
            out.append(arr)
        return tuple(out)


# ---------------------------------------------------------------------------
# Benchmark registry (MoE / looped-transformer track)
# ---------------------------------------------------------------------------
BENCH_OVERRIDES = {}


def _inkling_mini_sliding(n=1):
    """Build 1 sliding MoE layer (layer 1) or the full 24-layer looped stack."""
    c = dataclasses.replace(INKLING2_MINI, expert_chunk=16, **BENCH_OVERRIDES)
    if n == 1:
        return InklingDecoderLayer(c, layer_idx=1)
    return InklingTextModel(c)


def _inkling_mini_full_attn(n=1):
    """Build 1 full-attention MoE layer (layer 5, dynamic sconv + AttnRes)."""
    c = dataclasses.replace(INKLING2_MINI, expert_chunk=16, **BENCH_OVERRIDES)
    if n == 1:
        return InklingDecoderLayer(c, layer_idx=5)
    return InklingTextModel(c)


def _inkling_tiny_loop(n=1):
    """Build the tiny looped Inkling model (8 physical -> 16 logical layers)."""
    c = dataclasses.replace(TINY_INKLING, **BENCH_OVERRIDES)
    if n == 1:
        return InklingTextModel(c)
    return InklingTextModel(c)


LAYER_PLAN = {
    "inkling2_mini": {
        "n_layers": INKLING2_MINI.total_n_layers,
        "n_physical_layers": INKLING2_MINI.n_layers,
        "n_logical_layers": INKLING2_MINI.total_n_layers,
        "n_moe_layers": INKLING2_MINI.total_n_layers,
        "n_sliding_logical": 40,
        "n_full_logical": 8,
        "loop_num_passes": INKLING2_MINI.loop_num_passes,
    },
    "inkling2_mini_full_attn": {
        "n_layers": INKLING2_MINI.total_n_layers,
        "n_physical_layers": INKLING2_MINI.n_layers,
        "n_logical_layers": INKLING2_MINI.total_n_layers,
        "n_moe_layers": INKLING2_MINI.total_n_layers,
        "n_sliding_logical": 40,
        "n_full_logical": 8,
        "loop_num_passes": INKLING2_MINI.loop_num_passes,
    },
}

MODEL_NOTES = {
    "inkling2_mini": (
        "Inkling-2-Mini has 24 physical layers (layers 6..17 looped 3x = 48 "
        "logical layers: 40 sliding + 8 full attention, all 128-expert MoE); "
        "the measured block is one sliding-attention MoE layer (layer 1) "
        "extrapolated over 48 logical layer applications (cross-pass message "
        "gates and dynamic full-attention convs excluded)"
    ),
    "inkling2_mini_full_attn": (
        "Inkling-2-Mini full-attention MoE layer (layer 5: dynamic K/V short "
        "convs + 3-query Block AttnRes + 128-expert soft-capped MoE); "
        "extrapolated over 48 logical layers for comparison"
    ),
}


def register(blocks):
    """Register Inkling 2 Mini blocks in the benchmark block registry."""
    blocks["inkling2_mini"] = (
        _inkling_mini_sliding,
        INKLING2_MINI.dim,
        32,
        INKLING2_MINI.total_n_layers,
        "Inkling 2 Mini (24 phys / 48 logical looped, 128x MoE sliding blk)",
    )
    blocks["inkling2_mini_full_attn"] = (
        _inkling_mini_full_attn,
        INKLING2_MINI.dim,
        32,
        INKLING2_MINI.total_n_layers,
        "Inkling 2 Mini (24 phys / 48 logical looped, 128x MoE full-attn blk)",
    )
    blocks["inkling2_tiny_loop"] = (
        _inkling_tiny_loop,
        TINY_INKLING.dim,
        16,
        1,
        "Tiny Inkling looped stack (8 phys / 16 logical layers)",
    )
    return blocks

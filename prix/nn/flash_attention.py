#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""FlashAttention-style tiled online softmax and cross-branch wire coalescing.

Implements `tiled_online_softmax`, `FlashMultiheadAttention`, and
`coalesced_linear` for PriX:

1. `tiled_online_softmax` & `FlashMultiheadAttention`:
   Evaluates attention in key/value blocks of size `block_size` using the online
   softmax recurrence:
     m_new = max(m_old, m_block)
     alpha = exp(m_old - m_new)
     p_blk = exp(scores_block - m_new)
     l_new = l_old * alpha + sum(p_blk)
     acc_new = acc_old * alpha + p_blk @ v_block
   This bounds peak FSS comparison / exponential key memory to
   $O(B \cdot H \cdot T \cdot B_c)$ instead of $O(B \cdot H \cdot T^2)$.
2. `coalesced_linear(x, layers)`:
   Evaluates multiple parallel `nn.Linear` projections that share the same input
   `x` (such as `[q_proj, k_proj, v_proj]` or `[gate_proj, up_proj]`) via a
   single concatenated weight matrix, opening `x - a` only once instead of $M$
   times.
"""

import jax
import jax.numpy as jnp

import prix
from prix.nn.module import Linear
from prix.nn.module import Module as Module
from prix.nn.module import MultiheadAttention
from prix.nn.module import causal_mask_value


def _is_private(x):
    return isinstance(x, prix.Array)


def tiled_online_softmax(scores, block_size: int = 64, mask=None):
    """Computes `softmax(scores, dim=-1)` over `(..., T_q, T_k)` by tiling.

    Tiles the last dimension into blocks of size `block_size` using the online
    softmax recurrence.
    """
    t_k = int(scores.shape[-1])
    block_size = max(1, int(block_size))
    if t_k <= block_size:
        if _is_private(scores):
            return scores.softmax(dim=-1, mask=mask)
        if mask is not None:
            scores = jnp.where(mask, scores, -jnp.inf)
        return jax.nn.softmax(scores, axis=-1)

    if mask is not None:
        mask_arr = jnp.asarray(mask, dtype=bool)
        fill = float(causal_mask_value()) if _is_private(scores) else -1e9
        add_mask = jnp.where(mask_arr, 0.0, fill).astype(jnp.float32)
        scores = scores + add_mask

    # Pass 1: Tiled running maximum m and running denominator l
    m_run = None
    l_run = None
    block_ranges = [
        (lo, min(lo + block_size, t_k)) for lo in range(0, t_k, block_size)
    ]

    for lo, hi in block_ranges:
        s_blk = scores[..., lo:hi]
        m_blk = (
            s_blk.max(dim=-1, keepdim=True, return_argmax=False)
            if _is_private(s_blk)
            else jnp.max(s_blk, axis=-1, keepdims=True)
        )
        if m_run is None:
            m_run = m_blk
            e_blk = (
                (s_blk - m_run).exp()
                if _is_private(s_blk)
                else jnp.exp(s_blk - m_run)
            )
            l_run = (
                e_blk.sum(dim=-1, keepdim=True)
                if _is_private(e_blk)
                else jnp.sum(e_blk, axis=-1, keepdims=True)
            )
        else:
            if _is_private(m_run):
                from prix import fss

                uses_fss = getattr(prix.cfg.mpc, "protocol", "beaver") == "fss"
                if uses_fss:
                    prix.communicator.check_fss_parties()
                m_new = (
                    fss.fss_max_pairwise(m_run, m_blk)
                    if uses_fss
                    else prix.cat([m_run, m_blk], dim=-1).max(
                        dim=-1, keepdim=True, return_argmax=False
                    )
                )
                alpha = (m_run - m_new).exp()
                e_blk = (s_blk - m_new).exp()
                l_run = l_run * alpha + e_blk.sum(dim=-1, keepdim=True)
            else:
                m_new = jnp.maximum(m_run, m_blk)
                alpha = jnp.exp(m_run - m_new)
                e_blk = jnp.exp(s_blk - m_new)
                l_run = l_run * alpha + jnp.sum(e_blk, axis=-1, keepdims=True)
            m_run = m_new

    inv_l = l_run.reciprocal() if _is_private(l_run) else (1.0 / l_run)
    probs = []
    for lo, hi in block_ranges:
        s_blk = scores[..., lo:hi]
        e_blk = (
            (s_blk - m_run).exp()
            if _is_private(s_blk)
            else jnp.exp(s_blk - m_run)
        )
        probs.append(e_blk * inv_l)

    return (
        prix.cat(probs, dim=-1)
        if _is_private(scores)
        else jnp.concatenate(probs, axis=-1)
    )


def coalesced_linear(x, layers):
    """Evaluates parallel `nn.Linear` layers sharing the same input `x`.

    Fuses weights of `[L_1, ..., L_m]` (each taking `(..., in_features)`) along
    `out_features`. In MPC, this opens `x - a` once instead of `m` times.

    Preserves static masked-weight (`_wview`) metadata so that the online and
    offline dealers reuse the registered per-layer weight masks without opening
    the concatenated weights or falling back to general Beaver triples.
    """
    layers = list(layers)
    if len(layers) == 0:
        return ()
    if len(layers) == 1:
        return (layers[0](x),)
    from prix.autograd import is_grad_enabled
    from prix.dealer import cat_wview
    from prix.pipeline import get_active_pipeline
    import prix.ringprobe as ringprobe

    pipe = get_active_pipeline()
    if (
        isinstance(x, list)
        or any(not isinstance(layer, Linear) for layer in layers)
        or prix.cfg.mpc.get("he_linear", False)
        or ringprobe.ENABLED
    ):
        return tuple(layer(x) for layer in layers)

    sizes = [int(layer.out_features) for layer in layers]
    weights = [layer.weight for layer in layers]
    biases = [
        layer.bias
        if ("bias" in layer._parameters and layer.bias is not None)
        else None
        for layer in layers
    ]
    if is_grad_enabled() and (
        getattr(x, "requires_grad", False)
        or any(getattr(w, "requires_grad", False) for w in weights)
        or any(
            b is not None and getattr(b, "requires_grad", False) for b in biases
        )
    ):
        return tuple(layer(x) for layer in layers)
    if isinstance(
        getattr(x, "device", None), jax.sharding.NamedSharding
    ) or any(
        isinstance(getattr(w, "device", None), jax.sharding.NamedSharding)
        for w in weights
    ):
        return tuple(layer(x) for layer in layers)

    if any(_is_private(w) for w in weights):
        w_cat = prix.cat(weights, dim=0)
        srcs = {getattr(w, "_w_src", 0) for w in weights}
        if (
            all(getattr(w, "_is_parameter", False) for w in weights)
            and len(srcs) == 1
        ):
            w_cat._is_parameter = True
            w_cat._w_src = srcs.pop()
            wviews = [getattr(w, "_wview", None) for w in weights]
            if all(wv is not None for wv in wviews):
                w_cat._wview = cat_wview(wviews, axis=0)
            if all(
                getattr(w, "_plain_encoded", None) is not None for w in weights
            ):
                w_cat._plain_encoded = jnp.concatenate(
                    [w._plain_encoded for w in weights], axis=0
                )
        if (
            pipe is not None
            and pipe.num_microbatches > 1
            and _is_private(x)
            and x.ndim > 0
            and x.shape[pipe.active_dim % x.ndim] >= pipe.num_microbatches
        ):
            from prix.pipeline import execute_with_pipeline

            y_all = execute_with_pipeline(pipe, x, w_cat, None)
        else:
            w_t = w_cat.t()
            y_all = (
                x.matmul(w_t) if hasattr(x, "matmul") else jnp.matmul(x, w_t)
            )
    else:
        w_cat = jnp.concatenate([jnp.asarray(w) for w in weights], axis=0)
        w_t = jnp.swapaxes(w_cat, -1, -2)
        y_all = x.matmul(w_t) if hasattr(x, "matmul") else jnp.matmul(x, w_t)

    outs = []
    offset = 0
    for layer, sz in zip(layers, sizes, strict=True):
        part = y_all[..., offset : offset + sz]
        if "bias" in layer._parameters and layer.bias is not None:
            part = part + layer.bias
        outs.append(part)
        offset += sz
    return tuple(outs)


class FlashMultiheadAttention(MultiheadAttention):
    """Multi-head attention with `coalesced_linear` and tiled online softmax.

    Uses `coalesced_linear` for Q/K/V projections (1 input opening instead of 3)
    and block-tiled online attention over key/value chunks of size `block_size`.
    """

    def __init__(
        self,
        embed_dim,
        num_heads,
        block_size: int = 64,
        dropout=0.0,
        bias=True,
        batch_first=True,
    ):
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first,
        )
        self.block_size = max(1, int(block_size))

    def forward(self, query, key=None, value=None, attn_mask=None):
        """Computes multi-head attention over `(query, key, value)`."""
        same_qkv = (key is None or key is query) and (
            value is None or value is query or value is key
        )
        key = query if key is None else key
        value = key if value is None else value
        b, t_q, _ = query.shape

        if same_qkv:
            q_lin, k_lin, v_lin = coalesced_linear(
                query, (self.q_proj, self.k_proj, self.v_proj)
            )
        else:
            q_lin, k_lin, v_lin = (
                self.q_proj(query),
                self.k_proj(key),
                self.v_proj(value),
            )

        q = self._split_heads(q_lin)
        k = self._split_heads(k_lin)
        v = self._split_heads(v_lin)
        scale = self.head_dim**-0.5

        scores = (
            q.matmul(k.transpose(-2, -1), scale=scale)
            if _is_private(q)
            else jnp.matmul(q, jnp.swapaxes(k, -2, -1)) * scale
        )
        keep = None
        if attn_mask is not None:
            am = jnp.asarray(attn_mask, dtype=jnp.float32)
            keep = am > -1e3
            scores = scores + jnp.where(keep, am, 0.0)

        p = tiled_online_softmax(scores, block_size=self.block_size, mask=keep)
        ctx = p.matmul(v) if _is_private(p) else jnp.matmul(p, v)
        if _is_private(ctx):
            ctx = ctx.transpose(1, 2).reshape(b, t_q, self.embed_dim)
        else:
            ctx = jnp.reshape(jnp.swapaxes(ctx, 1, 2), (b, t_q, self.embed_dim))
        return self.out_proj(ctx)


__all__ = [
    "tiled_online_softmax",
    "coalesced_linear",
    "FlashMultiheadAttention",
]

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Mixture-of-Experts (`MoE`) layer for PriX."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from prix.nn.activations import observe_activation_input
from prix.nn.attention import _is_private
from prix.nn.attention import _rs
from prix.nn.attention import _tp
from prix.nn.base import Module
from prix.nn.base import _next_init_key
from prix.nn.linear import Linear
from prix.nn.linear import coalesced_linear


def _plain_topk_mask(s, k):
    n = s.shape[-1]
    idx = jnp.arange(n)
    beats = (s[..., None, :] > s[..., :, None]) | (
        (s[..., None, :] == s[..., :, None]) & (idx[None, :] < idx[:, None])
    )
    return (jnp.sum(beats, axis=-1) < k).astype(s.dtype)


class MoE(Module):
    """DeepSeek-V3-style mixture of experts (Kimi K2, Moonlight).

    Uses a sigmoid router with an expert-bias correction for the choice,
    top-k routing, normalized and scaled gates, SwiGLU experts, plus
    always-on shared experts:

        s = sigmoid(x W_r^T);  m = topk_mask(s + bias, k)
        g = m s / sum(m s) * routed_scale
        y = sum_e g_e * Expert_e(x) + Shared(x)

    `routing="oblivious"` (default) keeps the routing secret: m is a secret
    mask and every expert is evaluated on every token, weighted by its secret
    gate, so nothing about the choice leaks; this costs n_experts / top_k
    times the expert work of a sparse MoE. `routing="revealed"` opens m and
    evaluates only the chosen experts: much cheaper, but it reveals which
    experts each token uses, i.e. information about the input. It is an
    insecure baseline, for cost comparisons only.

    Expert weights are stacked: w_gate, w_up (E, d, f) and w_down (E, f, d)
    in x @ W layout. `expert_chunk` evaluates experts in groups of that size
    (less memory); `expert_loader(lo, hi)`, if set, returns
    (w_gate, w_up, w_down) for experts lo:hi on demand (e.g. lazily read and
    secret-shared from a checkpoint), so the full expert set never has to be
    resident.
    """

    def __init__(
        self,
        dim,
        n_experts,
        top_k,
        ffn_dim,
        n_shared=0,
        shared_ffn_dim=None,
        routed_scale=1.0,
        norm_topk=True,
        routing="oblivious",
        topk_method="pairwise",
        expert_chunk=None,
        expert_loader=None,
    ):
        super().__init__()
        if routing not in ("oblivious", "revealed"):
            raise ValueError("routing must be 'oblivious' or 'revealed'")
        self.dim, self.n_experts, self.top_k, self.ffn_dim = (
            dim,
            n_experts,
            top_k,
            ffn_dim,
        )
        self.routed_scale, self.norm_topk = float(routed_scale), norm_topk
        self.routing, self.topk_method = routing, topk_method
        self.expert_chunk, self.expert_loader = expert_chunk, expert_loader
        self.gate = Linear(dim, n_experts, bias=False)
        self.register_parameter(
            "e_score_correction_bias",
            jnp.zeros((n_experts,), dtype=jnp.float32),
        )
        if expert_loader is None:
            scale = 1.0 / math.sqrt(dim)
            for name, shape in (
                ("w_gate", (n_experts, dim, ffn_dim)),
                ("w_up", (n_experts, dim, ffn_dim)),
                ("w_down", (n_experts, ffn_dim, dim)),
            ):
                self.register_parameter(
                    name,
                    jax.random.uniform(
                        _next_init_key(), shape, jnp.float32, -scale, scale
                    ),
                )
        self.n_shared = n_shared
        if n_shared:
            sf = shared_ffn_dim or n_shared * ffn_dim
            self.shared_gate = Linear(dim, sf, bias=False)
            self.shared_up = Linear(dim, sf, bias=False)
            self.shared_down = Linear(sf, dim, bias=False)
        # Plaintext of the routing mask when routing='revealed' (for inspection)
        self.last_mask = None

    # -- routing ---------------------------------------------------------------
    def route(self, x2):
        """Routes tokens `(N, d)` to `(mask (N, E), gates (N, E))`."""
        logits = self.gate(x2)
        if _is_private(x2):
            s = logits.sigmoid()
            m = (s + self.e_score_correction_bias).topk_mask(
                self.top_k, dim=-1, method=self.topk_method
            )
            g = s * m
            if self.norm_topk:
                g = g * _reciprocal_upto(
                    g.sum(dim=-1, keepdim=True), float(self.top_k)
                )
        else:
            observe_activation_input("sigmoid", logits)
            s = jax.nn.sigmoid(logits)
            m = _plain_topk_mask(s + self.e_score_correction_bias, self.top_k)
            g = s * m
            if self.norm_topk:
                g = g / (jnp.sum(g, axis=-1, keepdims=True) + 1e-20)
        return m, g * self.routed_scale

    # -- experts ---------------------------------------------------------------
    def _weights(self, lo, hi):
        if self.expert_loader is not None:
            return self.expert_loader(lo, hi)
        return self.w_gate[lo:hi], self.w_up[lo:hi], self.w_down[lo:hi]

    @staticmethod
    def _silu(x):
        if _is_private(x):
            return x.silu()
        observe_activation_input("silu", x)
        return jax.nn.silu(x)

    def _activate(self, gate, up):
        """Gated FFN activation (SwiGLU by default; subclasses may override)."""
        return self._silu(gate) * up

    def _experts_dense(self, x2, g):
        """sum_e g_e Expert_e(x) over all experts (oblivious)."""
        n = x2.shape[0]
        chunk = self.expert_chunk or self.n_experts
        gT = _tp(g, 0, 1)  # (E, N)
        y = None
        for lo in range(0, self.n_experts, chunk):
            hi = min(lo + chunk, self.n_experts)
            wg, wu, wd = self._weights(lo, hi)
            hcur = self._activate(x2 @ wg, x2 @ wu)  # (e, N, f)
            hcur = hcur * _rs(gT[lo:hi], hi - lo, n, 1)  # gate before down-proj
            part = (
                (hcur @ wd).sum(dim=0)
                if _is_private(hcur)
                else jnp.sum(hcur @ wd, axis=0)
            )
            y = part if y is None else y + part
        return y

    def _experts_revealed(self, x2, m, g):
        """Insecure baseline: opens routing mask and runs chosen experts."""
        _warn_revealed()
        m_plain = np.asarray(m.reconstruct() if _is_private(m) else m) > 0.5
        self.last_mask = m_plain
        y = None
        for e in range(self.n_experts):
            tok = np.nonzero(m_plain[:, e])[0]
            if tok.size == 0:
                continue
            wg, wu, wd = self._weights(e, e + 1)
            xe = x2[tok]
            he = self._activate(xe @ wg[0], xe @ wu[0])
            ye = (he @ wd[0]) * _rs(g[tok, e], tok.size, 1)
            contrib = _scatter_rows(ye, tok, x2.shape[0])
            y = contrib if y is None else y + contrib
        return y if y is not None else x2 * 0.0

    def forward(self, x):
        """Applies mixture-of-experts layer to `x`."""
        shape = x.shape
        x2 = _rs(x, -1, shape[-1])
        m, g = self.route(x2)
        if self.routing == "revealed":
            y = self._experts_revealed(x2, m, g)
        else:
            y = self._experts_dense(x2, g)
        if self.n_shared:
            sh_gate, sh_up = coalesced_linear(
                x2, (self.shared_gate, self.shared_up)
            )
            y = y + self.shared_down(self._activate(sh_gate, sh_up))
        return _rs(y, *shape)


def _reciprocal_upto(x, upper):
    """Computes `1/x` for `x` in `(0, upper]`.

    LUT reciprocals are accurate only for `x >~ 1` (and `pywt` bior2.2 LUTs
    ring below `1`), so scale `x` by `s = (2^lut_max_bits - 1) / upper` and
    evaluate the `>= 1` table (`1/x ~= s / max(s x, 1)`). For `spline` and
    `fusefss`, widen `lut_max_bits` when `upper` exceeds `2^lut_max_bits`.
    """
    from prix.config import cfg

    rc = cfg.functions.reciprocal
    if rc.method in ("spline", "fusefss") and float(upper) > float(
        2 ** int(rc.lut_max_bits)
    ):
        need_bits = int(math.ceil(math.log2(float(upper) + 1.0)))
        with cfg.temp_override(
            {"functions.reciprocal.lut_max_bits": need_bits}
        ):
            return x.reciprocal()
    if rc.method in ("haar", "bior", "spline_lut"):
        s = (float(2 ** int(rc.lut_max_bits)) - 1.0) / float(upper)
        if s > 1:
            return (x * s).reciprocal(at_least_one=True) * s
    return x.reciprocal()


_REVEALED_WARNED = []


def _warn_revealed():
    if not _REVEALED_WARNED:
        _REVEALED_WARNED.append(True)
        import warnings

        warnings.warn(
            "MoE(routing='revealed') opens each token's expert choice, which "
            "leaks information about the input; use it only as an insecure "
            "cost baseline.",
            stacklevel=3,
        )


def _scatter_rows(rows, idx, n):
    """Places `rows` `(len(idx), d)` at `idx` of an `(n, d)` zero matrix."""
    if _is_private(rows):
        out = rows.clone()
        out.share = (
            jnp.zeros((n,) + rows.share.shape[1:], rows.share.dtype)
            .at[jnp.asarray(idx)]
            .set(rows.share)
        )
        return out
    return (
        jnp.zeros((n,) + rows.shape[1:], rows.dtype)
        .at[jnp.asarray(idx)]
        .set(rows)
    )

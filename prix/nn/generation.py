#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private KV caching and private speculative decoding for PriX.

Key capabilities:
1. `KVCache`: Stores secret-shared (`prix.Array`) or plaintext (`jax.Array`)
   keys and values across layers, supporting incremental single-token decode
   (`T_step = 1`), multi-token speculative verification (`T_step = gamma + 1`),
   and cache rollback (`truncate(length)`).
2. `MLAKVCache`: Compressed latent cache for DeepSeek-V3 / Kimi K2.5 Multi-head
   Latent Attention, storing only the low-rank latent `c_kv` and shared rotary
   key `k_rope`.
3. `CachedCausalAttention` & `CachedDecoderLM`: RoPE-aware causal decoder
   supporting MHA and Grouped-Query Attention (GQA) with rectangular causal
   masks for incremental steps.
4. `speculative_decode`: Drafts `gamma` tokens with a lightweight draft model
   and verifies all `gamma + 1` positions in a single parallel forward pass of
   the target model (same MPC round count as 1 token), yielding greedy-decoding
   equivalence with up to `(gamma + 1)x` fewer target-model forward passes.

Leakage of `speculative_decode` on secret-shared inputs (both computing parties
learn):
  * the generated tokens (the protocol output, also opened by
    `generate_cached`), and
  * per verification step, the number n_acc of accepted draft tokens, where for
    a batch n_acc = min over the batch (the number of target forward passes is
    a function of these).
Draft tokens are never opened: the draft argmax stays a secret one-hot vector,
its embedding is a one-hot x embedding-table product, the comparison with the
target's argmax and the prefix-AND are evaluated in MPC (log-depth Hillis-Steele
scan), and only n_acc and the accepted tokens plus the target's bonus token are
opened. Rejected draft tokens, the per-position match pattern and per-sample
acceptance lengths stay secret.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.nn.activations import observe_activation_input
from prix.nn.base import Module
from prix.nn.base import ModuleList
from prix.nn.linear import Linear
from prix.nn.linear import coalesced_linear
from prix.nn.norm import RMSNorm


def _is_private(x):
    return isinstance(x, prix.Array)


def _cat(xs, axis):
    if any(_is_private(t) for t in xs):
        ref = next(t for t in xs if _is_private(t))
        wrapped = [
            t
            if _is_private(t)
            else prix.Array(
                jnp.asarray(t, dtype=jnp.float32), src=0, device=ref.device
            )
            for t in xs
        ]
        return prix.cat(wrapped, dim=axis)
    return jnp.concatenate(xs, axis=axis)


def _swap(x, a, b):
    return x.transpose(a, b) if _is_private(x) else jnp.swapaxes(x, a, b)


def _reshape(x, *s):
    return x.reshape(*s) if _is_private(x) else jnp.reshape(x, s)


def _repeat_kv(x, n_rep):
    """Expands KV heads `(B, T, H_kv, D_h)` -> `(B, T, H_kv * n_rep, D_h)`."""
    if n_rep == 1:
        return x
    b, t, kv, d = x.shape
    if _is_private(x):
        return (
            x[:, :, :, None, :]
            .expand(b, t, kv, n_rep, d)
            .reshape(b, t, kv * n_rep, d)
        )
    return jnp.repeat(x, n_rep, axis=2)


def _rope_tables(head_dim, max_len, theta=10000.0):
    inv = 1.0 / (
        theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    )
    ang = np.outer(np.arange(max_len, dtype=np.float64), inv)
    return jnp.asarray(np.cos(ang), jnp.float32), jnp.asarray(
        np.sin(ang), jnp.float32
    )


def _apply_rope_offset(x, cos, sin, start_pos=0):
    """Apply RoPE on `(B, T, H, D_h)` starting at `start_pos`."""
    _, t, _, d = x.shape
    c = cos[start_pos : start_pos + t, None, :]
    s = sin[start_pos : start_pos + t, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    if _is_private(x) and not (x.requires_grad and prix.is_grad_enabled()):
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode
        from prix.encoder import encode

        f = int(prix.cfg.encoder.precision_bits)
        if x.precision > f and x.precision + f > 52:
            x = x.trunc_pr(62, x.precision - f)
            x.precision = f
            x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        shift = x.precision if x.precision > f else f
        out_prec = f if (x.precision > f and f > 0) else x.precision
        if is_symbolic_mode() or isinstance(x.share, _MetaShare):
            out = prix.Array.from_shares(
                _MetaShare(x.shape, np.int64),
                precision=out_prec,
                device=x.device,
            )
            return out.trunc_pr(62, shift) if shift > 0 else out
        c_enc = encode(c, precision=f, device=x.device)
        s_enc = encode(s, precision=f, device=x.device)
        r1 = x1.share * c_enc - x2.share * s_enc
        r2 = x2.share * c_enc + x1.share * s_enc
        out = prix.Array.from_shares(
            jnp.concatenate([r1, r2], axis=-1),
            precision=out_prec,
            device=x.device,
        )
        return out.trunc_pr(62, shift) if shift > 0 else out
    return _cat([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


class KVCache:
    """Per-layer secret-shared or plaintext Key-Value cache.

    Stores tensors of shape `(B, T_cached, H_kv, D_h)`.
    """

    def __init__(self, n_layers: int):
        self.n_layers = int(n_layers)
        self.k_cache = [None] * self.n_layers
        self.v_cache = [None] * self.n_layers

    def seq_len(self, layer_idx: int = 0) -> int:
        """Return cached sequence length for `layer_idx`."""
        k = self.k_cache[layer_idx]
        return 0 if k is None else int(k.shape[1])

    def update(self, layer_idx: int, k_new, v_new):
        """Append `k_new, v_new` of shape `(B, T_step, H_kv, D_h)` along axis 1.

        Returns the full `(k_all, v_all)` up to the new sequence length.
        """
        if self.k_cache[layer_idx] is None:
            self.k_cache[layer_idx] = k_new
            self.v_cache[layer_idx] = v_new
        else:
            self.k_cache[layer_idx] = _cat(
                [self.k_cache[layer_idx], k_new], axis=1
            )
            self.v_cache[layer_idx] = _cat(
                [self.v_cache[layer_idx], v_new], axis=1
            )
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def truncate(self, max_len: int):
        """Rolls back all layers in the cache to at most `max_len` tokens."""
        max_len = int(max_len)
        for i in range(self.n_layers):
            if self.k_cache[i] is not None:
                if max_len <= 0:
                    self.k_cache[i] = None
                    self.v_cache[i] = None
                elif self.k_cache[i].shape[1] > max_len:
                    self.k_cache[i] = self.k_cache[i][:, :max_len]
                    self.v_cache[i] = self.v_cache[i][:, :max_len]
        return self

    def clear(self):
        """Clear all cached keys and values."""
        return self.truncate(0)


class MLAKVCache:
    """Compressed latent KV cache for Multi-head Latent Attention.

    Stores only the compressed latent `c_kv` `(B, T, kv_lora_rank)` and rotary
    key `k_rope` `(B, 1, T, d_rope)`.
    """

    def __init__(self, n_layers: int):
        self.n_layers = int(n_layers)
        self.c_cache = [None] * self.n_layers
        self.kr_cache = [None] * self.n_layers

    def seq_len(self, layer_idx: int = 0) -> int:
        """Return cached sequence length for `layer_idx`."""
        c = self.c_cache[layer_idx]
        return 0 if c is None else int(c.shape[1])

    def update(self, layer_idx: int, c_new, kr_new):
        """Append `c_new` and `kr_new` to `layer_idx` and return full cache."""
        if self.c_cache[layer_idx] is None:
            self.c_cache[layer_idx] = c_new
            self.kr_cache[layer_idx] = kr_new
        else:
            self.c_cache[layer_idx] = _cat(
                [self.c_cache[layer_idx], c_new], axis=1
            )
            self.kr_cache[layer_idx] = _cat(
                [self.kr_cache[layer_idx], kr_new], axis=2
            )
        return self.c_cache[layer_idx], self.kr_cache[layer_idx]

    def truncate(self, max_len: int):
        """Roll back all layers in the cache to at most `max_len` tokens."""
        max_len = int(max_len)
        for i in range(self.n_layers):
            if self.c_cache[i] is not None:
                if max_len <= 0:
                    self.c_cache[i] = None
                    self.kr_cache[i] = None
                elif self.c_cache[i].shape[1] > max_len:
                    self.c_cache[i] = self.c_cache[i][:, :max_len]
                    self.kr_cache[i] = self.kr_cache[i][:, :, :max_len]
        return self


class CachedCausalAttention(Module):
    """Causal self-attention with RoPE, GQA, and `KVCache` support."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int = None,
        head_dim: int = None,
        rope_theta: float = 10000.0,
        max_len: int = 2048,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_heads if n_kv_heads is None else n_kv_heads)
        self.head_dim = int(dim // n_heads if head_dim is None else head_dim)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.layer_idx = int(layer_idx)
        self.wq = Linear(self.dim, self.n_heads * self.head_dim, bias=False)
        self.wk = Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = Linear(self.n_heads * self.head_dim, self.dim, bias=False)
        cos, sin = _rope_tables(self.head_dim, max_len, rope_theta)
        object.__setattr__(self, "_cos", cos)
        object.__setattr__(self, "_sin", sin)

    def forward(self, x, kv_cache: KVCache = None, start_pos: int = None):
        """Apply causal self-attention with RoPE and optional `KVCache`."""
        b, t_step, _ = x.shape
        if start_pos is None:
            start_pos = (
                kv_cache.seq_len(self.layer_idx) if kv_cache is not None else 0
            )

        q_raw, k_raw, v_raw = coalesced_linear(x, (self.wq, self.wk, self.wv))
        q = _reshape(q_raw, b, t_step, self.n_heads, self.head_dim)
        k = _reshape(k_raw, b, t_step, self.n_kv_heads, self.head_dim)
        v = _reshape(v_raw, b, t_step, self.n_kv_heads, self.head_dim)

        q = _apply_rope_offset(q, self._cos, self._sin, start_pos=start_pos)
        k = _apply_rope_offset(k, self._cos, self._sin, start_pos=start_pos)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        t_total = k.shape[1]
        k_exp = _repeat_kv(k, self.n_rep)
        v_exp = _repeat_kv(v, self.n_rep)

        q = _swap(q, 1, 2)  # (B, H, T_step, D_h)
        k_exp = _swap(k_exp, 1, 2)  # (B, H, T_total, D_h)
        v_exp = _swap(v_exp, 1, 2)  # (B, H, T_total, D_h)

        scale = 1.0 / math.sqrt(self.head_dim)
        kt = _swap(k_exp, 2, 3)
        scores = (
            q.matmul(kt, scale=scale) if _is_private(q) else (q @ kt) * scale
        )  # (B, H, T_step, T_total)

        if t_step == 1 and t_total == start_pos + 1:
            # Single-token decode step attends to all cached prefix positions
            # (no masked positions).
            p = (
                scores.softmax(dim=-1)
                if _is_private(scores)
                else jax.nn.softmax(scores, axis=-1)
            )
        else:
            keep = jnp.tril(
                jnp.ones((t_step, t_total), dtype=bool), k=int(start_pos)
            )
            if _is_private(scores):
                p = scores.softmax(dim=-1, mask=keep)
            else:
                p = jax.nn.softmax(jnp.where(keep, scores, -jnp.inf), axis=-1)

        out = _reshape(
            _swap(p @ v_exp, 1, 2), b, t_step, self.n_heads * self.head_dim
        )
        return self.wo(out)


class CachedDecoderBlock(Module):
    """Transformer decoder layer with RMSNorm, attention, and SwiGLU MLP."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_dim: int,
        n_kv_heads: int = None,
        layer_idx: int = 0,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(dim, norm_eps)
        self.attn = CachedCausalAttention(
            dim, n_heads, n_kv_heads=n_kv_heads, layer_idx=layer_idx
        )
        self.ffn_norm = RMSNorm(dim, norm_eps)
        self.gate_proj = Linear(dim, ffn_dim, bias=False)
        self.up_proj = Linear(dim, ffn_dim, bias=False)
        self.down_proj = Linear(ffn_dim, dim, bias=False)

    def _mlp(self, x):
        g_raw, u_raw = coalesced_linear(x, (self.gate_proj, self.up_proj))
        if _is_private(g_raw):
            g = g_raw.silu()
        else:
            observe_activation_input("silu", g_raw)
            g = jax.nn.silu(g_raw)
        return self.down_proj(g * u_raw)

    def forward(self, x, kv_cache: KVCache = None, start_pos: int = None):
        """Apply pre-norm attention and SwiGLU MLP residual block."""
        x = x + self.attn(
            self.attn_norm(x), kv_cache=kv_cache, start_pos=start_pos
        )
        x = x + self._mlp(self.ffn_norm(x))
        return x


class CachedDecoderLM(Module):
    """Multi-layer autoregressive Transformer decoder.

    Supports private KV-cached generation and speculative decoding
    verification.
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        n_layers: int,
        n_heads: int,
        ffn_dim: int = None,
        n_kv_heads: int = None,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.ffn_dim = int(ffn_dim if ffn_dim is not None else 2 * dim)
        self.layers = ModuleList(
            [
                CachedDecoderBlock(
                    self.dim,
                    self.n_heads,
                    self.ffn_dim,
                    n_kv_heads=n_kv_heads,
                    layer_idx=i,
                )
                for i in range(self.n_layers)
            ]
        )
        self.norm = RMSNorm(self.dim)
        self.lm_head = Linear(self.dim, self.vocab_size, bias=False)

    def init_cache(self) -> KVCache:
        """Initialize an empty `KVCache` for this model."""
        return KVCache(self.n_layers)

    def forward(
        self,
        x_emb,
        kv_cache: KVCache = None,
        start_pos: int = None,
        last_only: bool = False,
    ):
        """Run transformer decoder layers and project to vocabulary logits."""
        if start_pos is None and kv_cache is not None:
            start_pos = kv_cache.seq_len(0)
        h = x_emb
        for layer in self.layers:
            h = layer(h, kv_cache=kv_cache, start_pos=start_pos)
        if last_only and h.shape[1] > 1:
            h = h[:, -1:, :]
        return self.lm_head(self.norm(h))


def _greedy_token(logits_step):
    """Return greedy next token index `(B,)` from logits `(B, V)`."""
    if _is_private(logits_step):
        idx_enc = logits_step.argmax(dim=-1, one_hot=False)
        return (
            np.rint(np.asarray(idx_enc.reconstruct()))
            .reshape(logits_step.shape[0])
            .astype(np.int64)
        )
    return np.argmax(np.asarray(logits_step), axis=-1).astype(np.int64)


def generate_cached(
    model: CachedDecoderLM,
    prompt_emb,
    new_tokens: int,
    embed_fn,
    pipeline=None,
    last_only: bool = False,
):
    """Autoregressive token-by-token generation using `KVCache`.

    `embed_fn(token_ids_2d)` maps `(B, T_step)` token IDs to `(B, T_step, D)`
    embeddings (secret-shared if `prompt_emb` is a `prix.Array`). Every
    generated token is opened. Pass `pipeline=MicroBatchPipeline(M)` (or enter
    one as a context manager) to overlap communication and compute across `B`.
    """
    import contextlib

    ctx = pipeline if pipeline is not None else contextlib.nullcontext()
    with ctx:
        cache = model.init_cache()
        if int(new_tokens) <= 0:
            return np.empty((prompt_emb.shape[0], 0), dtype=np.int64), cache
        logits = model(prompt_emb, kv_cache=cache, last_only=last_only)
        next_tok = _greedy_token(logits[:, -1, :])
        generated = [next_tok]

        for _ in range(int(new_tokens) - 1):
            step_emb = embed_fn(next_tok[:, None])
            logits_step = model(step_emb, kv_cache=cache)
            next_tok = _greedy_token(logits_step[:, -1, :])
            generated.append(next_tok)

    return np.stack(generated, axis=1), cache


def oblivious_prefix_and(bits):
    """Inclusive prefix-AND along axis 1 of a secret `(B, K)` 0/1 `prix.Array`.

    Computed with precision 0 using a Hillis-Steele scan: `ceil(log2 K)`
    multiplication rounds instead of `K - 1`.
    """
    k = int(bits.shape[1])
    p = bits
    shift = 1
    while shift < k:
        tail = p[:, shift:] * p[:, : k - shift]  # p[j] <- p[j] AND p[j - shift]
        p = prix.cat([p[:, :shift], tail], dim=1)
        shift *= 2
    return p


def _onehot_to_index(onehot):
    """Return secret index of a secret one-hot `(..., V)` vector."""
    v = int(onehot.shape[-1])
    return (onehot * jnp.arange(v, dtype=jnp.int64)).sum(dim=-1)


def _embedding_table(embed_fn, vocab_size, embedding):
    """Return `(V, D)` embedding table from `embedding` or `embed_fn`."""
    if embedding is None:
        embedding = embed_fn(np.arange(vocab_size, dtype=np.int64)[None, :])
    shape = tuple(embedding.shape)
    return (
        _reshape(embedding, shape[-2], shape[-1])
        if len(shape) == 3
        else embedding
    )


def speculative_decode(
    target_model: CachedDecoderLM,
    draft_model: CachedDecoderLM,
    prompt_emb,
    new_tokens: int,
    embed_fn,
    gamma: int = 4,
    embedding=None,
):
    r"""Run private speculative decoding with a draft and target model.

      1. Prefills `target_cache` and `draft_cache` on `prompt_emb` (getting
         the first token $t_0$).
      2. In each outer iteration, `draft_model` autoregressively proposes
         $\gamma$ tokens $\hat{t}_1, \dots, \hat{t}_\gamma$. On secret inputs
         these stay secret one-hot vectors whose embeddings are computed as
         one-hot $\times$ embedding table.
      3. `target_model` verifies the chunk
         $[t_{\text{last}}, \hat{t}_1, \dots, \hat{t}_\gamma]$ in ONE parallel
         forward pass (taking the same MPC communication rounds as 1 token).
      4. The draft tokens are compared with the target's argmax in MPC; a
         log-depth prefix-AND (and an AND over the batch) gives the number of
         accepted tokens $n_{\text{acc}}$, which is opened together with the
         accepted tokens and the target's bonus token at position
         $n_{\text{acc}}$. Both caches are then rolled back to the accepted
         length.

    `embed_fn(ids)` maps public `(B, T)` token ids to embeddings (used for the
    prompt's successor and bonus tokens, which are public outputs).
    `embedding` is the `(V, D)` table used for secret draft tokens; if omitted
    it is `embed_fn(arange(V))`, so `embed_fn` must be a row lookup of a fixed
    table.

    See the module docstring for the exact leakage. Returns
    `(generated_tokens, stats_dict)` with `generated_tokens` of shape
    `(B, new_tokens)`, equal to greedy decoding of `target_model` (up to
    fixed-point noise on secret inputs).
    """
    gamma = max(1, int(gamma))
    new_tokens = int(new_tokens)
    if new_tokens <= 0:
        return np.empty((prompt_emb.shape[0], 0), dtype=np.int64), {
            "new_tokens": 0,
            "target_forward_passes": 0,
            "draft_proposed": 0,
            "draft_accepted": 0,
            "acceptance_rate": 0.0,
            "round_reduction_factor": 1.0,
        }
    target_cache = target_model.init_cache()
    draft_cache = draft_model.init_cache()

    # Step 1: Prefill target and draft caches on prompt_emb
    t_logits = target_model(prompt_emb, kv_cache=target_cache)
    if new_tokens > 1:
        _ = draft_model(prompt_emb, kv_cache=draft_cache)

    cur_tok = _greedy_token(t_logits[:, -1, :])
    generated = [cur_tok]
    target_forward_passes = 1
    total_accepted_draft = 0
    total_proposed_draft = 0
    private = _is_private(t_logits)
    table = None

    while len(generated) < new_tokens:
        rem = new_tokens - len(generated)
        cur_gamma = min(gamma, rem)
        base_len = target_cache.seq_len(0)
        cur_emb = embed_fn(cur_tok[:, None])

        # Step 2: Draft `cur_gamma` tokens using draft_model
        # Secret (B, V) one-hot vectors (private) / public ids (plain)
        draft_onehots = []
        draft_embs = []  # embeddings of draft tokens 1..cur_gamma
        d_emb = cur_emb
        for _ in range(cur_gamma):
            d_logits = draft_model(d_emb, kv_cache=draft_cache)
            last = d_logits[:, -1, :]
            if private:
                oh = last.argmax(dim=-1, one_hot=True)  # (B, V), never opened
                if table is None:
                    table = _embedding_table(
                        embed_fn, int(last.shape[-1]), embedding
                    )
                d_emb = oh.unsqueeze(1) @ table  # (B, 1, D)
                draft_onehots.append(oh)
            else:
                tok = _greedy_token(last)
                d_emb = embed_fn(tok[:, None])
                draft_onehots.append(tok)
            draft_embs.append(d_emb)
        total_proposed_draft += cur_gamma

        # Step 3: Verify `[cur_tok, draft_1, ..., draft_k]` in one target pass
        verify_emb = _cat(
            [cur_emb] + draft_embs, axis=1
        )  # (B, cur_gamma + 1, D)
        v_logits = target_model(
            verify_emb, kv_cache=target_cache
        )  # (B, cur_gamma + 1, V)
        target_forward_passes += 1

        # Tokens emitted this step: n_acc accepted + 1 bonus, capped by `rem`.
        if private:
            target_preds_enc = v_logits.argmax(
                dim=-1, one_hot=False
            )  # (B, cur_gamma + 1), secret
            draft_ids_enc = prix.stack(
                [_onehot_to_index(oh) for oh in draft_onehots], dim=1
            )
            matches_enc = (
                target_preds_enc[:, :cur_gamma] == draft_ids_enc
            )  # (B, cur_gamma), secret bits
            if matches_enc.shape[0] > 1:
                matches_enc = matches_enc.prod(
                    dim=0, keepdim=True
                )  # AND over the batch (log depth)
            prefix_valid_enc = oblivious_prefix_and(matches_enc)
            n_acc = int(
                np.rint(
                    np.asarray(prefix_valid_enc.sum(dim=1).reconstruct())
                ).reshape(-1)[0]
            )
            n_emit = min(n_acc + 1, rem)
            emitted = (
                np.rint(np.asarray(target_preds_enc[:, :n_emit].reconstruct()))
                .reshape(verify_emb.shape[0], n_emit)
                .astype(np.int64)
            )
        else:
            target_preds = np.argmax(np.asarray(v_logits), axis=-1).astype(
                np.int64
            )  # (B, cur_gamma + 1)
            draft_ids = np.stack(draft_onehots, axis=1)
            matches = (target_preds[:, :cur_gamma] == draft_ids).astype(
                np.int64
            )
            n_acc = int(np.min(np.sum(np.cumprod(matches, axis=1), axis=1)))
            n_emit = min(n_acc + 1, rem)
            emitted = target_preds[:, :n_emit]

        total_accepted_draft += n_acc
        # Accepted draft tokens equal the target's predictions there.
        generated.extend(emitted[:, j] for j in range(n_emit))
        if len(generated) >= new_tokens:
            break
        cur_tok = emitted[:, n_acc]  # bonus token (n_emit == n_acc + 1 here)

        # Roll back caches.
        # Target holds [prefix, cur_tok, d_1..d_cur_gamma]; keep to d_n_acc.
        # Draft holds [prefix, cur_tok, d_1..d_{cur_gamma-1}] and needs the
        # same accepted_cache_len.
        accepted_cache_len = base_len + n_acc + 1
        target_cache.truncate(accepted_cache_len)
        if n_acc == cur_gamma:
            # Draft never consumed its own last proposal d_cur_gamma: feed now.
            draft_cache.truncate(accepted_cache_len - 1)
            _ = draft_model(draft_embs[-1], kv_cache=draft_cache)
        else:
            draft_cache.truncate(accepted_cache_len)

    tokens_out = np.stack(generated[:new_tokens], axis=1)
    stats = {
        "new_tokens": new_tokens,
        "target_forward_passes": target_forward_passes,
        "draft_proposed": total_proposed_draft,
        "draft_accepted": total_accepted_draft,
        "acceptance_rate": float(
            total_accepted_draft / max(1, total_proposed_draft)
        ),
        "round_reduction_factor": float(
            new_tokens / max(1, target_forward_passes)
        ),
    }
    return tokens_out, stats


__all__ = [
    "KVCache",
    "MLAKVCache",
    "CachedCausalAttention",
    "CachedDecoderBlock",
    "CachedDecoderLM",
    "generate_cached",
    "oblivious_prefix_and",
    "speculative_decode",
]

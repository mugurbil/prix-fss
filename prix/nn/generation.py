#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Autoregressive Encrypted KV Caching (`KVCache`, `MLAKVCache`, `CachedCausalAttention`,
`CachedDecoderLM`) and Private Speculative Decoding (`speculative_decode`) for PriX.

Key capabilities:
1. `KVCache`: Stores secret-shared (`prix.Array`) or plaintext (`jax.Array`) keys and values
   across layers, supporting incremental single-token decode (`T_step = 1`), multi-token
   speculative verification (`T_step = gamma + 1`), and cache rollback (`truncate(length)`).
2. `MLAKVCache`: Compressed latent cache for DeepSeek-V3 / Kimi K2.5 Multi-head Latent
   Attention, storing only the low-rank latent `c_kv` and shared rotary key `k_rope`.
3. `CachedCausalAttention` & `CachedDecoderLM`: RoPE-aware causal decoder supporting MHA
   and Grouped-Query Attention (GQA) with rectangular causal masks for incremental steps.
4. `speculative_decode`: Drafts `gamma` tokens with a lightweight draft model and verifies
   all `gamma + 1` positions in a single parallel forward pass of the target model (same
   MPC round count as 1 token), yielding exact greedy-decoding equivalence with up to
   `(gamma + 1)x` fewer target-model communication rounds.
"""

import math
import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.nn.flash_attention import coalesced_linear
from prix.nn.module import Linear, Module, ModuleList, RMSNorm


def _is_private(x):
    return isinstance(x, prix.Array)


def _cat(xs, axis):
    if any(_is_private(t) for t in xs):
        return prix.cat(xs, dim=axis)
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
        return x[:, :, :, None, :].expand(b, t, kv, n_rep, d).reshape(b, t, kv * n_rep, d)
    return jnp.repeat(x, n_rep, axis=2)


def _rope_tables(head_dim, max_len, theta=10000.0):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    ang = np.outer(np.arange(max_len, dtype=np.float64), inv)
    return jnp.asarray(np.cos(ang), jnp.float32), jnp.asarray(np.sin(ang), jnp.float32)


def _apply_rope_offset(x, cos, sin, start_pos=0):
    """Applies RoPE on `(B, T, H, D_h)` starting at sequence position `start_pos`."""
    b, t, h, d = x.shape
    c = cos[start_pos : start_pos + t, None, :]
    s = sin[start_pos : start_pos + t, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return _cat([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


class KVCache:
    """
    Per-layer secret-shared or plaintext Key-Value cache storing tensors of shape
    `(B, T_cached, H_kv, D_h)`.
    """

    def __init__(self, n_layers: int):
        self.n_layers = int(n_layers)
        self.k_cache = [None] * self.n_layers
        self.v_cache = [None] * self.n_layers

    def seq_len(self, layer_idx: int = 0) -> int:
        k = self.k_cache[layer_idx]
        return 0 if k is None else int(k.shape[1])

    def update(self, layer_idx: int, k_new, v_new):
        """
        Appends `k_new, v_new` of shape `(B, T_step, H_kv, D_h)` along `axis=1` and returns
        the full `(k_all, v_all)` up to the new sequence length.
        """
        if self.k_cache[layer_idx] is None:
            self.k_cache[layer_idx] = k_new
            self.v_cache[layer_idx] = v_new
        else:
            self.k_cache[layer_idx] = _cat([self.k_cache[layer_idx], k_new], axis=1)
            self.v_cache[layer_idx] = _cat([self.v_cache[layer_idx], v_new], axis=1)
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
        return self.truncate(0)


class MLAKVCache:
    """
    Compressed latent KV cache for Multi-head Latent Attention (`MLAttention`), storing only
    the compressed latent `c_kv` `(B, T, kv_lora_rank)` and rotary key `k_rope` `(B, 1, T, d_rope)`.
    """

    def __init__(self, n_layers: int):
        self.n_layers = int(n_layers)
        self.c_cache = [None] * self.n_layers
        self.kr_cache = [None] * self.n_layers

    def seq_len(self, layer_idx: int = 0) -> int:
        c = self.c_cache[layer_idx]
        return 0 if c is None else int(c.shape[1])

    def update(self, layer_idx: int, c_new, kr_new):
        if self.c_cache[layer_idx] is None:
            self.c_cache[layer_idx] = c_new
            self.kr_cache[layer_idx] = kr_new
        else:
            self.c_cache[layer_idx] = _cat([self.c_cache[layer_idx], c_new], axis=1)
            self.kr_cache[layer_idx] = _cat([self.kr_cache[layer_idx], kr_new], axis=2)
        return self.c_cache[layer_idx], self.kr_cache[layer_idx]

    def truncate(self, max_len: int):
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
    """
    Causal self-attention with RoPE, Grouped-Query Attention (`n_kv_heads`), and `KVCache` support.
    """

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
        b, t_step, _ = x.shape
        if start_pos is None:
            start_pos = kv_cache.seq_len(self.layer_idx) if kv_cache is not None else 0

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

        q = _swap(q, 1, 2)       # (B, H, T_step, D_h)
        k_exp = _swap(k_exp, 1, 2)  # (B, H, T_total, D_h)
        v_exp = _swap(v_exp, 1, 2)  # (B, H, T_total, D_h)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ _swap(k_exp, 2, 3)) * scale  # (B, H, T_step, T_total)

        if t_step == 1 and t_total == start_pos + 1:
            # Single-token decode step attends to all cached prefix positions (no masked positions)
            p = scores.softmax(dim=-1) if _is_private(scores) else jax.nn.softmax(scores, axis=-1)
        else:
            keep = jnp.tril(jnp.ones((t_step, t_total), dtype=bool), k=int(start_pos))
            if _is_private(scores):
                p = scores.softmax(dim=-1, mask=keep)
            else:
                p = jax.nn.softmax(jnp.where(keep, scores, -jnp.inf), axis=-1)

        out = _reshape(_swap(p @ v_exp, 1, 2), b, t_step, self.n_heads * self.head_dim)
        return self.wo(out)


class CachedDecoderBlock(Module):
    """Transformer decoder layer with RMSNorm, `CachedCausalAttention`, and SwiGLU MLP."""

    def __init__(self, dim: int, n_heads: int, ffn_dim: int, n_kv_heads: int = None, layer_idx: int = 0, norm_eps: float = 1e-6):
        super().__init__()
        self.attn_norm = RMSNorm(dim, norm_eps)
        self.attn = CachedCausalAttention(dim, n_heads, n_kv_heads=n_kv_heads, layer_idx=layer_idx)
        self.ffn_norm = RMSNorm(dim, norm_eps)
        self.gate_proj = Linear(dim, ffn_dim, bias=False)
        self.up_proj = Linear(dim, ffn_dim, bias=False)
        self.down_proj = Linear(ffn_dim, dim, bias=False)

    def _mlp(self, x):
        g_raw, u_raw = coalesced_linear(x, (self.gate_proj, self.up_proj))
        g = g_raw.silu() if _is_private(g_raw) else jax.nn.silu(g_raw)
        return self.down_proj(g * u_raw)

    def forward(self, x, kv_cache: KVCache = None, start_pos: int = None):
        x = x + self.attn(self.attn_norm(x), kv_cache=kv_cache, start_pos=start_pos)
        x = x + self._mlp(self.ffn_norm(x))
        return x


class CachedDecoderLM(Module):
    """
    Multi-layer autoregressive Transformer decoder supporting encrypted KV-cached generation
    and speculative decoding verification.
    """

    def __init__(self, vocab_size: int, dim: int, n_layers: int, n_heads: int, ffn_dim: int = None, n_kv_heads: int = None):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.ffn_dim = int(ffn_dim if ffn_dim is not None else 2 * dim)
        self.layers = ModuleList(
            [
                CachedDecoderBlock(self.dim, self.n_heads, self.ffn_dim, n_kv_heads=n_kv_heads, layer_idx=i)
                for i in range(self.n_layers)
            ]
        )
        self.norm = RMSNorm(self.dim)
        self.lm_head = Linear(self.dim, self.vocab_size, bias=False)

    def init_cache(self) -> KVCache:
        return KVCache(self.n_layers)

    def forward(self, x_emb, kv_cache: KVCache = None, start_pos: int = None):
        if start_pos is None and kv_cache is not None:
            start_pos = kv_cache.seq_len(0)
        h = x_emb
        for layer in self.layers:
            h = layer(h, kv_cache=kv_cache, start_pos=start_pos)
        return self.lm_head(self.norm(h))


def _greedy_token(logits_step):
    """Returns greedy next token index `(B,)` from last-step logits `(B, V)` without revealing logits."""
    if _is_private(logits_step):
        idx_enc = logits_step.argmax(dim=-1, one_hot=False)
        return np.rint(np.asarray(idx_enc.get_plain_text())).reshape(logits_step.shape[0]).astype(np.int64)
    return np.argmax(np.asarray(logits_step), axis=-1).astype(np.int64)


def generate_cached(model: CachedDecoderLM, prompt_emb, new_tokens: int, embed_fn):
    """
    Autoregressive token-by-token generation using `KVCache`.
    `embed_fn(token_ids_2d)` maps `(B, T_step)` token IDs to `(B, T_step, D)` embeddings
    (secret-shared if `prompt_emb` is a `prix.Array`).
    """
    cache = model.init_cache()
    logits = model(prompt_emb, kv_cache=cache)
    next_tok = _greedy_token(logits[:, -1, :])
    generated = [next_tok]

    for _ in range(int(new_tokens) - 1):
        step_emb = embed_fn(next_tok[:, None])
        logits_step = model(step_emb, kv_cache=cache)
        next_tok = _greedy_token(logits_step[:, -1, :])
        generated.append(next_tok)

    return np.stack(generated, axis=1), cache


def speculative_decode(
    target_model: CachedDecoderLM,
    draft_model: CachedDecoderLM,
    prompt_emb,
    new_tokens: int,
    embed_fn,
    gamma: int = 4,
):
    r"""
    Private Speculative Decoding:
      1. Prefills `target_cache` and `draft_cache` on `prompt_emb` (getting the first token $t_0$).
      2. In each outer iteration, `draft_model` autoregressively proposes $\gamma$ tokens
         $\hat{t}_1, \dots, \hat{t}_\gamma$.
      3. `target_model` verifies the chunk $[t_{\text{last}}, \hat{t}_1, \dots, \hat{t}_\gamma]$
         in ONE parallel forward pass (taking the same MPC communication rounds as 1 token!).
      4. Prefix-all-ones comparison accepts the longest matching prefix of length $n_{\text{acc}} \in [0, \gamma]$
         plus 1 bonus token from the target model's $(n_{\text{acc}})$-th logit, then truncates
         `target_cache` and `draft_cache` to the accepted length.

    Returns `(generated_tokens, stats_dict)` where `generated_tokens` has shape `(B, new_tokens)`
    and is guaranteed bit-for-bit identical to greedy decoding of `target_model` (for `B=1`).
    """
    gamma = max(1, int(gamma))
    new_tokens = int(new_tokens)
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

    while len(generated) < new_tokens:
        rem = new_tokens - len(generated)
        cur_gamma = min(gamma, rem)
        base_len = target_cache.seq_len(0)

        # Step 2: Draft `cur_gamma` tokens using draft_model
        draft_toks = []
        d_in = cur_tok
        for _ in range(cur_gamma):
            d_emb = embed_fn(d_in[:, None])
            d_logits = draft_model(d_emb, kv_cache=draft_cache)
            d_in = _greedy_token(d_logits[:, -1, :])
            draft_toks.append(d_in)
        total_proposed_draft += cur_gamma

        # Step 3: Verify `[cur_tok, draft_1, ..., draft_k]` in a SINGLE target_model forward pass
        verify_ids = np.stack([cur_tok] + draft_toks, axis=1)  # (B, cur_gamma + 1)
        verify_emb = embed_fn(verify_ids)
        v_logits = target_model(verify_emb, kv_cache=target_cache)  # (B, cur_gamma + 1, V)
        target_forward_passes += 1

        if _is_private(v_logits):
            target_preds_enc = v_logits.argmax(dim=-1, one_hot=False)  # (B, cur_gamma + 1), secret-shared
            draft_ids_enc = prix.cryptensor(
                verify_ids[:, 1:].astype(np.float32), precision=target_preds_enc.precision
            )
            matches_enc = target_preds_enc[:, :cur_gamma] == draft_ids_enc  # (B, cur_gamma) in {0, 1}
            # Prefix-AND in MPC so rejected token matches after the first mismatch are never revealed
            prefix_cols = [matches_enc[:, :1]]
            for j in range(1, cur_gamma):
                prefix_cols.append(prefix_cols[-1] * matches_enc[:, j : j + 1])
            prefix_valid_enc = _cat(prefix_cols, axis=1)
            n_acc_arr = np.asarray(prefix_valid_enc.sum(dim=1).get_plain_text())
            n_acc = int(np.min(np.rint(n_acc_arr)))
            bonus_tok = (
                np.rint(np.asarray(target_preds_enc[:, n_acc].get_plain_text()))
                .reshape(verify_ids.shape[0])
                .astype(np.int64)
            )
        else:
            v_plain = np.asarray(v_logits)
            target_preds = np.argmax(v_plain, axis=-1).astype(np.int64)  # (B, cur_gamma + 1)
            matches = (target_preds[:, :cur_gamma] == verify_ids[:, 1:]).astype(np.int64)
            prefix_valid = np.cumprod(matches, axis=1)
            n_acc = int(np.min(np.sum(prefix_valid, axis=1)))
            bonus_tok = target_preds[:, n_acc]

        total_accepted_draft += n_acc

        for j in range(n_acc):
            if len(generated) < new_tokens:
                generated.append(draft_toks[j])

        # Bonus token from target_model at position `n_acc`
        if len(generated) < new_tokens:
            generated.append(bonus_tok)
        cur_tok = bonus_tok

        # Roll back caches to match accepted tokens (`base_len + n_acc + 1`)
        accepted_cache_len = base_len + n_acc + 1
        target_cache.truncate(accepted_cache_len)
        draft_cache.truncate(accepted_cache_len - 1)
        if len(generated) < new_tokens and n_acc == cur_gamma:
            # Advance draft cache by the last accepted draft token so it matches `accepted_cache_len`
            _ = draft_model(embed_fn(draft_toks[-1][:, None]), kv_cache=draft_cache)
        elif len(generated) < new_tokens:
            # Ensure draft cache has seen `verify_ids[:, n_acc]`
            draft_cache.truncate(base_len + n_acc)
            if n_acc == 0:
                _ = draft_model(embed_fn(verify_ids[:, :1]), kv_cache=draft_cache)

    tokens_out = np.stack(generated[:new_tokens], axis=1)
    stats = {
        "new_tokens": new_tokens,
        "target_forward_passes": target_forward_passes,
        "draft_proposed": total_proposed_draft,
        "draft_accepted": total_accepted_draft,
        "acceptance_rate": float(total_accepted_draft / max(1, total_proposed_draft)),
        "round_reduction_factor": float(new_tokens / max(1, target_forward_passes)),
    }
    return tokens_out, stats


__all__ = [
    "KVCache",
    "MLAKVCache",
    "CachedCausalAttention",
    "CachedDecoderBlock",
    "CachedDecoderLM",
    "generate_cached",
    "speculative_decode",
]

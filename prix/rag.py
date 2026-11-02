#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Private Retrieval-Augmented Generation (`ObliviousRetriever`) for PriX.

Enables end-to-end encrypted top-$k$ vector similarity search and context assembly:
  1. Computes similarity scores $\llbracket s \rrbracket = \llbracket q \rrbracket D^T$ between
     a secret-shared query embedding $\llbracket q \rrbracket \in \mathbb{Z}_{2^{64}}^{B \times d}$
     and a document embedding table $D \in \mathbb{R}^{N_{\text{docs}} \times d}$ (0 communication
     rounds when the corpus $D$ is public; 1 Beaver round when $D$ is also secret-shared).
  2. Selects the top-$k$ documents obliviously via `scores.topk_mask(k, dim=-1)` without revealing
     which documents matched the user's private query.
  3. Aggregates or retrieves the corresponding document token embeddings $\llbracket E_{\text{ctx}} \rrbracket$
     and prepends them directly to the user's prompt embeddings for encrypted LLM inference.
"""

import jax.numpy as jnp

import prix
from prix.nn.module import Module


def _is_private(x):
    return isinstance(x, prix.Array)


class ObliviousRetriever(Module):
    r"""Oblivious top-$k$ vector database retriever for Private RAG.

    Args:
        doc_embeddings: `(N_docs, embed_dim)` document index vectors (public `jax.Array` or `prix.Array`).
        doc_context: `(N_docs, doc_seq_len, hidden_dim)` or `(N_docs, hidden_dim)` document payload embeddings.
        top_k: Number of documents to retrieve per query.
        topk_method: Method passed to `topk_mask` (`"pairwise"` by default).
    """

    def __init__(
        self,
        doc_embeddings,
        doc_context,
        top_k: int = 2,
        topk_method: str = "pairwise",
    ):
        super().__init__()
        self.top_k = int(top_k)
        self.topk_method = str(topk_method)
        if not _is_private(doc_embeddings):
            doc_embeddings = jnp.asarray(doc_embeddings, dtype=jnp.float32)
        if not _is_private(doc_context):
            doc_context = jnp.asarray(doc_context, dtype=jnp.float32)
        self.register_buffer("doc_embeddings", doc_embeddings)
        self.register_buffer("doc_context", doc_context)

    def retrieve_scores_and_mask(self, query_emb):
        """Computes similarity scores `(B, N_docs)` and the binary top-$k$ indicator mask `(B, N_docs)`."""
        d_emb = self.doc_embeddings
        d_t = d_emb.t() if hasattr(d_emb, "t") else jnp.swapaxes(d_emb, -1, -2)
        scores = (
            query_emb.matmul(d_t)
            if hasattr(query_emb, "matmul")
            else jnp.matmul(query_emb, d_t)
        )
        if _is_private(scores):
            mask = scores.topk_mask(self.top_k, dim=-1, method=self.topk_method)
        else:
            from prix.nn.module import _plain_topk_mask

            mask = _plain_topk_mask(scores, self.top_k)
        return scores, mask

    def forward(self, query_emb, prompt_emb=None):
        """Retrieves the weighted/masked top-$k$ document representations for `query_emb` `(B, d)`.
        If `prompt_emb` `(B, T_p, hidden_dim)` is provided, prepends the retrieved context
        to `prompt_emb` along the sequence axis `dim=1`.
        """
        scores, mask = self.retrieve_scores_and_mask(query_emb)
        weights = mask * (1.0 / float(self.top_k))
        ctx = self.doc_context

        if ctx.ndim == 2:
            # (B, N_docs) @ (N_docs, hidden_dim) -> (B, hidden_dim)
            retrieved = (
                weights.matmul(ctx)
                if hasattr(weights, "matmul")
                else jnp.matmul(weights, ctx)
            )
            if prompt_emb is not None:
                ret_3d = (
                    retrieved.unsqueeze(1)
                    if hasattr(retrieved, "unsqueeze")
                    else retrieved[:, None, :]
                )
                return (
                    prix.cat([ret_3d, prompt_emb], dim=1)
                    if (_is_private(ret_3d) or _is_private(prompt_emb))
                    else jnp.concatenate([ret_3d, prompt_emb], axis=1)
                )
            return retrieved

        # 3D doc_context: (N_docs, T_doc, hidden_dim) -> (B, T_doc, hidden_dim)
        n_docs, t_doc, h_dim = ctx.shape
        ctx_flat = ctx.reshape(n_docs, t_doc * h_dim)
        ret_flat = (
            weights.matmul(ctx_flat)
            if hasattr(weights, "matmul")
            else jnp.matmul(weights, ctx_flat)
        )
        retrieved = ret_flat.reshape(query_emb.shape[0], t_doc, h_dim)
        if prompt_emb is not None:
            return (
                prix.cat([retrieved, prompt_emb], dim=1)
                if (_is_private(retrieved) or _is_private(prompt_emb))
                else jnp.concatenate([retrieved, prompt_emb], axis=1)
            )
        return retrieved


__all__ = ["ObliviousRetriever"]

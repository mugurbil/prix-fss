#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Unit tests for post-v0.3.0 roadmap features:
  - Workstream 3: Encrypted `KVCache`, `CachedDecoderLM`, and
    `speculative_decode` (`prix.nn.generation`)
  - Workstream 4: Malicious transcript auditing
    (`prix.security.malicious_audit`) and 3PC `RSS3Share`
  - Workstream 5: Private LoRA (`prix.nn.LoRALinear`, `inject_lora`) and
    INT8 GEMMs (`prix.nn.Int8Linear`)
  - Workstream 6: FlashAttention tiled online softmax & branch coalescing
    (`prix.nn.flash_attention`)
  - Workstream 7: Private RAG oblivious top-k retrieval
    (`prix.rag.ObliviousRetriever`)
"""

import unittest

import jax.numpy as jnp
import numpy as np

import prix
import prix.communicator as comm
import prix.nn as nn


def _worker_kv_cache_and_speculative():
    prix.set_mode("default")
    rng = np.random.default_rng(11)
    vocab_size, dim, n_layers, n_heads = 16, 8, 1, 2

    target = nn.CachedDecoderLM(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_dim=16,
    )
    # Create a draft model sharing weights with target for 100% acceptance.
    draft = nn.CachedDecoderLM(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_dim=16,
    )
    for (_, p_t), (name_d, _) in zip(
        target.named_parameters(), draft.named_parameters(), strict=True
    ):
        parts = name_d.split(".")
        mod = draft
        for part in parts[:-1]:
            mod = (
                mod[int(part)]
                if isinstance(mod, nn.ModuleList)
                else getattr(mod, part)
            )
        mod.set_parameter(parts[-1], p_t)

    target.encrypt()
    draft.encrypt()

    emb_table = rng.standard_normal((vocab_size, dim)).astype(np.float32) * 0.3
    x_full_np = rng.standard_normal((1, 4, dim)).astype(np.float32) * 0.3
    x_full = prix.cryptensor(x_full_np)

    # 1. Compare full-sequence forward vs KVCache prefill (2 tokens) + 2 steps.
    logits_full = np.asarray(target(x_full).get_plain_text())
    cache = target.init_cache()
    logits_pre = np.asarray(
        target(x_full[:, :2, :], kv_cache=cache).get_plain_text()
    )
    logits_s2 = np.asarray(
        target(x_full[:, 2:3, :], kv_cache=cache).get_plain_text()
    )
    logits_s3 = np.asarray(
        target(x_full[:, 3:4, :], kv_cache=cache).get_plain_text()
    )
    logits_inc = np.concatenate([logits_pre, logits_s2, logits_s3], axis=1)
    kv_max_err = float(np.max(np.abs(logits_full - logits_inc)))

    # 2. Compare greedy `generate_cached` vs `speculative_decode`
    def embed_fn(tok_ids):
        return prix.cryptensor(emb_table[np.asarray(tok_ids, dtype=np.int64)])

    prompt_emb = prix.cryptensor(x_full_np[:, :2, :])
    toks_std, _ = nn.generate_cached(
        target, prompt_emb, new_tokens=4, embed_fn=embed_fn
    )
    toks_spec, spec_stats = nn.speculative_decode(
        target, draft, prompt_emb, new_tokens=4, embed_fn=embed_fn, gamma=2
    )

    return {
        "kv_max_err": kv_max_err,
        "toks_match": bool(np.array_equal(toks_std, toks_spec)),
        "spec_stats": spec_stats,
    }


def test_kv_cache_and_speculative_decoding():
    res = prix.run(_worker_kv_cache_and_speculative, world_size=2)
    assert res["kv_max_err"] < 5e-3, (
        f"Incremental KVCache diverged from full forward: {res}"
    )
    assert res["toks_match"], (
        f"Speculative decode tokens did not match greedy decode: {res}"
    )
    assert res["spec_stats"]["target_forward_passes"] < 4


def _worker_lora_and_int8():
    prix.set_mode("default")
    rng = np.random.default_rng(23)
    x_np = rng.standard_normal((4, 8)).astype(np.float32) * 0.5
    y_target_np = rng.standard_normal((4, 6)).astype(np.float32) * 0.2

    # 1. Private LoRA: verify 0 rounds when lora_B == 0 and encrypted training.
    base_lin = nn.Linear(8, 6, bias=True)
    lora_lin = nn.LoRALinear.from_linear(base_lin, rank=2, alpha=4.0)
    base_lin.encrypt()
    lora_lin.encrypt()

    x_enc = prix.cryptensor(x_np)
    # Initially lora_B is zero, so LoRALinear must match base_lin
    diff_init = float(
        np.max(
            np.abs(
                np.asarray(base_lin(x_enc).get_plain_text())
                - np.asarray(lora_lin(x_enc).get_plain_text())
            )
        )
    )

    # Encrypted fine-tuning step on LoRA parameters only
    params = nn.lora_parameters(lora_lin, requires_grad=True)
    opt = prix.optim.SGD(params, lr=0.5)
    y_target = prix.cryptensor(y_target_np)
    with prix.enable_grad():
        pred0 = lora_lin(x_enc)
        loss0 = ((pred0 - y_target) * (pred0 - y_target)).mean()
        loss0_val = float(np.asarray(loss0.get_plain_text()))
        loss0.backward()
        opt.step()
        opt.zero_grad()
        pred1 = lora_lin(x_enc)
        loss1 = ((pred1 - y_target) * (pred1 - y_target)).mean()
        loss1_val = float(np.asarray(loss1.get_plain_text()))

    # 2. Int8Linear (public INT8 MXU/TensorCore path and encrypted INT8 path).
    lin_fp = nn.Linear(8, 6, bias=True)
    int8_pub = nn.Int8Linear.from_linear(
        lin_fp, encrypt_weights=False
    ).encrypt()
    int8_priv = nn.Int8Linear.from_linear(
        lin_fp, encrypt_weights=True
    ).encrypt()
    lin_fp.encrypt()

    out_fp = np.asarray(lin_fp(x_enc).get_plain_text())
    out_i8_pub = np.asarray(int8_pub(x_enc).get_plain_text())
    out_i8_priv = np.asarray(int8_priv(x_enc).get_plain_text())

    return {
        "lora_diff_init": diff_init,
        "loss0": loss0_val,
        "loss1": loss1_val,
        "i8_pub_vs_priv_err": float(np.max(np.abs(out_i8_pub - out_i8_priv))),
        "i8_vs_fp_err": float(np.max(np.abs(out_fp - out_i8_pub))),
    }


def test_private_lora_and_int8_linear():
    res = prix.run(_worker_lora_and_int8, world_size=2)
    assert res["lora_diff_init"] < 1e-4
    assert res["loss1"] < res["loss0"], (
        f"Encrypted LoRA step did not reduce loss: {res}"
    )
    assert res["i8_pub_vs_priv_err"] < 1e-3
    assert res["i8_vs_fp_err"] < 2e-2


def _worker_audit_and_flash_and_rag():
    prix.set_mode("default")
    rng = np.random.default_rng(99)
    x_np = rng.standard_normal((2, 8, 8)).astype(np.float32) * 0.4

    # 1. Malicious transcript auditor
    with prix.security.malicious_audit() as auditor:
        a = prix.cryptensor(x_np)
        b = (a * a).gelu()
        _ = b.get_plain_text()
    honest_events = auditor.num_events

    # Verify tampering raises SecurityError
    tamper_detected = False
    aud2 = prix.security.TranscriptAuditor()
    aud2.record(np.array([1, 2, 3], dtype=np.int64))
    if comm.get().get_rank() == 1:
        aud2.record(np.array([999], dtype=np.int64))
    try:
        aud2.verify()
    except prix.security.SecurityError:
        tamper_detected = True

    # 2. FlashMultiheadAttention & coalesced_linear vs MultiheadAttention
    mha_ref = nn.MultiheadAttention(embed_dim=8, num_heads=2, bias=True)
    mha_flash = nn.FlashMultiheadAttention(
        embed_dim=8, num_heads=2, block_size=4, bias=True
    )
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        getattr(mha_flash, name).set_parameter(
            "weight", getattr(mha_ref, name).weight
        )
        getattr(mha_flash, name).set_parameter(
            "bias", getattr(mha_ref, name).bias
        )
    mha_ref.encrypt()
    mha_flash.encrypt()

    x_enc = prix.cryptensor(x_np)
    sent_mha = []
    if prix.cfg.mpc.provider == "TTP" and comm.get().get_rank() == 0:
        from prix import provider as prov

        ttp = prov.TTPClient.get()
        orig_req = ttp.ttp_request

        def _spy(func_name, device, *args, **kwargs):
            sent_mha.append(func_name)
            return orig_req(func_name, device, *args, **kwargs)

        ttp.ttp_request = _spy
        try:
            out_mha_ref = np.asarray(mha_ref(x_enc).get_plain_text())
        finally:
            ttp.ttp_request = orig_req
    else:
        out_mha_ref = np.asarray(mha_ref(x_enc).get_plain_text())
    out_mha_flash = np.asarray(mha_flash(x_enc).get_plain_text())
    flash_diff = float(np.max(np.abs(out_mha_ref - out_mha_flash)))

    # 3. Private RAG ObliviousRetriever
    docs_emb = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.8, 0.8, 0.0, 0.0],
            [-1.0, -1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    docs_ctx = np.arange(4 * 2 * 4, dtype=np.float32).reshape(4, 2, 4)
    retriever_plain = prix.rag.ObliviousRetriever(docs_emb, docs_ctx, top_k=2)
    retriever_enc = prix.rag.ObliviousRetriever(
        docs_emb, docs_ctx, top_k=2
    ).encrypt()

    q_np = np.array([[0.9, 0.7, 0.0, 0.0]], dtype=np.float32)
    ctx_ref = np.asarray(retriever_plain(jnp.asarray(q_np)))
    ctx_mpc = np.asarray(retriever_enc(prix.cryptensor(q_np)).get_plain_text())
    rag_diff = float(np.max(np.abs(ctx_ref - ctx_mpc)))

    # 4. Beaver sacrifice (`active_security`) on rectangular matmul & tamper
    m_lhs_np = np.array(
        [[1.0, -0.5, 2.0, 0.25], [-1.5, 0.75, 0.5, -1.0]], dtype=np.float32
    )
    m_rhs_np = np.arange(12, dtype=np.float32).reshape(4, 3) * 0.2 - 0.5
    with prix.cfg.temp_override({"mpc.active_security": True}):
        m_lhs = prix.cryptensor(m_lhs_np)
        m_rhs = prix.cryptensor(m_rhs_np)
        m_prod = np.asarray(m_lhs.matmul(m_rhs).get_plain_text())
    sacrifice_matmul_err = float(np.max(np.abs(m_prod - (m_lhs_np @ m_rhs_np))))

    prov = prix.provider.get_default_provider()
    a, b, c_tr = prov.generate_additive_triple((2, 3), (3, 2), "matmul")
    f_tr, g_tr, h_tr = prov.generate_additive_triple((2, 3), (3, 2), "matmul")
    if comm.get().get_rank() == 0:
        c_tr.share = c_tr.share + jnp.int64(1)
    sacrifice_tamper_caught = False
    try:
        prix.security.verify_beaver_sacrifice(
            a, b, c_tr, f_tr, g_tr, h_tr, "matmul"
        )
    except prix.security.SecurityError:
        sacrifice_tamper_caught = True

    return {
        "honest_events": honest_events,
        "tamper_detected": tamper_detected,
        "flash_diff": flash_diff,
        "rag_diff": rag_diff,
        "mha_masked_linear_calls": sent_mha.count("masked_linear"),
        "mha_linear_triple_calls": sent_mha.count("linear_triple"),
        "sacrifice_matmul_err": sacrifice_matmul_err,
        "sacrifice_tamper_caught": sacrifice_tamper_caught,
    }


def _worker_rss3():
    prix.security.enable_experimental_rss3()
    x_np = np.array([1.5, -2.0, 3.25], dtype=np.float32)
    y_np = np.array([2.0, -0.5, 4.0], dtype=np.float32)
    x_rss = prix.security.RSS3Share.share_from_plain(x_np, src=0)
    y_rss = prix.security.RSS3Share.share_from_plain(y_np, src=1)
    z_rss = (x_rss * y_rss) + x_rss
    z_plain = np.asarray(z_rss.get_plain_text())
    ref = x_np * y_np + x_np
    mul_err = float(np.max(np.abs(z_plain - ref)))

    # Rectangular 3PC dealerless matmul + ReLU + mean
    a_np = np.array(
        [[1.25, -0.75, 0.5, -1.0], [-0.5, 1.5, -1.25, 0.25]],
        dtype=np.float32,
    )
    b_np = np.array(
        [
            [0.5, -1.0, 0.25],
            [-0.75, 0.5, 1.0],
            [1.0, 0.25, -0.5],
            [-0.25, 0.75, 0.5],
        ],
        dtype=np.float32,
    )
    a_rss = prix.security.RSS3Share.share_from_plain(a_np, src=0)
    b_rss = prix.security.RSS3Share.share_from_plain(b_np, src=1)
    mm_rss = (a_rss @ b_rss).relu()
    mm_plain = np.asarray(mm_rss.get_plain_text())
    mm_ref = np.maximum(a_np @ b_np, 0.0)
    mm_err = float(np.max(np.abs(mm_plain - mm_ref)))
    mean_err = float(
        np.abs(np.asarray(mm_rss.mean().get_plain_text()) - np.mean(mm_ref))
    )
    return {"mul_err": mul_err, "mm_err": mm_err, "mean_err": mean_err}


def test_audit_flash_rag_and_rss3():
    # Verify hardware AES-NI/VAES/NEON PRNG (`libprix_aes.so`) determinism.
    from prix.random import aes128_ctr_np
    from prix.random import aes_info

    stream_full = aes128_ctr_np(123456789, 0, (16,))
    stream_part1 = aes128_ctr_np(123456789, 0, (3,))
    stream_part2 = aes128_ctr_np(123456789, 3, (13,))
    assert np.array_equal(
        stream_full, np.concatenate([stream_part1, stream_part2])
    )
    info = aes_info()
    if info is not None:
        assert "vaes" in info and isinstance(info["vaes"], bool)
        assert "arch" in info and isinstance(info["arch"], str)

    res = prix.run(_worker_audit_and_flash_and_rag, world_size=2)
    assert res["honest_events"] > 0
    assert res["tamper_detected"] is True
    assert res["flash_diff"] < 1e-2, f"FlashMultiheadAttention diverged: {res}"
    assert res["rag_diff"] < 1e-2, f"ObliviousRetriever diverged: {res}"
    # MultiheadAttention Q/K/V coalesced into 1 masked_linear + 1 for out_proj
    assert res["mha_masked_linear_calls"] == 2, res
    assert res["mha_linear_triple_calls"] == 0, res
    assert res["sacrifice_matmul_err"] < 1e-3, res
    assert res["sacrifice_tamper_caught"] is True, res

    rss3 = prix.run(_worker_rss3, world_size=3, mode="crypten")
    assert rss3["mul_err"] < 1e-3, rss3
    assert rss3["mm_err"] < 1e-3, rss3
    assert rss3["mean_err"] < 1e-3, rss3


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import numpy as np

import prix
from prix.distributed.pipeline import MicroBatchPipeline
from prix.distributed.pipeline import pipelined_linear
import prix.nn as nn
from prix.runtime.launcher import MultiProcessLauncher


def _worker_pipelined_linear():
    rank = prix.comm.get().get_rank()

    # Inputs: 4 micro-batches of shape (2, 8)
    np.random.seed(42 + rank)
    w_raw = np.random.randn(16, 8).astype(np.float32)
    b_raw = np.random.randn(16).astype(np.float32)

    w = prix.array(w_raw, src=0)
    b = prix.array(b_raw, src=0)

    mbs = []
    x_raw_list = []
    for i in range(4):
        x_raw = np.random.randn(2, 8).astype(np.float32) * (i + 1)
        x_raw_list.append(x_raw)
        mbs.append(prix.array(x_raw, src=1))

    # Pipelined execution under malicious transcript audit
    with prix.diagnostics.security.malicious_audit() as auditor:
        outs = pipelined_linear(mbs, w, b)
    assert len(outs) == 4
    assert auditor.num_events >= 4

    # Verify against standard sequential x @ w.T + b
    for i in range(4):
        standard_out = mbs[i].matmul(w.t()).add(b)
        expected = standard_out.reconstruct()
        actual = outs[i].reconstruct()
        np.testing.assert_allclose(
            np.asarray(actual), np.asarray(expected), atol=1e-3
        )


def _worker_microbatch_pipeline():
    # Test a 2-layer MLP with GELU nonlinearity
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.GELU(),
        nn.Linear(32, 8),
    ).make_private(src=0)

    x_raw = np.random.randn(8, 16).astype(np.float32)
    x = prix.array(x_raw, src=1)

    # 1. Standard full-batch forward
    y_standard = model(x).reconstruct()

    # 2. Pipelined micro-batch forward (split into 4 micro-batches of size 2)
    pipeline = MicroBatchPipeline(num_microbatches=4)
    y_pipelined = pipeline.run(model, x, dim=0).reconstruct()

    np.testing.assert_allclose(
        np.asarray(y_pipelined), np.asarray(y_standard), atol=1e-3
    )


def _worker_transformer_block_pipeline():
    # Test a full Pre-LN Transformer block with micro-batching
    class MiniTransformer(nn.Module):
        def __init__(self, d=32, h=4, ffn=64):
            super().__init__()
            self.attn = nn.MultiheadAttention(d, h)
            self.ln1 = nn.LayerNorm(d)
            self.ln2 = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, ffn)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(ffn, d)

        def forward(self, x):
            x = self.ln1(x + self.attn(x, x, x))
            return self.ln2(x + self.fc2(self.act(self.fc1(x))))

    model = MiniTransformer(d=16, h=2, ffn=32).make_private(src=0)
    x_raw = np.random.randn(4, 8, 16).astype(
        np.float32
    )  # batch=4, seq_len=8, dim=16
    x = prix.array(x_raw, src=1)

    # Full batch
    y_full = model(x).reconstruct()

    # Pipelined across 2 micro-batches
    pipeline = MicroBatchPipeline(num_microbatches=2)
    y_pipe = pipeline.run(model, x, dim=0).reconstruct()

    np.testing.assert_allclose(
        np.asarray(y_pipe), np.asarray(y_full), atol=1e-3
    )


def _worker_pipelined_deferred_shift():
    # Test a 2-layer MLP with GELU nonlinearity under deferred shift
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.GELU(),
        nn.Linear(32, 8),
    ).make_private(src=0)

    x_raw = np.random.default_rng(11).normal(0, 1.5, (8, 16)).astype(np.float32)
    x = prix.array(x_raw, src=1)

    # 1. Test under sigma_ars (sigma_ars_async path in PipelinedLinearExecutor)
    with prix.cfg.temp_override({"encoder.truncation": "sigma_ars"}):
        y_std = model(x)
        pipeline = MicroBatchPipeline(num_microbatches=4)
        y_pipe = pipeline.run(model, x, dim=0)
        assert y_pipe.precision == 16
        np.testing.assert_allclose(
            np.asarray(y_pipe.reconstruct()),
            np.asarray(y_std.reconstruct()),
            atol=5e-3,
        )

    # 2. Test under sigma_ars_floor (exact-floor async path)
    with prix.cfg.temp_override({"encoder.truncation": "sigma_ars_floor"}):
        y_std_fl = model(x)
        pipeline_fl = MicroBatchPipeline(num_microbatches=4)
        y_pipe_fl = pipeline_fl.run(model, x, dim=0)
        assert y_pipe_fl.precision == 16
        np.testing.assert_allclose(
            np.asarray(y_pipe_fl.reconstruct()),
            np.asarray(y_std_fl.reconstruct()),
            atol=5e-3,
        )

    # 3. Test under prob (prob_async path in PipelinedLinearExecutor)
    with prix.cfg.temp_override({"encoder.truncation": "prob"}):
        y_std2 = model(x)
        pipeline2 = MicroBatchPipeline(num_microbatches=4)
        y_pipe2 = pipeline2.run(model, x, dim=0)
        assert y_pipe2.precision == 16
        np.testing.assert_allclose(
            np.asarray(y_pipe2.reconstruct()),
            np.asarray(y_std2.reconstruct()),
            atol=5e-3,
        )


def _worker_pipelined_spline_mode():
    rng = np.random.default_rng(13)
    x_np = rng.normal(0, 0.7, (8, 16)).astype(np.float32)
    mlp = nn.Sequential(
        nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8)
    ).make_private(src=0)
    x = prix.array(x_np, src=1)
    pipeline = MicroBatchPipeline(num_microbatches=4)
    y_std = mlp(x)
    y_pipe = pipeline.run(mlp, x, dim=0)
    pre = prix.dealer.record(lambda z: pipeline.run(mlp, z, dim=0), x)
    with prix.dealer.replay(pre):
        y_replay = pipeline.run(mlp, x, dim=0)
    return (
        np.asarray(y_std.reconstruct()),
        np.asarray(y_pipe.reconstruct()),
        np.asarray(y_replay.reconstruct()),
    )


def _worker_pipelined_fss_mode():
    rng = np.random.default_rng(19)
    x_np = rng.normal(0, 0.7, (8, 16)).astype(np.float32)

    fc1 = nn.Linear(16, 32)
    fc2 = nn.Linear(32, 8)
    w1_np = np.asarray(fc1.weight, dtype=np.float32)
    b1_np = np.asarray(fc1.bias, dtype=np.float32)
    w2_np = np.asarray(fc2.weight, dtype=np.float32)
    b2_np = np.asarray(fc2.bias, dtype=np.float32)
    mlp = nn.Sequential(fc1, nn.GELU(), fc2).make_private(src=0)

    x = prix.array(x_np, src=1)
    pipeline = MicroBatchPipeline(num_microbatches=4)

    y1_pipe = pipeline.run(mlp[0], x, dim=0)
    assert y1_pipe.precision == 32

    y_std = mlp(x)
    y_pipe = pipeline.run(mlp, x, dim=0)
    assert y_pipe.precision == y_std.precision == 32

    pre = prix.dealer.record(lambda z: pipeline.run(mlp, z, dim=0), x)
    with prix.dealer.replay(pre):
        y_replay = pipeline.run(mlp, x, dim=0)
    return (
        np.asarray(y_pipe.reconstruct()),
        np.asarray(y_std.reconstruct()),
        np.asarray(y_replay.reconstruct()),
        x_np,
        w1_np,
        b1_np,
        w2_np,
        b2_np,
    )


def _worker_pipelined_autograd_and_lora():
    rng = np.random.default_rng(7)
    x_np = rng.normal(0.0, 0.5, (4, 12)).astype(np.float32)
    y_np = np.eye(4, dtype=np.float32)[[0, 2, 1, 3]]

    # 1. Standard vs pipelined MLP forward + backward gradients
    fc1_a, fc2_a = nn.Linear(12, 16), nn.Linear(16, 4)
    fc1_b, fc2_b = nn.Linear(12, 16), nn.Linear(16, 4)
    fc1_b.set_parameter("weight", fc1_a.weight)
    fc1_b.set_parameter("bias", fc1_a.bias)
    fc2_b.set_parameter("weight", fc2_a.weight)
    fc2_b.set_parameter("bias", fc2_a.bias)

    mlp_std = nn.Sequential(fc1_a, nn.GELU(), fc2_a).make_private(src=0)
    mlp_pipe = nn.Sequential(fc1_b, nn.GELU(), fc2_b).make_private(src=0)
    mlp_std.train()
    mlp_pipe.train()

    loss_fn = nn.CrossEntropyLoss()
    x_std = prix.array(x_np, src=1, requires_grad=True)
    y_enc = prix.array(y_np, src=1)
    with MicroBatchPipeline(num_microbatches=1, dim=0):
        loss_std = loss_fn(mlp_std(x_std), y_enc)
        loss_std.backward()

    x_pipe = prix.array(x_np, src=1, requires_grad=True)
    with MicroBatchPipeline(num_microbatches=2, dim=0):
        loss_pipe = loss_fn(mlp_pipe(x_pipe), y_enc)
        loss_pipe.backward()

    # 2. LoRALinear 3D sequence forward + backward under MicroBatchPipeline
    seq_np = rng.normal(0.0, 0.4, (4, 6, 12)).astype(np.float32)
    base_a = nn.Linear(12, 8)
    base_b = nn.Linear(12, 8)
    base_b.set_parameter("weight", base_a.weight)
    base_b.set_parameter("bias", base_a.bias)
    lora_std = nn.experimental.LoRALinear.from_linear(base_a, rank=4, alpha=8.0)
    lora_pipe = nn.experimental.LoRALinear.from_linear(
        base_b, rank=4, alpha=8.0
    )
    lora_pipe.set_parameter("lora_A", lora_std.lora_A)
    # Give lora_B non-zero values so lora_A receives a non-zero gradient too
    b_init = rng.normal(0.0, 0.2, lora_std.lora_B.shape).astype(np.float32)
    lora_std.set_parameter("lora_B", b_init)
    lora_pipe.set_parameter("lora_B", b_init)
    lora_std.make_private(src=0).train()
    lora_pipe.make_private(src=0).train()

    s_std = prix.array(seq_np, src=1, requires_grad=True)
    loss_l_std = (lora_std(s_std) * lora_std(s_std)).mean()
    loss_l_std.backward()

    s_pipe = prix.array(seq_np, src=1, requires_grad=True)
    with MicroBatchPipeline(num_microbatches=2, dim=0):
        loss_l_pipe = (lora_pipe(s_pipe) * lora_pipe(s_pipe)).mean()
        loss_l_pipe.backward()

    return {
        "loss_std": np.asarray(loss_std.reconstruct()),
        "loss_pipe": np.asarray(loss_pipe.reconstruct()),
        "dx_std": np.asarray(x_std.grad.reconstruct()),
        "dx_pipe": np.asarray(x_pipe.grad.reconstruct()),
        "grads_std": [
            np.asarray(p.grad.reconstruct()) for p in mlp_std.parameters()
        ],
        "grads_pipe": [
            np.asarray(p.grad.reconstruct()) for p in mlp_pipe.parameters()
        ],
        "lora_loss_std": np.asarray(loss_l_std.reconstruct()),
        "lora_loss_pipe": np.asarray(loss_l_pipe.reconstruct()),
        "lora_a_std": np.asarray(lora_std.lora_A.grad.reconstruct()),
        "lora_a_pipe": np.asarray(lora_pipe.lora_A.grad.reconstruct()),
        "lora_b_std": np.asarray(lora_std.lora_B.grad.reconstruct()),
        "lora_b_pipe": np.asarray(lora_pipe.lora_B.grad.reconstruct()),
    }


def _worker_pipelined_coalesced_linear():
    from prix.nn.linear import coalesced_linear

    rng = np.random.default_rng(23)
    x_np = rng.normal(0.0, 0.5, (4, 6, 16)).astype(np.float32)
    q_proj = nn.Linear(16, 16).make_private(src=0)
    k_proj = nn.Linear(16, 8).make_private(src=0)
    v_proj = nn.Linear(16, 8).make_private(src=0)
    for m in (q_proj, k_proj, v_proj):
        m.eval()

    x = prix.array(x_np, src=1)
    c = prix.comm.get()
    c.set_verbosity(True)

    with prix.no_grad():
        q_s, k_s, v_s = coalesced_linear(x, (q_proj, k_proj, v_proj))

        pipe = MicroBatchPipeline(num_microbatches=2, dim=0)
        c.reset_communication_stats()
        with pipe:
            q_p, k_p, v_p = coalesced_linear(x, (q_proj, k_proj, v_proj))
        rounds_coal = int(c.comm_rounds)

        c.reset_communication_stats()
        with pipe:
            _ = (q_proj(x), k_proj(x), v_proj(x))
        rounds_sep = int(c.comm_rounds)

        def _fn(z):
            with pipe:
                return coalesced_linear(z, (q_proj, k_proj, v_proj))[0]

        pre = prix.dealer.record(_fn, x)
        with prix.dealer.replay(pre):
            q_rep = _fn(x)

    return (
        [np.asarray(t.reconstruct()) for t in (q_s, k_s, v_s)],
        [np.asarray(t.reconstruct()) for t in (q_p, k_p, v_p)],
        np.asarray(q_rep.reconstruct()),
        rounds_coal,
        rounds_sep,
    )


def _worker_pipelined_cached_decode():
    rng = np.random.default_rng(31)
    vocab, dim = 24, 16
    embed_w = rng.normal(0.0, 0.3, (vocab, dim)).astype(np.float32)
    lm = nn.CachedDecoderLM(
        vocab_size=vocab, dim=dim, n_layers=1, n_heads=2, ffn_dim=32
    ).make_private(src=0)
    lm.eval()

    tok_ids = rng.integers(0, vocab, size=(4, 5), dtype=np.int64)
    p_emb = prix.array(embed_w[tok_ids], src=1)
    w_emb_priv = prix.array(embed_w, src=0)

    def embed_fn(ids):
        oh = np.eye(vocab, dtype=np.float32)[np.asarray(ids, dtype=np.int64)]
        return prix.array(oh, src=1).matmul(w_emb_priv)

    with prix.no_grad():
        c_full = lm.init_cache()
        c_last = lm.init_cache()
        log_full = np.asarray(lm(p_emb, kv_cache=c_full).reconstruct())
        log_last = np.asarray(
            lm(p_emb, kv_cache=c_last, last_only=True).reconstruct()
        )
        toks_std, _ = nn.generate_cached(
            lm, p_emb, new_tokens=3, embed_fn=embed_fn
        )
        toks_pipe, _ = nn.generate_cached(
            lm,
            p_emb,
            new_tokens=3,
            embed_fn=embed_fn,
            pipeline=MicroBatchPipeline(num_microbatches=2, dim=0),
            last_only=True,
        )
    return log_full, log_last, toks_std, toks_pipe


class TestPipeline(unittest.TestCase):
    def test_pipelined_linear(self):
        launcher = MultiProcessLauncher(
            2, _worker_pipelined_linear, None, transport="tcp"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_microbatch_mlp(self):
        launcher = MultiProcessLauncher(
            2, _worker_microbatch_pipeline, None, transport="tcp"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_microbatch_transformer(self):
        launcher = MultiProcessLauncher(
            2, _worker_transformer_block_pipeline, None, transport="tcp"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_pipelined_linear_deferred_shift(self):
        prix.run(
            _worker_pipelined_deferred_shift,
            world_size=2,
            mode="wave",
            timeout=600,
        )

    def test_pipelined_spline_sigma_ars_async(self):
        for label, mode, ov in (
            ("spline", "spline", {}),
            ("sigma_floor", "sigma", {"encoder.truncation": "sigma_ars_floor"}),
        ):
            for dlr in ("online", "simulated"):
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config(mode)
                    for k, v in ov.items():
                        setattr(prix.cfg, k, v)
                    prix.cfg.mpc.dealer = dlr
                    if dlr == "simulated":
                        prix.cfg.mpc.simulated_dealer = True
                    y_std, y_pipe, y_replay = prix.run(
                        _worker_pipelined_spline_mode, world_size=2, timeout=600
                    )
                np.testing.assert_allclose(
                    y_pipe, y_std, atol=5e-3, err_msg=f"{label}/{dlr}"
                )
                np.testing.assert_allclose(
                    y_replay, y_std, atol=5e-3, err_msg=f"{label}/{dlr}"
                )

    def test_pipelined_fss_mode(self):
        from scipy.special import erf

        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("fusefss")
                # fusefss_prob's fold: GeLU reads the 2f pipelined product
                prix.cfg.encoder.truncation = "prob"
                prix.cfg.encoder.matmul_defer_shift = True
                prix.cfg.mpc.dealer = dlr
                if dlr == "simulated":
                    prix.cfg.mpc.simulated_dealer = True
                (
                    y_pipe,
                    y_std,
                    y_replay,
                    x_np,
                    w1_np,
                    b1_np,
                    w2_np,
                    b2_np,
                ) = prix.run(
                    _worker_pipelined_fss_mode, world_size=2, timeout=600
                )
            h1 = x_np @ w1_np.T + b1_np
            gelu = 0.5 * h1 * (1.0 + erf(h1 / np.sqrt(2.0)))
            ref = gelu @ w2_np.T + b2_np
            np.testing.assert_allclose(y_pipe, y_std, atol=5e-3, err_msg=dlr)
            np.testing.assert_allclose(y_pipe, y_replay, atol=5e-3, err_msg=dlr)
            np.testing.assert_allclose(y_pipe, ref, atol=1e-2, err_msg=dlr)

    def test_pipelined_autograd_and_lora(self):
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("fusefss")
                prix.cfg.mpc.dealer = dlr
                if dlr == "simulated":
                    prix.cfg.mpc.simulated_dealer = True
                out = prix.run(
                    _worker_pipelined_autograd_and_lora,
                    world_size=2,
                    timeout=600,
                )
            np.testing.assert_allclose(
                out["loss_pipe"], out["loss_std"], atol=5e-3, err_msg=dlr
            )
            np.testing.assert_allclose(
                out["dx_pipe"], out["dx_std"], atol=5e-3, err_msg=dlr
            )
            for g_p, g_s in zip(
                out["grads_pipe"], out["grads_std"], strict=True
            ):
                np.testing.assert_allclose(g_p, g_s, atol=5e-3, err_msg=dlr)
            np.testing.assert_allclose(
                out["lora_loss_pipe"],
                out["lora_loss_std"],
                atol=5e-3,
                err_msg=dlr,
            )
            np.testing.assert_allclose(
                out["lora_a_pipe"], out["lora_a_std"], atol=5e-3, err_msg=dlr
            )
            np.testing.assert_allclose(
                out["lora_b_pipe"], out["lora_b_std"], atol=5e-3, err_msg=dlr
            )

    def test_pipelined_coalesced_linear(self):
        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("fusefss")
                prix.cfg.mpc.dealer = dlr
                if dlr == "simulated":
                    prix.cfg.mpc.simulated_dealer = True
                std_outs, pipe_outs, q_rep, r_coal, r_sep = prix.run(
                    _worker_pipelined_coalesced_linear,
                    world_size=2,
                    timeout=600,
                )
            for t_p, t_s in zip(pipe_outs, std_outs, strict=True):
                np.testing.assert_allclose(t_p, t_s, atol=5e-3, err_msg=dlr)
            np.testing.assert_allclose(
                q_rep, pipe_outs[0], atol=5e-3, err_msg=dlr
            )
            self.assertLess(r_coal, r_sep)

    def test_pipelined_cached_decode(self):
        log_full, log_last, toks_std, toks_pipe = prix.run(
            _worker_pipelined_cached_decode,
            world_size=2,
            mode="sigma",
            timeout=600,
        )
        self.assertEqual(log_full.shape, (4, 5, 24))
        self.assertEqual(log_last.shape, (4, 1, 24))
        np.testing.assert_allclose(
            log_last[:, 0, :], log_full[:, -1, :], atol=5e-3
        )
        np.testing.assert_array_equal(toks_pipe, toks_std)


if __name__ == "__main__":
    unittest.main()

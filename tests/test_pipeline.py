#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import numpy as np

import prix
from prix.launcher import MultiProcessLauncher
import prix.nn as nn
from prix.pipeline import MicroBatchPipeline
from prix.pipeline import pipelined_linear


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
    with prix.security.malicious_audit() as auditor:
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

    with prix.cfg.temp_override({"encoder.spline_defer_shift": True}):
        # 1. Test under sigma_ars (sync_trunc path in PipelinedLinearExecutor)
        y_std = model(x)
        pipeline = MicroBatchPipeline(num_microbatches=4)
        y_pipe = pipeline.run(model, x, dim=0)
        assert y_pipe.precision == 16
        np.testing.assert_allclose(
            np.asarray(y_pipe.reconstruct()),
            np.asarray(y_std.reconstruct()),
            atol=5e-3,
        )

        # 2. Test under egk (egk_async path in PipelinedLinearExecutor)
        with prix.cfg.temp_override({"encoder.trunc_pr": "egk"}):
            y_std2 = model(x)
            pipeline2 = MicroBatchPipeline(num_microbatches=4)
            y_pipe2 = pipeline2.run(model, x, dim=0)
            assert y_pipe2.precision == 16
            np.testing.assert_allclose(
                np.asarray(y_pipe2.reconstruct()),
                np.asarray(y_std2.reconstruct()),
                atol=5e-3,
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
    assert y_pipe.precision == 16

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


class TestPipeline(unittest.TestCase):
    def test_pipelined_linear(self):
        launcher = MultiProcessLauncher(
            2, 0, _worker_pipelined_linear, None, transport="tcp"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_microbatch_mlp(self):
        launcher = MultiProcessLauncher(
            2, 0, _worker_microbatch_pipeline, None, transport="tcp"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_microbatch_transformer(self):
        launcher = MultiProcessLauncher(
            2, 0, _worker_transformer_block_pipeline, None, transport="tcp"
        )
        launcher.start()
        launcher.join()
        launcher.terminate()

    def test_pipelined_linear_deferred_shift(self):
        prix.run(
            _worker_pipelined_deferred_shift,
            world_size=2,
            mode="fusefss",
            timeout=600,
        )

    def test_pipelined_fss_mode(self):
        from scipy.special import erf

        for dlr in ("online", "simulated"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("fss")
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


if __name__ == "__main__":
    unittest.main()

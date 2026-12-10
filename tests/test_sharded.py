#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Unit tests for intra-party multi-accelerator sharding
(`prix.distributed.sharding` and
`prix.nn.sharded`). Can be run on a single host with simulated XLA CPU devices:
  XLA_FLAGS="--xla_force_host_platform_device_count=4" JAX_PLATFORMS=cpu \\
    pytest tests/test_sharded.py
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.communicator as comm
from prix.distributed.sharding import batch_sharded
from prix.distributed.sharding import col_sharded
from prix.distributed.sharding import init_device_mesh
from prix.distributed.sharding import replicated
from prix.distributed.sharding import row_sharded
from prix.distributed.sharding import shard_array
import prix.nn as nn


def _sharding_spec(arr):
    sh = getattr(arr, "sharding", None)
    if sh is None or not hasattr(sh, "spec"):
        return ()
    return tuple(sh.spec)


def _available_tp_degree():
    n_devs = len(jax.devices())
    world_size = comm.get().get_world_size() if comm.is_initialized() else 2
    per_party = max(1, n_devs // world_size)
    return 2 if per_party >= 2 else 1


def _worker_sharding_and_comm():
    tp = _available_tp_degree()
    mesh = init_device_mesh(tp_degree=tp)
    x_np = np.arange(32, dtype=np.float32).reshape(4, 8) / 10.0

    x_col = shard_array(prix.array(x_np), col_sharded(mesh, ndim=2))
    x_row = shard_array(prix.array(x_np), row_sharded(mesh, axis=0, ndim=2))

    s_col = comm.get().all_reduce(x_col.share, op="sum")
    s_row = comm.get().all_reduce(x_row.share, op="sum")
    b_col, b_row = comm.get().all_reduce(
        [x_col.share, x_row.share], op="sum", batched=True
    )

    rec = np.asarray(x_col.reconstruct())
    return {
        "tp": tp,
        "col_spec": _sharding_spec(s_col),
        "row_spec": _sharding_spec(s_row),
        "b_col_spec": _sharding_spec(b_col),
        "b_row_spec": _sharding_spec(b_row),
        "max_err": float(np.max(np.abs(rec - x_np))),
    }


def _strip_trailing_none(spec):
    lst = list(spec)
    while lst and lst[-1] is None:
        lst.pop()
    return tuple(lst)


def test_sharding_and_comm():
    TestSharded().test_sharding_and_comm()


def _worker_linear_and_ffn():
    prix.set_mode("fusefss")
    tp = _available_tp_degree()
    mesh = init_device_mesh(tp_degree=tp)

    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((2, 4, 8)).astype(np.float32) * 0.5
    w1_np = rng.standard_normal((16, 8)).astype(np.float32) * 0.25
    b1_np = rng.standard_normal((16,)).astype(np.float32) * 0.1
    w2_np = rng.standard_normal((8, 16)).astype(np.float32) * 0.25
    b2_np = rng.standard_normal((8,)).astype(np.float32) * 0.1

    # Reference unsharded MLP: fc1 -> gelu -> fc2
    fc1_ref = nn.Linear(8, 16)
    fc2_ref = nn.Linear(16, 8)
    fc1_ref.set_parameter("weight", jnp.asarray(w1_np))
    fc1_ref.set_parameter("bias", jnp.asarray(b1_np))
    fc2_ref.set_parameter("weight", jnp.asarray(w2_np))
    fc2_ref.set_parameter("bias", jnp.asarray(b2_np))
    fc1_ref.make_private()
    fc2_ref.make_private()

    x_ref = prix.array(x_np)
    h_ref = fc1_ref(x_ref).gelu()
    y_ref = fc2_ref(h_ref).reconstruct()

    # Sharded ParallelFFN
    ffn = nn.ParallelFFN(8, 16, activation="gelu", bias=True, mesh=mesh)
    ffn.fc1.set_parameter("weight", jnp.asarray(w1_np))
    ffn.fc1.set_parameter("bias", jnp.asarray(b1_np))
    ffn.fc2.set_parameter("weight", jnp.asarray(w2_np))
    ffn.fc2.set_parameter("bias", jnp.asarray(b2_np))
    ffn.make_private()

    x_sh = shard_array(prix.array(x_np), replicated(mesh))
    h_sh = ffn.fc1(x_sh)
    h_act = h_sh.gelu()
    y_sh = ffn.fc2(h_act)
    y_sh_plain = y_sh.reconstruct()

    diff = float(np.max(np.abs(np.asarray(y_ref) - np.asarray(y_sh_plain))))
    return {
        "tp": tp,
        "diff": diff,
        "h_spec": _sharding_spec(h_sh),
        "act_spec": _sharding_spec(h_act),
        "y_spec": _sharding_spec(y_sh),
    }


def test_parallel_linear_and_ffn():
    TestSharded().test_parallel_linear_and_ffn()


def _worker_parallel_mha_and_moe():
    prix.set_mode("fusefss")
    tp = _available_tp_degree()
    mesh = init_device_mesh(tp_degree=tp)

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((2, 4, 8)).astype(np.float32) * 0.4

    # Reference MultiheadAttention vs ParallelMultiheadAttention
    mha_ref = nn.MultiheadAttention(embed_dim=8, num_heads=4, bias=True)
    mha_par = nn.ParallelMultiheadAttention(
        embed_dim=8, num_heads=4, bias=True, mesh=mesh
    )
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        w = rng.standard_normal((8, 8)).astype(np.float32) * 0.2
        b = rng.standard_normal((8,)).astype(np.float32) * 0.05
        getattr(mha_ref, name).set_parameter("weight", jnp.asarray(w))
        getattr(mha_ref, name).set_parameter("bias", jnp.asarray(b))
        getattr(mha_par, name).set_parameter("weight", jnp.asarray(w))
        getattr(mha_par, name).set_parameter("bias", jnp.asarray(b))

    mha_ref.make_private()
    mha_par.make_private()

    x_ref = prix.array(x_np)
    x_sh = shard_array(prix.array(x_np), replicated(mesh))

    q_heads = mha_par._split_heads(mha_par.q_proj(x_sh))
    out_ref = np.asarray(mha_ref(x_ref).reconstruct())
    out_par = np.asarray(mha_par(x_sh).reconstruct())
    mha_diff = float(np.max(np.abs(out_ref - out_par)))

    # ShardedMoE vs MoE
    moe_ref = nn.MoE(dim=8, n_experts=4, top_k=2, ffn_dim=8, n_shared=1)
    moe_par = nn.ShardedMoE(
        dim=8, n_experts=4, top_k=2, ffn_dim=8, n_shared=1, mesh=mesh
    )
    moe_par.gate.set_parameter("weight", moe_ref.gate.weight)
    moe_par.set_parameter(
        "e_score_correction_bias", moe_ref.e_score_correction_bias
    )
    for w_name in ("w_gate", "w_up", "w_down"):
        moe_par.set_parameter(w_name, getattr(moe_ref, w_name))
    moe_par.shared_gate.set_parameter("weight", moe_ref.shared_gate.weight)
    moe_par.shared_up.set_parameter("weight", moe_ref.shared_up.weight)
    moe_par.shared_down.set_parameter("weight", moe_ref.shared_down.weight)

    moe_ref.make_private()
    moe_par.make_private()
    moe_out_ref = np.asarray(moe_ref(x_ref).reconstruct())
    moe_out_par = np.asarray(moe_par(x_sh).reconstruct())
    moe_diff = float(np.max(np.abs(moe_out_ref - moe_out_par)))

    return {
        "tp": tp,
        "q_heads_spec": _sharding_spec(q_heads),
        "w_gate_spec": _sharding_spec(moe_par.w_gate),
        "mha_diff": mha_diff,
        "moe_diff": moe_diff,
    }


def _worker_gqa_and_offload(offload_plain=True):
    tp = _available_tp_degree()
    mesh = init_device_mesh(tp_degree=tp)
    rank = comm.get().get_rank()

    rng = np.random.default_rng(17)
    x_np = rng.standard_normal((2, 4, 12)).astype(np.float32) * 0.35

    mha_ref = nn.MultiheadAttention(
        embed_dim=12, num_heads=4, num_kv_heads=2, head_dim=4, bias=False
    )
    mha_par = nn.ParallelMultiheadAttention(
        embed_dim=12,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        bias=False,
        mesh=mesh,
    )
    for name, shp in (
        ("q_proj", (16, 12)),
        ("k_proj", (8, 12)),
        ("v_proj", (8, 12)),
        ("out_proj", (12, 16)),
    ):
        w = rng.standard_normal(shp).astype(np.float32) * 0.2
        getattr(mha_ref, name).set_parameter("weight", jnp.asarray(w))
        getattr(mha_par, name).set_parameter("weight", jnp.asarray(w))

    mha_ref.make_private(src=1)
    mha_par.make_private(src=1)

    x_ref = prix.array(x_np, src=0)
    x_sh = shard_array(prix.array(x_np, src=0), replicated(mesh))

    out_ref = np.asarray(mha_ref(x_ref).reconstruct())
    out_par = np.asarray(mha_par(x_sh).reconstruct())
    k_rep = mha_par._repeat_kv(
        mha_par._split_heads(mha_par.k_proj(x_sh), mha_par.num_kv_heads)
    )
    pe = mha_par.q_proj.weight._plain_encoded
    pe_on_cpu0 = (
        pe.devices() == {jax.devices("cpu")[0]}
        if (rank == 1 and pe is not None)
        else True
    )
    return {
        "tp": tp,
        "gqa_diff": float(np.max(np.abs(out_ref - out_par))),
        "k_rep_shape": tuple(k_rep.shape),
        "k_rep_spec": _sharding_spec(k_rep),
        "w_spec": _sharding_spec(mha_par.q_proj.weight),
        "pe_on_cpu0": bool(pe_on_cpu0),
        "has_pe": (pe is not None) if rank == 1 else True,
    }


def _build_tiny_dp_classifier(rng_seed=11):
    rng = np.random.default_rng(rng_seed)

    class TinyClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(8)
            self.attn = nn.MultiheadAttention(embed_dim=8, num_heads=2)
            self.ln2 = nn.LayerNorm(8)
            self.fc1 = nn.Linear(8, 16)
            self.fc2 = nn.Linear(16, 8)
            self.head = nn.Linear(8, 4)

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            x = x + self.fc2(self.fc1(self.ln2(x)).gelu())
            return self.head(x.mean(dim=1))

    mod = TinyClassifier()
    for _, sub in mod.named_modules():
        for pname, pval in list(sub._parameters.items()):
            w = rng.standard_normal(pval.shape).astype(np.float32) * 0.2
            if pname == "weight" and sub.__class__.__name__ == "LayerNorm":
                w = np.ones(pval.shape, dtype=np.float32)
            elif pname == "bias":
                w = np.zeros(pval.shape, dtype=np.float32)
            sub.set_parameter(pname, jnp.asarray(w))
    return mod


def _worker_dp_training(lora=False):
    dp_max = _available_tp_degree()
    rng = np.random.default_rng(99)
    x_np = rng.standard_normal((4, 4, 8)).astype(np.float32) * 0.4
    y_np = np.eye(4, dtype=np.float32)[np.array([0, 1, 2, 3])]

    runs = {}
    for dp in sorted({1, dp_max}):
        mesh = init_device_mesh(tp_degree=1, dp_degree=dp)
        mod = _build_tiny_dp_classifier(rng_seed=11)
        if lora:
            nn.experimental.inject_lora(
                mod,
                rank=2,
                alpha=4.0,
                target_names=(
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "out_proj",
                    "fc1",
                    "fc2",
                ),
            )
            mod.to(replicated(mesh))
            for sub in mod.modules():
                if isinstance(sub, nn.experimental.LoRALinear):
                    sub.make_private(src=1)
            mod.head.make_private(src=1)
        else:
            mod.to(replicated(mesh))
            mod.make_private(src=1)
        mod.train()
        trainable = [
            p
            for p in mod.parameters()
            if isinstance(p, prix.Array) and p.requires_grad
        ]
        for p in mod.parameters():
            if isinstance(p, prix.Array):
                p.requires_grad = True
        trainable = [p for p in mod.parameters() if isinstance(p, prix.Array)]
        opt = prix.optim.SGD(trainable, lr=0.05)

        comm.get().set_verbosity(True)
        comm.get().reset_communication_stats()

        x_sh = shard_array(prix.array(x_np, src=0), batch_sharded(mesh, ndim=3))
        y_sh = shard_array(prix.array(y_np, src=0), batch_sharded(mesh, ndim=2))
        logits = mod(x_sh)
        diff = logits - y_sh
        loss = (diff * diff).mean()
        loss.backward()
        grad_specs = [_sharding_spec(p.grad) for p in trainable]
        grad_head = np.asarray(mod.head.weight.grad.reconstruct())
        opt.step()
        loss_val = float(np.asarray(loss.reconstruct()))
        head_w = np.asarray(mod.head.weight.reconstruct())
        runs[dp] = {
            "rounds": int(comm.get().comm_rounds),
            "bytes": int(comm.get().comm_bytes),
            "loss": loss_val,
            "grad_head": grad_head,
            "head_w": head_w,
            "x_spec": _sharding_spec(x_sh),
            "logits_spec": _sharding_spec(logits),
            "grad_specs": grad_specs,
        }
    return {"dp_max": dp_max, "runs": runs}


class TestSharded(unittest.TestCase):
    def test_sharding_and_comm(self):
        res = prix.run(_worker_sharding_and_comm, world_size=2)
        self.assertLess(res["max_err"], 1e-4)
        if res["tp"] >= 2:
            self.assertEqual(
                _strip_trailing_none(res["col_spec"]), (None, "tp")
            )
            self.assertEqual(_strip_trailing_none(res["row_spec"]), ("tp",))
            self.assertEqual(
                _strip_trailing_none(res["b_col_spec"]), (None, "tp")
            )
            self.assertEqual(_strip_trailing_none(res["b_row_spec"]), ("tp",))

    def test_parallel_linear_and_ffn(self):
        res = prix.run(_worker_linear_and_ffn, world_size=2)
        self.assertLess(
            res["diff"],
            1e-3,
            f"Sharded FFN diverged from unsharded reference: {res}",
        )
        if res["tp"] >= 2:
            self.assertEqual(res["h_spec"], (None, None, "tp"))
            self.assertEqual(res["act_spec"], (None, None, "tp"))
            self.assertEqual(res["y_spec"], ())

    def test_parallel_mha_and_moe(self):
        res = prix.run(_worker_parallel_mha_and_moe, world_size=2)
        self.assertLess(
            res["mha_diff"],
            1e-3,
            f"ParallelMHA diverged from MultiheadAttention: {res}",
        )
        self.assertLess(
            res["moe_diff"], 1e-3, f"ShardedMoE diverged from MoE: {res}"
        )
        if res["tp"] >= 2:
            self.assertEqual(
                _strip_trailing_none(res["q_heads_spec"]), (None, "tp")
            )
            self.assertEqual(_strip_trailing_none(res["w_gate_spec"]), ("tp",))

    def test_data_parallel_training_parity_and_rounds(self):
        for overrides in (
            {},
            {"mpc.fss_prg": "chacha12", "mpc.prng": "chacha12"},
        ):
            prix.cfg.load_config("sigma")
            with prix.cfg.temp_override(overrides):
                res = prix.run(_worker_dp_training, False, world_size=2)
            r1 = res["runs"][1]
            self.assertTrue(np.isfinite(r1["loss"]))
            if res["dp_max"] >= 2:
                r2 = res["runs"][res["dp_max"]]
                self.assertEqual(r2["x_spec"], ("dp", None, None))
                self.assertEqual(r2["logits_spec"], ("dp", None))
                for gs in r2["grad_specs"]:
                    self.assertEqual(gs, ())
                self.assertEqual(r1["rounds"], r2["rounds"])
                self.assertEqual(r1["bytes"], r2["bytes"])
                self.assertLess(abs(r1["loss"] - r2["loss"]), 5e-3)
                self.assertLess(
                    float(np.max(np.abs(r1["grad_head"] - r2["grad_head"]))),
                    1e-2,
                )
                self.assertLess(
                    float(np.max(np.abs(r1["head_w"] - r2["head_w"]))),
                    5e-3,
                )

    def test_data_parallel_lora_training(self):
        prix.cfg.load_config("sigma")
        with prix.cfg.temp_override(
            {"mpc.fss_prg": "chacha12", "mpc.prng": "chacha12"}
        ):
            res = prix.run(_worker_dp_training, True, world_size=2)
        r1 = res["runs"][1]
        self.assertTrue(np.isfinite(r1["loss"]))
        if res["dp_max"] >= 2:
            r2 = res["runs"][res["dp_max"]]
            self.assertEqual(r1["rounds"], r2["rounds"])
            self.assertEqual(r1["bytes"], r2["bytes"])
            self.assertLess(abs(r1["loss"] - r2["loss"]), 5e-3)
            self.assertLess(
                float(np.max(np.abs(r1["grad_head"] - r2["grad_head"]))),
                1e-2,
            )

    def test_parallel_gqa_and_offload_plain_weights(self):
        for overrides in (
            {"mpc.offload_plain_weights": True},
            {
                "mpc.dealer": "simulated",
                "mpc.simulated_dealer": True,
                "mpc.offload_plain_weights": True,
            },
        ):
            prix.cfg.load_config("step")
            with prix.cfg.temp_override(overrides):
                res = prix.run(_worker_gqa_and_offload, True, world_size=2)
            self.assertLess(res["gqa_diff"], 1e-3)
            self.assertEqual(res["k_rep_shape"], (2, 4, 4, 4))
            self.assertTrue(res["has_pe"])
            self.assertTrue(res["pe_on_cpu0"])
            if res["tp"] >= 2:
                self.assertEqual(
                    _strip_trailing_none(res["k_rep_spec"]), (None, "tp")
                )
                self.assertEqual(_strip_trailing_none(res["w_spec"]), ("tp",))


def test_parallel_mha_and_moe():
    TestSharded().test_parallel_mha_and_moe()


if __name__ == "__main__":
    unittest.main()

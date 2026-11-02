#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Unit tests for intra-party multi-accelerator sharding (`prix.sharding` and `prix.nn.sharded`).
Can be run on a single host with simulated XLA CPU devices:
  XLA_FLAGS="--xla_force_host_platform_device_count=4" JAX_PLATFORMS=cpu pytest tests/test_sharded.py
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.communicator as comm
import prix.nn as nn
from prix.sharding import col_sharded
from prix.sharding import head_sharded
from prix.sharding import init_device_mesh
from prix.sharding import replicated
from prix.sharding import row_sharded
from prix.sharding import shard_array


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

    x_col = shard_array(prix.cryptensor(x_np), col_sharded(mesh, ndim=2))
    x_row = shard_array(
        prix.cryptensor(x_np), row_sharded(mesh, axis=0, ndim=2)
    )

    s_col = comm.get().all_reduce(x_col.share, op="sum")
    s_row = comm.get().all_reduce(x_row.share, op="sum")
    b_col, b_row = comm.get().all_reduce(
        [x_col.share, x_row.share], op="sum", batched=True
    )

    rec = np.asarray(x_col.get_plain_text())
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
    prix.set_mode("default")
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
    fc1_ref.encrypt()
    fc2_ref.encrypt()

    x_ref = prix.cryptensor(x_np)
    h_ref = fc1_ref(x_ref).gelu()
    y_ref = fc2_ref(h_ref).get_plain_text()

    # Sharded ParallelFFN
    ffn = nn.ParallelFFN(8, 16, activation="gelu", bias=True, mesh=mesh)
    ffn.fc1.set_parameter("weight", jnp.asarray(w1_np))
    ffn.fc1.set_parameter("bias", jnp.asarray(b1_np))
    ffn.fc2.set_parameter("weight", jnp.asarray(w2_np))
    ffn.fc2.set_parameter("bias", jnp.asarray(b2_np))
    ffn.encrypt()

    x_sh = shard_array(prix.cryptensor(x_np), replicated(mesh))
    h_sh = ffn.fc1(x_sh)
    h_act = h_sh.gelu()
    y_sh = ffn.fc2(h_act)
    y_sh_plain = y_sh.get_plain_text()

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
    prix.set_mode("default")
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

    mha_ref.encrypt()
    mha_par.encrypt()

    x_ref = prix.cryptensor(x_np)
    x_sh = shard_array(prix.cryptensor(x_np), replicated(mesh))

    q_heads = mha_par._split_heads(mha_par.q_proj(x_sh))
    out_ref = np.asarray(mha_ref(x_ref).get_plain_text())
    out_par = np.asarray(mha_par(x_sh).get_plain_text())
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

    moe_ref.encrypt()
    moe_par.encrypt()
    moe_out_ref = np.asarray(moe_ref(x_ref).get_plain_text())
    moe_out_par = np.asarray(moe_par(x_sh).get_plain_text())
    moe_diff = float(np.max(np.abs(moe_out_ref - moe_out_par)))

    return {
        "tp": tp,
        "q_heads_spec": _sharding_spec(q_heads),
        "w_gate_spec": _sharding_spec(moe_par.w_gate),
        "mha_diff": mha_diff,
        "moe_diff": moe_diff,
    }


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


def test_parallel_mha_and_moe():
    TestSharded().test_parallel_mha_and_moe()


if __name__ == "__main__":
    unittest.main()

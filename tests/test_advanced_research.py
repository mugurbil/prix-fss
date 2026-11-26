#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for PriX's advanced research diagnostics and PyTorch 2.x importer.

Covers:
  1. `estimate_training_cost` (exact symbolic vs real training parity,
     forward/backward/optimizer phase split, frozen LoRA-style params,
     multi-mode comparison).
  2. `diff_gradients` (parameter-by-parameter MPC vs float64 JAX gradients).
  3. `estimate_generation_cost` (exact symbolic vs real `CachedDecoderLM`
     prefill + decode parity, KV-cache memory, and speculative decoding model).
  4. `optimize_protocols` (automated mixed-protocol per-layer assignment).
  5. `from_torch_export` & `from_pytorch(..., backend="auto")` on modern
     PyTorch 2.x layers (`RMSNorm`, `scaled_dot_product_attention`, GQA, SiLU).
"""

import copy
import json

import jax.numpy as jnp
import numpy as np
import pytest

import prix
import prix.communicator as comm
from prix.dealer.base import reset_preproc_stats
from prix.diagnostics import breakdown
from prix.diagnostics import diff_gradients
from prix.diagnostics import estimate_generation_cost
from prix.diagnostics import estimate_training_cost
from prix.diagnostics import meta_init
from prix.diagnostics import optimize_protocols
from prix.nn import GELU
from prix.nn import CachedDecoderLM
from prix.nn import LayerNorm
from prix.nn import Linear
from prix.nn import Sequential


def _fixed_mlp():
    """Deterministic small MLP with repeatable weights across calls."""
    m = Sequential(Linear(6, 8), GELU(), Linear(8, 4))
    rng = np.random.default_rng(123)
    for mod in m.modules():
        if isinstance(mod, Linear):
            w = rng.normal(0.0, 0.3, size=mod.weight.shape).astype(np.float32)
            mod.set_parameter("weight", jnp.asarray(w))
            if "bias" in mod._parameters:
                b = rng.normal(0.0, 0.05, size=mod.bias.shape).astype(
                    np.float32
                )
                mod.set_parameter("bias", jnp.asarray(b))
    m.eval()
    return m


# ---------------------------------------------------------------------------
# 1. Symbolic training cost & exact parity with real training step
# ---------------------------------------------------------------------------


def test_estimate_training_cost_exact_parity_and_lora_freeze():
    """`estimate_training_cost` matches real fwd+bwd+SGD rounds and bytes."""
    model = _fixed_mlp()
    x_np = np.linspace(-0.8, 0.8, 12, dtype=np.float32).reshape(2, 6)

    est = estimate_training_cost(
        model,
        x_np.shape,
        optimizer="sgd",
        optimizer_kwargs={"lr": 0.05},
        mode="spline",
        network="wan",
        hardware="cpu",
        steady_state=True,
    )
    assert est.forward["rounds"] > 0
    assert est.backward["rounds"] > 0
    assert est.rounds == (
        est.forward["rounds"] + est.backward["rounds"] + est.opt["rounds"]
    )
    assert est.est_comm_ms is not None and est.est_comm_ms > 0
    assert est.est_compute_ms is not None and est.est_compute_ms > 0
    assert est.est_total_ms == pytest.approx(
        est.est_comm_ms + est.est_compute_ms
    )
    assert "forward" in est.summary()
    assert r"\toprule" in est.to_latex()
    assert json.loads(est.to_json())["rounds"] == est.rounds

    # Verify exact steady-state parity against a real training step (step 1).
    def _train_worker():
        m = copy.deepcopy(model)
        m.train(True)
        m.make_private(src=0)
        opt = prix.optim.SGD(m.parameters(), lr=0.05)
        x = prix.array(x_np, src=0)
        # Step 0 transitions parameters to dynamic Beaver shares (steady state).
        opt.zero_grad()
        (m(x).square().mean()).backward()
        opt.step()

        # Step 1: steady-state training step.
        c = comm.get()
        c.reset_communication_stats()
        reset_preproc_stats()
        with breakdown(root=m) as bd:
            opt.zero_grad()
            loss = m(x).square().mean()
            loss.backward()
            opt.step()
        if c.get_rank() == 0:
            return (
                bd.result.total.rounds,
                bd.result.total.online_bytes,
                bd.result.total.preproc_bytes_l128,
            )
        return None

    real_r, real_b, real_p = prix.simulate(
        _train_worker, world_size=2, mode="spline", seed=1
    )
    assert est.rounds == real_r
    assert est.online_bytes == real_b
    assert abs(est.preproc_bytes_l128 - real_p) <= 1.0

    # Frozen base weights (`respect_requires_grad=True`) reduce backward cost.
    m_frozen = copy.deepcopy(model)
    m_frozen[0]._requires_grad["weight"] = False
    m_frozen[0]._requires_grad["bias"] = False
    est_frozen = estimate_training_cost(
        m_frozen,
        x_np.shape,
        optimizer="sgd",
        mode="spline",
        respect_requires_grad=True,
    )
    assert est_frozen.frozen_params > 0
    assert est_frozen.trainable_params < est.trainable_params
    assert est_frozen.online_bytes < est.online_bytes

    # Multi-mode training comparison.
    mrep = estimate_training_cost(
        model,
        x_np.shape,
        optimizer="adam",
        modes=["spline", "curl"],
        network="wan",
    )
    assert mrep["spline"].opt["rounds"] > 0
    assert "spline" in mrep.summary()


# ---------------------------------------------------------------------------
# 2. Gradient divergence vs float64 JAX autodiff
# ---------------------------------------------------------------------------


def test_diff_gradients_matches_float64_reference():
    """`diff_gradients` computes accurate per-parameter grad diffs vs JAX."""
    x_np = np.linspace(-0.75, 0.75, 12, dtype=np.float32).reshape(2, 6)
    rep = diff_gradients(
        _fixed_mlp,
        lambda: x_np,
        mode="spline",
        reference_dtype="float64",
        seed=4,
    )
    assert len(rep) == 4  # 2 Linear layers x (weight, bias)
    assert rep.max_grad_err < 5e-2
    assert rep.first_divergence(max_abs=0.1) is None
    for gd in rep.grads:
        assert gd.cos_sim > 0.99
    assert "Gradient Diff" in rep.summary()
    parsed = json.loads(rep.to_json())
    assert len(parsed["grads"]) == 4


# ---------------------------------------------------------------------------
# 3. LLM generation, KV-cache & speculative decoding symbolic cost model
# ---------------------------------------------------------------------------


def test_estimate_generation_cost_parity_and_speculative():
    """`estimate_generation_cost` matches `CachedDecoderLM` & models spec."""
    target = CachedDecoderLM(
        vocab_size=16, dim=16, n_layers=2, n_heads=2, ffn_dim=32, n_kv_heads=1
    )
    draft = CachedDecoderLM(
        vocab_size=16, dim=16, n_layers=1, n_heads=2, ffn_dim=16, n_kv_heads=1
    )
    target.eval()
    draft.eval()

    est = estimate_generation_cost(
        target,
        prompt_len=4,
        gen_len=3,
        batch_size=1,
        mode="spline",
        network="wan",
        hardware="cpu",
        include_argmax=False,
        last_only=True,
        draft_model=draft,
        gamma=2,
        accept_rate=0.8,
    )
    assert est.prefill.rounds > 0
    assert est.decode.rounds > 0
    assert est.kv_cache_bytes == 2 * 2 * 1 * (4 + 3) * 1 * 8 * 8
    assert est.ttft_ms > 0
    assert est.tpot_ms > 0
    assert est.tokens_per_sec > 0
    assert est.speculative is not None
    assert est.speculative["expected_accepted"] > 1.0
    assert "Speculative" in est.summary()
    assert r"\toprule" in est.to_latex()
    assert json.loads(est.to_json())["total_rounds"] == est.total_rounds

    # Verify exact steady-state parity against real CachedDecoderLM passes.
    prompt_np = np.ones((1, 4, 16), dtype=np.float32) * 0.1
    step_np = np.ones((1, 1, 16), dtype=np.float32) * 0.1

    def _gen_worker():
        m = copy.deepcopy(target).make_private(src=0)
        p_arr = prix.array(prompt_np, src=0)
        s_arr = prix.array(step_np, src=0)
        # Warmup absorbs one-time static masked-weight setup openings.
        warm_cache = m.init_cache()
        m(p_arr, kv_cache=warm_cache, last_only=True)

        c = comm.get()
        c.reset_communication_stats()
        reset_preproc_stats()
        cache = m.init_cache()
        with breakdown(root=m) as bd_pre:
            m(p_arr, kv_cache=cache, last_only=True)
        with breakdown(root=m) as bd_dec:
            m(s_arr, kv_cache=cache)
            m(s_arr, kv_cache=cache)
        if c.get_rank() == 0:
            return (
                bd_pre.result.total.rounds,
                bd_pre.result.total.online_bytes,
                bd_dec.result.total.rounds,
                bd_dec.result.total.online_bytes,
            )
        return None

    pre_r, pre_b, dec_r, dec_b = prix.simulate(
        _gen_worker, world_size=2, mode="spline", seed=2
    )
    assert est.prefill.rounds == pre_r
    assert est.prefill.online_bytes == pre_b
    assert est.decode.rounds == dec_r
    assert est.decode.online_bytes == dec_b

    # Long gen_len=64 uses fast affine interpolation under meta_init.
    with meta_init():
        big = CachedDecoderLM(
            vocab_size=256, dim=64, n_layers=4, n_heads=4, ffn_dim=128
        )
    mrep = estimate_generation_cost(
        big,
        prompt_len=32,
        gen_len=64,
        modes=["spline", "sigma"],
        network="wan",
    )
    assert mrep["spline"].decode.rounds > 0
    assert "TTFT" in mrep.summary()


# ---------------------------------------------------------------------------
# 4. Automated mixed-protocol search
# ---------------------------------------------------------------------------


def test_optimize_protocols_synthesizes_mixed_plan():
    """`optimize_protocols` reduces cost within the target error budget."""
    model = Sequential(
        Linear(6, 8),
        LayerNorm(8),
        GELU(),
        Linear(8, 8),
        GELU(),
        Linear(8, 4),
    )
    rng = np.random.default_rng(7)
    for mod in model.modules():
        if isinstance(mod, Linear):
            w = rng.normal(0.0, 0.3, size=mod.weight.shape).astype(np.float32)
            mod.set_parameter("weight", jnp.asarray(w))
    model.eval()
    x_np = np.linspace(-0.8, 0.8, 12, dtype=np.float32).reshape(2, 6)

    plan = optimize_protocols(
        model,
        x_np,
        base_mode="spline",
        candidate_modes=("poly", "sigma"),
        objective="preproc_bytes_l128",
        max_abs_err=0.1,
        apply=True,
        seed=0,
    )
    assert plan.optimized_metric <= plan.baseline_metric
    assert plan.optimized_max_err <= 0.1
    assert plan.improvement_ratio >= 1.0
    assert "Mixed-Protocol Plan" in plan.summary()
    parsed = json.loads(plan.to_json())
    assert parsed["applied"] is True
    # Applied assignments set `_mode_override` on chosen submodules.
    for path, (m_name, _ov) in plan.assignments.items():
        sub = dict(model.named_modules())[path]
        assert sub._mode_override[0] == m_name


# ---------------------------------------------------------------------------
# 5. PyTorch 2.x `torch.export` importer
# ---------------------------------------------------------------------------


def test_from_torch_export_modern_sdpa_rmsnorm_silu():
    """`from_torch_export` converts SDPA + RMSNorm + SiLU accurately."""
    torch = pytest.importorskip("torch")
    import torch.nn as tnn
    import torch.nn.functional as tfn

    class ModernAttnBlock(tnn.Module):
        def __init__(self):
            super().__init__()
            self.norm = tnn.RMSNorm(8)
            self.qkv = tnn.Linear(8, 24)
            self.out = tnn.Linear(8, 8)

        def forward(self, x):
            h = self.norm(x)
            # Shape-dependent control flow breaks torch.fx.symbolic_trace,
            # exercising `from_pytorch(..., backend="auto")` fallback to
            # `torch.export`.
            if x.shape[1] > 1:
                q, k, v = self.qkv(h).chunk(3, dim=-1)
            else:
                q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(x.shape[0], x.shape[1], 2, 4).transpose(1, 2)
            k = k.view(x.shape[0], x.shape[1], 2, 4).transpose(1, 2)
            v = v.view(x.shape[0], x.shape[1], 2, 4).transpose(1, 2)
            a = tfn.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(x.shape[0], x.shape[1], 8)
            return self.out(tfn.silu(a))

    torch.manual_seed(0)
    t_mod = ModernAttnBlock().eval()
    x_torch = torch.randn(2, 4, 8)
    with torch.no_grad():
        expected = t_mod(x_torch).numpy()

    # Test explicit `from_torch_export` and `from_pytorch(..., backend="auto")`.
    prix_mod = prix.nn.from_torch_export(t_mod, x_torch)
    plain_got = np.asarray(prix_mod(jnp.asarray(x_torch.numpy())))
    np.testing.assert_allclose(plain_got, expected, atol=1e-4)

    # Auto-fallback via from_pytorch succeeds on this non-FX-traceable block.
    prix_auto = prix.nn.from_pytorch(t_mod, x_torch)
    auto_got = np.asarray(prix_auto(jnp.asarray(x_torch.numpy())))
    np.testing.assert_allclose(auto_got, expected, atol=1e-4)

    # Run privately under MPC via prix.simulate() and check numerical fidelity!
    x_np = x_torch.numpy()

    def _mpc_worker():
        priv = copy.deepcopy(prix_mod).make_private(src=0)
        y = priv(prix.array(x_np, src=0))
        out = np.asarray(y.reconstruct(), dtype=np.float64)
        return out if comm.get().get_rank() == 0 else None

    mpc_got = prix.simulate(_mpc_worker, world_size=2, mode="spline", seed=0)
    np.testing.assert_allclose(mpc_got, expected, atol=5e-2)

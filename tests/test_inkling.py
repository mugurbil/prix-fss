#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 Mini (`inkling2_loop`) parity, MPC, and benchmark tests."""

import functools
import unittest

import numpy as np

import prix


def _run(fn, mode="spline", timeout=900):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        return prix.run(fn, world_size=2, timeout=timeout)


def _build_layer(layer_idx, cfg_kw=None, seed=0):
    import jax.numpy as jnp

    from examples.llms.models import inkling
    import prix.nn.base as mod

    mod._PARAM_KEY = None
    c = inkling.tiny(**(cfg_kw or {}))
    blk = inkling.InklingDecoderLayer(c, layer_idx=layer_idx)
    blk.mlp.set_parameter(
        "e_score_correction_bias",
        jnp.asarray(np.linspace(-0.2, 0.2, c.n_experts), jnp.float32),
    )
    x = (
        np.random.default_rng(seed)
        .normal(0.0, 0.5, size=(1, 6, c.dim))
        .astype(np.float32)
    )
    return blk, x


def _layer_party(layer_idx, cfg_kw=None):
    blk, x = _build_layer(layer_idx, cfg_kw=cfg_kw)
    ref = np.asarray(blk(x))
    blk.make_private(src=0)
    y = np.asarray(blk(prix.array(x, src=1)).reconstruct())
    return y, ref


def _loop_model_party():
    import jax.numpy as jnp

    from examples.llms.models import inkling
    import prix.nn.base as mod

    mod._PARAM_KEY = None
    c = inkling.tiny()
    mdl = inkling.InklingTextModel(c)
    for lay in mdl.layers:
        # Spread router logits across experts so top-k choices stay separated
        # over the 16-layer loop under degree-1 spline approximation error.
        lay.mlp.set_parameter(
            "e_score_correction_bias",
            jnp.asarray(np.linspace(-0.4, 0.4, c.n_experts), jnp.float32),
        )
    # Use non-zero query/message weights so AttnRes and MessageGate are active.
    rng = np.random.default_rng(7)
    mdl.message_input.set_parameter(
        "query",
        jnp.asarray(
            rng.normal(0.0, 0.2, mdl.message_input.query.shape), jnp.float32
        ),
    )
    mdl.final_input.set_parameter(
        "query",
        jnp.asarray(
            rng.normal(0.0, 0.2, mdl.final_input.query.shape), jnp.float32
        ),
    )
    x = rng.normal(0.0, 0.5, size=(1, 6, c.dim)).astype(np.float32)
    ref = np.asarray(mdl(x))
    mdl.make_private(src=0)
    y = np.asarray(mdl(prix.array(x, src=1)).reconstruct())
    return y, ref


def _routing_party():
    blk, x = _build_layer(1)
    out = {}
    blk.make_private(src=0)
    xe = prix.array(x, src=1)
    out["oblivious"] = np.asarray(blk(xe).reconstruct())
    blk.mlp.routing = "revealed"
    out["revealed"] = np.asarray(blk(xe).reconstruct())
    out["mask"] = blk.mlp.last_mask
    blk.mlp.routing, blk.mlp.expert_chunk = "oblivious", 2
    out["chunked"] = np.asarray(blk(xe).reconstruct())
    blk.mlp.expert_chunk, blk.mlp.topk_method = None, "argmax"
    out["argmax"] = np.asarray(blk(xe).reconstruct())
    return out


def _disk_loader_party(tmp_dir):
    import dataclasses
    import os

    import jax.numpy as jnp
    import torch

    from examples.llms.models import inkling

    c = inkling.tiny(
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        swa_n_heads=4,
        swa_n_kv_heads=2,
        swa_head_dim=8,
        moe_ffn_dim=16,
        n_experts=4,
        top_k=2,
    )
    g = torch.Generator().manual_seed(3)
    w13 = torch.randint(0, 256, (4, 32, 16), generator=g, dtype=torch.uint8)
    s13 = (torch.randn((4, 32, 2), generator=g) * 0.2).to(torch.float8_e4m3fn)
    a13 = torch.rand((4,), generator=g) * 0.5 + 0.1
    d13 = torch.tensor([6.0 * 448.0])
    w2 = torch.randint(0, 256, (4, 32, 8), generator=g, dtype=torch.uint8)
    s2 = (torch.randn((4, 32, 1), generator=g) * 0.2).to(torch.float8_e4m3fn)
    a2 = torch.rand((4,), generator=g) * 0.5 + 0.1
    d2 = torch.tensor([6.0 * 448.0])

    specs = {
        "w13_weight": (w13, "U8"),
        "w13_weight_scale": (s13.view(torch.uint8), "F8_E4M3"),
        "w13_weight_amax": (a13, "F32"),
        "w13_weight_outer_scale_denominator": (d13, "F32"),
        "w2_weight": (w2, "U8"),
        "w2_weight_scale": (s2.view(torch.uint8), "F8_E4M3"),
        "w2_weight_amax": (a2, "F32"),
        "w2_weight_outer_scale_denominator": (d2, "F32"),
    }
    ef = {}
    for k, (t, dt) in specs.items():
        path = os.path.join(tmp_dir, f"{k}.bin")
        t.numpy().tofile(path)
        ef[k] = {
            "safetensors": False,
            "path": path,
            "shape": list(t.shape),
            "dtype": dt,
        }
    loader = inkling.DiskExpertLoader(ef, c)
    blk = inkling.InklingDecoderLayer(
        dataclasses.replace(c, expert_chunk=2, expert_loader=loader),
        layer_idx=0,
    )
    blk.mlp.set_parameter(
        "e_score_correction_bias",
        jnp.asarray(np.linspace(-0.2, 0.2, c.n_experts), jnp.float32),
    )
    x = (
        np.random.default_rng(4)
        .normal(0.0, 0.5, size=(1, 6, c.dim))
        .astype(np.float32)
    )
    ref = np.asarray(blk(x))
    blk.make_private(src=0)
    y = np.asarray(blk(prix.array(x, src=1)).reconstruct())
    return y, ref


class TestInklingMPC(unittest.TestCase):
    def test_disk_expert_loader_spline(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            y, ref = _run(functools.partial(_disk_loader_party, tmp), "spline")
        np.testing.assert_allclose(
            y,
            ref,
            atol=3e-2 * (1.0 + np.abs(ref).max()),
            err_msg="spline/disk_expert_loader",
        )

    def test_sliding_and_full_layers_spline(self):
        for layer_idx in (0, 1, 5):
            y, ref = _run(functools.partial(_layer_party, layer_idx), "spline")
            np.testing.assert_allclose(
                y,
                ref,
                atol=3e-2 * (1.0 + np.abs(ref).max()),
                err_msg=f"spline/layer={layer_idx}",
            )

    def test_full_looped_model_spline(self):
        y, ref = _run(_loop_model_party, "spline")
        np.testing.assert_allclose(
            y,
            ref,
            atol=5e-2 * (1.0 + np.abs(ref).max()),
            err_msg="spline/full_looped_model",
        )

    def test_sliding_layer_crypten(self):
        y, ref = _run(functools.partial(_layer_party, 1), "crypten")
        np.testing.assert_allclose(
            y,
            ref,
            atol=5e-2 * (1.0 + np.abs(ref).max()),
            err_msg="crypten/layer=1",
        )

    def test_oblivious_revealed_chunked_agree(self):
        out = _run(_routing_party, "spline")
        ref = out["oblivious"]
        for k in ("revealed", "chunked", "argmax"):
            np.testing.assert_allclose(
                out[k],
                ref,
                atol=3e-2 * (1.0 + np.abs(ref).max()),
                err_msg=k,
            )
        self.assertEqual(out["mask"].sum(), 6 * 2)  # 6 tokens x top-2


def _hf_parity_party():
    import jax.numpy as jnp
    import torch
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopTextModel,
    )

    from examples.llms.models import inkling
    from examples.llms.models.hf_weights import set_weights

    torch.manual_seed(0)
    c = inkling.tiny()
    hc = inkling.hf_config(c)
    hc._attn_implementation = "eager"
    hf_mdl = Inkling2LoopTextModel(hc).eval()
    with torch.no_grad():
        for p in hf_mdl.parameters():
            p.uniform_(-0.3, 0.3)
        for name, buf in hf_mdl.named_buffers():
            if "e_score" in name:
                buf.uniform_(-0.1, 0.1)
    sd = {k: v.detach().float().numpy() for k, v in hf_mdl.state_dict().items()}
    prix_mdl = set_weights(
        inkling.InklingTextModel(c), inkling.hf_model_weights(sd, c)
    )
    x = (
        np.random.default_rng(0)
        .normal(0.0, 0.6, size=(1, 7, c.dim))
        .astype(np.float32)
    )
    with torch.no_grad():
        ref = hf_mdl(
            inputs_embeds=torch.from_numpy(x), use_cache=False
        ).last_hidden_state.numpy()
    got = np.asarray(prix_mdl(jnp.asarray(x)))
    return float(np.abs(got - ref).max()), float(np.abs(got - ref).mean())


try:
    import torch  # noqa: F401
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: F401
        Inkling2LoopTextModel,
    )

    HAVE_HF_INKLING = True
except ImportError:
    HAVE_HF_INKLING = False


@unittest.skipUnless(
    HAVE_HF_INKLING, "needs torch + transformers with inkling2_loop"
)
class TestMatchesTransformers(unittest.TestCase):
    def test_plaintext_looped_model_matches_hf_inkling2_loop(self):
        max_err, mae = prix.run(_hf_parity_party, world_size=1, timeout=600)
        self.assertLess(max_err, 1e-4, f"max_err={max_err}, mae={mae}")

    def test_dequantize_experts_matches_transformers(self):
        import torch
        from transformers.core_model_loading import (
            Inkling2LoopDequantizeExperts,
        )
        from transformers.core_model_loading import Interleave

        from examples.llms.models import inkling

        g = torch.Generator().manual_seed(0)
        # NVFP4 + interleave (w13_weight layout: E=4, rows=16, cols_packed=16)
        w4 = torch.randint(0, 256, (4, 16, 16), generator=g, dtype=torch.uint8)
        s4 = torch.randn((4, 16, 2), generator=g).to(torch.float8_e4m3fn)
        amax = torch.rand((4,), generator=g) + 0.1
        denom = torch.tensor([6.0 * 448.0])
        got4 = inkling.dequantize_experts(
            w4, s4, amax=amax, outer_scale_denom=denom, interleave=True
        )
        op = Inkling2LoopDequantizeExperts()
        src = ["w", "s", "a", "d"]
        raw = op.convert(
            {"w": w4, "s": s4, "a": amax, "d": denom}, src, ["out"]
        )["out"]
        ref4 = Interleave(dim=1).convert({"out": raw}, ["out"], ["out"])["out"]
        # transformers outputs bf16 by default when model=None; compare in bf16
        torch.testing.assert_close(got4.bfloat16(), ref4, atol=0, rtol=0)

        # MXFP8 (w2_weight layout: E=4, rows=16, cols=32)
        w8 = torch.randn((4, 16, 32), generator=g).to(torch.float8_e4m3fn)
        s8 = torch.randint(120, 134, (4, 16, 1), generator=g, dtype=torch.uint8)
        got8 = inkling.dequantize_experts(w8, s8, interleave=False)
        ref8 = op.convert({"w": w8, "s": s8}, src, ["out"])["out"]
        torch.testing.assert_close(got8.bfloat16(), ref8, atol=0, rtol=0)


class TestInklingBenchmarkRegistration(unittest.TestCase):
    def test_registered_in_benchmark_fss_modes(self):
        import os
        import sys

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(root, "benchmarks"))
        import benchmark_fss_modes as bfm

        for name in (
            "inkling2_mini",
            "inkling2_mini_full_attn",
            "inkling2_tiny_loop",
        ):
            self.assertIn(name, bfm.MODERN_BLOCKS)
        self.assertEqual(
            bfm._LAYER_PLAN["inkling2_mini"]["n_logical_layers"], 48
        )
        self.assertEqual(
            bfm._LAYER_PLAN["inkling2_mini"]["n_physical_layers"], 24
        )


if __name__ == "__main__":
    unittest.main()

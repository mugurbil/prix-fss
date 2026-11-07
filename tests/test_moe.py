#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Secure top-k, MLA attention, and mixture of experts."""

import functools
import unittest

import numpy as np

import prix


def _plain_topk(s, k):
    n = s.shape[-1]
    idx = np.arange(n)
    beats = (s[..., None, :] > s[..., :, None]) | (
        (s[..., None, :] == s[..., :, None]) & (idx[None, :] < idx[:, None])
    )
    return (beats.sum(-1) < k).astype(np.float32)


def _topk_party():
    rng = np.random.default_rng(0)
    s = rng.uniform(-2, 2, size=(5, 8)).astype(np.float32)
    s[0, 3] = s[0, 5] = s[0, 6] = 1.5  # exact ties
    s[1, :] = 0.25  # all equal
    x = prix.array(s, src=0)
    out = {}
    for method in ("pairwise", "argmax"):
        for k in (1, 2, 7):
            out[(method, k)] = np.asarray(
                x.topk_mask(k, dim=-1, method=method).reconstruct()
            )
    out["dim0"] = np.asarray(x.topk_mask(2, dim=0).reconstruct())
    return s, out


def _run(fn, mode="crypten", timeout=900):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        return prix.run(fn, world_size=2, timeout=timeout)


class TestTopK(unittest.TestCase):
    def test_topk_mask(self):
        for mode in ("crypten", "default"):
            s, out = _run(_topk_party, mode)
            for (method, k), m in [
                (key, v) for key, v in out.items() if key != "dim0"
            ]:
                ref = _plain_topk(s, k)
                if method == "pairwise":  # exact tie-breaking by index
                    np.testing.assert_array_equal(
                        np.round(m), ref, err_msg=f"{mode}/{method}/k={k}"
                    )
                else:
                    # argmax breaks ties at random: check count and maxima.
                    mr = np.round(m)
                    np.testing.assert_array_equal(
                        mr.sum(-1),
                        np.full(5, k),
                        err_msg=f"{mode}/{method}/k={k}",
                    )
                    for r in range(5):
                        kth = np.sort(s[r])[::-1][k - 1]
                        self.assertTrue(
                            np.all(s[r][mr[r] > 0] >= kth - 1e-4),
                            f"{mode}/{method}/k={k}/row{r}",
                        )
            np.testing.assert_array_equal(
                np.round(out["dim0"]),
                _plain_topk(s.T, 2).T,
                err_msg=f"{mode}/dim0",
            )


def _block(cfg_kw, layer, seed=0):
    import jax.numpy as jnp

    from examples.llms.models import moe
    import prix.nn.module as mod

    mod._PARAM_KEY = None
    c = moe.tiny(**cfg_kw)
    blk = moe.MoEBlock(c, layer=layer)
    if (
        not blk.dense
    ):  # spread the router logits so that the top-k choice is well separated
        blk.mlp.set_parameter(
            "e_score_correction_bias",
            jnp.asarray(np.linspace(-0.2, 0.2, c.n_experts), jnp.float32),
        )
    x = (
        np.random.default_rng(seed)
        .normal(size=(1, 6, c.dim))
        .astype(np.float32)
    )
    return blk, x


def _private_vs_plain_party(cfg_kw, layer):
    blk, x = _block(cfg_kw, layer)
    ref = np.asarray(blk(x))
    blk.make_private(src=0)
    y = np.asarray(blk(prix.array(x, src=1)).reconstruct())
    return y, ref


class TestMoEBlock(unittest.TestCase):
    def _check(self, cfg_kw, layer, mode, tol):
        y, ref = _run(
            functools.partial(_private_vs_plain_party, cfg_kw, layer), mode
        )
        np.testing.assert_allclose(
            y,
            ref,
            atol=tol * (1 + np.abs(ref).max()),
            err_msg=f"{cfg_kw}/{layer}/{mode}",
        )

    def test_moe_layer_crypten(self):
        self._check({}, 1, "crypten", 3e-2)

    def test_moe_layer_default(self):
        self._check({}, 1, "default", 5e-2)

    def test_q_lora_and_dense_layer(self):
        self._check({"q_lora_rank": 6}, 0, "crypten", 3e-2)
        self._check({"q_lora_rank": 6}, 1, "crypten", 3e-2)

    def test_yarn(self):
        yarn = {
            "type": "yarn",
            "factor": 4.0,
            "beta_fast": 1.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16,
        }
        self._check({"yarn": yarn}, 1, "crypten", 3e-2)


def _routing_party():
    blk, x = _block({}, 1)
    out = {}
    blk.make_private(src=0)
    xe = prix.array(x, src=1)
    out["oblivious"] = np.asarray(blk(xe).reconstruct())
    blk.mlp.routing = "revealed"
    out["revealed"] = np.asarray(blk(xe).reconstruct())
    out["mask"] = blk.mlp.last_mask
    blk.mlp.routing, blk.mlp.expert_chunk = "oblivious", 3
    out["chunked"] = np.asarray(blk(xe).reconstruct())
    blk.mlp.expert_chunk, blk.mlp.topk_method = None, "argmax"
    out["argmax"] = np.asarray(blk(xe).reconstruct())
    return out


class TestRouting(unittest.TestCase):
    def test_oblivious_revealed_chunked_agree(self):
        out = _run(_routing_party)
        ref = out["oblivious"]
        for k in ("revealed", "chunked", "argmax"):
            np.testing.assert_allclose(
                out[k], ref, atol=2e-2 * (1 + np.abs(ref).max()), err_msg=k
            )
        self.assertEqual(out["mask"].sum(), 6 * 2)  # 6 tokens x top-2


def _grad_party():
    import jax
    import jax.numpy as jnp

    blk, x = _block({}, 1)
    slots = [
        (m, k) for _, m in blk.named_modules() for k in list(m._parameters)
    ]
    plain = [jnp.asarray(m._parameters[k]) for m, k in slots]
    c = np.random.default_rng(5).uniform(-1, 1, size=x.shape).astype(np.float32)

    def f(params):
        for (m, k), v in zip(slots, params, strict=True):
            m._parameters[k] = v
        return jnp.sum(blk(jnp.asarray(x, jnp.float64)) * c)

    ref = [
        np.asarray(g)
        for g in jax.grad(f)([p.astype(jnp.float64) for p in plain])
    ]
    for (m, k), v in zip(slots, plain, strict=True):
        m._parameters[k] = v
    blk.make_private(src=0).train()
    (blk(prix.array(x, src=1)) * c).sum().backward()
    # The expert-bias only moves the (non-differentiable) top-k choice, so it
    # gets no gradient.
    got = [
        None
        if m._parameters[k].grad is None
        else np.asarray(m._parameters[k].grad.reconstruct())
        for m, k in slots
    ]
    return [f"{type(m).__name__}.{k}" for m, k in slots], got, ref


class TestMoEGradients(unittest.TestCase):
    def test_gradients_match_jax(self):
        names, got, ref = _run(_grad_party)
        for n, g, r in zip(names, got, ref, strict=True):
            if g is None:
                self.assertEqual(float(np.abs(r).max()), 0.0, n)
                continue
            np.testing.assert_allclose(
                g, r, atol=5e-2 * (1 + np.abs(r).max()), err_msg=n
            )


def _hf_party():
    import jax.numpy as jnp
    import torch
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3DecoderLayer,
    )
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3RotaryEmbedding,
    )

    from examples.llms.models import moe
    from examples.llms.models.hf_weights import set_weights

    torch.manual_seed(0)
    errs = {}
    for ql in (None, 6):
        for layer in (0, 1):
            c = moe.tiny(q_lora_rank=ql)
            hc = moe.hf_config(c, n_layers=2)
            hc._attn_implementation = "eager"
            L = DeepseekV3DecoderLayer(hc, layer).eval()
            with torch.no_grad():
                for p in L.parameters():
                    p.uniform_(-0.4, 0.4)
                for n, b in L.named_buffers():
                    if "e_score" in n:
                        b.uniform_(-0.1, 0.1)
            sd = {k: v.detach().numpy() for k, v in L.state_dict().items()}
            blk = set_weights(
                moe.MoEBlock(c, layer=layer), moe.hf_layer_weights(sd, c)
            )
            x = (
                np.random.default_rng(0)
                .normal(size=(1, 7, c.dim))
                .astype(np.float32)
            )
            pos = torch.arange(7)[None]
            cos, sin = DeepseekV3RotaryEmbedding(hc)(torch.from_numpy(x), pos)
            mask = torch.full((7, 7), float("-inf")).triu(1)[None, None]
            with torch.no_grad():
                ref = L(
                    torch.from_numpy(x),
                    attention_mask=mask,
                    position_embeddings=(cos, sin),
                    position_ids=pos,
                )
                ref = (ref[0] if isinstance(ref, tuple) else ref).numpy()
            errs[(ql, layer)] = float(
                np.abs(np.asarray(blk(jnp.asarray(x))) - ref).max()
            )
    return errs


try:
    import torch  # noqa: F401
    from transformers import DeepseekV3Config  # noqa: F401

    HAVE_HF = True
except ImportError:
    HAVE_HF = False


@unittest.skipUnless(HAVE_HF, "needs torch + transformers")
class TestMatchesTransformers(unittest.TestCase):
    def test_plaintext_block_matches_deepseek_v3_layer(self):
        errs = prix.run(_hf_party, world_size=1, timeout=600)
        for key, e in errs.items():
            self.assertLess(e, 1e-3, key)


if __name__ == "__main__":
    unittest.main()

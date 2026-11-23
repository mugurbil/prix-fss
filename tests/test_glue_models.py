#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.models.bert import BertForSequenceClassification
from prix.models.modern import ViTClassifier


def test_bert_sequence_classification_mask_and_hidden_states():
    """Verifies plaintext and private BertForSequenceClassification."""
    key = jax.random.PRNGKey(0)
    raw_emb = jax.random.normal(key, (2, 6, 16), dtype=jnp.float32) * 0.2
    # Sample 0 has 6 valid tokens; Sample 1 has 3 valid tokens and 3 padded
    mask = jnp.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=jnp.int32)

    # Modify padded positions of Sample 1 and verify plaintext output is
    # invariant to padded tokens
    raw_emb_perturbed = raw_emb.at[1, 3:, :].set(99.0)

    mdl = BertForSequenceClassification(
        vocab_size=32,
        emb_size=16,
        seq_len=8,
        n_heads=2,
        n_layers=2,
        num_labels=3,
    )
    logits_a, hs_a = mdl.forward_from_embeddings(
        raw_emb, attention_mask=mask, return_hidden_states=True
    )
    logits_b, _ = mdl.forward_from_embeddings(
        raw_emb_perturbed, attention_mask=mask, return_hidden_states=True
    )
    assert logits_a.shape == (2, 3)
    assert len(hs_a) == 2
    assert float(jnp.max(jnp.abs(logits_a[1] - logits_b[1]))) < 1e-5

    weights = {
        k: np.asarray(v, dtype=np.float32) for k, v in mdl.named_parameters()
    }

    def _worker():
        prix.set_mode("fusefss")
        m = BertForSequenceClassification(
            vocab_size=32,
            emb_size=16,
            seq_len=8,
            n_heads=2,
            n_layers=2,
            num_labels=3,
        )
        for k, v in weights.items():
            *mods, pname = k.split(".")
            sub = m
            for part in mods:
                sub = sub[int(part)] if part.isdigit() else getattr(sub, part)
            sub.set_parameter(pname, jnp.asarray(v, dtype=jnp.float32))
        m.make_private()
        x_enc = prix.array(raw_emb, src=0)
        out_enc, hs_enc = m.forward_from_embeddings(
            x_enc, attention_mask=mask, return_hidden_states=True
        )
        return np.asarray(out_enc.reconstruct()), [
            np.asarray(h.reconstruct()) for h in hs_enc
        ]

    mpc_logits, mpc_hs = prix.run(_worker, world_size=2)
    assert mpc_logits.shape == (2, 3)
    assert len(mpc_hs) == 2
    assert np.max(np.abs(mpc_logits - np.asarray(logits_a))) < 0.05


def test_vit_classifier_plaintext_and_private():
    """Verifies ViTClassifier forward pass and hidden states in CPU and MPC."""
    key = jax.random.PRNGKey(7)
    x = jax.random.normal(key, (2, 5, 16), dtype=jnp.float32) * 0.2
    mdl = ViTClassifier(dim=16, n_heads=2, ffn_dim=32, n_layers=2, num_labels=4)
    logits_plain, hs_plain = mdl(x, return_hidden_states=True)
    assert logits_plain.shape == (2, 4)
    assert len(hs_plain) == 2

    weights = {
        k: np.asarray(v, dtype=np.float32) for k, v in mdl.named_parameters()
    }

    def _worker():
        prix.set_mode("fusefss")
        m = ViTClassifier(
            dim=16, n_heads=2, ffn_dim=32, n_layers=2, num_labels=4
        )
        for k, v in weights.items():
            *mods, pname = k.split(".")
            sub = m
            for part in mods:
                sub = sub[int(part)] if part.isdigit() else getattr(sub, part)
            sub.set_parameter(pname, jnp.asarray(v, dtype=jnp.float32))
        m.make_private()
        out_enc, hs_enc = m(prix.array(x, src=0), return_hidden_states=True)
        return np.asarray(out_enc.reconstruct()), len(hs_enc)

    mpc_logits, n_hs = prix.run(_worker, world_size=2)
    assert mpc_logits.shape == (2, 4)
    assert n_hs == 2
    assert np.max(np.abs(mpc_logits - np.asarray(logits_plain))) < 0.05


def test_real_model_notebook_imports_and_calibration_call():
    """Verifies notebook 04's imports and its calibrate_norm_prescale call."""
    import importlib
    import json
    import os
    import re

    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "examples",
        "04_real_model_accuracy.ipynb",
    )
    with open(path) as f:
        nb = json.load(f)
    src = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    imports = re.findall(
        r"^from (prix\.models\.[\w.]+) import (\w+)$", src, re.M
    )
    assert imports
    assert "from examples." not in src
    for mod, name in imports:
        assert hasattr(importlib.import_module(mod), name), (mod, name)
    assert "calibrate_norm_prescale(" in src

    # The notebook calibrates on raw embeddings with (emb, None, mask).
    mdl = BertForSequenceClassification(
        vocab_size=32, emb_size=16, seq_len=8, n_heads=2, n_layers=1
    )
    emb = np.full((2, 6, 16), 40.0, dtype=np.float32)
    emb[:, :, ::2] *= -1
    mask = np.ones((2, 6), dtype=np.int32)
    report = prix.nn.calibrate_norm_prescale(mdl, emb, None, mask)
    assert report and all(len(v) == 2 for v in report.values())

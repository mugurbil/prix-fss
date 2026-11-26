#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
New features across configurations: bundle replay, autograd and MoE
routing under each dealer (simulated / online), party count (2 / 3) and
kernel path (fused on-device / host), in a Beaver mode and an FSS mode. One
small workload per configuration, compared with plaintext.
"""

import functools
import os
import unittest

import numpy as np

import prix

# (mode, dealer, world_size, fused); FSS modes are 2-party only.
# A `<preset>_prob` mode runs the preset with probabilistic TruncPr for
# products and LUT indices (benchmarks/variants_ablation.py), so TruncPr
# keeps feature coverage next to the presets' standard Step-ARS.
CONFIGS = [
    ("crypten", "simulated", 2, "0"),
    ("crypten", "online", 2, "1"),
    ("crypten", "online", 3, "0"),
    ("crypten_prob", "simulated", 3, "0"),
    ("crypten_prob", "online", 2, "1"),
    ("crypten_prob", "online", 3, "0"),
    ("curl", "simulated", 2, "1"),
    ("curl", "online", 3, "0"),
    ("curl_prob", "online", 2, "0"),
    ("fusefss", "simulated", 2, "1"),
    ("fusefss", "online", 2, "0"),
    ("sigma", "online", 2, "1"),
    ("wave", "online", 2, "0"),
]

# Per-config overrides. Curl's `prob` LUT indexing rounds each table index up
# at random (Curl's boundary error), so two runs of the same softmax differ
# by up to ~0.3; exact indexing (the preset's) makes runs repeatable, which
# lets replay be checked against a direct run, so curl_prob keeps it and
# takes only TruncPr products. Curl's own accuracy is covered by
# tests/test_mode_ranges.py and tests/test_regressions.py.
_PROB = {"truncation": "prob", "lut_indexing": "prob"}
MODE_CFG = {
    "crypten_prob": {"encoder": _PROB},
    "curl_prob": {"encoder": {"truncation": "prob"}},
}

# "forward" and "grad" and "moe" are errors against plaintext; "replay" is the
# difference between a replayed and a direct MPC run (truncation noise only).
TOL = {"forward": 0.02, "replay": 5e-3, "grad": 0.02, "moe": 0.05}
# Curl's coarse tables (exp: 2^5 bior2.2 entries on [-64, 0)) give a
# repeatable softmax error of ~0.06 under exact indexing.
MODE_TOL = {"curl": {"forward": 0.1}, "curl_prob": {"forward": 0.1}}


def _workload(fused):
    import jax
    import jax.numpy as jnp

    import prix.dealer as dealer
    import prix.nn as nn
    import prix.nn.base as mod

    os.environ["PRIX_FUSED_KERNELS"] = fused
    mod._PARAM_KEY = None
    rng = np.random.default_rng(0)
    x_np = rng.uniform(-1, 1, size=(4, 8)).astype(np.float32)
    out = {}

    # 1. Replay of a small MLP forward pass.
    mlp = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 4))
    ref = np.asarray(mlp(jnp.asarray(x_np)))
    mlp.make_private(src=0)
    x = prix.array(x_np, src=1)

    def step():
        return np.asarray(mlp(x).softmax(dim=-1).reconstruct())

    direct = step()
    pre = dealer.record(step)
    with dealer.replay(pre):
        y = step()
    e = np.exp(ref - ref.max(-1, keepdims=True))
    out["forward"] = float(np.abs(direct - e / e.sum(-1, keepdims=True)).max())
    out["replay"] = float(np.abs(y - direct).max())

    # 2. One autograd step: gradient of sum(relu(x W)) w.r.t. W.
    w_np = rng.uniform(-1, 1, size=(8, 3)).astype(np.float32)
    w = prix.array(w_np, src=0, requires_grad=True)
    (x @ w).relu().sum().backward()
    g_ref = np.asarray(
        jax.grad(lambda ww: jnp.sum(jax.nn.relu(jnp.asarray(x_np) @ ww)))(
            jnp.asarray(w_np)
        )
    )
    out["grad"] = float(np.abs(np.asarray(w.grad.reconstruct()) - g_ref).max())

    # 3. A tiny MoE layer with oblivious top-2 routing.
    moe = nn.MoE(8, 4, 2, 6, n_shared=1, routed_scale=1.5)
    moe.set_parameter(
        "e_score_correction_bias",
        jnp.asarray([0.3, -0.1, 0.2, -0.3], jnp.float32),
    )
    ref = np.asarray(moe(jnp.asarray(x_np)))
    moe.make_private(src=0)
    out["moe"] = float(np.abs(np.asarray(moe(x).reconstruct()) - ref).max())
    return out


class TestFeatureMatrix(unittest.TestCase):
    def test_configs(self):
        bad = []
        for mode, dlr, ws, fused in CONFIGS:
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode.removesuffix("_prob"))
                for section, values in MODE_CFG.get(mode, {}).items():
                    getattr(prix.cfg, section).update(values)
                prix.cfg.mpc.dealer = dlr
                prix.cfg.mpc.simulated_dealer = (
                    dlr == "simulated"
                )  # the simulated dealer is an explicit opt-in
                r = prix.run(
                    functools.partial(_workload, fused),
                    world_size=ws,
                    timeout=900,
                )
            tag = f"{mode}/{dlr}/{ws}pc/fused={fused}"
            for k, tol in {**TOL, **MODE_TOL.get(mode, {})}.items():
                if not r[k] <= tol:
                    bad.append(f"{tag}: {k} error {r[k]:.3g} > {tol}")
        self.assertFalse(bad, "\n".join(bad))


if __name__ == "__main__":
    unittest.main()

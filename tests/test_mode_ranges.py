#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Every nonlinearity in every mode, on the input range the docs promise it is
accurate on (docs/modes_and_configuration.md, section 5). Catches silent
regressions and docs/code drift: if a function is wrong inside its documented
range, either the code or the docs must change.
"""

import functools
import math
import os
import unittest

import numpy as np

# Heavy matrix tests run in the full CI job (PRIX_SLOW_TESTS=1) and locally
# by default.
slow = unittest.skipIf(
    os.environ.get("PRIX_SLOW_TESTS", "1") == "0",
    "slow test (PRIX_SLOW_TESTS=0)",
)

MODES = (
    "default",
    "wave",
    "wave_paper",
    "sigma",
    "sigma_paper",
    "curl",
    "curl_paper",
    "poly",
    "shaft",
    "shaft_paper",
    "crypten",
    "crypten_paper",
    "fission",
)

# function -> (Array call, exact reference, default grid)
FUNCS = {
    "exp": (lambda a: a.exp(), np.exp, (-8.0, 0.0)),
    "log": (lambda a: a.log(), np.log, (1.0, 50.0)),
    "reciprocal": (lambda a: a.reciprocal(), lambda x: 1 / x, (1.0, 50.0)),
    "inv_sqrt": (
        lambda a: a.inv_sqrt(),
        lambda x: 1 / np.sqrt(x),
        (0.05, 50.0),
    ),
    "sigmoid": (
        lambda a: a.sigmoid(),
        lambda x: 1 / (1 + np.exp(-x)),
        (-8.0, 8.0),
    ),
    "tanh": (lambda a: a.tanh(), np.tanh, (-6.0, 6.0)),
    "erf": (lambda a: a.erf(), np.vectorize(math.erf), (-4.0, 4.0)),
    "gelu": (
        lambda a: a.gelu(),
        lambda x: 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2))),
        (-6.0, 6.0),
    ),
    "silu": (lambda a: a.silu(), lambda x: x / (1 + np.exp(-x)), (-8.0, 8.0)),
    "relu": (lambda a: a.relu(), lambda x: np.maximum(x, 0), (-8.0, 8.0)),
}

# Documented range restrictions ("Known limits" in the docs): mode -> {fn: grid}
RANGES = {
    "sigma": {},  # SIGMA's 13-bit float rsqrt covers every positive input
    "sigma_paper": {},  # f = 12, 50-bit comparisons; same float rsqrt
    "wave": {},  # range-extended inv_sqrt
    "wave_paper": {
        "inv_sqrt": (0.05, 15.9)
    },  # Wave has no range extension: Curl's [0, 16) table
    "curl": {
        "inv_sqrt": (0.05, 15.9),
        "gelu": (-7.5, 7.5),
    },  # PriX's Curl tables: [0, 16) and [-8, 8) (top bin wraps)
    "curl_paper": {
        "inv_sqrt": (0.05, 1.9),
        "gelu": (-3.5, 3.5),
    },  # Curl's published tables: [0, 2) and |x| < 4
    "crypten": {
        "erf": (-1.6, 1.6),
        "gelu": (-2.5, 2.5),
        "inv_sqrt": (0.15, 50.0),
    },  # Taylor erf; NR inv_sqrt
    "crypten_paper": {
        "erf": (-1.6, 1.6),
        "gelu": (-2.5, 2.5),
        "inv_sqrt": (0.15, 50.0),
    },
    "poly": {"inv_sqrt": (0.15, 50.0)},
    "shaft": {
        "sigmoid": (-6.0, 6.0),
        "tanh": (-4.0, 4.0),
        "inv_sqrt": (0.15, 50.0),
    },
    "shaft_paper": {
        "sigmoid": (-6.0, 6.0),
        "tanh": (-4.0, 4.0),
        "inv_sqrt": (0.15, 50.0),
    },
}

# Worst-case absolute error allowed per function inside its range; looser per
# mode where the docs state a coarser approximation (curl exp near 0, poly
# fits within ~0.02, shaft Fourier ringing).
TOL = {
    "exp": 0.02,
    "log": 0.05,
    "reciprocal": 0.02,
    "inv_sqrt": 0.02,
    "sigmoid": 0.02,
    "tanh": 0.03,
    "erf": 0.03,
    "gelu": 0.03,
    "silu": 0.03,
    "relu": 1e-3,
}
MODE_TOL = {
    "curl_paper": {
        "exp": 0.7,
        "gelu": 0.2,
        "silu": 0.5,
        "erf": 0.05,
        "inv_sqrt": 0.2,
        "reciprocal": 0.06,
    },  # 2^7-entry reciprocal
    "curl": {
        "exp": 0.7,
        "gelu": 0.2,
        "silu": 0.5,
        "erf": 0.05,
        "inv_sqrt": 0.2,
    },
    "poly": {"log": 0.05, "tanh": 0.03},
    "shaft": {"sigmoid": 0.1, "tanh": 0.15, "erf": 0.1, "log": 0.05},
    "shaft_paper": {"sigmoid": 0.1, "tanh": 0.15, "erf": 0.1, "log": 0.05},
    "sigma": {
        "sigmoid": 0.05,
        "tanh": 0.1,
        "erf": 0.08,
        "inv_sqrt": 0.05,
        "log": 0.15,
        "reciprocal": 0.04,
    },
    "sigma_paper": {
        "sigmoid": 0.05,
        "tanh": 0.1,
        "erf": 0.08,
        "inv_sqrt": 0.05,
        "log": 0.15,
        "reciprocal": 0.04,
    },
    "wave": {"silu": 0.05},
    "wave_paper": {"silu": 0.05},
    "crypten": {"erf": 0.05, "gelu": 0.05, "log": 0.05},
    "crypten_paper": {"erf": 0.05, "gelu": 0.05, "log": 0.05},
}

# Input std of the LayerNorm check. Curl's published inv_sqrt table stops at 2,
# so row variances must stay below it.
LN_STD = {"curl_paper": 0.5}
SOFTMAX_TOL = {
    "curl_paper": 0.15
}  # Curl's 32-entry exp table on [-64, 64), as in test_numerics


def _grid(mode, fn):
    lo, hi = RANGES.get(mode, {}).get(fn, FUNCS[fn][2])
    return np.linspace(lo, hi, 129).astype(np.float32)


def _party(mode):
    import prix

    out = {}
    for name, (call, _, _) in FUNCS.items():
        out[name] = np.asarray(
            call(prix.array(_grid(mode, name))).reconstruct(), np.float64
        )
    rng = np.random.default_rng(0)
    s = rng.normal(0, 2.0, size=(4, 32)).astype(np.float32)
    out["softmax"] = (
        np.asarray(prix.array(s).softmax(dim=-1).reconstruct(), np.float64),
        s,
    )
    ln = rng.normal(0.5, LN_STD.get(mode, 2.0), size=(4, 64)).astype(np.float32)
    out["layernorm"] = (
        np.asarray(prix.array(ln).layernorm().reconstruct(), np.float64),
        ln,
    )
    return out


@slow
class TestModeRanges(unittest.TestCase):
    def _mode(self, mode):
        import prix

        with prix.cfg.temp_override(
            {"mpc.allow_insecure_truncation": True}
            if mode in ("crypten_paper", "shaft_paper")
            else {}
        ):
            res = prix.run(
                functools.partial(_party, mode),
                world_size=2,
                mode=mode,
                timeout=900,
            )
        bad = []
        for name, (_, ref, _) in FUNCS.items():
            x = _grid(mode, name).astype(np.float64)
            err = np.abs(res[name] - ref(x)).max()
            tol = MODE_TOL.get(mode, {}).get(name, TOL[name])
            if not err <= tol:
                bad.append(
                    f"{name}: worst error {err:.3g} > {tol} "
                    f"on [{x[0]:.3g}, {x[-1]:.3g}]"
                )
        got, s = res["softmax"]
        e = np.exp(s - s.max(-1, keepdims=True))
        err = np.abs(got - e / e.sum(-1, keepdims=True)).max()
        if not err <= SOFTMAX_TOL.get(mode, 0.06):
            bad.append(f"softmax: {err:.3g}")
        got, ln = res["layernorm"]
        m, v = ln.mean(-1, keepdims=True), ln.var(-1, keepdims=True)
        tol_ln = 0.02
        err = np.abs(got - (ln - m) / np.sqrt(v + 1e-5)).max()
        if not err <= tol_ln:
            bad.append(f"layernorm: {err:.3g}")
        self.assertFalse(bad, f"{mode}: " + "; ".join(bad))


for _m in MODES:
    setattr(TestModeRanges, f"test_{_m}", lambda self, m=_m: self._mode(m))


if __name__ == "__main__":
    unittest.main()

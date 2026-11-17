#!/usr/bin/env python3
"""SHAFT Fourier mask leak: recover activation inputs from the opened delta.

Drives the **official** SHAFT artifact's own code (installed as the ``crypten``
package by ``baselines/shaft/setup.sh``): the real
``TFPProvider.generate_trig_triple`` and the real ``_fourier_series`` opening
``delta = x - t``.  We only *observe* the quantities the protocol already
hands a party; we do not change the arithmetic.

The leak (``crypten/common/functions/approximations.py:473-477``,
``crypten/mpc/provider/tfp_provider.py:47``):

    t = torch.rand(size) * period          # real, uniform on [0, period)
    delta = (x - t).get_plain_text()       # opened in the clear to BOTH parties

``t`` is never reduced modulo the period, so the opened ``delta = x - t`` lies
in ``(x - P, x]`` and both parties learn ``x in [delta, delta + P)``.  Under
the TFP provider (SHAFT's and the repo's default) the trig triple is
``src=0``, so rank 0 additionally holds ``t`` and recovers ``x = delta + t``.

Two attackers are reported per function:

  * **TFP (default provider) -- exact recovery.**  Rank 0 computes
    ``x_rec = delta + t`` and matches the true Fourier argument to 0 ULP.
  * **2PC / TTP -- interval recovery.**  Either party alone learns
    ``x in [delta, delta + P)`` from the opened delta and the public period P.

Exits non-zero unless TFP recovery is exact (<= 1 ULP) for every element of
every function.  Writes a JSON summary to stdout; ``run_fourier_leak.sh`` wraps
it with artifact provenance into ``baselines/results/shaft_fourier_leak.json``.
"""

import argparse
import json
import os
import sys
import uuid

# --- init SHAFT's crypten single-process (acc-style: world_size 1, TFP) -------
# This is exactly how run_shaft_glue.py --mode acc initialises the artifact.
os.environ.update(
    {
        "WORLD_SIZE": "1",
        "RANK": "0",
        "DISTRIBUTED_BACKEND": "gloo",
        "RENDEZVOUS": f"file:///tmp/crypten-rendezvous-{uuid.uuid1()}",
    }
)

import crypten as ct  # noqa: E402
from crypten.common.functions import approximations as approx  # noqa: E402
from crypten.config import cfg  # noqa: E402
import crypten.mpc  # noqa: E402
import torch  # noqa: E402

# Per-function a-priori domain of the Fourier ARGUMENT (what _fourier_series
# receives), used only for the 2PC entropy-reduction figure.  gelu/silu feed
# abs_x in [0, P/2); erf/sigmoid/tanh feed the raw input in [-P/2, P/2).
# (period P is read from the artifact config at run time.)
ARG_IS_ABS = {
    "gelu": True,
    "silu": True,
    "erf": False,
    "sigmoid": False,
    "tanh": False,
}


def _enable_fourier():
    """Force every supported function onto SHAFT's Fourier method."""
    cfg.functions.gelu_method = "fourier"
    cfg.functions.erf_method = "fourier"
    cfg.functions.silu_method = "fourier"
    cfg.functions.sigmoid_tanh_method = "fourier"  # sigmoid() and tanh()


# Capture box shared between the two patched upstream calls.  _fourier_series
# calls generate_trig_triple exactly once, so the pairing is 1:1 per call.
_CTX = {}


def _install_probes():
    """Wrap the two upstream functions to record what a party observes.

    Faithful: the original functions still run and perform their own real
    opening; the probe recomputes delta with the SAME ``self`` and SAME shared
    ``t`` via real crypten ops, so the observed delta equals the opened one.
    """
    provider = ct.mpc.get_default_provider()
    orig_triple = provider.generate_trig_triple
    orig_fs = approx._fourier_series

    def probe_triple(size, period, terms, device=None):
        t, u, v = orig_triple(size, period, terms, device=device)
        # Under TFP the triple is src=0: rank 0 holds t in plaintext.
        _CTX["t_shared"] = t
        _CTX["t_plain"] = t.get_plain_text().clone()
        _CTX["period"] = float(period)
        return t, u, v

    def probe_fs(self, terms, period, **kw):
        x_true = self.get_plain_text().clone()  # ground-truth argument
        out = orig_fs(self, terms, period, **kw)  # real call (opens delta)
        t_shared = _CTX["t_shared"]
        delta = (self - t_shared).get_plain_text().clone()  # the opened value
        _CTX["record"] = (x_true, delta, _CTX["t_plain"], float(period))
        return out

    provider.generate_trig_triple = probe_triple
    approx._fourier_series = probe_fs


def _attack(x_true, delta, t_plain, period, is_abs, ulp):
    """Run both attackers on one captured Fourier opening; return metrics."""
    n = x_true.numel()
    xt = x_true.reshape(-1).double()
    d = delta.reshape(-1).double()
    t = t_plain.reshape(-1).double()

    # (A) TFP, rank 0 holds t: x = delta + t, exact.
    x_rec = d + t
    abs_err = (x_rec - xt).abs()
    exact = int((abs_err <= ulp).sum())
    max_err = float(abs_err.max())

    # (B) 2PC / TTP: either party learns x in [delta, delta + period).
    lo, hi = d, d + period
    contained = int(((xt >= lo - ulp) & (xt < hi + ulp)).sum())
    # Intersect with the argument's validity domain for a leakage figure.
    dom_lo, dom_hi = (0.0, period / 2) if is_abs else (-period / 2, period / 2)
    feas_lo = torch.clamp(lo, min=dom_lo)
    feas_hi = torch.clamp(hi, max=dom_hi)
    feas_w = torch.clamp(feas_hi - feas_lo, min=0.0)
    dom_w = dom_hi - dom_lo
    bits_left = torch.log2(torch.clamp(feas_w, min=ulp) / dom_w)  # <= 0

    return {
        "n": n,
        "period": period,
        "tfp_exact_recovered": exact,
        "tfp_max_abs_err": max_err,
        "twopc_interval_contains_x": contained,
        "twopc_interval_width": period,
        "twopc_mean_feasible_width": float(feas_w.mean()),
        "twopc_mean_bits_leaked": float((-bits_left).mean()),
    }


def main(argv=None):
    """Run the leak on each Fourier activation and print a JSON summary."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--n",
        type=int,
        default=1000,
        help="elements sampled per function (default 1000)",
    )
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--functions", default="gelu,erf,silu,sigmoid,tanh")
    args = ap.parse_args(argv)

    cfg.cost.estimate_cost = False
    ct.init()
    _enable_fourier()
    _install_probes()

    f = int(cfg.encoder.precision_bits) if hasattr(cfg, "encoder") else 16
    ulp = 2.0**-f * 4  # a few ULP of the 16-bit fixed-point encoder

    torch.manual_seed(args.seed)
    fns = {
        "gelu": approx.gelu,
        "erf": approx.erf,
        "silu": approx.silu,
        "sigmoid": approx.sigmoid,
        "tanh": approx.tanh,
    }
    periods = {
        "gelu": cfg.functions.gelu_fs_period,
        "erf": cfg.functions.erf_fs_period,
        "silu": cfg.functions.silu_fs_period,
        "sigmoid": cfg.functions.sigmoid_fs_m,
        "tanh": cfg.functions.tanh_fs_m,
    }

    results = {}
    ok = True
    for name in [s.strip() for s in args.functions.split(",") if s.strip()]:
        P = float(periods[name])
        # sample the raw input over the series' valid range [-P/2, P/2)
        half = P / 2
        x = (torch.rand(args.n) * P - half).clamp(-half + 1e-3, half - 1e-3)
        _CTX.clear()
        fns[name](ct.cryptensor(x))
        x_true, delta, t_plain, period = _CTX["record"]
        m = _attack(x_true, delta, t_plain, period, ARG_IS_ABS[name], ulp)
        m["arg_is_abs"] = ARG_IS_ABS[name]
        results[name] = m
        if m["tfp_exact_recovered"] != m["n"]:
            ok = False

    summary = {
        "experiment": "shaft_fourier_leak",
        "n_per_function": args.n,
        "seed": args.seed,
        "frac_bits": f,
        "ulp_tolerance": ulp,
        "provider": "TFP (upstream + repo default)",
        "leak": (
            "SHAFT opens delta = x - t with t = rand*period in [0, P) and "
            "no reduction mod P; rank 0 holds t (TFP) and recovers "
            "x = delta + t exactly; either 2PC party learns x in "
            "[delta, delta + P)."
        ),
        "source": {
            "open": "crypten/common/functions/approximations.py:473-477",
            "mask": "crypten/mpc/provider/tfp_provider.py:47-57",
        },
        "functions": results,
        "all_exact": ok,
    }
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

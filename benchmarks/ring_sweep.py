# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Ring-width study (plan WP-0): could PriX run over Z_{2^32} vs Z_{2^64}?

For every mode and fixed-point precision f, runs the paper's sublayers and one
BERT-base block (L = 128) with the ring probe enabled (prix/ringprobe.py). The
probe reconstructs every value at the sites where a k-bit ring would first
break (TruncPr inputs, local truncation inputs, comparison inputs, LUT /
Truncate-Reduce inputs) and counts violations for k = 32. Accuracy is measured
in the 64-bit ring at precision f, which is exactly what a 32-bit ring would
compute whenever the violation count is zero.

Timings and rounds are NOT meaningful here (the probe adds openings).

Usage (from the repository root):
    # All modes, f in 16,12,10,8:
    JAX_PLATFORMS=cpu python benchmarks/ring_sweep.py
    # Subset of modes and precisions:
    JAX_PLATFORMS=cpu python benchmarks/ring_sweep.py \
        --modes default,shaft --precisions 16,12
Writes benchmarks/results/ring_sweep.json (override with --out).
"""

import os

# Must be set before prix is imported (here and in the parties).
os.environ["PRIX_RING_PROBE"] = "1"

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import erf  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from benchmark_fss_modes import TransformerBlock  # noqa: E402
import provenance  # noqa: E402

import prix  # noqa: E402
from prix.config import cfg  # noqa: E402
from prix.diagnostics import ringprobe  # noqa: E402
import prix.nn as nn  # noqa: E402

# variant -> (mode, config overrides).
VARIANTS = {
    "spline": ("spline", {}),
    "wave": ("wave", {}),
    "grotto": ("grotto", {}),
    "sigma": ("sigma", {}),
    "fusefss": ("fusefss", {}),
    "step": ("step", {}),
    "curl": ("curl", {}),
    "shaft": ("shaft", {}),
    "poly": ("poly", {}),
    "crypten": ("crypten", {}),
}


def _err(got, ref):
    got = np.asarray(got, dtype=np.float64)
    return {
        "mae": float(np.mean(np.abs(got - ref))),
        "max_err": float(np.max(np.abs(got - ref))),
    }


def _measure(name, fn, ref):
    ringprobe.reset()
    try:
        out = fn()
        res = _err(out.reconstruct(), ref)
    except Exception as e:  # noqa: BLE001 (wrapped value can raise)
        res = {"error": f"{type(e).__name__}: {e}"[:300]}
    res["probe"] = ringprobe.stats()
    return name, res


def worker(args):
    """Run ring-probe accuracy measurements for one variant and precision."""
    if len(args) == 3:
        variant, f, seq = args
        fss_prg = fss_prg_rounds = prng = None
    else:
        variant, f, seq, fss_prg, fss_prg_rounds, prng = args
    if variant in VARIANTS:
        mode, overrides = VARIANTS[variant]
    else:
        from variants_ablation import ABLATION_VARIANTS

        mode, overrides, _ = ABLATION_VARIANTS[variant]
    prix.set_mode(mode)
    if any(x is not None for x in (fss_prg, fss_prg_rounds, prng)):
        from benchmark_fss_modes import _resolve_fss_prg

        from prix.runtime.jit import sync_prng_mode

        if fss_prg:
            cfg.mpc.fss_prg = _resolve_fss_prg(fss_prg)
        if fss_prg_rounds is not None:
            cfg.mpc.fss_prg_rounds = int(fss_prg_rounds)
        if prng:
            cfg.mpc.prng = prng
        sync_prng_mode()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.encoder.precision_bits = int(f)
    rng = np.random.RandomState(42)
    out = {}

    g_np = rng.uniform(-3.5, 3.5, size=(1, seq, 3072)).astype(np.float32)
    g64 = g_np.astype(np.float64)
    k, v = _measure(
        "gelu",
        lambda: prix.array(g_np, src=0).gelu(),
        0.5 * g64 * (1.0 + erf(g64 / np.sqrt(2.0))),
    )
    out[k] = v

    s_np = rng.uniform(-4.0, 4.0, size=(1, 12, seq, seq)).astype(np.float32)
    e = np.exp(s_np.astype(np.float64) - s_np.max(axis=-1, keepdims=True))
    k, v = _measure(
        "softmax",
        lambda: prix.array(s_np, src=0).softmax(axis=-1),
        e / e.sum(axis=-1, keepdims=True),
    )
    out[k] = v

    l_np = rng.normal(0.0, 1.0, size=(1, seq, 768)).astype(np.float32)
    ln = nn.LayerNorm(768)
    ln.make_private()
    l64 = l_np.astype(np.float64)
    k, v = _measure(
        "layernorm",
        lambda: ln(prix.array(l_np, src=0)),
        (l64 - l64.mean(-1, keepdims=True))
        / np.sqrt(l64.var(-1, keepdims=True) + 1e-5),
    )
    out[k] = v

    np.random.seed(123)
    blk = TransformerBlock(768, 12, 3072)
    x_np = rng.normal(0.0, 0.5, size=(1, seq, 768)).astype(np.float32)
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        ref = np.asarray(blk(x_np), dtype=np.float64)
    blk.make_private()
    k, v = _measure(
        "bert_base_block", lambda: blk(prix.array(x_np, src=0)), ref
    )
    out[k] = v
    out["_env"] = provenance.variant_env(
        extra={
            "variant": variant,
            "precision_bits": int(f),
            "seq": int(seq),
        }
    )
    return out


def _git_commit():
    try:
        return subprocess.check_output(
            [
                "git",
                "-C",
                os.path.dirname(HERE),
                "rev-parse",
                "--short",
                "HEAD",
            ],
            text=True,
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def parse_args(argv=None):
    """Parse CLI arguments for the ring-width sweep driver."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--modes", default=",".join(VARIANTS))
    p.add_argument("--precisions", default="16,12,10,8")
    p.add_argument("--seq", type=int, default=128)
    p.add_argument(
        "--fss-prg",
        default=os.environ.get("FSS_PRG"),
        help="override cfg.mpc.fss_prg (auto|aes128|chacha)",
    )
    p.add_argument(
        "--fss-prg-rounds",
        type=int,
        default=None,
        help="override cfg.mpc.fss_prg_rounds (12 or 20)",
    )
    p.add_argument(
        "--prng",
        default=os.environ.get("PRNG"),
        help=("override cfg.mpc.prng (auto|aes128|chacha12|siphash24)"),
    )
    p.add_argument(
        "--ignore-load",
        action="store_true",
        help="accepted for run_studies.sh compatibility (accuracy-only sweep)",
    )
    p.add_argument(
        "--out", default=os.path.join(HERE, "results", "ring_sweep.json")
    )
    return p.parse_args(argv)


def main(argv=None):
    """Run the ring-width sweep CLI across modes and precisions."""
    a = parse_args(argv)

    # Explicit opt-in to the simulated dealer (accuracy sweep).
    provenance.use_simulated_dealer()
    modes = [m for m in a.modes.split(",") if m]
    precs = [int(x) for x in a.precisions.split(",") if x]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    git = provenance.git_info()
    for m in modes:
        for f in precs:
            print(f"--- {m} f={f}", flush=True)
            r = prix.run(
                worker,
                (m, f, a.seq, a.fss_prg, a.fss_prg_rounds, a.prng),
                world_size=2,
                timeout=3600,
            )
            res.setdefault(m, {})[str(f)] = r
            blk = r["bert_base_block"]
            viol = {t: s.get("viol_k32") for t, s in blk["probe"].items()}
            print(
                f"    block MAE {blk.get('mae', blk.get('error'))}  "
                f"k32 violations {viol}",
                flush=True,
            )
            res["_env"] = {
                "git_commit": _git_commit(),
                "git": git,
                "cpu": provenance.cpu_model(),
                "seq": a.seq,
                "ring_bits_probed": list(ringprobe.RING_BITS),
                "host": platform.node(),
                "jax": __import__("jax").__version__,
                "python": platform.python_version(),
                "loadavg_1m": os.getloadavg()[0],
                "timestamp": datetime.datetime.now().isoformat(
                    timespec="seconds"
                ),
            }
            os.makedirs(os.path.dirname(a.out), exist_ok=True)
            json.dump(res, open(a.out, "w"), indent=1)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()

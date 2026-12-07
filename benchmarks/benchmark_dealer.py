#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline phase with a real dealer (prix.dealer).

Measures what it costs to generate, ship, and load the correlated randomness of
one Transformer block, next to the online phase it enables.

For each protocol mode and block (2 parties, CPU), a dealer process generates
`--n` bundles from the block's public trace and streams them over PriX's TCP
transport; the parties then run the block online from the bundles. Reported per
block (one inference):

  trace_s                 recording the public request trace (once per model and
                          shape)
  gen_s                   dealer time to generate all parties' material for one
                          inference (each configuration runs one extra,
                          unreported warm-up inference)
  bundle_mb_1p            bytes actually shipped to ONE party (expanded
                          material, pickle-free .npz)
  key_mb_1p / _l128       the seed-compressed size a dealer could send instead
                          (prix.dealer accounting; lambda = 128 for FSS
                          seeds), for comparison with SIGMA
  setup_mb_1p             masked-weight setup shipped once per model (shares of
                          b, |W| words)
  recv_s                  transfer + deserialization of one bundle at a party
  prepare_s               local masked-weight conversion of one bundle (untimed
                          online)
  online_s, rounds, online_mb_1p   the online phase (replay), same protocol as
                                   --online-only
  mae                     block error vs. float64

Every run uses cryptographic PRNGs (defaulting to `cfg.mpc.prng="auto"`,
`cfg.mpc.fss_prg="auto"`, i.e., AES-128-NI on x86_64 CPUs with AES-NI or
ChaCha12 / SipHash-2-4 elsewhere); the dealer refuses anything else. Network
settings (`--net
local,lan,wan`) use `prix.run(network=...)` (the TCP transport's emulation),
which applies to the dealer's transfer and the online phase alike.

Usage:
  python benchmarks/benchmark_dealer.py --modes spline,sigma \
    --models bert_base --n 3
"""

import argparse
import datetime
import functools
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import model_registry as _reg  # noqa: E402

import prix  # noqa: E402
import prix.nn as nn  # noqa: E402

MODES = {  # key: (preset, overrides)
    "spline": ("spline", {}),
    "fusefss": ("fusefss", {}),
    "sigma": ("sigma", {}),
    "wave": ("wave", {}),
    "grotto": ("grotto", {}),
    "step": ("step", {}),
    "curl": ("curl", {}),
    "shaft": ("shaft", {}),
    "crypten": ("crypten", {}),
}
MODELS = {
    "bert_base": (768, 12, 3072, 128),
    "gpt2_64": (768, 12, 3072, 64),
    "tiny": (64, 2, 256, 16),
}
# prix.run(network=...) profiles: lan 0.5 ms / 1 Gbit/s, wan 20 ms / 100 Mbit/s.
NETS = (
    "local",
    "lan",
    "wan",
)
SECURE = {"mpc.prng": "auto", "mpc.fss_prg": "auto"}


def _load_dealer_workload(model):
    """Build block and return real checkpoint or seeded workload + CPU ref."""
    from benchmark_fss_modes import TransformerBlock
    import jax

    from prix.models.gpt import GPTBlock

    d, h, ffn, L = MODELS[model]
    np.random.seed(123)
    if model.startswith("gpt2"):
        blk = GPTBlock(d, h, approximate_gelu=True)
    else:
        eps = 1e-12 if model.startswith("bert") else 1e-5
        blk = TransformerBlock(d, h, ffn, eps=eps)
    if _reg.has_benchmark_checkpoint(model):
        ckpt = _reg.load_benchmark_checkpoint(model)
        _reg.apply_checkpoint_weights(blk, ckpt)
        x_np = np.asarray(ckpt["x"], dtype=np.float32)
        x_cal = np.asarray(ckpt["x_cal"], dtype=np.float32)
        y_ref = np.asarray(ckpt["y_ref"], dtype=np.float64)
        with jax.default_device(jax.devices("cpu")[0]):
            plain = np.asarray(blk(x_np), dtype=np.float64)
        rel = float(
            np.abs(plain - y_ref).max() / max(float(np.abs(y_ref).max()), 1e-12)
        )
        assert rel < 2e-5, (
            f"{model} dealer plaintext relative parity drift {rel:.3e} >= 2e-5"
        )
        return blk, x_np, x_cal, plain, dict(ckpt["meta"])
    x_np = (
        np.random.default_rng(0)
        .normal(0.0, 0.5, size=(1, L, d))
        .astype(np.float32)
    )
    with jax.default_device(jax.devices("cpu")[0]):
        ref = np.asarray(blk(x_np), dtype=np.float64)
    return blk, x_np, None, ref, None


def _trace_step(model):
    import jax

    blk, x_np, x_cal, _, _ = _load_dealer_workload(model)
    if x_cal is not None:
        with jax.default_device(jax.devices("cpu")[0]):
            nn.calibrate_norm_prescale(blk, x_cal)
    blk.make_private(src=0)
    blk.eval()
    return blk(
        prix.array(np.zeros_like(x_np, dtype=np.float32), src=1)
    ).reconstruct()


def _party(model, n):
    import jax

    import prix.dealer as dealer

    blk, x_np, x_cal, ref, ckpt_meta = _load_dealer_workload(model)
    prescale = {}
    if x_cal is not None:
        with jax.default_device(jax.devices("cpu")[0]):
            prescale = {
                k: int(v[1])
                for k, v in nn.calibrate_norm_prescale(blk, x_cal).items()
                if v[1] > 0
            }
    blk.make_private(src=0)
    blk.eval()
    c = prix.comm.get()
    c.set_verbosity(True)  # rounds / bytes
    t0 = time.perf_counter()
    setup = dealer.receive_setup()
    t_setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    dealer.bind_setup(setup)
    t_bind = time.perf_counter() - t0
    rows = []
    # Inference 0 warms up (JIT compilation) and is not reported.
    for _ in range(n + 1):
        c.barrier()
        t0 = time.perf_counter()
        pre = dealer.receive()
        t_recv = time.perf_counter() - t0
        t0 = time.perf_counter()
        dealer.prepare(pre)
        t_prep = time.perf_counter() - t0
        x = prix.array(x_np, src=1)
        c.barrier()
        c.reset_communication_stats()
        t0 = time.perf_counter()
        with dealer.replay(pre):
            out = blk(x)
            out.share.block_until_ready()
        t_on = time.perf_counter() - t0
        rows.append(
            dict(
                recv_s=t_recv,
                prepare_s=t_prep,
                online_s=t_on,
                rounds=int(c.comm_rounds),
                online_mb_1p=c.comm_bytes / 1e6,
                bundle_mb_1p=pre.nbytes / 1e6,
                gen_s=pre.meta["gen_s"],
            )
        )
        y = np.asarray(out.reconstruct(), dtype=np.float64)
    rows = rows[1:]
    med = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    meta = pre.meta
    diff = np.abs(y - ref)
    mae = float(diff.mean())
    ref_mean = float(np.abs(ref).mean())
    med.update(
        setup_mb_1p=setup.nbytes / 1e6,
        setup_recv_s=t_setup,
        bind_s=t_bind,
        key_mb_1p=meta["key_bytes_1p"] / 1e6,
        key_mb_1p_l128=meta["key_bytes_1p_l128"] / 1e6,
        mae=mae,
        nmae=mae / ref_mean if ref_mean > 0.0 else mae,
    )
    if ckpt_meta is not None:
        med["checkpoint"] = ckpt_meta["repo"]
        med["checkpoint_layer"] = int(ckpt_meta["layer_start"])
        med["prescale"] = prescale
    # Inside the party: the config / PRG that actually ran.
    import provenance

    med["_env"] = provenance.variant_env(extra={"model": model, "n": n})
    return med


def run_one(mode, model, n, net, prg_overrides=None):
    """Trace and run one dealer + online benchmark configuration."""
    import prix.dealer as dealer

    preset, ov = MODES[mode]
    overrides = {**ov, **SECURE, **(prg_overrides or {})}
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(preset)
        for k, v in overrides.items():
            setattr(prix.cfg, k, v)
        t0 = time.perf_counter()
        tr = dealer.trace(functools.partial(_trace_step, model))
        trace_s = time.perf_counter() - t0
        res = prix.run(
            _party,
            model,
            n,
            world_size=2,
            network=None if net == "local" else net,
            dealer=dealer.Job(tr, n=n + 1),
            timeout=7200,
        )
    res.update(trace_s=trace_s, trace_requests=len(tr), net=net, secure=True)
    return res


def main():
    """Run the dealer offline + online benchmark CLI."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--modes",
        default="spline,fusefss,sigma,wave,grotto,step,curl,shaft,crypten",
    )
    ap.add_argument("--models", default="bert_base,gpt2_64")
    ap.add_argument(
        "--n",
        type=int,
        default=3,
        help="inferences (bundles) per configuration; medians reported",
    )
    ap.add_argument(
        "--net",
        default="local",
        help="comma list of local,lan,wan (first mode/model only for lan/wan)",
    )
    ap.add_argument(
        "--prng",
        default="auto",
        help="cryptographic PRNG for shares/triples (default: auto)",
    )
    ap.add_argument(
        "--fss-prg",
        default="auto",
        help="cryptographic PRG for FSS trees (default: auto)",
    )
    ap.add_argument(
        "--fss-prg-rounds",
        type=int,
        default=None,
        help="optional ChaCha round count when --fss-prg chacha is used",
    )
    ap.add_argument("--max-load", type=float, default=2.0)
    ap.add_argument("--ignore-load", action="store_true")
    ap.add_argument(
        "--out", default=os.path.join(HERE, "results", "dealer_cpu.json")
    )
    a = ap.parse_args()
    import provenance

    loadavg_start = provenance.check_load(
        a.max_load, a.ignore_load, what="dealer benchmark"
    )
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    prg_ov = {"mpc.prng": a.prng, "mpc.fss_prg": a.fss_prg}
    if a.fss_prg_rounds is not None:
        prg_ov["mpc.fss_prg_rounds"] = a.fss_prg_rounds
    out = {}
    modes, models, nets = (
        a.modes.split(","),
        a.models.split(","),
        a.net.split(","),
    )
    _reg.ensure_benchmark_checkpoints(models)
    for mode in modes:
        for model in models:
            key = f"{mode}/{model}"
            out[key] = {"secure": run_one(mode, model, a.n, "local", prg_ov)}
            if mode == modes[0] and model == models[0]:
                for net in nets:
                    if net != "local":
                        out[key][f"secure_{net}"] = run_one(
                            mode, model, a.n, net, prg_ov
                        )
            r = out[key]["secure"]
            print(
                f"{key:20s} gen {r['gen_s']:7.2f} s | "
                f"bundle {r['bundle_mb_1p']:8.1f} MB "
                f"(key {r['key_mb_1p_l128']:7.1f} MB) | "
                f"recv {r['recv_s']:6.2f} s | "
                f"online {r['online_s']:6.2f} s, {r['rounds']} rds | "
                f"NMAE {r['nmae']:.2e} (MAE {r['mae']:.1e})",
                flush=True,
            )
    try:
        commit = subprocess.check_output(
            ["git", "-C", HERE, "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        commit = None
    out["_env"] = dict(
        git_commit=commit,
        prix_version=prix.__version__,
        host=platform.node(),
        n=a.n,
        loadavg_1m=os.getloadavg()[0],
        loadavg_start=loadavg_start,
        ignore_load=bool(a.ignore_load),
        python=platform.python_version(),
        timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
        nets=nets,
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

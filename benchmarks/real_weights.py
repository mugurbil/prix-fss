# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Real-weight accuracy (plan WP-M / RQ2): one layer of each released checkpoint, fed its real input
hidden states (a fixed English passage; a COCO image for ViT), evaluated under every PriX mode and
compared with the layer output computed by Hugging Face `transformers`.

Before any MPC run, the PriX block with the loaded weights must reproduce the `transformers`
output in plaintext (relative error < 1e-5), which validates the loader.

Usage (from the repository root; needs torch, transformers and a HF login for Gemma; MoE checkpoints
are opt-in, e.g. --models moonlight_16b --layers 1 --seq 32):
    JAX_PLATFORMS=cpu python benchmarks/real_weights.py                         # all models, layer 6
    JAX_PLATFORMS=cpu python benchmarks/real_weights.py --models qwen3_06b --layers 2,6,20
Writes benchmarks/results/real_weights_cpu.json (merged into an existing file).
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import prix  # noqa: E402
from prix.config import cfg  # noqa: E402
from benchmark_fss_modes import EXTRA_OVERRIDES, VARIANTS  # noqa: E402
from examples.llms.models.hf_weights import MOE_REPOS, REPOS, build_block, load_layer, load_moe_layer, set_weights  # noqa: E402

# variant -> (mode, lut_indexing, truncation): the FSS-benchmark variants plus the CrypTen-style modes.
ALL_VARIANTS = {k: v[:3] for k, v in VARIANTS.items()}
ALL_VARIANTS.update({"poly": ("poly", None, None), "crypten": ("crypten", None, None)})
DEFAULT_VARIANTS = ["default", "wave_det", "sigma", "sigma_ext", "curl", "shaft", "poly", "crypten"]


def _stats(got, ref):
    err = np.abs(np.asarray(got, np.float64) - ref)
    return {"mae": float(err.mean()), "max_err": float(err.max()), "nmae": float(err.mean() / np.abs(ref).mean()),
            # error on the ordinary tokens only (the first token carries the massive activations)
            "mae_rest": float(err[:, 1:].mean()), "max_err_rest": float(err[:, 1:].max())}


def worker(args):
    name, variant, weights, x, y, meta = args[:6]
    extra = args[6] if len(args) > 6 else {}
    mode, lut, trunc = ALL_VARIANTS[variant]
    prix.set_mode(mode)
    if lut is not None:
        cfg.encoder.lut_indexing = lut
    if trunc is not None:
        cfg.encoder.truncation = trunc
    for k, v in {**EXTRA_OVERRIDES.get(variant, {}), **extra}.items():
        setattr(cfg, k, v)
    if name in MOE_REPOS:  # DeepSeek-V3-family MoE layer (oblivious routing, experts in groups of 16)
        import dataclasses

        from examples.llms.models import moe
        from examples.llms.models.hf_weights import _moe_cfg

        blk = set_weights(moe.MoEBlock(dataclasses.replace(_moe_cfg(name), expert_chunk=16), layer=meta["layer"]), weights)
    else:
        blk = set_weights(build_block(name, meta), weights)
    plain_rel = float(np.abs(np.asarray(blk(x), np.float64) - y).max() / np.abs(y).max())
    if plain_rel > 1e-5:
        return {"error": f"loader mismatch: plaintext relative error {plain_rel:.1e}", "time_s": 0.0, "rounds": 0, "online_bytes_1p": 0.0}
    # Plaintext calibration of LayerNorm/RMSNorm prescaling (a no-op unless |x| > 2^13).
    import prix.nn as nn

    prescale = {k: v[1] for k, v in nn.calibrate_norm_prescale(blk, x).items() if v[1] > 0}
    blk.encrypt()
    c = prix.comm.get()
    c.set_verbosity(True)
    c.reset_communication_stats()
    t = time.perf_counter()
    try:
        out = np.asarray(blk(prix.array(x, src=0)).reconstruct(), np.float64)
        res = _stats(out, y)
    except Exception as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}"[:300]}
    res.update({"time_s": time.perf_counter() - t, "rounds": int(c.comm_rounds), "online_bytes_1p": float(c.comm_bytes),
                "plaintext_rel_err": plain_rel, "norm_prescale_bits": prescale})
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=",".join(REPOS))
    p.add_argument("--layers", default="6")
    p.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--out", default=os.path.join(HERE, "results", "real_weights_cpu.json"))
    a = p.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name in [m for m in a.models.split(",") if m]:
        for layer in [int(v) for v in a.layers.split(",") if v]:
            try:
                loader = load_moe_layer if name in MOE_REPOS else load_layer
                weights, x, y, meta = loader(name, layer, a.seq)
            except Exception as e:  # noqa: BLE001  (e.g. gated checkpoint without access)
                print(f"!!! {name} layer {layer}: cannot load ({type(e).__name__}: {str(e)[:120]})", flush=True)
                continue
            entry = {"meta": meta, "y_max_abs": float(np.abs(y).max()),
                     "y_rms": float(np.sqrt((y ** 2).mean())), "x_max_abs": float(np.abs(x).max()), "variants": {}}
            print(f"=== {name} layer {layer}: |x|max {entry['x_max_abs']:.0f}, |y|max {entry['y_max_abs']:.0f}, rms {entry['y_rms']:.2f}", flush=True)
            for v in [v for v in a.variants.split(",") if v]:
                r = prix.run(worker, (name, v, weights, x, y, meta), world_size=2, start_method="fork", timeout=3600)
                entry["variants"][v] = r
                msg = r.get("error") or f"MAE {r['mae']:.2e} (rest {r['mae_rest']:.2e}) max {r['max_err']:.2e} nMAE {r['nmae']:.1e}"
                print(f"    {v:10s} {msg}  [{r['time_s']:.1f} s, {r['rounds']} rds]", flush=True)
            res.setdefault(name, {})[str(layer)] = entry
            res["_env"] = {"git_commit": subprocess.run(["git", "-C", os.path.dirname(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                           "seq": a.seq, "host": platform.node(), "loadavg_1m": os.getloadavg()[0],
                           "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                           "transformers": __import__("transformers").__version__, "jax": __import__("jax").__version__}
            json.dump(res, open(a.out, "w"), indent=1)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()

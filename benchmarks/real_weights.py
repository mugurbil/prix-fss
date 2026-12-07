# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Real-weight accuracy (plan WP-M / RQ2) on released checkpoints.

Evaluates one layer of each released checkpoint on its real input hidden
states (a fixed English passage; a COCO image for ViT) under every PriX mode
and compares with the layer output computed by Hugging Face `transformers`.

Before any MPC run, the PriX block with the loaded weights must reproduce the
`transformers` output in plaintext (relative error < 2e-5), which validates
the loader.

Measurement protocol:
  * LayerNorm/RMSNorm prescale (a PUBLIC parameter) is calibrated on SEPARATE
    data: the same layer fed a different passage (hf_weights.CALIB_TEXT) or
    image (CALIB_IMAGE_URL), never on the private input that is evaluated.
  * One untimed warm-up run (JIT compilation), then --repeats timed runs; every
    repeat's output is reconstructed and its error recorded (median / p10 / p90
    reported). `--sessions S` pools S independent sessions per variant,
    cyclically shifting variant order across sessions so transient host load
    spikes do not bias adjacent sweep points. By default dealer `Gen` runs
    inline (time includes randomness generation, simulated dealer); with
    --online-only each repeat's randomness is recorded first and only its
    replay is timed.
  * Rounds and the latency floor rounds x RTT for the LAN (1 ms) and WAN
    (40 ms) profiles.

Usage (from the repository root; needs torch, transformers and a HF login for
Gemma; MoE checkpoints are opt-in, e.g. --models moonlight_16b --layers 1
--seq 32):
    # All models, layer 6:
    JAX_PLATFORMS=cpu python benchmarks/real_weights.py
    # Specific model and layers:
    JAX_PLATFORMS=cpu python benchmarks/real_weights.py \
        --models qwen3_06b --layers 2,6,20
Writes benchmarks/results/real_weights_cpu_<cpu>.json (merged into existing).
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import benchmark_fss_modes as bfm  # noqa: E402
from benchmark_fss_modes import EXTRA_OVERRIDES  # noqa: E402,F401
from benchmark_fss_modes import apply_variant  # noqa: E402,F401
from benchmark_fss_modes import variant_spec  # noqa: E402,F401
import model_registry as hf_weights  # noqa: E402
from model_registry import INKLING_REPOS  # noqa: E402
from model_registry import MOE_REPOS  # noqa: E402
from model_registry import REPOS  # noqa: E402
from model_registry import build_block  # noqa: E402
from model_registry import load_inkling_layer  # noqa: E402
from model_registry import load_layer  # noqa: E402
from model_registry import load_moe_layer  # noqa: E402
from model_registry import set_weights  # noqa: E402
import provenance  # noqa: E402

import prix  # noqa: E402

DEFAULT_VARIANTS = [
    "spline",
    "wave",
    "grotto",
    "sigma",
    "fusefss",
    "step",
    "curl",
    "shaft",
    "poly",
    "crypten",
]
RTT_S = bfm.RTT_S  # round-trip times of the emulated lan / wan profiles


def _stats(got, ref):
    err = np.abs(np.asarray(got, np.float64) - ref)
    return {
        "mae": float(err.mean()),
        "max_err": float(err.max()),
        "nmae": float(err.mean() / np.abs(ref).mean()),
        # Error on ordinary tokens (first token carries massive activations).
        "mae_rest": float(err[:, 1:].mean()),
        "max_err_rest": float(err[:, 1:].max()),
    }


def latency_floor(rounds):
    """Propagation latency of `rounds` sequential rounds per profile (s)."""
    return {k: float(rounds) * v for k, v in RTT_S.items()}


def merge_variant_sessions(sess_runs, ref_abs_mean=None):
    """Pool per-repeat samples for one variant across independent sessions."""
    if len(sess_runs) == 1:
        return sess_runs[0]
    for r in sess_runs:
        if r.get("error") or not r.get("time_samples"):
            return r
    out = json.loads(json.dumps(sess_runs[0]))
    sess_times = [float(np.median(r["time_samples"])) for r in sess_runs]
    for r in sess_runs[1:]:
        for k, v in r.items():
            if isinstance(v, list) and (
                k.endswith("_samples")
                or k in ("mae_all", "nmae_all", "max_err_all")
            ):
                out[k] = list(out.get(k, [])) + list(v)
    bfm.summarize(out)
    if ref_abs_mean and ref_abs_mean > 0 and "mae" in out:
        out["nmae"] = float(out["mae"] / ref_abs_mean)
    out["session_time_s"] = sess_times
    env = out.setdefault("_env", {})
    env["sessions"] = len(sess_runs)
    for field, dest in (
        ("cfg_hash", "session_cfg_hashes"),
        ("loadavg", "session_loadavgs"),
        ("loadavg_start", "session_loadavg_starts"),
        ("timestamp", "session_timestamps"),
    ):
        vals = [(r.get("_env") or {}).get(field) for r in sess_runs]
        if any(v is not None for v in vals):
            env[dest] = vals
    return out


def worker(args):
    """Run one real-weight evaluation in a party process.

    args = (name, variant, weights, x, y, meta[, extra_overrides[, opts]]).
    opts: {"x_cal": calibration input (separate data), "repeats": int,
    "online_only": bool, "fss_prg": str, "prng": str}. `x_cal` is required:
    the public prescale is never calibrated on the evaluated input.
    """
    name, variant, weights, x, y, meta = args[:6]
    extra = args[6] if len(args) > 6 else {}
    opts = args[7] if len(args) > 7 else {}
    apply_variant(
        variant, extra=extra, fss_prg=opts.get("fss_prg"), prng=opts.get("prng")
    )
    # DeepSeek-V3-family MoE layer (oblivious routing, experts in groups of 16).
    bs = meta.get("block_states")
    bs_cal = opts.get("bs_cal")
    if name in MOE_REPOS:
        import dataclasses

        from prix.models import moe
        from prix.models.hf import moe_config

        blk = set_weights(
            moe.MoEBlock(
                dataclasses.replace(moe_config(name), expert_chunk=16),
                layer=meta["layer"],
            ),
            weights,
        )
    elif name in INKLING_REPOS:
        import dataclasses

        from prix.models import inkling
        from prix.models.hf import inkling_config

        base_c = inkling_config(name)
        ef = meta.get("expert_files")
        loader = inkling.DiskExpertLoader(ef, base_c) if ef else None
        blk = set_weights(
            inkling.InklingDecoderLayer(
                dataclasses.replace(
                    base_c,
                    expert_chunk=8 if loader is not None else 16,
                    expert_loader=loader,
                ),
                layer_idx=meta["layer"],
            ),
            weights,
        )
    else:
        blk = set_weights(build_block(name, meta), weights)
    env = provenance.variant_env(
        extra={
            "variant": variant,
            "overrides": extra,
            "model": name,
            "layer": meta.get("layer"),
            "online_only": bool(opts.get("online_only")),
        }
    )
    # Plaintext reference & calibration on CPU so TPU BF16 / GPU TF32 never
    # trigger false loader mismatches or skew prescale calibration.
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        plain_out = blk(x, block_states=bs) if name in INKLING_REPOS else blk(x)
    plain_rel = float(
        np.abs(np.asarray(plain_out, np.float64) - y).max() / np.abs(y).max()
    )
    if plain_rel > 2e-5:
        return {
            "error": (
                f"loader mismatch: plaintext relative error {plain_rel:.1e}"
            ),
            "time_s": 0.0,
            "rounds": 0,
            "online_bytes_1p": 0.0,
            "_env": env,
        }
    # Plaintext calibration of LayerNorm/RMSNorm prescaling (no-op unless
    # |x| > 2^13) on separate data.
    import prix.nn as nn

    x_cal = opts.get("x_cal")
    if x_cal is None:
        raise ValueError("real_weights.worker needs opts['x_cal']")
    cal_args = (x_cal, bs_cal) if name in INKLING_REPOS else (x_cal,)
    with jax.default_device(jax.devices("cpu")[0]):
        prescale = {
            k: v[1]
            for k, v in nn.calibrate_norm_prescale(blk, *cal_args).items()
            if v[1] > 0
        }
    blk.make_private()
    c = prix.comm.get()
    c.set_verbosity(True)
    bfm.ONLINE_ONLY = bool(opts.get("online_only"))
    xs = prix.array(x, src=0)
    bs_s = prix.array(bs, src=0) if bs is not None else None
    run_fn = (
        (lambda: blk(xs, block_states=bs_s))
        if name in INKLING_REPOS
        else (lambda: blk(xs))
    )
    try:
        out, st = bfm._timed(run_fn, int(opts.get("repeats", 1)), c, ref=y)
        res = _stats(
            out.reconstruct(), y
        )  # last repeat (token-split statistics)
        res["mae_last"] = res["mae"]
        # mae / max_err become the median / max over ALL repeats
        res.update(
            {
                k: st[k]
                for k in st
                if k.startswith(
                    ("mae", "max_err", "time_", "key_bytes", "preproc")
                )
                or k in ("n_samples",)
            }
        )
        res.update(
            {
                "time_s": st["time_s"],
                "rounds": int(st["rounds"]),
                "online_bytes_1p": float(st["online_bytes_1p"]),
            }
        )
    except Exception as e:  # noqa: BLE001
        res = {
            "error": f"{type(e).__name__}: {e}"[:300],
            "time_s": 0.0,
            "rounds": int(c.comm_rounds),
            "online_bytes_1p": float(c.comm_bytes),
        }
    res.update(
        {
            "plaintext_rel_err": plain_rel,
            "norm_prescale_bits": prescale,
            "latency_floor_s": latency_floor(res.get("rounds", 0)),
            "_env": env,
            "timing": "online only (replay)"
            if opts.get("online_only")
            else "inline Gen + online (simulated dealer)",
        }
    )
    return res


def _load(name, layer, seq):
    """Load (weights, x, y, meta, x_cal, bs_cal) with disjoint calibration."""
    bs_cal = None
    if name in MOE_REPOS:
        weights, x, y, meta = load_moe_layer(name, layer, seq)
        x_cal = load_moe_layer(name, layer, seq, text=hf_weights.CALIB_TEXT)[1]
    elif name in INKLING_REPOS:
        weights, x, y, meta = load_inkling_layer(
            name, layer, seq, lazy_experts=True
        )
        _, x_cal, _, meta_cal = load_inkling_layer(
            name, layer, seq, text=hf_weights.CALIB_TEXT, lazy_experts=True
        )
        bs_cal = meta_cal.get("block_states")
    else:
        weights, x, y, meta = load_layer(name, layer, seq)
        x_cal = load_layer(
            name,
            layer,
            seq,
            text=hf_weights.CALIB_TEXT,
            image_url=hf_weights.CALIB_IMAGE_URL,
        )[1]
    return weights, x, y, meta, x_cal, bs_cal


def main(argv=None):
    """Run the real-weight checkpoint accuracy and timing CLI."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--models", default=",".join(REPOS))
    p.add_argument("--layers", default="6")
    p.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    p.add_argument("--seq", type=int, default=128)
    p.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="timed repeats after one untimed warm-up run",
    )
    p.add_argument(
        "--sessions",
        type=int,
        default=1,
        help="independent sessions pooled per variant (rotates variant order)",
    )
    p.add_argument(
        "--online-only",
        action="store_true",
        help="time only the online phase (record + replay)",
    )
    p.add_argument(
        "--fss-prg",
        default=None,
        choices=["chacha", "aes128", "auto"],
    )
    p.add_argument(
        "--prng",
        default=None,
        choices=["auto", "aes128", "chacha12", "siphash24"],
    )
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--ignore-load", action="store_true")
    p.add_argument(
        "--out",
        default=None,
        help="default: benchmarks/results/real_weights_cpu_<cpu>.json",
    )
    a = p.parse_args(argv)
    # Cost benchmark: explicit opt-in to the simulated dealer.
    provenance.use_simulated_dealer()
    la = provenance.check_load(
        a.max_load, a.ignore_load, what="real-weights run"
    )
    out_path = a.out or os.path.join(
        HERE, "results", f"real_weights_cpu_{provenance.cpu_slug()}.json"
    )
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    opts = {
        "repeats": a.repeats,
        "online_only": a.online_only,
        "fss_prg": a.fss_prg,
        "prng": a.prng,
    }
    for name in [m for m in a.models.split(",") if m]:
        for layer in [int(v) for v in a.layers.split(",") if v]:
            try:
                weights, x, y, meta, x_cal, bs_cal = _load(name, layer, a.seq)
            # e.g. gated checkpoint without access
            except Exception as e:  # noqa: BLE001
                print(
                    f"!!! {name} layer {layer}: cannot load "
                    f"({type(e).__name__}: {str(e)[:120]})",
                    flush=True,
                )
                continue
            meta_json = {
                k: v
                for k, v in meta.items()
                if k not in ("block_states", "expert_files")
            }
            entry = {
                "meta": meta_json,
                "y_max_abs": float(np.abs(y).max()),
                "seq": a.seq,
                "y_rms": float(np.sqrt((y**2).mean())),
                "x_max_abs": float(np.abs(x).max()),
                "variants": {},
            }
            # Moonlight: 27 layers = 1 dense + 26 MoE; this is ONE MoE layer.
            if name in MOE_REPOS:
                n_tot = meta.get("n_layers_total", "?")
                n_dense = meta.get("n_dense_layers", "?")
                n_moe = meta.get("n_moe_layers", "?")
                entry["layers_note"] = (
                    f"one MoE layer of {n_tot} ({n_dense} dense + {n_moe} MoE)"
                )
            elif name in INKLING_REPOS:
                n_phys = meta.get("n_layers_physical", "?")
                n_log = meta.get("n_layers_logical", "?")
                entry["layers_note"] = (
                    f"one MoE layer of {n_phys} physical ({n_log} logical)"
                )
            print(
                f"=== {name} layer {layer}: |x|max {entry['x_max_abs']:.0f}, "
                f"|y|max {entry['y_max_abs']:.0f}, rms {entry['y_rms']:.2f}",
                flush=True,
            )
            variants = [v for v in a.variants.split(",") if v]
            n_sessions = max(1, int(a.sessions))
            sess_map = {v: [] for v in variants}
            sess_orders = []
            for s in range(n_sessions):
                if s == 0:
                    la_s = la
                else:
                    la_s = provenance.check_load(
                        a.max_load,
                        a.ignore_load,
                        what=f"real-weights session {s + 1}/{n_sessions}",
                        wait_s=bfm._session_load_wait_s(s),
                    )
                order = bfm.session_variant_order(variants, s, n_sessions)
                sess_orders.append(order)
                if n_sessions > 1:
                    print(
                        f"  --- session {s + 1}/{n_sessions} "
                        f"(load {la_s:.2f}) ---",
                        flush=True,
                    )
                for v in order:
                    r = prix.run(
                        worker,
                        (
                            name,
                            v,
                            weights,
                            x,
                            y,
                            meta,
                            {},
                            {**opts, "x_cal": x_cal, "bs_cal": bs_cal},
                        ),
                        world_size=2,
                        timeout=3600,
                    )
                    r.setdefault("_env", {})["loadavg_start"] = la_s
                    sess_map[v].append(r)
            ref_abs_mean = float(np.abs(y).mean())
            for v in variants:
                r = merge_variant_sessions(
                    sess_map[v], ref_abs_mean=ref_abs_mean
                )
                entry["variants"][v] = r
                p10 = r.get("mae_p10", float("nan"))
                p90 = r.get("mae_p90", float("nan"))
                msg = r.get("error") or (
                    f"MAE {r['mae']:.2e} [p10 {p10:.2e}, p90 {p90:.2e}] "
                    f"(rest {r['mae_rest']:.2e}) max {r['max_err']:.2e} "
                    f"nMAE {r['nmae']:.1e}"
                )
                print(
                    f"    {v:10s} {msg}  [{r['time_s']:.1f} s median of "
                    f"{r.get('n_samples', 0)}, {r['rounds']} rds, "
                    f"WAN floor {r['latency_floor_s']['wan']:.1f} s]",
                    flush=True,
                )
                sess_times = r.get("session_time_s")
                if sess_times:
                    lo, hi = min(sess_times), max(sess_times)
                    if lo > 0 and hi / lo > 1.15:
                        fmt = ", ".join(f"{t:.2f}s" for t in sess_times)
                        print(
                            f"    [session-spread] {v}: {hi / lo:.2f}x [{fmt}]",
                            flush=True,
                        )
            res.setdefault(name, {})[str(layer)] = entry
            res["_env"] = {
                **provenance.host_info(),
                "git": provenance.git_info(),
                "argv": sys.argv[1:] if argv is None else argv,
                "seq": a.seq,
                "repeats": a.repeats,
                "sessions": n_sessions,
                "online_only": a.online_only,
                "transformers": __import__("transformers").__version__,
            }
            if n_sessions > 1:
                res["_env"]["session_variant_orders"] = sess_orders
            json.dump(res, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

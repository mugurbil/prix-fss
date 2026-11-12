#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Input ranges of real Transformers versus each preset's accurate domain.

Two parts, written to one results file:

  stats (plaintext, `transformers`): on released checkpoints, records the
    inputs every nonlinearity actually sees: per-row variance (LayerNorm) or
    mean square (RMSNorm) of every norm input, i.e. the inverse square root's
    argument, and |x| of every GeLU / SiLU activation input. Log2 histograms
    and quantiles per model. Inputs: GLUE SST-2 dev sentences (BERT),
    `hf_weights.TEXT` (decoders), the COCO image (ViT).

  sweep (MPC, 2 parties): per preset, the error of inv_sqrt, reciprocal,
    exp, GeLU and SiLU on log-spaced input magnitudes (four points per
    octave), and of softmax and attention (softmax(s) @ V) on rows of length
    L in {128, 512, 2048} with peaked (N(0, 3^2)) and flat (all-equal) logits.
    The flat rows put the denominator at L, the largest a softmax sees.

Usage (from the repository root):
    JAX_PLATFORMS=cpu python benchmarks/range_study.py --part stats
    JAX_PLATFORMS=cpu python benchmarks/range_study.py --part sweep \
        --variants fss,sigma,fusefss,shaft
Writes benchmarks/results/range_study_cpu_<cpu>.json (merged into existing).
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from benchmark_fss_modes import apply_variant  # noqa: E402
import provenance  # noqa: E402

import prix  # noqa: E402

STATS_MODELS = (
    "bert_base_sst2",
    "qwen3_06b",
    "smollm2_135m",
    "gemma3_270m",
    "gemma2_2b",
    "vit_b16",
)
SWEEP_VARIANTS = (
    "fss",
    "fusefss",
    "sigma",
    "wave",
    "curl",
    "shaft",
    "poly",
    "crypten",
)
LOG2_BINS = np.arange(-24, 33)  # histogram edges in log2 units
OCTAVE_PTS = 4
SOFTMAX_LENGTHS = (128, 512, 2048)
SOFTMAX_ROWS = 4
SWEEPS = {
    # name: (lo log2, hi log2, sign) of the input magnitude
    "inv_sqrt": (-16, 24, 1),
    "reciprocal": (-4, 20, 1),
    "exp": (-6, 12, -1),
    "gelu": (-4, 12, 0),
    "silu": (-4, 12, 0),
}


def _hist(values):
    """Log2 histogram and quantiles of positive `values`."""
    v = np.asarray(values, np.float64).ravel()
    v = v[v > 0]
    counts, _ = np.histogram(np.log2(v), bins=LOG2_BINS)
    q = np.quantile(v, [0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0])
    return {
        "n": int(v.size),
        "log2_edges": LOG2_BINS.tolist(),
        "counts": counts.tolist(),
        "quantiles": dict(
            zip(
                ("min", "p0.1", "p1", "p50", "p99", "p99.9", "max"),
                map(float, q),
                strict=True,
            )
        ),
    }


def _hooked_forward(model, run):
    """Run `run()` with hooks recording norm and activation inputs."""
    import torch

    norm_in, act_in = [], []
    is_norm = ("LayerNorm", "RMSNorm")
    is_act = ("GELU", "SiLU", "Gelu", "Silu")

    def norm_hook(mod, inp, _out):
        x = inp[0].detach().double()
        if "RMS" in type(mod).__name__:
            s = (x**2).mean(-1)
        else:
            s = x.var(-1, unbiased=False)
        norm_in.append(s.reshape(-1).numpy())

    def act_hook(_mod, inp, _out):
        act_in.append(inp[0].detach().abs().double().reshape(-1).numpy())

    handles = []
    for m in model.modules():
        name = type(m).__name__
        if any(k in name for k in is_norm):
            handles.append(m.register_forward_hook(norm_hook))
        elif any(k in name for k in is_act):
            handles.append(m.register_forward_hook(act_hook))
    with torch.no_grad():
        run()
    for h in handles:
        h.remove()
    return np.concatenate(norm_in), (
        np.concatenate(act_in) if act_in else np.zeros(0)
    )


def stats_for(name, n_glue=32, seq=128):
    """Return norm-input and activation-input statistics of model `name`."""
    import torch

    from examples.llms.models import hf_weights as hw

    if name.startswith("bert_base"):
        from transformers import AutoModelForSequenceClassification
        from transformers import AutoTokenizer

        repo, task = hw.GLUE_MODELS[name][:2]
        model = AutoModelForSequenceClassification.from_pretrained(
            repo, attn_implementation="eager"
        ).eval()
        tok = AutoTokenizer.from_pretrained(repo)
        df, cols = hw.load_glue_dataset(task, max_samples=n_glue)
        texts = [tuple(df[c].iloc[i] for c in cols) for i in range(len(df))]

        def run():
            for t in texts:
                model(**tok(*t, return_tensors="pt", truncation=True))

        source = f"{task} validation head {len(texts)}"
    elif name == "vit_b16":
        from transformers import ViTForImageClassification
        from transformers import ViTImageProcessor

        repo = hw.REPOS[name]
        model = ViTForImageClassification.from_pretrained(
            repo, attn_implementation="eager"
        ).eval()
        proc = ViTImageProcessor.from_pretrained(repo)
        img = hw.load_image(hw.IMAGE_URL)

        def run():
            model(**proc(images=img, return_tensors="pt"))

        source = hw.IMAGE_URL
    else:
        from transformers import AutoModelForCausalLM
        from transformers import AutoTokenizer

        repo = hw.REPOS[name]
        model = AutoModelForCausalLM.from_pretrained(
            repo, torch_dtype=torch.float32, attn_implementation="eager"
        ).eval()
        tok = AutoTokenizer.from_pretrained(repo)
        ids = hw._decoder_inputs(tok, seq)

        def run():
            model(input_ids=ids)

        source = "TEXT"
    norm_in, act_in = _hooked_forward(model, run)
    return {
        "repo": repo,
        "input": source,
        "norm_input": _hist(norm_in),
        "act_input": _hist(act_in) if act_in.size else None,
    }


def _grid(lo, hi, sign):
    mags = 2.0 ** np.arange(lo, hi + 1e-9, 1.0 / OCTAVE_PTS)
    if sign == 0:
        return np.concatenate([-mags[::-1], mags])
    return sign * mags


def _ref(fn, x):
    from scipy.special import erf
    from scipy.special import expit

    x = np.asarray(x, np.float64)
    return {
        "inv_sqrt": lambda: x**-0.5,
        "reciprocal": lambda: 1.0 / x,
        "exp": lambda: np.exp(x),
        "gelu": lambda: 0.5 * x * (1 + erf(x / np.sqrt(2.0))),
        "silu": lambda: x * expit(x),
    }[fn]()


def _eval(fn, x):
    a = prix.array(np.asarray(x, np.float32), src=0)
    return np.asarray(getattr(a, fn)().reconstruct(), np.float64)


def sweep_worker(args):
    """Evaluate every sweep and softmax case under one variant."""
    variant, opts = args
    apply_variant(variant, fss_prg=opts.get("fss_prg"), prng=opts.get("prng"))
    env = provenance.variant_env(extra={"variant": variant})
    out = {"functions": {}, "softmax": {}, "_env": env}
    for fn, (lo, hi, sign) in SWEEPS.items():
        x = _grid(lo, hi, sign)
        try:
            got = _eval(fn, x)
        except Exception as e:  # noqa: BLE001
            out["functions"][fn] = {"error": f"{type(e).__name__}: {e}"[:200]}
            continue
        ref = _ref(fn, x)
        # relative error for inv_sqrt / reciprocal / exp; error relative to
        # max(|f(x)|, 1) for the activations
        scale = (
            np.maximum(np.abs(ref), 1.0)
            if fn in ("gelu", "silu")
            else np.abs(ref)
        )
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            rel = np.abs(got - ref) / np.maximum(scale, 2.0**-16)
        out["functions"][fn] = {
            "x": x.tolist(),
            "rel_err": np.where(np.isfinite(rel), rel, 1e30).tolist(),
        }
    rng = np.random.default_rng(0)
    for L in opts.get("lengths", SOFTMAX_LENGTHS):
        v = rng.standard_normal((SOFTMAX_ROWS, L, 16))
        for kind in ("peaked", "flat"):
            s = (
                rng.normal(0.0, 3.0, (SOFTMAX_ROWS, L))
                if kind == "peaked"
                else np.zeros((SOFTMAX_ROWS, L))
            )
            p_ref = np.exp(s - s.max(-1, keepdims=True))
            p_ref /= p_ref.sum(-1, keepdims=True)
            o_ref = np.einsum("rl,rld->rd", p_ref, v)
            try:
                sp = prix.array(s.astype(np.float32), src=0).softmax(-1)
                p = np.asarray(sp.reconstruct(), np.float64)
                o = np.asarray(
                    prix.array(p.astype(np.float32), src=0)
                    .unsqueeze(1)
                    .matmul(prix.array(v.astype(np.float32), src=0))
                    .reconstruct(),
                    np.float64,
                )[:, 0]
            except Exception as e:  # noqa: BLE001
                out["softmax"][f"{kind}_{L}"] = {
                    "error": f"{type(e).__name__}: {e}"[:200]
                }
                continue
            out["softmax"][f"{kind}_{L}"] = {
                "L": L,
                "kind": kind,
                "prob_max_err_xL": float(np.abs(p - p_ref).max() * L),
                "row_sum_err": float(np.abs(p.sum(-1) - 1).max()),
                "attn_out_mae": float(np.abs(o - o_ref).mean()),
            }
    return out


def main(argv=None):
    """Run the range study CLI."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--part", choices=["stats", "sweep", "both"], default="both")
    p.add_argument("--models", default=",".join(STATS_MODELS))
    p.add_argument("--variants", default=",".join(SWEEP_VARIANTS))
    p.add_argument(
        "--lengths",
        default=",".join(map(str, SOFTMAX_LENGTHS)),
        help="softmax row lengths",
    )
    p.add_argument("--n-glue", type=int, default=32)
    p.add_argument(
        "--fss-prg", default=None, choices=["chacha", "aes128", "auto"]
    )
    p.add_argument(
        "--prng",
        default=None,
        choices=["auto", "aes128", "chacha12", "siphash24"],
    )
    p.add_argument(
        "--out",
        default=None,
        help="default: benchmarks/results/range_study_cpu_<cpu>.json",
    )
    a = p.parse_args(argv)
    out_path = a.out or os.path.join(
        HERE, "results", f"range_study_cpu_{provenance.cpu_slug()}.json"
    )
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    meta = {
        **provenance.host_info(),
        "git": provenance.git_info(),
        "argv": sys.argv[1:] if argv is None else argv,
    }
    if a.part in ("stats", "both"):
        stats = res.setdefault("stats", {})
        for name in [m for m in a.models.split(",") if m]:
            try:
                stats[name] = stats_for(name, n_glue=a.n_glue)
            except Exception as e:  # noqa: BLE001  (e.g. gated checkpoint)
                print(f"!!! {name}: {type(e).__name__}: {str(e)[:160]}")
                continue
            q = stats[name]["norm_input"]["quantiles"]
            print(
                f"    {name:16s} norm input [{q['min']:.2e}, {q['max']:.2e}]",
                flush=True,
            )
        res["_env_stats"] = meta
        json.dump(res, open(out_path, "w"), indent=1)
    if a.part in ("sweep", "both"):
        provenance.use_simulated_dealer()
        opts = {
            "fss_prg": a.fss_prg,
            "prng": a.prng,
            "lengths": [int(v) for v in a.lengths.split(",") if v],
        }
        sweep = res.setdefault("sweep", {})
        for v in [v for v in a.variants.split(",") if v]:
            sweep[v] = prix.run(
                sweep_worker, (v, opts), world_size=2, timeout=3 * 3600
            )
            f = sweep[v]["functions"].get("inv_sqrt", {})
            if "rel_err" in f:
                x, e = np.asarray(f["x"]), np.asarray(f["rel_err"])
                ok = x[e < 0.01]
                rng = f"[{ok.min():.1e}, {ok.max():.1e}]" if ok.size else "none"
                print(f"    {v:10s} inv_sqrt within 1%: {rng}", flush=True)
            res["_env"] = meta
            json.dump(res, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

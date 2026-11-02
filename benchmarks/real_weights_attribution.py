# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Attribution for real-weight failures (benchmarks/real_weights.py).

Reruns a failing (model, mode) with ONE configuration change at a time, so each
failure is traced to a specific function and input range, and records the
plaintext range of the inputs each nonlinearity sees.

"One change" = the settings of ONE function (or one mpc/encoder knob). The
label printed and stored for every case is DERIVED FROM THE LIVE CONFIG: the
resolved config of the case is diffed against the resolved config of the
baseline run (`changes`, `label_live`), so a stale description can no longer
disagree with what ran, overrides that equal the preset value show up as
no-ops, and a case touching more than one function is flagged `multi_change`
(audit 2027, finding #19).

    JAX_PLATFORMS=cpu python benchmarks/real_weights_attribution.py \
        [--gemma | --sigma-gemma2]
Writes benchmarks/results/real_weights_attribution_cpu_<cpu>.json.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import provenance  # noqa: E402
from real_weights import EXTRA_OVERRIDES  # noqa: E402
from real_weights import _load  # noqa: E402
from real_weights import worker  # noqa: E402

import prix  # noqa: E402

# The sigma_ext LayerNorm (inv_sqrt) settings; see benchmark_fss_modes.
EXT_LN = EXTRA_OVERRIDES["sigma_ext"]
# Curl builds Haar tables as bin means (encoder.haar_sampling: mean); the
# range-extended LayerNorm's e=20 window is only exact with point samples, so
# the curl cases sample that one table "left".
EXT_LN_CURL = {**EXT_LN, "functions.inv_sqrt.haar_sampling": "left"}
WIDE_CMP = {"mpc.fss_bits": 64}  # 64-bit instead of 48-bit FSS comparisons
# inv_sqrt windows [24,16,8,0] instead of [20,12,6,0].
WIDE_LN = {"functions.inv_sqrt.range_scales": [24, 16, 8, 0]}
GEMMA_CASES = {
    ("gemma3_270m", "default"): {
        "64-bit comparisons": WIDE_CMP,
        "LayerNorm range scales [24,16,8,0]": WIDE_LN,
        "both (two changes)": {**WIDE_CMP, **WIDE_LN},
    },
    ("gemma2_2b", "default"): {
        "64-bit comparisons": WIDE_CMP,
        "LayerNorm range scales [24,16,8,0]": WIDE_LN,
        "both (two changes)": {**WIDE_CMP, **WIDE_LN},
    },
}
# SIGMA (ext. LN) on Gemma 2: copy ONE function's config from default at a time.
_D = {  # default-preset settings for functions where sigma.yaml differs
    "exp": {
        "functions.exp.method": "bior",
        "functions.exp.haar_size_bits": 5,
        "functions.exp.bior_size_bits": 5,
        "functions.exp.lut_max_bits": 4,
    },
    "gelu": {
        "functions.gelu.method": "bior",
        "functions.gelu.lut_max_bits": 3,
        "functions.gelu.bior_size_bits": 5,
        "functions.gelu.haar_size_bits": 5,
    },
    "reciprocal": {
        "functions.reciprocal.method": "bior",
        "functions.reciprocal.haar_size_bits": 8,
        "functions.reciprocal.bior_size_bits": 8,
    },
    "sigmoid_tanh": {
        "functions.sigmoid_tanh.method": "bior",
        "functions.sigmoid_tanh.bior_size_bits": 8,
    },
    "fss_bits 48": {"mpc.fss_bits": 48},
}
SIGMA_GEMMA2_CASES = {
    ("gemma2_2b", "sigma_ext"): {f"default {k}": v for k, v in _D.items()}
}
CASES = {
    # (model, variant): {intended label: overrides}; stored label is live.
    # Since v0.3 the default preset already has tail-safe GeLU/SiLU ("bior"),
    # so the activation cases start from the pre-0.3 LUT-only preset
    # (`default_lutonly`); against `default` they were no-ops.
    ("vit_b16", "default_lutonly"): {
        "gelu with tails": {"functions.gelu.method": "bior"},
        "gelu LUT-only over a wider table": {
            "functions.gelu.lut_max_bits": 5,
            "functions.gelu.bior_size_bits": 7,
        },
    },
    ("smollm2_135m", "default_lutonly"): {
        "silu with tails": {"functions.silu.method": "bior"}
    },
    ("qwen3_06b", "sigma"): {"range-extended LayerNorm": EXT_LN},
    ("qwen3_06b", "curl"): {"range-extended LayerNorm": EXT_LN_CURL},
    ("vit_b16", "curl"): {"range-extended LayerNorm": EXT_LN_CURL},
    # shaft.yaml / approximations.yaml already use lut_indexing "crypten": the
    # old extra "encoder.lut_indexing": "crypten" override was a no-op and is
    # dropped (one change only).
    ("qwen3_06b", "shaft"): {"range-extended LayerNorm": EXT_LN},
    ("qwen3_06b", "crypten"): {"range-extended LayerNorm": EXT_LN},
}


def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _group(key):
    parts = key.split(".")
    return ".".join(parts[:2]) if parts[0] == "functions" else key


def live_changes(base_cfg, case_cfg):
    """Return [(dotted key, baseline value, case value)] for differing keys."""
    fb, fc = _flatten(base_cfg), _flatten(case_cfg)
    return [
        (k, fb.get(k), fc.get(k))
        for k in sorted(set(fb) | set(fc))
        if fb.get(k) != fc.get(k)
    ]


def live_label(changes):
    """Format a human-readable summary of live configuration changes."""
    if not changes:
        return "no-op (identical to the baseline config)"
    return "; ".join(
        f"{k}: {json.dumps(a)} -> {json.dumps(b)}" for k, a, b in changes
    )


def annotate(case, base_cfg):
    """Add live-config label fields to a case result (needs `_env.cfg`)."""
    ch = live_changes(base_cfg, ((case.get("_env") or {}).get("cfg")) or {})
    groups = sorted({_group(k) for k, _, _ in ch})
    case.update(
        {
            "changes": [list(c) for c in ch],
            "label_live": live_label(ch),
            "changed_groups": groups,
            "multi_change": len(groups) > 1,
            "noop": not ch,
        }
    )
    return case


def input_ranges(name, x, weights, meta):
    """Plaintext statistics of what each nonlinearity sees in this layer."""
    import jax.numpy as jnp

    from examples.llms.models.hf_weights import build_block
    from examples.llms.models.hf_weights import set_weights

    blk = set_weights(build_block(name, meta), weights)
    xs = jnp.asarray(x)
    if name == "vit_b16":
        var1 = jnp.var(xs, -1)
        h = xs + blk.attn(blk.ln1(xs), blk.ln1(xs), blk.ln1(xs))
        ffn_in = blk.fc1(blk.ln2(h))
        return {
            "norm_var_max": float(max(var1.max(), jnp.var(h, -1).max())),
            "norm_var_min": float(min(var1.min(), jnp.var(h, -1).min())),
            "act_in_absmax": float(jnp.abs(ffn_in).max()),
            "act_in_frac_outside_8": float((jnp.abs(ffn_in) >= 8).mean()),
        }
    L = blk
    ms1 = jnp.mean(xs**2, -1)
    h = xs + L.attn(L.attn_norm(xs))
    gate = L.mlp.gate(L.mlp_norm(h))
    return {
        "norm_var_max": float(max(ms1.max(), jnp.mean(h**2, -1).max())),
        "norm_var_min": float(min(ms1.min(), jnp.mean(h**2, -1).min())),
        "act_in_absmax": float(jnp.abs(gate).max()),
        "act_in_frac_outside_8": float((jnp.abs(gate) >= 8).mean()),
        "act_in_frac_outside_16": float((jnp.abs(gate) >= 16).mean()),
    }


def main(argv=None):
    """Run the real-weight failure attribution CLI."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--gemma", action="store_true")
    ap.add_argument("--sigma-gemma2", action="store_true")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="timed repeats per case (accuracy only: 1 is enough)",
    )
    ap.add_argument(
        "--models",
        default=None,
        help="restrict to these models (comma-separated)",
    )
    ap.add_argument(
        "--fss-prg",
        default=None,
        choices=["splitmix64", "chacha", "aes128", "auto"],
    )
    ap.add_argument(
        "--prng",
        default=None,
        choices=["auto", "aes128", "chacha12", "siphash24", "splitmix64"],
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    # Cost benchmark: explicit opt-in to the simulated dealer.
    provenance.use_simulated_dealer()
    cases = (
        GEMMA_CASES
        if a.gemma
        else SIGMA_GEMMA2_CASES
        if a.sigma_gemma2
        else CASES
    )
    stem = "real_weights_attribution" + (
        "_gemma" if a.gemma else "_sigma_gemma2" if a.sigma_gemma2 else ""
    )
    out_path = a.out or os.path.join(
        HERE, "results", f"{stem}_cpu_{provenance.cpu_slug()}.json"
    )
    only = set(a.models.split(",")) if a.models else None
    opts = {"repeats": a.repeats, "fss_prg": a.fss_prg, "prng": a.prng}
    res = {}
    loaded = {}
    for (name, variant), tries in cases.items():
        if only and name not in only:
            continue
        if name not in loaded:
            loaded[name] = _load(name, a.layer, a.seq)
        weights, x, y, meta, x_cal = loaded[name]
        if name not in res:
            res[name] = {"input_ranges": None, "cases": {}}
        base_cfg = None
        for label, ov in {"baseline": {}, **tries}.items():
            r = prix.run(
                worker,
                (
                    name,
                    variant,
                    weights,
                    x,
                    y,
                    meta,
                    ov,
                    {**opts, "x_cal": x_cal},
                ),
                world_size=2,
                timeout=3600,
            )
            if label == "baseline":
                base_cfg = (r.get("_env") or {}).get("cfg") or {}
            else:
                annotate(r, base_cfg)
            res[name]["cases"].setdefault(variant, {})[label] = {
                "overrides": ov,
                **r,
            }
            desc = (
                "baseline"
                if label == "baseline"
                else r["label_live"]
                + ("  [MULTI-CHANGE]" if r["multi_change"] else "")
            )
            print(
                f"{name:13s} {variant:8s} {desc[:110]:110s} "
                + (
                    r.get("error")
                    or f"MAE {r['mae']:.2e} max {r['max_err']:.2e}"
                ),
                flush=True,
            )
        json.dump(res, open(out_path, "w"), indent=1)
    # Plaintext input ranges, computed last so parent never runs JAX pre-fork.
    for name, (weights, x, _y, meta, _) in loaded.items():
        res[name]["input_ranges"] = input_ranges(name, x, weights, meta)
        print(name, res[name]["input_ranges"], flush=True)
    res["_env"] = {
        **provenance.host_info(),
        "git": provenance.git_info(),
        "argv": sys.argv[1:] if argv is None else argv,
        "seq": a.seq,
        "layer": a.layer,
    }
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

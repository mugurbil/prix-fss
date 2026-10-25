"""
Attribution for real-weight failures (benchmarks/real_weights.py): reruns a failing (model, mode)
with ONE configuration change at a time, so each failure is traced to a specific function and
input range, and records the plaintext range of the inputs each nonlinearity sees.

    JAX_PLATFORMS=cpu python benchmarks/real_weights_attribution.py
Writes benchmarks/results/real_weights_attribution_cpu.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import prix  # noqa: E402
from real_weights import EXTRA_OVERRIDES, worker  # noqa: E402
from examples.llms.models.hf_weights import load_layer  # noqa: E402

EXT_LN = EXTRA_OVERRIDES["sigma_ext"]  # range-extended inv_sqrt (bior_scaled over [2^-8, 2^16))
WIDE_CMP = {"mpc.fss_bits": 64}                                   # comparisons exact for |x| < 2^30 (was 2^14)
WIDE_LN = {"functions.inv_sqrt.range_scales": [24, 16, 8, 0]}       # LayerNorm variances down to 2^-16 (was 2^-8)
GEMMA_# SIGMA (ext. LN) on Gemma 2: copy ONE function's configuration from the default preset at a time.
_D = {  # default-preset settings for the functions in which sigma.yaml differs
    "exp": {"functions.exp.method": "bior", "functions.exp.haar_size_bits": 5},
    "gelu": {"functions.gelu.method": "bior", "functions.gelu.lut_max_bits": 3, "functions.gelu.bior_size_bits": 5, "functions.gelu.haar_size_bits": 5},
    "reciprocal": {"functions.reciprocal.method": "bior", "functions.reciprocal.haar_size_bits": 8},
    "sigmoid_tanh": {"functions.sigmoid_tanh.method": "bior"},
    "fss_bits 48": {"mpc.fss_bits": 48},
}
SIGMA_GEMMA2_CASES = {("gemma2_2b", "sigma_ext"): {f"default {k}": v for k, v in _D.items()}}
CASES = {
    ("gemma3_270m", "default"): {"64-bit comparisons": WIDE_CMP, "LayerNorm range down to 2^-16": WIDE_LN,
                                 "both": {**WIDE_CMP, **WIDE_LN}},
    ("gemma2_2b", "default"): {"64-bit comparisons": WIDE_CMP, "LayerNorm range down to 2^-16": WIDE_LN,
                               "both": {**WIDE_CMP, **WIDE_LN}},
}
# SIGMA (ext. LN) on Gemma 2: copy ONE function's configuration from the default preset at a time.
_D = {  # default-preset settings for the functions in which sigma.yaml differs
    "exp": {"functions.exp.method": "bior", "functions.exp.haar_size_bits": 5},
    "gelu": {"functions.gelu.method": "bior", "functions.gelu.lut_max_bits": 3, "functions.gelu.bior_size_bits": 5, "functions.gelu.haar_size_bits": 5},
    "reciprocal": {"functions.reciprocal.method": "bior", "functions.reciprocal.haar_size_bits": 8},
    "sigmoid_tanh": {"functions.sigmoid_tanh.method": "bior"},
    "fss_bits 48": {"mpc.fss_bits": 48},
}
SIGMA_GEMMA2_CASES = {("gemma2_2b", "sigma_ext"): {f"default {k}": v for k, v in _D.items()}}
CASES = {
    # (model, variant): {label: overrides}
    ("vit_b16", "default"): {"gelu with tails (bior: ReLU - LUT(|x|) on |x| < 8)": {"functions.gelu.method": "bior"},
                             "gelu LUT-only over [-32, 32)": {"functions.gelu.lut_max_bits": 5, "functions.gelu.bior_size_bits": 7}},
    ("smollm2_135m", "default"): {"silu with tails": {"functions.silu.method": "bior"}},
    ("qwen3_06b", "sigma"): {"range-extended LayerNorm": EXT_LN},
    ("qwen3_06b", "curl"): {"range-extended LayerNorm": EXT_LN},
    ("vit_b16", "curl"): {"range-extended LayerNorm": EXT_LN},
    ("qwen3_06b", "shaft"): {"range-extended LayerNorm": {**EXT_LN, "encoder.lut_indexing": "crypten"}},
    ("qwen3_06b", "crypten"): {"range-extended LayerNorm": {**EXT_LN, "encoder.lut_indexing": "crypten"}},
}


def input_ranges(name, x, weights, meta):
    """Plaintext statistics of what each nonlinearity sees in this layer."""
    import jax.numpy as jnp
    from examples.llms.models.hf_weights import build_block, set_weights

    blk = set_weights(build_block(name, meta), weights)
    xs = jnp.asarray(x)
    if name == "vit_b16":
        var1 = jnp.var(xs, -1)
        h = xs + blk.attn(blk.ln1(xs), blk.ln1(xs), blk.ln1(xs))
        ffn_in = blk.fc1(blk.ln2(h))
        return {"norm_var_max": float(max(var1.max(), jnp.var(h, -1).max())), "norm_var_min": float(min(var1.min(), jnp.var(h, -1).min())),
                "act_in_absmax": float(jnp.abs(ffn_in).max()), "act_in_frac_outside_8": float((jnp.abs(ffn_in) >= 8).mean())}
    L = blk
    ms1 = jnp.mean(xs ** 2, -1)
    h = xs + L.attn(L.attn_norm(xs))
    gate = L.mlp.gate(L.mlp_norm(h))
    return {"norm_var_max": float(max(ms1.max(), jnp.mean(h ** 2, -1).max())), "norm_var_min": float(min(ms1.min(), jnp.mean(h ** 2, -1).min())),
            "act_in_absmax": float(jnp.abs(gate).max()), "act_in_frac_outside_8": float((jnp.abs(gate) >= 8).mean()),
            "act_in_frac_outside_16": float((jnp.abs(gate) >= 16).mean())}


def main():
    out_path = os.path.join(HERE, "results", "real_weights_attribution_cpu.json")
    global CASES
    if "--gemma" in sys.argv:
        CASES = GEMMA_CASES
        out_path = out_path.replace("_cpu.json", "_gemma_cpu.json")
    if "--sigma-gemma2" in sys.argv:
        CASES = SIGMA_GEMMA2_CASES
        out_path = out_path.replace("_cpu.json", "_sigma_gemma2_cpu.json")
    res = {}
    loaded = {}
    for (name, variant), tries in CASES.items():
        if name not in loaded:
            loaded[name] = load_layer(name, 6, 128)
        weights, x, y, meta = loaded[name]
        if name not in res:
            res[name] = {"input_ranges": None, "cases": {}}
        for label, ov in {"baseline": {}, **tries}.items():
            r = prix.run(worker, (name, variant, weights, x, y, meta, ov), world_size=2, start_method="fork", timeout=3600)
            res[name]["cases"].setdefault(variant, {})[label] = {"overrides": ov, **r}
            print(f"{name:13s} {variant:8s} {label:52s} " + (r.get("error") or f"MAE {r['mae']:.2e} max {r['max_err']:.2e}"), flush=True)
        json.dump(res, open(out_path, "w"), indent=1)
    # plaintext input ranges, computed last so the parent never runs JAX before forking
    for name, (weights, x, y, meta) in loaded.items():
        res[name]["input_ranges"] = input_ranges(name, x, weights, meta)
        print(name, res[name]["input_ranges"], flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

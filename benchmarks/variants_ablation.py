#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Ablation and paper-configuration variants of PriX's presets.

    ABLATION_VARIANTS = {name: (mode, overrides, description)}

Every entry runs as `prix.init(mode, overrides=overrides)` (or
`prix.set_mode(mode, overrides=...)`, or `prix.run(fn, mode=mode)` with
`prix.set_mode(mode, overrides=overrides)` inside `fn`). The overrides use
dotted config keys and are applied on top of the preset yaml, which is itself
merged on top of default.yaml.

Groups:
  * default ablations (paper Sec. "What matters"): 0th-order tables with
    matched sizes (left / mean sampled), no range extension, no tail gating,
    clipping instead of gating;
  * FSS attribution: fss_lut, fss with default's tables as FSS LUTs;
  * SIGMA attribution: SIGMA + range-extended LayerNorm, + first-order tables,
    + 48-bit comparisons and EGK truncation;
  * paper configurations: sigma_paper (SIGMA's published settings) and puma
    (PUMA / BumbleBee's approximations on top of `poly`).

`python benchmarks/variants_ablation.py` prints the table.
"""

# Table sizes of `default` (prix/config/default.yaml): the 0th-order variants
# use the same number of entries per table (haar_size_bits = bior_size_bits),
# so only the table order changes.
_DEFAULT_HAAR = {
    "functions.exp.method": "haar",  # 6 (matches bior_size_bits 6, [-8, 0])
    "functions.log.method": "haar",  # 8
    "functions.reciprocal.method": "haar",  # 10
    "functions.sqrt.method": "haar",  # 6
    "functions.sigmoid_tanh.method": "haar",  # 9
    "functions.erf.method": "haar",  # 8
    "functions.gelu.method": "haar",  # 5, tail-safe gating kept
    "functions.silu.method": "haar",  # 5, tail-safe gating kept
    "functions.inv_sqrt.method": "haar_scaled",
    # = bior_size_bits 12 (default.yaml's haar_size_bits is 16).
    "functions.inv_sqrt.haar_size_bits": 12,
}

# SIGMA + the default preset's four-window LayerNorm, 0th-order (Haar) tables.
_SIGMA_EXT = {
    "functions.inv_sqrt.method": "haar_scaled",
    "functions.inv_sqrt.lut_max_bits": 16,
    "functions.inv_sqrt.haar_size_bits": 12,
    "functions.inv_sqrt.range_scales": [20, 12, 6, 0],
}

# sigma_ext with first-order Chebyshev-node tables of SIGMA's haar table sizes.
_SIGMA_EXT_BIOR = dict(
    _SIGMA_EXT,
    **{
        "encoder.wavelet_method": "minimax",
        "functions.inv_sqrt.method": "bior_scaled",
        "functions.inv_sqrt.bior_size_bits": 12,
        "functions.gelu.method": "bior",
        "functions.gelu.bior_size_bits": 8,
        "functions.silu.method": "bior",
        "functions.silu.bior_size_bits": 10,
        "functions.reciprocal.method": "bior",
        "functions.reciprocal.bior_size_bits": 10,
        "functions.sigmoid_tanh.method": "bior",
        "functions.sigmoid_tanh.bior_size_bits": 8,
        # exp stays SIGMA's "split" nExp (exact on its quantised grid)
    },
)

# fss with the default preset's tables in place of its spline gates: the same
# first-order Chebyshev-node tables as `default`, evaluated as Wave-indexed
# FSS LUTs (tail-safe GeLU/SiLU, correct for every input).
_FSS_LUT = {
    "encoder.spline_defer_shift": False,
    "encoder.matmul_defer_shift": False,
    "functions.exp.method": "bior",
    "functions.exp.bior_size_bits": 6,
    "functions.exp.lut_max_bits": 3,
    "functions.sigmoid_tanh.method": "bior",
    "functions.sigmoid_tanh.bior_size_bits": 9,
    "functions.sigmoid_tanh.sigmoid_lut_max_bits": 4,
    "functions.sigmoid_tanh.tanh_lut_max_bits": 3,
    "functions.erf.method": "bior",
    "functions.erf.bior_size_bits": 8,
    "functions.erf.lut_max_bits": 5,
    "functions.gelu.method": "bior",
    "functions.gelu.bior_size_bits": 5,
    "functions.gelu.lut_max_bits": 2,
    "functions.silu.method": "bior",
    "functions.silu.bior_size_bits": 7,
    "functions.silu.lut_max_bits": 4,
    "functions.reciprocal.method": "bior",
    "functions.reciprocal.bior_size_bits": 10,
    "functions.reciprocal.lut_max_bits": 6,
    "functions.inv_sqrt.method": "bior_scaled",
}

ABLATION_VARIANTS = {
    # ---------------- default ablations ----------------
    "default_haar": (
        "default",
        dict(_DEFAULT_HAAR, **{"encoder.haar_sampling": "left"}),
        "default with 0th-order (piecewise-constant) tables of the same "
        "sizes, point-sampled f(x_k) (SIGMA-style); range extension and "
        "tail gating kept",
    ),
    "default_haar_mean": (
        "default",
        dict(_DEFAULT_HAAR, **{"encoder.haar_sampling": "mean"}),
        "default_haar with bin-average (PyWT Haar coefficient) tables instead "
        "of point samples",
    ),
    "default_norange": (
        "default",
        {"functions.inv_sqrt.range_scales": [12]},
        "default without range extension: one inv_sqrt window over [0, 16) "
        "(SIGMA-like bounded domain), same table builder and knot spacing; "
        "inputs >= 16 saturate",
    ),
    "default_lutonly": (
        "default",
        {
            "functions.gelu.method": "bior-lut-only",
            "functions.silu.method": "bior-lut-only",
        },
        "default without tail gating: one table of GeLU / SiLU over "
        "[-2^m, 2^m) that wraps outside",
    ),
    "default_clip": (
        "default",
        {
            "functions.gelu.method": "bior-clip",
            "functions.silu.method": "bior-clip",
        },
        "default with clipping instead of gating: x clamped to [-2^m, 2^m) "
        "then a GeLU / SiLU table (saturates at f(2^m) for large x)",
    ),
    # ---------------- FSS attribution ----------------
    "fss_lut": (
        "fss",
        dict(_FSS_LUT),
        "fss with default's first-order tables as Wave-indexed FSS LUTs "
        "(3-round tail-safe GeLU/SiLU) instead of FuseFSS spline gates: "
        "the same tables as default, so default vs fss_lut isolates "
        "Beaver/one-hot vs FSS indexing",
    ),
    # ---------------- SIGMA attribution ----------------
    "sigma_ext": (
        "sigma",
        dict(_SIGMA_EXT),
        "SIGMA + the default preset's four-window range-extended LayerNorm "
        "([20, 12, 6, 0], 2^12-entry point-sampled 0th-order window tables)",
    ),
    "sigma_ext_bior": (
        "sigma",
        dict(_SIGMA_EXT_BIOR),
        "sigma_ext with first-order Chebyshev-node tables of the same sizes "
        "(GeLU, SiLU, reciprocal, sigmoid, inv_sqrt windows); exp stays "
        "SIGMA's split nExp",
    ),
    "sigma_ext_fss48": (
        "sigma",
        dict(_SIGMA_EXT, **{"mpc.fss_bits": 48, "encoder.trunc_pr": "egk"}),
        "sigma_ext with 48-bit comparisons and EGK TruncPr (the two remaining "
        "non-table differences to default)",
    ),
    # ---------------- paper-configuration presets ----------------
    "sigma_paper": (
        "sigma",
        {"encoder.precision_bits": 12, "mpc.fss_bits": 50},
        "SIGMA's published settings: f = 12, 50-bit comparisons, point-sampled "
        "tables, SIGMA GeLU/SiLU/nExp, 13-bit float rsqrt (ring stays Z_2^64)",
    ),
    # PUMA (Dong et al., 2023, 3PC ABY3 on SecretFlow-SPU) and BumbleBee
    # (Lu et al., NDSS 2025 / OpenBumbleBee, dealer-free 2PC HE+OT on SPU)
    # share these exact approximations (4-segment GeLU on [-4, -1.95, 3],
    # -14-clipped limit exp, and SPU MSB-normalized Newton rsqrt/reciprocal).
    # Here they run in PriX's 2PC + dealer setting (Beaver triples, one-hot
    # comparisons, EGK TruncPr), so costs are not PUMA's or BumbleBee's.
    "puma": (
        "poly",
        {
            "encoder.precision_bits": 18,
            # PUMA Pi_exp: 0 below -14, else (1 + x/2^8)^(2^8)
            "functions.exp.method": "puma",
            "functions.exp.iterations": 8,
            "functions.exp.clip_lb": -14.0,
            "functions.exp.all_neg": True,
            # PUMA's 4-segment GeLU (deg 3 / deg 6 coefficients); SiLU as
            # x * sigmoid(x)
            "functions.gelu.method": "puma",
            "functions.silu.method": "puma",
            # SPU-style MSB normalisation + polynomial guess + 2 Newton steps
            "functions.inv_sqrt.method": "spu",
            "functions.inv_sqrt.spu_iters": 2,
            "functions.inv_sqrt.spu_max_bits": 30,
            "functions.reciprocal.method": "spu",
            "functions.reciprocal.spu_iters": 2,
            "functions.reciprocal.spu_max_bits": 30,
        },
        "PUMA / BumbleBee approximations in 2PC + dealer: exp with -14 clip, "
        "4-segment GeLU (deg 3 / deg 6), SPU-style rsqrt / reciprocal with "
        "MSB normalisation, f = 18",
    ),
}


def apply(name):
    """Switch the current process to variant `name` inside a party."""
    import prix

    mode, overrides, _ = ABLATION_VARIANTS[name]
    return prix.set_mode(mode, overrides=dict(overrides) or None)


if __name__ == "__main__":
    for k, (mode, ov, desc) in ABLATION_VARIANTS.items():
        print(f"{k:18s} mode={mode:14s} {len(ov):2d} overrides  {desc}")

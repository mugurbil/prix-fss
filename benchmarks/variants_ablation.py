#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Ablation and paper-configuration variants of PriX's presets.

    ABLATION_VARIANTS = {name: (mode, overrides, description)}

Every entry runs as `prix.init(mode, overrides=overrides)` (or `prix.set_mode(mode, overrides=...)`,
or `prix.run(fn, mode=mode)` with `prix.set_mode(mode, overrides=overrides)` inside `fn`). The
overrides use dotted config keys and are applied on top of the preset yaml, which is itself merged
on top of default.yaml.

Groups:
  * default ablations (paper Sec. "What matters"): 0th-order tables with matched sizes (left / mean
    sampled), no range extension, no tail gating, clipping instead of gating;
  * SIGMA attribution: SIGMA + range-extended LayerNorm, + first-order tables, + 48-bit comparisons
    and EGK truncation, and the pre-2027 bounded [0, 16) LayerNorm table;
  * paper-configuration presets: sigma_paper, puma, crypten_paper, wave_ext, curl_paper.

`python benchmarks/variants_ablation.py` prints the table.
"""

# Table sizes of `default` (prix/config/default.yaml): the 0th-order variants use the same number of
# entries per table (haar_size_bits = bior_size_bits), so only the table order changes.
_DEFAULT_HAAR = {
    "functions.exp.method": "haar",            # haar_size_bits 6 = bior_size_bits 6, [-8, 0]
    "functions.log.method": "haar",            # 8
    "functions.reciprocal.method": "haar",     # 10
    "functions.sqrt.method": "haar",           # 6
    "functions.sigmoid_tanh.method": "haar",   # 9
    "functions.erf.method": "haar",            # 8
    "functions.gelu.method": "haar",           # 5, tail-safe gating kept
    "functions.silu.method": "haar",           # 5, tail-safe gating kept
    "functions.inv_sqrt.method": "haar_scaled",
    "functions.inv_sqrt.haar_size_bits": 12,   # = bior_size_bits 12 (default.yaml's haar_size_bits is 16)
}

# SIGMA + the default preset's four-window LayerNorm, 0th-order (Haar) window tables.
_SIGMA_EXT = {
    "functions.inv_sqrt.method": "haar_scaled",
    "functions.inv_sqrt.lut_max_bits": 16,
    "functions.inv_sqrt.haar_size_bits": 12,
    "functions.inv_sqrt.range_scales": [20, 12, 6, 0],
    "encoder.haar_sampling": "left",
}

# sigma_ext with first-order Chebyshev-node tables of the SAME sizes as SIGMA's haar tables.
_SIGMA_EXT_BIOR = dict(_SIGMA_EXT, **{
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
})

# Curl's own configs/default.yaml table sizes (github.com/jimouris/curl), on top of the `curl` preset
# (whose sizes were widened for real checkpoints), and CrypTen's softmax (reciprocal LUT on [0, 64)
# applied directly to the sum, no widening). Curl's LayerNorm table covers only [0, 2).
_CURL_PAPER = {
    "functions.exp.lut_max_bits": 6,
    "functions.exp.bior_size_bits": 5,
    "functions.exp.haar_size_bits": 5,
    "functions.reciprocal.bior_size_bits": 7,
    "functions.inv_sqrt.lut_max_bits": 1,
    "functions.inv_sqrt.bior_size_bits": 10,
    "functions.gelu.lut_max_bits": 2,
    "functions.softmax.method": "crypten",
}

ABLATION_VARIANTS = {
    # ---------------- default ablations ----------------
    "default_haar": (
        "default", dict(_DEFAULT_HAAR, **{"encoder.haar_sampling": "left"}),
        "default with 0th-order (piecewise-constant) tables of the same sizes, point-sampled f(x_k) "
        "(SIGMA-style); range extension and tail gating kept",
    ),
    "default_haar_mean": (
        "default", dict(_DEFAULT_HAAR, **{"encoder.haar_sampling": "mean"}),
        "default_haar with bin-average (PyWT Haar coefficient) tables instead of point samples",
    ),
    "default_norange": (
        "default", {"functions.inv_sqrt.range_scales": [12]},
        "default without range extension: one inv_sqrt window over [0, 16) (SIGMA-like bounded domain), "
        "same table builder and knot spacing; inputs >= 16 saturate",
    ),
    "default_lutonly": (
        "default", {"functions.gelu.method": "bior-lut-only", "functions.silu.method": "bior-lut-only"},
        "default without tail gating: one table of GeLU / SiLU over [-2^m, 2^m) that wraps outside",
    ),
    "default_clip": (
        "default", {"functions.gelu.method": "bior-clip", "functions.silu.method": "bior-clip"},
        "default with clipping instead of gating: x clamped to [-2^m, 2^m) then a GeLU / SiLU table "
        "(saturates at f(2^m) for large x)",
    ),
    # ---------------- SIGMA attribution ----------------
    "sigma_ext": (
        "sigma", dict(_SIGMA_EXT),
        "SIGMA + the default preset's four-window range-extended LayerNorm ([20, 12, 6, 0], 2^12-entry "
        "point-sampled 0th-order window tables)",
    ),
    "sigma_ext_bior": (
        "sigma", dict(_SIGMA_EXT_BIOR),
        "sigma_ext with first-order Chebyshev-node tables of the same sizes (GeLU, SiLU, reciprocal, "
        "sigmoid, inv_sqrt windows); exp stays SIGMA's split nExp",
    ),
    "sigma_ext_fss48": (
        "sigma", dict(_SIGMA_EXT, **{"mpc.fss_bits": 48, "encoder.trunc_pr": "egk"}),
        "sigma_ext with 48-bit comparisons and EGK TruncPr (the two remaining non-table differences "
        "to default)",
    ),
    "sigma_bounded_ln": (
        "sigma", {"functions.inv_sqrt.method": "tailored_haar", "functions.inv_sqrt.saturate": False,
                  "functions.inv_sqrt.tailored_0_lut_max_bits": 0, "functions.inv_sqrt.tailored_0_haar_size_bits": 10,
                  "functions.inv_sqrt.tailored_1_lut_max_bits": 4, "functions.inv_sqrt.tailored_1_haar_size_bits": 10},
        "PriX's pre-2027 `sigma` LayerNorm: two 2^10 tables over [0, 1) and [0, 16), no saturation "
        "(NOT SIGMA's rsqrt, which is a 13-bit float table; kept to reproduce old numbers)",
    ),
    # ---------------- paper-configuration presets ----------------
    "sigma_paper": (
        "sigma_paper", {},
        "SIGMA's published settings: f = 12, 50-bit comparisons, point-sampled tables, SIGMA GeLU/SiLU/"
        "nExp, 13-bit float rsqrt (ring stays Z_2^64)",
    ),
    "puma": (
        "puma", {},
        "PUMA approximations in 2PC + dealer: exp with -14 clip, 4-segment GeLU (deg 3 / deg 6), SPU-style "
        "rsqrt / reciprocal with MSB normalisation, f = 18",
    ),
    "crypten_paper": (
        "crypten_paper", {},
        "CrypTen defaults: limit exp, NR reciprocal (all_pos False), NR rsqrt, Taylor erf, CrypTen softmax",
    ),
    "wave_ext": (
        "wave_ext", {},
        "Wave (PyWT bior tables, 2-round LUTs, local final shift) + the four-window range-extended LayerNorm",
    ),
    "curl_paper": (
        "curl", dict(_CURL_PAPER),
        "Curl with its own published table sizes (LayerNorm table on [0, 2)) and CrypTen's softmax",
    ),
}


def apply(name):
    """Switches the current process to variant `name` (call inside a party function)."""
    import prix

    mode, overrides, _ = ABLATION_VARIANTS[name]
    return prix.set_mode(mode, overrides=dict(overrides) or None)


if __name__ == "__main__":
    for k, (mode, ov, desc) in ABLATION_VARIANTS.items():
        print(f"{k:18s} mode={mode:14s} {len(ov):2d} overrides  {desc}")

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
  * spline ablations (paper Sec. "What matters"): table swaps the spline
    gates for first-order Chebyshev-node tables (`spline_lut`), and each
    further variant changes one component of table: PyWavelets `bior(5,3)`
    wavelet tables of the same sizes (table_bior), 0th-order tables of the
    same sizes (table_haar), no range extension (table_norange), no tail
    gating (table_lutonly);
  * controls: spline_narrow (activation gates up to 2^7 only), spline_deg2
    (degree-2 activation and exp gates with fewer intervals: lower per-gate
    error for a larger key and a wider output truncation), spline_grotto
    (Grotto's one-DPF piece selection and sign-corrected product instead of
    the vector DCF), fusefss_matched (FuseFSS's m-DCF gates on spline's
    function settings: the equal-function protocol control), sigma_mid
    (midpoint-sampled tables: the zero-cost bias fix), sigma_big (8x larger
    tables: SIGMA near spline's accuracy);
  * truncation axis: every preset truncates under the standard
    functionality and shifts no opened value locally (FSS presets with
    SIGMA's ARS, non-FSS presets with PriX's N-party 2-round Pi_Trunc and
    exact LUT indexing); <preset>_prob swaps in probabilistic TruncPr
    [CdH10, EGK+20] (Curl's cutoff-revealing functionality):
      - FSS: spline_prob, sigma_prob, wave_prob, fusefss_prob, grotto_prob.
        spline_prob and fusefss_prob also take what that functionality
        allows their gates: reading the producing matmul's untruncated
        output and, for spline, a coarse gate index with a deferred 1-round
        output;
      - non-FSS: curl_prob, poly_prob, shaft_prob, crypten_prob also index
        their LUTs with TruncPr, as Curl, PUMA, SHAFT and CrypTen do (the
        configurations the upstream baselines are compared against);
        step_prob keeps exact LUT indexing;
  * comparison axis (non-FSS): `step_2r` selects 2-round ring-monomial
    Pi_Cmp comparisons and Pi_Trunc truncations everywhere in place of the
    2-round Step default (`step_sum` + `step_ars_sum`, weighted chunk-sum
    Pi^sum and Pi_Trunc^sum); `step_3r` and
    `curl_3r` select compact-key 3-round F_2+daBit Pi_Cmp^(3) comparisons;
    `curl_gmw` is curl_prob with 8-round GMW carry-lookahead comparisons in
    place of 2-round Step (matching upstream jimouris/curl for pure
    compiler-isolation decomposition: curl_gmw -> curl_prob -> curl -> curl_3r
    changes one component per step);
  * paper configurations: sigma_paper (SIGMA's published settings) and puma
    (PUMA / BumbleBee's approximations and probabilistic truncation on top
    of `poly`).

`python benchmarks/variants_ablation.py` prints the table.
"""

# spline with first-order Chebyshev-node tables in place of its spline gates,
# evaluated as Wave-indexed FSS LUTs (tail-safe GeLU/SiLU, correct for every
# input). The other spline ablations each change one component of it.
_TABLE = {
    "functions.exp.method": "spline_lut",
    "functions.exp.lut_size_bits": 6,
    "functions.exp.lut_max_bits": 3,
    "functions.sigmoid_tanh.method": "spline_lut",
    "functions.sigmoid_tanh.lut_size_bits": 9,
    "functions.sigmoid_tanh.sigmoid_lut_max_bits": 4,
    "functions.sigmoid_tanh.tanh_lut_max_bits": 3,
    "functions.erf.method": "spline_lut",
    "functions.erf.lut_size_bits": 8,
    "functions.erf.lut_max_bits": 5,
    "functions.gelu.method": "spline_lut",
    "functions.gelu.lut_size_bits": 5,
    "functions.gelu.lut_max_bits": 2,
    "functions.silu.method": "spline_lut",
    "functions.silu.lut_size_bits": 7,
    "functions.silu.lut_max_bits": 4,
    "functions.reciprocal.method": "spline_lut",
    "functions.reciprocal.lut_size_bits": 10,
    "functions.reciprocal.lut_max_bits": 6,
    "functions.inv_sqrt.method": "spline_lut_scaled",
    "functions.inv_sqrt.lut_size_bits": 12,
}

# PyWavelets bior(5,3) (`bior2.2`) wavelet tables with the exact same sizes,
# ranges, and 2PC Wave-indexed protocol as `_TABLE`, isolating Chebyshev-node
# minimax line fits vs. wavelet filter-bank coefficients.
_TABLE_BIOR = dict(
    _TABLE,
    **{
        "functions.exp.method": "bior",
        "functions.exp.bior_size_bits": 6,
        "functions.log.method": "bior",
        "functions.log.bior_size_bits": 8,
        "functions.reciprocal.method": "bior",
        "functions.reciprocal.bior_size_bits": 10,
        "functions.sqrt.method": "bior",
        "functions.sqrt.bior_size_bits": 6,
        "functions.trigonometry.method": "bior",
        "functions.trigonometry.bior_size_bits": 8,
        "functions.sigmoid_tanh.method": "bior",
        "functions.sigmoid_tanh.bior_size_bits": 9,
        "functions.erf.method": "bior",
        "functions.erf.bior_size_bits": 8,
        "functions.gelu.method": "bior",
        "functions.gelu.bior_size_bits": 5,
        "functions.silu.method": "bior",
        "functions.silu.bior_size_bits": 7,
        "functions.inv_sqrt.method": "bior_scaled",
        "functions.inv_sqrt.bior_size_bits": 12,
    },
)

# 0th-order tables with the same number of entries as _TABLE's
# (haar_size_bits = lut_size_bits), so only the table order changes.
_TABLE_HAAR = dict(
    _TABLE,
    **{
        "encoder.haar_sampling": "left",
        "functions.exp.method": "haar",
        "functions.exp.haar_size_bits": 6,
        "functions.log.method": "haar",
        "functions.log.haar_size_bits": 8,
        "functions.reciprocal.method": "haar",
        "functions.reciprocal.haar_size_bits": 10,
        "functions.sqrt.method": "haar",
        "functions.sqrt.haar_size_bits": 6,
        "functions.sigmoid_tanh.method": "haar",
        "functions.sigmoid_tanh.haar_size_bits": 9,
        "functions.erf.method": "haar",
        "functions.erf.haar_size_bits": 8,
        "functions.gelu.method": "haar",
        "functions.gelu.haar_size_bits": 5,
        "functions.silu.method": "haar",
        "functions.silu.haar_size_bits": 7,
        "functions.inv_sqrt.method": "haar_scaled",
        "functions.inv_sqrt.haar_size_bits": 12,
    },
)

# spline_prob: spline's activation and exp gates on a coarse index of the
# opened input (still deferring their output shift, as in spline), and power
# gates keeping 14 extra output bits too (free under TruncPr), under TruncPr.
_SPLINE_PROB = {
    "encoder.truncation": "prob",
    "encoder.power_defer_shift": True,
    "encoder.matmul_defer_shift": True,
    "functions.exp.spline_frac_bits": 6,
}
for _fn in ("gelu", "silu", "erf", "sigmoid_tanh"):
    _SPLINE_PROB[f"functions.{_fn}.spline_frac_bits"] = 6

# fusefss_prob: FuseFSS's fused GEMM truncation and reduced polynomial
# precision, under TruncPr.
_FUSEFSS_PROB = {
    "encoder.truncation": "prob",
    "encoder.matmul_defer_shift": True,
    "functions.exp.dmpf_poly_bits": 12,
}
for _fn in ("gelu", "silu", "erf", "sigmoid_tanh"):
    _FUSEFSS_PROB[f"functions.{_fn}.dmpf_poly_bits"] = 11

# fusefss_matched: FuseFSS's m-cutpoint DMPF gates on spline's function
# settings (degree, interval count, bound, input domain, coefficient and
# polynomial bits for every activation and exp; spline's Wave-indexed
# `spline_lut` tables for log/sqrt/trigonometry; 48-bit FSS comparisons), so
# what remains against `spline` is the piece-selection protocol (m DCFs at the
# masked cutpoints vs. one mask-monomial vector DCF), FuseFSS's uniform piece
# placement and fits, its log-spaced power gates, and the gate truncation that
# spline defers into the next product.
_FUSEFSS_MATCHED = {
    "encoder.lut_indexing": "wave",
    "encoder.lut_scale_bits": 12,
    "encoder.lut_defer_shift": True,
    "mpc.fss_bits": 48,
    "functions.exp.dmpf_degree": 1,
    "functions.exp.dmpf_intervals": 32,
    "functions.exp.dmpf_bound": 12.0,
    "functions.exp.dmpf_input_bits": 12,
    "functions.exp.dmpf_coeff_bits": 16,
    "functions.exp.dmpf_poly_bits": 16,
    "functions.log.method": "spline_lut",
    "functions.log.lut_size_bits": 8,
    "functions.log.lut_max_bits": 6,
    "functions.sqrt.method": "spline_lut",
    "functions.sqrt.lut_size_bits": 6,
    "functions.sqrt.lut_max_bits": 6,
    "functions.trigonometry.method": "spline_lut",
    "functions.trigonometry.lut_size_bits": 8,
}
for _fn, _m, _b in (
    ("gelu", 24, 4.0),
    ("erf", 24, 4.0),
    ("sigmoid_tanh", 24, 6.0),
    ("silu", 32, 8.0),
):
    _FUSEFSS_MATCHED.update(
        {
            f"functions.{_fn}.dmpf_degree": 1,
            f"functions.{_fn}.dmpf_intervals": _m,
            f"functions.{_fn}.dmpf_bound": _b,
            f"functions.{_fn}.dmpf_input_bits": 12,
            f"functions.{_fn}.dmpf_coeff_bits": 12,
            f"functions.{_fn}.dmpf_poly_bits": 16,
        }
    )

# Non-FSS <preset>_prob: Curl's cutoff-revealing functionality. Probabilistic
# TruncPr for every product and gate output, and TruncPr's probabilistic LUT
# index in place of the exact Step-ARS floor, as the upstream frameworks do.
_PROB = {
    "encoder.truncation": "prob",
    "encoder.lut_indexing": "prob",
}

ABLATION_VARIANTS = {
    # ---------------- spline ablations ----------------
    "table": (
        "spline",
        dict(_TABLE),
        "spline with first-order Chebyshev-node tables (`spline_lut`) as "
        "Wave-indexed FSS LUTs (3-round tail-safe GeLU/SiLU, four-window "
        "inv_sqrt) instead of spline gates",
    ),
    "table_bior": (
        "spline",
        dict(_TABLE_BIOR),
        "table with PyWavelets bior(5,3) (`bior2.2`) wavelet tables of the "
        "same sizes and identical online protocol, isolating Chebyshev-node "
        "minimax line fits vs. wavelet filter-bank coefficients",
    ),
    "table_haar": (
        "spline",
        dict(_TABLE_HAAR),
        "table with 0th-order (piecewise-constant) tables of the same "
        "sizes, point-sampled f(x_k) (SIGMA-style); range extension and "
        "tail gating kept",
    ),
    "table_norange": (
        "spline",
        dict(_TABLE, **{"functions.inv_sqrt.range_scales": [12]}),
        "table without range extension: one inv_sqrt window over [0, 16) "
        "(SIGMA-like bounded domain), same table builder and knot spacing; "
        "inputs >= 16 saturate",
    ),
    "table_lutonly": (
        "spline",
        dict(
            _TABLE,
            **{
                "functions.gelu.method": "spline_lut-lut-only",
                "functions.silu.method": "spline_lut-lut-only",
            },
        ),
        "table without tail gating: one table of GeLU / SiLU over "
        "[-2^m, 2^m) that wraps outside",
    ),
    # ---------------- controls (one setting changed) ----------------
    "spline_grotto": (
        "spline",
        {"encoder.spline_selector": "grotto"},
        "spline with Grotto's piece selection (one DPF, prefix parities, "
        "sign-corrected product) in place of the vector DCF: identical "
        "outputs, one more round and 8 (1 + p) B/elem per gate",
    ),
    "fusefss_matched": (
        "fusefss",
        dict(_FUSEFSS_MATCHED),
        "fusefss with spline's function settings (degree-1 activation and exp "
        "gates with spline's interval counts, bounds and |x| < 2^12 domain, "
        "spline_lut log/sqrt/trigonometry, 48-bit FSS comparisons): the "
        "equal-function control that isolates FuseFSS's m-DCF piece selection "
        "from spline's single vector DCF",
    ),
    "spline_narrow": (
        "spline",
        {
            "functions.gelu.spline_input_bits": 7,
            "functions.silu.spline_input_bits": 7,
            "functions.erf.spline_input_bits": 7,
            "functions.sigmoid_tanh.spline_input_bits": 7,
        },
        "spline with activation gates valid only for |x| < 2^7 (five fewer DCF "
        "levels per gate); released BERT-base and Qwen3 checkpoints have "
        "activation inputs above that bound",
    ),
    "spline_deg2": (
        "spline",
        {
            "functions.gelu.spline_degree": 2,
            "functions.gelu.spline_intervals": 16,
            "functions.silu.spline_degree": 2,
            "functions.silu.spline_intervals": 16,
            "functions.erf.spline_degree": 2,
            "functions.erf.spline_intervals": 16,
            "functions.sigmoid_tanh.spline_degree": 2,
            "functions.sigmoid_tanh.spline_intervals": 16,
            "functions.exp.spline_degree": 2,
            "functions.exp.spline_intervals": 16,
            "encoder.spline_defer_shift": False,
        },
        "spline with degree-2 activation and exp gates (16 intervals): "
        "payload p = 3 instead of 2, and an output scale of 2^44 (exp 2^48) "
        "too wide to defer into the next product at full precision, so each "
        "gate takes 2 rounds (16 B/elem) with its own 28-bit (exp 32-bit) ARS "
        "instead of 1 round, for 2-5x lower per-gate error and fewer "
        "intervals to evaluate online",
    ),
    "spline_prob": (
        "spline",
        dict(_SPLINE_PROB),
        "spline under Curl's cutoff-revealing functionality: probabilistic "
        "TruncPr in place of SIGMA's ARS, activation and exp gates indexed "
        "coarsely and returning their output for the next product in 1 round, "
        "and gates reading the producing matmul's untruncated output",
    ),
    "sigma_prob": (
        "sigma",
        {"encoder.truncation": "prob"},
        "sigma with probabilistic TruncPr in place of ARS: the same truncation "
        "functionality as spline_prob",
    ),
    "wave_prob": (
        "wave",
        {"encoder.truncation": "prob"},
        "wave with probabilistic TruncPr in place of ARS, as Wave publishes "
        "it: the same truncation functionality as spline_prob",
    ),
    "fusefss_prob": (
        "fusefss",
        dict(_FUSEFSS_PROB),
        "fusefss under Curl's cutoff-revealing functionality: probabilistic "
        "TruncPr in place of ARS, gates reading the producing "
        "matmul's untruncated output (FuseFSS's fusion) and polynomials "
        "evaluated at reduced precision",
    ),
    "grotto_prob": (
        "grotto",
        {"encoder.truncation": "prob"},
        "grotto with probabilistic TruncPr in place of ARS: the same "
        "truncation functionality as spline_prob",
    ),
    "sigma_mid": (
        "sigma",
        {"encoder.haar_sampling": "mid"},
        "sigma with midpoint-sampled 0th-order tables f(x_k + h/2): the "
        "zero-cost removal of the first-order bias (GeLU, SiLU, reciprocal, "
        "sigmoid/tanh, erf; the float inv_sqrt table already rounds its "
        "index to nearest)",
    ),
    "sigma_big": (
        "sigma",
        {
            "functions.gelu.haar_size_bits": 11,
            "functions.silu.haar_size_bits": 13,
            "functions.reciprocal.haar_size_bits": 13,
            "functions.inv_sqrt.mantissa_bits": 10,
        },
        "sigma with 8x larger GeLU, SiLU, reciprocal and inv_sqrt tables: "
        "SIGMA's protocols at table sizes that approach spline's error, for a "
        "cost comparison at similar accuracy",
    ),
    # ---------------- non-FSS truncation axis ----------------
    "step_tele": (
        "step",
        {"encoder.truncation": "step_tele_bits"},
        "step with 1-round Telescoping-Step unbiased probabilistic truncation "
        "(C=16 chunked, 8 B/elem online, standard security): 42 rounds on "
        "BERT-base Layer 6 with 3-round bior nonlinearities",
    ),
    "step_tele_pow2r": (
        "step",
        {
            "encoder.truncation": "step_tele_bits",
            "functions.reciprocal.method": "step_spline_2r",
            "functions.inv_sqrt.method": "step_spline_2r",
        },
        "step_tele with exact 2-round Step spline power gates (reciprocal and "
        "inv_sqrt): 39 rounds on BERT-base Layer 6 under standard security",
    ),
    "step_tele_fast": (
        "step",
        {
            "encoder.truncation": "step_tele_bits",
            "functions.exp.method": "step_spline_2r",
            "functions.exp.spline_intervals": 12,
            "functions.exp.spline_bound": 12.0,
            "functions.gelu.method": "step_spline_2r",
            "functions.gelu.spline_intervals": 16,
            "functions.silu.method": "step_spline_2r",
            "functions.silu.spline_intervals": 16,
            "functions.reciprocal.method": "step_spline_2r",
            "functions.inv_sqrt.method": "step_spline_2r",
        },
        "step_tele with exact 2-round Step splines on all activations, exp, "
        "reciprocal, and inv_sqrt (compact intervals): 37 rounds on BERT-base "
        "Layer 6 under standard security (1 round above step_prob with "
        "matmul_defer_shift)",
    ),
    "step_tele_hq": (
        "step",
        {
            "encoder.truncation": "step_tele_bits",
            "functions.exp.method": "step_spline_2r",
            "functions.exp.spline_intervals": 16,
            "functions.gelu.method": "step_spline_2r",
            "functions.gelu.spline_intervals": 24,
            "functions.silu.method": "step_spline_2r",
            "functions.silu.spline_intervals": 24,
            "functions.reciprocal.method": "step_spline_2r",
            "functions.inv_sqrt.method": "step_spline_2r",
        },
        "step_tele with exact 2-round Step splines on all gates using higher "
        "interval counts: 37 rounds on BERT-base Layer 6 with higher accuracy",
    ),
    "step_prob": (
        "step",
        {"encoder.truncation": "prob", "encoder.matmul_defer_shift": True},
        "step under Curl's cutoff-revealing functionality: probabilistic "
        "TruncPr for products, matmul_defer_shift folding linear -> "
        "activation truncation, and 2-round centered optimal-tangent Y0 "
        "gates (step_y0_gate for activations/exp, step_y0_multi_gate for "
        "inv_sqrt/reciprocal; Pi_Trunc^sum exact indexing for remaining LUTs)",
    ),
    **{
        f"{_p}_prob": (
            _p,
            dict(_PROB),
            f"{_p} with probabilistic TruncPr (Curl's cutoff-revealing "
            "functionality) in place of 2-round Pi_Trunc, and TruncPr LUT "
            "indexing in place of exact Step-ARS indexing",
        )
        for _p in ("curl", "poly", "shaft", "crypten")
    },
    # ---------------- non-FSS comparison axis ----------------
    "step_2r": (
        "step",
        {"mpc.cmp": "step_2r", "encoder.truncation": "step_ars"},
        "step with 2-round ring-monomial Pi_Cmp comparisons and Pi_Trunc "
        "truncations instead of weighted chunk-sum Pi^sum / Pi_Trunc^sum",
    ),
    "step_3r": (
        "step",
        {"mpc.cmp": "step_3r"},
        "step with 3-round F_2+daBit Pi_Cmp^(3) comparisons instead of "
        "2-round Step (compact keys, +1 round per comparison)",
    ),
    "curl_gmw": (
        "curl",
        {**_PROB, "mpc.cmp": "gmw"},
        "curl_prob with 8-round GMW carry-lookahead comparisons instead of "
        "2-round Step (same nonlinearities, GMW comparisons, and "
        "TruncPr as upstream jimouris/curl; keeps PriX masked-weight linear "
        "layers)",
    ),
    "curl_3r": (
        "curl",
        {"mpc.cmp": "step_3r"},
        "curl with 3-round F_2+daBit Pi_Cmp^(3) comparisons instead of "
        "2-round Step (compact keys, +1 round per comparison)",
    ),
    # ---------------- paper-configuration presets ----------------
    "sigma_paper": (
        "sigma",
        {
            "encoder.precision_bits": 12,
            "mpc.fss_bits": 50,
            "encoder.truncation": "sigma_ars_floor",
        },
        "SIGMA's published settings: f = 12, 50-bit comparisons, TrFloor "
        "exact-floor ARS, point-sampled tables, SIGMA GeLU/SiLU/nExp, 13-bit "
        "float rsqrt (ring stays Z_2^64)",
    ),
    # PUMA (Dong et al., 2023, 3PC ABY3 on SecretFlow-SPU) and BumbleBee
    # (Lu et al., NDSS 2025 / OpenBumbleBee, dealer-free 2PC HE+OT on SPU)
    # share these exact approximations (4-segment GeLU on [-4, -1.95, 3],
    # -14-clipped limit exp, and SPU MSB-normalized Newton rsqrt/reciprocal).
    # Here they run in PriX's 2PC + dealer setting (Beaver triples, 2-round
    # Pi_Cmp comparisons, probabilistic TruncPr), so costs are not PUMA's
    # or BumbleBee's.
    "puma": (
        "poly",
        {
            **_PROB,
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
        "MSB normalisation, f = 18, probabilistic TruncPr products and LUT "
        "indices (as PUMA's ABY3 truncation)",
    ),
}


def apply(name):
    """Switch the current process to variant `name` inside a party."""
    import prix

    mode, overrides, _ = ABLATION_VARIANTS[name]
    return prix.set_mode(mode, overrides=overrides)


if __name__ == "__main__":
    for k, (m, ov, desc) in ABLATION_VARIANTS.items():
        print(f"{k:16s}  (base: {m})  {desc}")
        for ok, val in ov.items():
            print(f"    {ok}: {val!r}")

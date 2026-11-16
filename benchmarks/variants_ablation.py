#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Paper-configuration variants of PriX's presets.

    ABLATION_VARIANTS = {name: (mode, overrides, description)}

Every entry runs as `prix.init(mode, overrides=overrides)` (or
`prix.set_mode(mode, overrides=...)`, or `prix.run(fn, mode=mode)` with
`prix.set_mode(mode, overrides=overrides)` inside `fn`). The overrides use
dotted config keys and are applied on top of the preset yaml, which is itself
merged on top of default.yaml.

`python benchmarks/variants_ablation.py` prints the table.
"""

ABLATION_VARIANTS = {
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
    # Here they run in PriX's 2PC + dealer setting (Beaver triples, GMW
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
    return prix.set_mode(mode, overrides=overrides)


if __name__ == "__main__":
    for k, (m, ov, desc) in ABLATION_VARIANTS.items():
        print(f"{k:16s}  (base: {m})  {desc}")
        for ok, val in ov.items():
            print(f"    {ok}: {val!r}")

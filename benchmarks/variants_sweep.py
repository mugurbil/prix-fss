#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Resolution sweeps for the cost/accuracy Pareto curves.

    SWEEP_VARIANTS = {"<preset>@<r>": (preset, overrides, description)}

Every table- or piece-based preset moves along one shared axis, the
resolution level `r`: 2^r times the preset's own bins or pieces. Each
function's table size bits (`haar_size_bits`, `bior_size_bits`,
`lut_size_bits`, SIGMA's float-LUT `mantissa_bits`) grow by `r`, and its
piece counts (`spline_intervals`, `dmpf_intervals`) scale by 2^r (rounded to
even counts). Only the
keys the function's configured method reads (`prix.config.config.METHOD_KEYS`)
change, so domains, degrees, truncation and comparisons stay the preset's.
Level 0 is the preset itself (run it under its own name).

`poly`, `shaft` and `crypten` are not swept: their knobs are iteration
counts, and their error on real inputs comes from range failures, not
resolution.

`python benchmarks/variants_sweep.py` prints the points.
"""

import os

import yaml

# Levels per preset. Piece-based presets take half steps (2^(r) pieces rounds
# to an integer); table bits take integer steps. Upper levels are bounded by
# the one-hot / DPF table sizes that still fit a BERT-base block in memory.
SWEEP_LEVELS = {
    "spline": (-1.0, -0.5, 0.5, 1.0, 1.5, 2.0),
    "grotto": (-1.0, -0.5, 0.5, 1.0, 1.5),
    "fusefss": (-1.0, -0.5, 0.5, 1.0),
    "sigma": (-2.0, -1.0, 1.0, 2.0, 3.0),
    "wave": (-2.0, -1.0, 1.0, 2.0),
    "step": (-2.0, -1.0, 1.0, 2.0),
    "curl": (-1.0, 1.0, 2.0, 3.0),
}

_BITS_KEYS = ("haar_size_bits", "bior_size_bits", "lut_size_bits")
_FLOAT_KEYS = ("mantissa_bits",)
_PIECE_KEYS = ("spline_intervals", "dmpf_intervals")
_MIN_PIECES = 2
_MIN_BITS = 2

_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "prix", "config"
)


def _preset_functions(preset):
    """The `functions` section of `preset`'s yaml merged onto default.yaml."""
    with open(os.path.join(_CONFIG_DIR, "default.yaml"), encoding="utf-8") as f:
        base = yaml.safe_load(f)["functions"]
    with open(
        os.path.join(_CONFIG_DIR, f"{preset}.yaml"), encoding="utf-8"
    ) as f:
        own = yaml.safe_load(f).get("functions") or {}
    return {
        fn: dict(base.get(fn, {}), **(node or {})) for fn, node in own.items()
    } | {fn: node for fn, node in base.items() if fn not in own}


def _read_keys(fn, method):
    """Keys `functions.<fn>` reads under `method`, or () if unknown."""
    from prix.config.config import METHOD_KEYS

    return tuple(METHOD_KEYS.get(fn, {}).get(str(method), ()))


def sweep_overrides(preset, level):
    """Dotted overrides that move `preset` to resolution level `level`."""
    r = float(level)
    out = {}
    for fn, node in sorted(_preset_functions(preset).items()):
        method = node.get("method")
        if method is None:
            continue
        keys = _read_keys(fn, method)
        for k in keys:
            v = node.get(k)
            if v is None:
                continue
            if k in _PIECE_KEYS:
                # Even counts: spline gates split the pieces symmetrically.
                new = max(_MIN_PIECES, 2 * int(round(int(v) * 2.0**r / 2.0)))
            elif k in _BITS_KEYS + _FLOAT_KEYS:
                if r != int(r):
                    continue
                new = max(_MIN_BITS, int(v) + int(r))
            else:
                continue
            if new != v:
                out[f"functions.{fn}.{k}"] = new
    return out


def _name(preset, level):
    return f"{preset}@{level:+g}"


def _build():
    out = {}
    for preset, levels in SWEEP_LEVELS.items():
        for lvl in levels:
            ov = sweep_overrides(preset, lvl)
            if not ov:
                continue
            out[_name(preset, lvl)] = (
                preset,
                ov,
                f"{preset} at resolution level {lvl:+g} (2^{lvl:g} x its "
                "table bins / pieces)",
            )
    return out


SWEEP_VARIANTS = _build()


def sweep_level(name):
    """Return `(preset, level)` for a sweep variant name or a bare preset."""
    if "@" not in name:
        return name, 0.0
    preset, lvl = name.split("@", 1)
    return preset, float(lvl)


if __name__ == "__main__":
    for k, (m, ov, _) in SWEEP_VARIANTS.items():
        print(f"{k:14s} (base: {m})")
        for ok, val in ov.items():
            print(f"    {ok}: {val!r}")

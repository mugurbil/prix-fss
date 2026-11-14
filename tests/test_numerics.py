#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Regression tests for preset configs, table construction, and preset numerics.

Single-process tests check table construction and configs; the MPC tests run
2 parties (`prix.run`) and batch several checks per run to keep the suite short.
"""

import functools
import math
import os
import sys
import unittest

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, "prix", "config")
PRESET_FILES = sorted(f for f in os.listdir(CONFIG_DIR) if f.endswith(".yaml"))

_erf = np.vectorize(math.erf)

# What a preset may set, by selected method (prix/approximations.py, luts.py).
ENCODER_KEYS = {
    "precision_bits",
    "truncation",
    "lut_indexing",
    "trunc_pr",
    "haar_sampling",
    "lut_shift",
}
# Read only by Wave first-order LUTs (lut_indexing wave).
WAVE_ENCODER_KEYS = {"lut_scale_bits", "lut_defer_shift"}
SPLINE_DEFER_ENCODER_KEYS = {"spline_scale_bits", "spline_defer_shift"}
# Read only by FuseFSS spline gates (a preset with a `fusefss` method).
SPLINE_INPUT_ENCODER_KEYS = {"matmul_defer_shift"}
HE_KEYS = {
    "he_linear",
    "he_backend",
    "he_poly_degree",
    "he_plain_bits",
    "he_flood_bits",
    "he_weight_int_bits",
    "he_num_primes",
    "he_allow_insecure_toy",
}
_HAAR = ("haar_size_bits", "lut_max_bits")
_BIOR = ("bior_size_bits", "lut_max_bits")
_SPLINE_LUT = ("lut_size_bits", "lut_max_bits")
_ST_HAAR = ("haar_size_bits", "sigmoid_lut_max_bits", "tanh_lut_max_bits")
_ST_BIOR = ("bior_size_bits", "sigmoid_lut_max_bits", "tanh_lut_max_bits")
_ST_SPLINE_LUT = ("lut_size_bits", "sigmoid_lut_max_bits", "tanh_lut_max_bits")
_ST_FS = (
    "sigmoid_fs_period",
    "sigmoid_fs_terms",
    "tanh_fs_period",
    "tanh_fs_terms",
)
_FS = ("fs_period", "fs_terms")
_RANGE_EXT = (
    "range_scales",
    "saturate",
    "window_endpoint_tables",
    "bior_size_bits",
    "lut_max_bits",
)
_RANGE_EXT_SPLINE = (
    "range_scales",
    "saturate",
    "window_endpoint_tables",
    "lut_size_bits",
    "lut_max_bits",
)
_SPLINE = (
    "spline_degree",
    "spline_intervals",
    "spline_bound",
    "spline_input_bits",
    "spline_coeff_bits",
    "spline_frac_bits",
    "spline_poly_bits",
)
_METHOD_KEYS = {
    "max": {"tree": (), "radix4_tree": (), "log_reduction": ()},
    "exp": {
        "split": ("all_neg", "neg_lut_size"),
        "fusefss": ("all_neg",) + _SPLINE,
        "bior": ("all_neg",) + _BIOR,
        "spline_lut": ("all_neg",) + _SPLINE_LUT,
        "poly": ("all_neg",),
        "limit": ("iterations",),
        "puma": ("iterations", "clip_lb"),
    },
    "log": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "iter": ("iterations", "exp_iterations", "order"),
    },
    "reciprocal": {
        "haar": ("all_pos",) + _HAAR,
        "bior": ("all_pos",) + _BIOR,
        "spline_lut": ("all_pos",) + _SPLINE_LUT,
        "NR": ("all_pos", "initial", "nr_iters"),
        "spu": ("all_pos", "spu_iters", "spu_max_bits"),
        "fusefss": ("all_pos", "lut_max_bits", "spline_input_bits"),
    },
    "sqrt": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "NR": ("nr_iters", "nr_initial"),
    },
    "inv_sqrt": {
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "bior_scaled": _RANGE_EXT,
        "spline_lut_scaled": _RANGE_EXT_SPLINE,
        "float_lut": ("mantissa_bits",),
        "fusefss": ("lut_max_bits", "spline_input_bits"),
        "NR": ("nr_iters", "nr_initial"),
        "spu": ("spu_iters", "spu_max_bits"),
    },
    "sigmoid_tanh": {
        "haar": _ST_HAAR,
        "bior": _ST_BIOR,
        "spline_lut": _ST_SPLINE_LUT,
        "poly": (),
        "reciprocal": (),
        "fourier": _ST_FS,
        "fusefss": _SPLINE,
    },
    "trigonometry": {
        "haar": ("haar_size_bits",),
        "bior": ("bior_size_bits",),
        "spline_lut": ("lut_size_bits",),
        "NR": ("iterations",),
    },
    "erf": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "Taylor": ("iterations",),
        "poly": (),
        "fourier": _FS,
        "fusefss": _SPLINE,
    },
    "gelu": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "bior-lut-only": _BIOR,
        "spline_lut-lut-only": _SPLINE_LUT,
        "fusefss": _SPLINE,
        "poly": (),
        "erf": (),
        "fourier": _FS,
        "puma": (),
    },
    "silu": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "bior-lut-only": _BIOR,
        "spline_lut-lut-only": _SPLINE_LUT,
        "fusefss": _SPLINE,
        "poly": (),
        "sigmoid": (),
        "fourier": _FS,
        "puma": (),
    },
    "softmax": {
        "composite": (),
        "ode": ("ode_clip", "ode_iter_num", "ode_ub", "ode_lb"),
    },
    "log_softmax": {"composite": ()},
    "layernorm": {"composite": ()},
}


def _indirect_keys(fn, functions):
    """Keys read through another function, or outside PriX."""
    if fn != "exp":
        return set()
    keys = set()
    if (
        functions["exp"]["method"] == "limit"
    ):  # the CrypTen-side config in benchmark_prix_vs_crypten reads it
        keys.add("all_neg")
    nr_guess = functions["reciprocal"]["method"] == "NR" or "NR" in (
        functions["inv_sqrt"]["method"],
        functions["sqrt"]["method"],
    )
    if nr_guess:  # NR initial guesses run exp as `limit`
        keys.add("iterations")
    return keys


def _gelu(x):
    return 0.5 * x * (1 + _erf(x / math.sqrt(2)))


def _silu(x):
    return x / (1 + np.exp(-x))


def _softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _layernorm(x, eps=1e-5):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(
        x.var(-1, keepdims=True) + eps
    )


def _load(mode, overrides=None):
    import jax

    jax.config.update("jax_enable_x64", True)
    import prix
    from prix.config import cfg

    cfg.set_mode(mode)
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    return prix, cfg


# ---------------------------------------------------------------------- configs
class TestPresetConfigs(unittest.TestCase):
    def test_every_preset_sets_table_knobs_explicitly(self):
        """no silent inheritance of table construction from default."""
        for f in PRESET_FILES:
            with open(os.path.join(CONFIG_DIR, f)) as fh:
                enc = (yaml.safe_load(fh) or {}).get("encoder", {})
            for key in ("haar_sampling", "lut_shift"):
                self.assertIn(
                    key, enc, f"{f}: encoder.{key} must be set explicitly"
                )

    def test_presets_only_set_what_their_mode_reads(self):
        """A preset holds its mode's settings; shared ones stay in default."""
        for f in PRESET_FILES:
            if f == "default.yaml":
                continue
            with open(os.path.join(CONFIG_DIR, f)) as fh:
                preset = yaml.safe_load(fh)
            extra_sections = set(preset) - {"encoder", "functions", "mpc", "nn"}
            self.assertFalse(extra_sections, f"{f}: {sorted(extra_sections)}")
            wave = preset["encoder"].get("lut_indexing") == "wave"
            spline_defer = bool(
                preset["encoder"].get("spline_defer_shift")
            ) and any(
                fcfg.get("method") == "fusefss"
                for fcfg in preset["functions"].values()
            )
            spline_input = bool(
                preset["encoder"].get("matmul_defer_shift")
            ) and any(
                fcfg.get("method") == "fusefss"
                for fcfg in preset["functions"].values()
            )
            self.assertEqual(
                set(preset["encoder"]),
                ENCODER_KEYS
                | (WAVE_ENCODER_KEYS if wave else set())
                | (SPLINE_DEFER_ENCODER_KEYS if spline_defer else set())
                | (SPLINE_INPUT_ENCODER_KEYS if spline_input else set()),
                f,
            )
            self.assertLessEqual(
                set(preset["mpc"]) - HE_KEYS,
                {"protocol", "fss_bits", "masked_weights"},
                f,
            )
            if preset["mpc"]["protocol"] != "fss":
                self.assertNotIn("fss_bits", preset["mpc"], f)
            self.assertLessEqual(set(preset.get("nn", {})), {"gradients"}, f)
            functions = preset["functions"]
            for fn, fcfg in functions.items():
                allowed = (
                    set(_METHOD_KEYS[fn].get(fcfg["method"], ()))
                    | {"method"}
                    | _indirect_keys(fn, functions)
                )
                self.assertLessEqual(
                    set(fcfg),
                    allowed,
                    f"{f}: functions.{fn} ({fcfg['method']})",
                )

    def test_method_key_table_covers_every_preset_method(self):
        from prix.config.config import METHOD_KEYS

        for f in PRESET_FILES:
            with open(os.path.join(CONFIG_DIR, f)) as fh:
                functions = yaml.safe_load(fh)["functions"]
            for fn, fcfg in functions.items():
                self.assertIn(
                    fcfg["method"], _METHOD_KEYS[fn], f"{f}: functions.{fn}"
                )
        for fn, methods in _METHOD_KEYS.items():
            self.assertIn(fn, METHOD_KEYS)
            for m, params in methods.items():
                self.assertIn(m, METHOD_KEYS[fn], f"{fn}.{m}")
                self.assertLessEqual(
                    set(params), set(METHOD_KEYS[fn][m]), f"{fn}.{m}"
                )
        self.assertEqual(
            set(METHOD_KEYS["softmax"]), set(_METHOD_KEYS["softmax"])
        )

    def test_unknown_preset_name_raises(self):
        from prix.config.config import PrixConfig

        for name in ("sigma_paper", "puma", "no_such_preset"):
            with self.assertRaisesRegex(ValueError, "unknown preset"):
                PrixConfig.resolve_config_path(name)

    def test_faithful_preset_values(self):
        _, cfg = _load("curl")
        self.assertEqual(cfg.functions.exp.method, "bior")
        self.assertEqual(
            (
                cfg.functions.exp.lut_max_bits,
                cfg.functions.reciprocal.bior_size_bits,
                cfg.functions.inv_sqrt.lut_max_bits,
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.softmax.method,
                cfg.mpc.masked_weights,
            ),
            (6, 7, 1, 2, "composite", False),
        )
        _, cfg = _load("sigma")
        self.assertEqual(cfg.encoder.haar_sampling, "left")
        self.assertEqual(
            cfg.functions.inv_sqrt.method, "float_lut"
        )  # SIGMA's 13-bit float rsqrt
        self.assertEqual(
            (cfg.encoder.precision_bits, cfg.mpc.fss_bits), (16, 64)
        )
        _, cfg = _load("wave")
        self.assertEqual(cfg.encoder.lut_shift, "exact")
        self.assertEqual(
            (cfg.encoder.lut_scale_bits, cfg.encoder.lut_defer_shift),
            (8, True),
        )
        self.assertEqual(
            list(cfg.functions.inv_sqrt.range_scales), [20, 12, 6, 0]
        )
        _, cfg = _load("poly")
        self.assertEqual(cfg.encoder.truncation, "egk")
        self.assertEqual(cfg.encoder.lut_indexing, "egk")
        _, cfg = _load("crypten")
        self.assertFalse(cfg.functions.reciprocal.all_pos)
        self.assertEqual(cfg.functions.softmax.method, "composite")
        self.assertEqual(cfg.encoder.truncation, "egk")
        self.assertEqual(cfg.encoder.lut_indexing, "egk")
        _, cfg = _load("shaft")
        self.assertEqual(cfg.encoder.truncation, "egk")
        self.assertEqual(cfg.encoder.lut_indexing, "egk")
        _, cfg = _load("poly", _puma_overrides())
        self.assertEqual(
            (
                cfg.functions.gelu.method,
                cfg.functions.exp.method,
                cfg.functions.inv_sqrt.method,
            ),
            ("puma", "puma", "spu"),
        )
        self.assertEqual(cfg.encoder.truncation, "egk")
        self.assertEqual(cfg.encoder.lut_indexing, "egk")
        _, cfg = _load("spline")
        self.assertEqual(cfg.encoder.lut_shift, "exact")
        self.assertEqual(
            (
                cfg.functions.log.method,
                cfg.functions.sqrt.method,
                cfg.functions.trigonometry.method,
            ),
            ("spline_lut", "spline_lut", "spline_lut"),
        )

    def test_variants_reference_valid_modes(self):
        sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
        from variants_ablation import ABLATION_VARIANTS

        from prix.config.config import PrixConfig

        required = {
            "table",
            "table_bior",
            "table_haar",
            "table_norange",
            "table_lutonly",
            "sigma_paper",
            "puma",
            "spline_nofold",
            "spline_ars",
            "sigma_egk",
            "sigma_mid",
            "sigma_big",
            "spline_narrow",
        }
        self.assertTrue(required <= set(ABLATION_VARIANTS))
        for name, (mode, ov, desc) in ABLATION_VARIANTS.items():
            self.assertIn(mode, PrixConfig._PRESET_FILES, name)
            self.assertIsInstance(ov, dict)
            self.assertTrue(desc)


class TestPresetLists(unittest.TestCase):
    """Every place that lists all modes names exactly the registered presets."""

    def _presets(self):
        from prix.config.config import PrixConfig

        return set(PrixConfig._PRESET_FILES)

    def _read(self, rel):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            return f.read()

    def test_every_config_key_is_documented(self):
        import glob
        import re

        doc = self._read("docs/modes_and_configuration.md")
        keys = set()

        def walk(d, path=()):
            for k, v in d.items():
                if isinstance(v, dict):
                    walk(v, path + (k,))
                else:
                    keys.add(path + (k,))

        for f in glob.glob(os.path.join(ROOT, "prix", "config", "*.yaml")):
            with open(f, encoding="utf-8") as fh:
                walk(yaml.safe_load(fh) or {})
        missing = sorted(
            ".".join(k)
            for k in keys
            if not re.search(rf"[`.]{re.escape(k[-1])}\b", doc)
        )
        self.assertEqual(
            missing, [], "config keys missing from modes_and_configuration.md"
        )

    def test_lists_match_the_registry(self):
        import re

        import prix

        doc = self._read("docs/modes_and_configuration.md")
        table = set(re.findall(r'^\| (?:\*\*)?`"(\w+)"`', doc, re.M))

        def loop(rel):
            m = re.search(r"for mode in \[(.*?)\]:", self._read(rel), re.S)
            return set(re.findall(r'\\?"(\w+)\\?"', m.group(1)))

        api = re.search(
            r"Switches PriX's active configuration preset \((.*?)\)",
            self._read("docs/api_reference.md"),
        )
        lists = {
            "docs/modes_and_configuration.md mode table": table,
            "prix.set_mode docstring": set(
                re.findall(r"^\s*- '(\w+)':", prix.set_mode.__doc__, re.M)
            ),
            "README.md mode loop": loop("README.md"),
            "docs/quickstart.md mode loop": loop("docs/quickstart.md"),
            "examples/07_tpu.ipynb mode loop": loop("examples/07_tpu.ipynb"),
            "examples/08_real_model_accuracy.ipynb mode loop": loop(
                "examples/08_real_model_accuracy.ipynb"
            ),
            "docs/api_reference.md set_mode": set(
                re.findall(r'`"(\w+)"`', api.group(1))
            ),
        }
        for where, names in lists.items():
            self.assertEqual(names, self._presets(), where)

    def test_removed_preset_files_are_gone(self):
        from prix.config.config import PrixConfig

        files = set(os.listdir(os.path.join(ROOT, "prix", "config")))
        used = set(PrixConfig._PRESET_FILES.values()) | {"default.yaml"}
        self.assertEqual({f for f in files if f.endswith(".yaml")}, used)
        self.assertNotIn("default", PrixConfig._PRESET_FILES)


# ----------------------------------------------------------------------- tables
class TestTables(unittest.TestCase):
    def setUp(self):
        self.prix, self.cfg = _load("spline")
        from prix.luts import LookupTables

        self.LT = LookupTables

    def test_decode_float64(self):
        """40000.0000153 (2^16-scaled) survives decode."""
        import jax.numpy as jnp

        from prix.encoder import decode

        v = jnp.asarray([40000 * 65536 + 1], dtype=jnp.int64)
        self.assertEqual(float(decode(v, 16)[0]), 40000 + 2.0**-16)

    def test_haar_left_mean_mid(self):
        """left = f(x_k) (SIGMA), mean = bin average, mid = f(x_k + h/2)."""

        def f(x):
            return np.reciprocal(np.sqrt(x))

        out = {}
        for s in ("left", "mean", "mid"):
            self.LT.generate_haar(4, 8, f, f"t_{s}", sampling=s)
            out[s] = (
                np.asarray(dict.__getitem__(self.LT.LUTs, f"t_{s}")) / 65536.0
            )
        h = 16 / 256
        k = np.arange(256)
        np.testing.assert_allclose(out["left"][1:], f(k[1:] * h), rtol=1e-4)
        self.assertAlmostEqual(
            out["left"][0], 256.0, places=2
        )  # x_0 = 0 -> 1 ULP
        np.testing.assert_allclose(out["mid"], f(k * h + h / 2), rtol=1e-4)
        self.assertTrue(
            np.all(out["mean"][1:] < out["left"][1:])
        )  # decreasing f: mean below left edge
        with self.assertRaises(ValueError):
            with self.cfg.temp_override({"encoder.haar_sampling": "bogus"}):
                self.LT.haar_sampling("gelu_haar")
        with self.cfg.temp_override(
            {
                "functions.gelu.haar_sampling": "mid",
                "encoder.haar_sampling": "left",
            }
        ):
            self.assertEqual(self.LT.haar_sampling("gelu_haar"), "mid")
            self.assertEqual(self.LT.haar_sampling("silu_haar"), "left")

    def test_endpoint_window_table_exact_at_knots(self):
        """e=20 window (inputs on knots) is exact; e=12 is not endpoint."""
        self.assertTrue(self.LT._inv_sqrt_window_endpoint(20))
        self.assertFalse(self.LT._inv_sqrt_window_endpoint(12))
        t = np.asarray(
            self.LT.get_lut("inv_sqrt_spline_lut_s20"), dtype=np.float64
        )
        j = 16 + 16 - 12
        c0 = t[0] / 2.0 ** (16 + j)
        k = np.arange(1, 4096)
        np.testing.assert_allclose(
            c0[1:], 2.0**10 / np.sqrt(16.0 * k), rtol=1e-9
        )

    def test_float_table(self):
        t = (
            np.asarray(self.LT.get_lut("inv_sqrt_float"), dtype=np.float64)
            / 65536.0
        )
        self.assertEqual(t.shape, (2**13,))
        # X = 1 (e=0, m=0) -> x = 2^-16 -> 256; X = 2^16 * 3 (e=17, m=64) -> 3
        self.assertAlmostEqual(t[0], 256.0, places=3)
        self.assertAlmostEqual(t[17 * 128 + 64], 3**-0.5, places=4)

    def test_spline_lut_vs_bior_and_removed_legacy_keys(self):
        from prix.config import cfg
        from prix.luts import LookupTables

        with cfg.temp_override(
            {
                "functions.inv_sqrt.lut_size_bits": 12,
                "functions.inv_sqrt.bior_size_bits": 12,
                "functions.inv_sqrt.lut_max_bits": 4,
            }
        ):
            t_spline = np.asarray(LookupTables.get_lut("inv_sqrt_spline_lut"))
            t_bior = np.asarray(LookupTables.get_lut("inv_sqrt_bior"))
        self.assertEqual(t_spline.shape, t_bior.shape)
        self.assertFalse(np.array_equal(t_spline, t_bior))
        # Removed legacy keys must be rejected by check_known_keys.
        for legacy in (
            "encoder.wavelet_method",
            "encoder.bior_scale_bits",
            "encoder.bior_defer_shift",
        ):
            with self.assertRaises(ValueError):
                cfg.check_known_keys({legacy: 0})


# ------------------------------------------------------------------ MPC helpers
def _run(fn, mode, timeout=900, **kw):
    import prix

    return prix.run(fn, world_size=2, mode=mode, timeout=timeout, **kw)


# spline with first-order Chebyshev-node tables for inv_sqrt (four windows) and
# erf, as in the table variant.
_FSS_LUT_METHODS = {
    "functions.inv_sqrt.method": "spline_lut_scaled",
    "functions.inv_sqrt.lut_size_bits": 12,
    "functions.erf.method": "spline_lut",
    "functions.erf.lut_size_bits": 8,
    "functions.erf.lut_max_bits": 5,
}


def _party_fss_lut(overrides):
    import jax.numpy as jnp

    import prix
    from prix import fss
    from prix.array import Array
    from prix.config import cfg

    prix.set_mode("spline", overrides=overrides)
    out = {}
    # public @ precision-0 private
    bits = prix.array(np.asarray([[-1.0, 2.0], [3.0, -4.0]], np.float32)) < 0
    w = np.asarray([[0.25, 1.5], [-0.75, 0.125]], np.float64)
    out["pubmat"] = np.asarray(bits.__rmatmul__(w).reconstruct(), np.float64)
    # saturation of the range-extended inv_sqrt
    v = np.asarray([2.0**-16, 0.0, 3.0, 7e4, 1e6, 2.0**-14], np.float32)
    out["inv_sqrt"] = np.asarray(
        prix.array(v).inv_sqrt().reconstruct(), np.float64
    )
    with cfg.temp_override(
        {
            "functions.inv_sqrt.method": "haar_scaled",
            "functions.inv_sqrt.haar_size_bits": 12,
            "encoder.haar_sampling": "left",
        }
    ):
        out["haar_left"] = np.asarray(
            prix.array(v[:1]).inv_sqrt().reconstruct(), np.float64
        )
    with cfg.temp_override(
        {
            "functions.inv_sqrt.method": "haar_scaled",
            "functions.inv_sqrt.haar_size_bits": 12,
            "encoder.haar_sampling": "mean",
        }
    ):
        out["haar_mean"] = np.asarray(
            prix.array(v[:1]).inv_sqrt().reconstruct(), np.float64
        )
    # erf with batched sign/range check
    xe = np.linspace(-6, 6, 61).astype(np.float32)
    out["erf"] = np.asarray(prix.array(xe).erf().reconstruct(), np.float64)
    # exact final shift vs Wave's local shift on shares that wrap
    j = 20
    Y = -1000 * (1 << j)
    s0 = (1 << 63) - 1
    s1 = Y + (1 << 63) + 1
    import prix.communicator as comm

    rank = comm.get().get_rank()
    hat = jnp.asarray([[1], [0], [Y], [0]], dtype=jnp.int64)
    bvr = jnp.zeros((8, 1), dtype=jnp.int64)
    wrap = lambda v: ((int(v) + (1 << 63)) % (1 << 64)) - (1 << 63)  # noqa: E731  (to signed int64)
    bvr = bvr.at[7, 0].set(
        jnp.int64(wrap(Y - s0)) if rank == 0 else jnp.int64(wrap(-s1))
    )
    shifted = {}
    with cfg.temp_override(
        {"encoder.lut_shift": "exact", "encoder.lut_defer_shift": False}
    ):
        y = fss._lut_final_shift(hat, bvr, j, rank == 0, (1,), None)
    y = Array.from_shares(y.share.reshape(1), precision=0)
    shifted["exact"] = int(np.asarray(y.reconstruct())[0])
    try:
        with cfg.temp_override({"encoder.lut_shift": "local"}):
            fss._lut_final_shift(hat, bvr, j, rank == 0, (1,), None)
        shifted["local_rejected"] = False
    except ValueError:
        shifted["local_rejected"] = True
    out["shift"] = shifted
    return out


def _party_sigma():
    import prix
    from prix import approximations
    from prix import fss
    from prix.config import cfg

    out = {}
    v = np.asarray(
        [2.0**-12, 0.01, 0.37, 1.0, 5.5, 17.0, 300.0, 7e4, 2.0**30], np.float32
    )
    out["float_lut"] = np.asarray(
        prix.array(v).inv_sqrt().reconstruct(), np.float64
    )
    # SIGMA nExp: no dummy random opening, one Pi^TR
    calls = {"tr": 0}
    orig_tr, orig_rand = (
        fss.sigma_tr_trunc,
        approximations.generate_random_ring_element,
    )

    def _tr(x, t):
        calls["tr"] += 1
        return orig_tr(x, t)

    def _no_rand(*a, **k):
        raise AssertionError("dummy round still present")

    fss.sigma_tr_trunc, approximations.generate_random_ring_element = (
        _tr,
        _no_rand,
    )
    try:
        xs = np.linspace(-15, 0, 31).astype(np.float32)
        with cfg.temp_override({"functions.exp.all_neg": True}):
            out["nexp"] = np.asarray(
                prix.array(xs).exp().reconstruct(), np.float64
            )
    finally:
        fss.sigma_tr_trunc, approximations.generate_random_ring_element = (
            orig_tr,
            orig_rand,
        )
    out["tr_calls"] = calls["tr"]
    # tailored_haar saturation
    with cfg.temp_override(
        {
            "functions.inv_sqrt.method": "tailored_haar",
            "functions.inv_sqrt.tailored_1_lut_max_bits": 4,
            "functions.inv_sqrt.tailored_1_haar_size_bits": 10,
            "functions.inv_sqrt.tailored_0_haar_size_bits": 10,
        }
    ):
        out["tailored"] = np.asarray(
            prix.array(np.asarray([0.5, 4.0, 20.0, 1e4], np.float32))
            .inv_sqrt()
            .reconstruct(),
            np.float64,
        )
    return out


def _party_curl_scaled():
    import prix

    prix.set_mode(
        "curl",
        overrides={
            "functions.inv_sqrt.method": "bior_scaled",
            "functions.inv_sqrt.lut_max_bits": 16,
            "functions.inv_sqrt.bior_size_bits": 12,
            "functions.inv_sqrt.range_scales": [20, 12, 6, 0],
        },
    )
    v = np.asarray([2.0**-14, 2.0**-9, 0.3, 7.0, 900.0, 3e4], np.float32)
    return np.asarray(prix.array(v).inv_sqrt().reconstruct(), np.float64)


def _party_scaled_rounds(mode, overrides):
    """Online rounds of one range-extended inv_sqrt, and its values."""
    import prix

    prix.set_mode(mode, overrides=overrides)
    c = prix.comm.get()
    v = np.asarray([2.0**-14, 2.0**-9, 0.3, 7.0, 900.0, 3e4], np.float32)
    x = prix.array(v)
    c.set_verbosity(True)
    c.reset_communication_stats()
    y = x.inv_sqrt()
    rounds = c.comm_rounds
    c.set_verbosity(False)
    return rounds, np.asarray(y.reconstruct(), np.float64)


_SCALED = {
    "functions.inv_sqrt.method": "bior_scaled",
    "functions.inv_sqrt.lut_max_bits": 16,
    "functions.inv_sqrt.bior_size_bits": 12,
    "functions.inv_sqrt.range_scales": [20, 12, 6, 0],
}


def _puma_overrides():
    """The `puma` paper variant's overrides on top of preset poly."""
    sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
    from variants_ablation import ABLATION_VARIANTS

    mode, overrides, _ = ABLATION_VARIANTS["puma"]
    assert mode == "poly", mode
    return dict(overrides)


def _party_puma(overrides):
    import prix

    prix.set_mode("poly", overrides=overrides)
    out = {}
    x = np.linspace(-6, 6, 97).astype(np.float32)
    out["gelu"] = np.asarray(prix.array(x).gelu().reconstruct(), np.float64)
    out["silu"] = np.asarray(prix.array(x).silu().reconstruct(), np.float64)
    xn = np.linspace(-20, 0, 41).astype(np.float32)
    out["exp"] = np.asarray(prix.array(xn).exp().reconstruct(), np.float64)
    v = np.asarray(
        [2.0**-10, 0.01, 0.5, 1.0, 3.0, 77.0, 5000.0, 1e6], np.float32
    )
    out["rsqrt"] = np.asarray(
        prix.array(v).inv_sqrt().reconstruct(), np.float64
    )
    out["recip"] = np.asarray(
        prix.array(v).reciprocal().reconstruct(), np.float64
    )
    return out


_X_ACT = np.linspace(-3.5, 3.5, 57).astype(np.float32)
_rng = np.random.default_rng(1)
_S = _rng.normal(0, 2.0, size=(3, 16)).astype(np.float32)
_LN = _rng.normal(0.3, 1.0, size=(3, 32)).astype(np.float32)


def _party_variants(names):
    sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
    from variants_ablation import ABLATION_VARIANTS

    import prix

    out = {}
    for name in names:
        mode, ov, _ = ABLATION_VARIANTS[name]
        prix.set_mode(mode, overrides=dict(ov) or None)
        out[name] = {
            "gelu": np.asarray(
                prix.array(_X_ACT).gelu().reconstruct(), np.float64
            ),
            "softmax": np.asarray(
                prix.array(_S).softmax(dim=-1).reconstruct(), np.float64
            ),
            "layernorm": np.asarray(
                prix.array(_LN).layernorm().reconstruct(), np.float64
            ),
        }
    return out


def _party_fss_lut_vs_bior():
    sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
    from variants_ablation import ABLATION_VARIANTS

    import prix
    import prix.communicator as comm

    c = comm.get()
    xg = np.linspace(-3.95, 3.95, 129, dtype=np.float32)
    xl = np.linspace(0.5, 4.0, 65, dtype=np.float32)
    xi = np.linspace(0.25, 4.0, 129, dtype=np.float32)
    out = {}
    for name in ("table", "table_bior"):
        mode, ov, _ = ABLATION_VARIANTS[name]
        prix.set_mode(mode, overrides=dict(ov))
        xg_sh = prix.array(xg)
        s_sh = prix.array(_S)
        ln_sh = prix.array(_LN)
        xl_sh = prix.array(xl)
        xi_sh = prix.array(xi)

        c.reset_communication_stats()
        yg_sh = xg_sh.gelu()
        g_cost = (int(c.comm_rounds), int(c.comm_bytes))

        c.reset_communication_stats()
        ysm_sh = s_sh.softmax(dim=-1)
        sm_cost = (int(c.comm_rounds), int(c.comm_bytes))

        c.reset_communication_stats()
        yln_sh = ln_sh.layernorm()
        ln_cost = (int(c.comm_rounds), int(c.comm_bytes))

        c.reset_communication_stats()
        yi_sh = xi_sh.inv_sqrt()
        i_cost = (int(c.comm_rounds), int(c.comm_bytes))

        yl_sh = xl_sh.log()
        out[name] = {
            "costs": (g_cost, sm_cost, ln_cost, i_cost),
            "gelu": np.asarray(yg_sh.reconstruct(), np.float64),
            "softmax": np.asarray(ysm_sh.reconstruct(), np.float64),
            "layernorm": np.asarray(yln_sh.reconstruct(), np.float64),
            "inv_sqrt": np.asarray(yi_sh.reconstruct(), np.float64),
            "log": np.asarray(yl_sh.reconstruct(), np.float64),
        }
    return out


def _party_range_probe():
    import prix
    from prix import ringprobe

    ringprobe.reset_range()
    ringprobe.enable_range(True, mode="record")
    try:
        x = prix.array(np.array([-12.0, -2.0, 1.0, 10.0], dtype=np.float32))
        _ = x.gelu().reconstruct()
        stats = ringprobe.range_stats()
        ringprobe.enable_range(True, mode="raise")
        raised = None
        try:
            _ = x.gelu().reconstruct()
        except ValueError as exc:
            raised = str(exc)
        return stats, raised
    finally:
        ringprobe.enable_range(False)
        ringprobe.reset_range()


# -------------------------------------------------------------------- MPC tests
class TestMPCNumerics(unittest.TestCase):
    def test_fss_lut_fixes(self):
        r = _run(_party_fss_lut, "spline", overrides=_FSS_LUT_METHODS)
        bits = np.asarray([[1, 0], [0, 1]], np.float64)
        w = np.asarray([[0.25, 1.5], [-0.75, 0.125]])
        np.testing.assert_allclose(r["pubmat"], w @ bits, atol=1e-6)
        got = r["inv_sqrt"]
        self.assertAlmostEqual(
            got[0], 256.0, delta=0.01
        )  # e=20 endpoint table: exact
        self.assertAlmostEqual(
            got[1], 256.0, delta=0.01
        )  # x < 1 ULP saturates to 2^(f/2)
        self.assertAlmostEqual(got[2], 3**-0.5, delta=1e-3)
        self.assertAlmostEqual(
            got[3], 2.0**-8, delta=2e-4
        )  # x >= 2^16 saturates
        self.assertAlmostEqual(got[4], 2.0**-8, delta=2e-4)
        self.assertAlmostEqual(got[5], 128.0, delta=0.01)
        self.assertAlmostEqual(
            r["haar_left"][0], 256.0, delta=0.01
        )  # point sample exact
        self.assertLess(r["haar_mean"][0], 230.0)  # bin mean: biased low (~212)
        xe = np.linspace(-6, 6, 61)
        self.assertLess(np.abs(r["erf"] - _erf(xe)).max(), 0.01)
        Y = -1000 * (1 << 20)
        self.assertLessEqual(abs(r["shift"]["exact"] - (Y >> 20)), 1)
        self.assertTrue(r["shift"]["local_rejected"])

    def test_sigma_preset_fixes(self):
        r = _run(_party_sigma, "sigma")
        v = np.asarray(
            [2.0**-12, 0.01, 0.37, 1.0, 5.5, 17.0, 300.0, 7e4, 2.0**30]
        )
        rel = r["float_lut"] / v**-0.5 - 1
        self.assertLess(
            np.abs(rel[:-1]).max(), 0.01, rel
        )  # 7-bit mantissa: <= 2^-8 relative
        self.assertLess(
            abs(r["float_lut"][-1] - 2.0**-15), 2.0**-14
        )  # tiny output, no wrap
        xs = np.linspace(-15, 0, 31)
        self.assertLess(np.abs(r["nexp"] - np.exp(xs)).max(), 2e-3)
        self.assertGreaterEqual(r["tr_calls"], 1)
        t = r["tailored"]
        self.assertAlmostEqual(
            t[2], 0.25, delta=0.01
        )  # x >= 16 saturates (was a wrapped index)
        self.assertAlmostEqual(t[3], 0.25, delta=0.01)
        self.assertAlmostEqual(t[1], 0.5, delta=0.01)

    def test_one_hot_bior_scaled_no_overflow(self):
        """One-hot: range-extended first-order windows under Curl LUTs."""
        got = _run(_party_curl_scaled, "curl")
        v = np.asarray([2.0**-14, 2.0**-9, 0.3, 7.0, 900.0, 3e4])
        rel = got / v**-0.5 - 1
        self.assertLess(np.abs(rel).max(), 0.02, rel)

    def test_one_hot_windows_batched(self):
        """Range-extended windows run as one batched one-hot LUT call.

        One call takes 4 rounds instead of 4 x 4 for one call per window, and
        stacked tables also work with FSS comparisons and one-hot LUTs
        (`lut_indexing: egk`), which must read the full table size.
        """
        v = np.asarray([2.0**-14, 2.0**-9, 0.3, 7.0, 900.0, 3e4])
        import prix

        def run(mode, ov):
            return prix.run(
                _party_scaled_rounds,
                mode,
                ov,
                world_size=2,
                mode=mode,
                timeout=900,
            )

        rounds, got = run("curl", _SCALED)
        self.assertLess(np.abs(got / v**-0.5 - 1).max(), 0.02)
        # 4 rounds of LUT + the batched comparison (8 GMW rounds) + 1 mux round
        self.assertLessEqual(rounds, 14, rounds)

    def test_puma_variant(self):
        r = _run(_party_puma, "poly", overrides=_puma_overrides())
        x = np.linspace(-6, 6, 97)
        self.assertLess(np.abs(r["gelu"] - _gelu(x)).max(), 0.02)
        self.assertLess(np.abs(r["silu"] - _silu(x)).max(), 0.02)
        xn = np.linspace(-20, 0, 41)
        self.assertLess(np.abs(r["exp"] - np.exp(xn)).max(), 0.02)
        self.assertTrue(np.all(r["exp"][xn < -14] == 0))
        v = np.asarray([2.0**-10, 0.01, 0.5, 1.0, 3.0, 77.0, 5000.0, 1e6])
        self.assertLess(np.abs(r["rsqrt"] / v**-0.5 - 1).max(), 0.01)
        rec_err = np.abs(r["recip"] - 1 / v)
        self.assertTrue(
            np.all(rec_err <= np.maximum(0.01 / v, 2.0**-16)), rec_err
        )  # 1% or 4 ULP at f=18

    def test_all_ablation_variants(self):
        sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
        from variants_ablation import ABLATION_VARIANTS

        groups = {}
        for name, (mode, _, _) in ABLATION_VARIANTS.items():
            groups.setdefault(mode, []).append(name)
        tol = {"gelu": 0.06, "softmax": 0.06, "layernorm": 0.06}
        # Variants with documented limits: "<variant>.<fn>": (tol, input mask).
        known = {}
        bad = []
        for mode, names in groups.items():
            res = _run(functools.partial(_party_variants, names), mode)
            for name in names:
                ref = {
                    "gelu": _gelu(_X_ACT.astype(np.float64)),
                    "softmax": _softmax(_S.astype(np.float64)),
                    "layernorm": _layernorm(_LN.astype(np.float64)),
                }
                for fn, t in tol.items():
                    t, sel = known.get(f"{name}.{fn}", (t, None))
                    diff = np.abs(res[name][fn] - ref[fn])
                    err = float((diff[sel] if sel is not None else diff).max())
                    if not err <= t:
                        bad.append(f"{name}.{fn}: {err:.3g}")
        self.assertFalse(bad, "; ".join(bad))

    def test_validate_overrides_and_strict_temp_override(self):
        import warnings

        from prix.config import cfg

        with cfg.temp_override({}):
            cfg.set_mode("spline")
            cfg.functions.gelu.method = "bior"
            # Valid override for active method ('bior')
            self.assertEqual(
                cfg.validate_overrides(
                    {"functions.gelu.lut_max_bits": 3}, strict=True
                ),
                [],
            )
            # Switching method + providing that method's parameter is valid
            with cfg.temp_override(
                {
                    "functions.gelu.method": "fourier",
                    "functions.gelu.fs_terms": 10,
                },
                strict=True,
            ):
                self.assertEqual(cfg.functions.gelu.method, "fourier")
                self.assertEqual(cfg.functions.gelu.fs_terms, 10)
            with cfg.temp_override(
                {
                    "functions.gelu.method": "fusefss",
                    "functions.gelu.spline_bound": 4.0,
                },
                strict=True,
            ):
                self.assertEqual(cfg.functions.gelu.method, "fusefss")
                self.assertEqual(cfg.functions.gelu.spline_bound, 4.0)
            # Parameter ignored by active method ('bior' ignores 'fs_terms')
            with self.assertRaisesRegex(ValueError, "not read by"):
                with cfg.temp_override(
                    {"functions.gelu.fs_terms": 10}, strict=True
                ):
                    pass
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                issues = cfg.validate_overrides(
                    {"functions.gelu.fs_terms": 10}, strict=False
                )
                self.assertEqual(len(issues), 1)
                self.assertEqual(len(w), 1)
            # Unknown parameter / function / top-level section
            for bad_override in (
                {"functions.gelu.nonexistent_param": 1},
                {"functions.no_such_fn.method": "bior"},
                {"unknown_section.foo": 1},
                {"functions.gelu.method": "no_such_method"},
            ):
                with self.assertRaises(ValueError):
                    cfg.validate_overrides(bad_override, strict=True)

    def test_unknown_config_keys_raise(self):
        import prix
        from prix.config import cfg

        # Removed keys (and typos) must not be accepted as silent no-ops.
        for dead in (
            "mpc.allow_insecure_truncation",
            "mpc.allow_insecure_prng",
            "encoder.int_div",
            "functions.gelu.no_such_param",
        ):
            with cfg.temp_override({}):
                cfg.set_mode("spline")
                self.assertEqual(cfg.unknown_keys({dead: 1}), [dead])
                with self.assertRaisesRegex(ValueError, "Unknown config key"):
                    with cfg.temp_override({dead: True}):
                        pass
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    cfg.validate_overrides({dead: True}, strict=True)
                with self.assertRaisesRegex(ValueError, "Unknown config key"):
                    prix.set_mode("spline", overrides={dead: True})
        # Keys defined only by a preset, per-function Haar sampling and the
        # shorthand `{fn: method}` overrides stay valid in every mode.
        with cfg.temp_override({}):
            cfg.set_mode("spline")
            self.assertEqual(
                cfg.unknown_keys(
                    {
                        "mpc.he_linear": True,
                        "mpc.he_num_primes": 6,
                        "functions.gelu.haar_sampling": "left",
                        "functions.inv_sqrt.range_scales": [20, 12, 6, 0],
                    }
                ),
                [],
            )
            prix.set_mode("spline", overrides={"gelu": "haar"})
            self.assertEqual(cfg.functions.gelu.method, "haar")

    def test_range_probe_unit_and_mpc(self):
        import warnings

        from prix import ringprobe

        ringprobe.reset_range()
        ringprobe.enable_range(True, mode="record")
        try:
            ringprobe.record_range_values(
                "log.bior", [2.0**-16, 1.0, 64.0, -0.5], 2.0**-16, 64.0
            )
            st = ringprobe.range_stats()["log.bior"]
            self.assertEqual(st["n"], 4)
            self.assertEqual(st["violations"], 2)
            self.assertEqual(st["below_lo"], 1)
            self.assertEqual(st["above_hi"], 1)
            self.assertAlmostEqual(st["violation_rate"], 0.5)

            ringprobe.enable_range(True, mode="warn")
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                ringprobe.record_range_values(
                    "log.bior", [100.0], 2.0**-16, 64.0
                )
                self.assertEqual(len(w), 1)

            ringprobe.enable_range(True, mode="raise")
            with self.assertRaisesRegex(ValueError, "Domain violation"):
                ringprobe.record_range_values(
                    "log.bior", [100.0], 2.0**-16, 64.0
                )
        finally:
            ringprobe.enable_range(False)
            ringprobe.reset_range()

        stats, raised = _run(_party_range_probe, "wave")
        self.assertIn("gelu.bior-lut-only", stats)
        self.assertEqual(stats["gelu.bior-lut-only"]["violations"], 2)
        self.assertEqual(stats["gelu.bior-lut-only"]["below_lo"], 1)
        self.assertEqual(stats["gelu.bior-lut-only"]["above_hi"], 1)
        self.assertIn("Domain violation", raised or "")

    def test_fss_lut_vs_bior_cost_and_accuracy(self):
        """table and table_bior match online cost; minimax beats pywt."""
        from prix.config import cfg

        xg = np.linspace(-3.95, 3.95, 129, dtype=np.float32).astype(np.float64)
        xl = np.linspace(0.5, 4.0, 65, dtype=np.float32).astype(np.float64)
        xi = np.linspace(0.25, 4.0, 129, dtype=np.float32).astype(np.float64)
        ref_gelu = _gelu(xg)
        ref_log = np.log(xl)
        ref_inv_sqrt = xi**-0.5

        for dlr_ov in (
            {},
            {"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        ):
            with cfg.temp_override(dlr_ov):
                res = _run(_party_fss_lut_vs_bior, "spline")
            lut_r, bior_r = res["table"], res["table_bior"]
            # Identical online rounds and bytes across GeLU, Softmax, LN, rsqrt.
            self.assertEqual(lut_r["costs"], bior_r["costs"])
            self.assertLess(
                np.abs(lut_r["gelu"] - ref_gelu).max(),
                np.abs(bior_r["gelu"] - ref_gelu).max(),
            )
            self.assertLess(
                np.abs(lut_r["log"] - ref_log).max(),
                np.abs(bior_r["log"] - ref_log).max(),
            )
            self.assertLess(
                np.abs(lut_r["inv_sqrt"] - ref_inv_sqrt).max(),
                np.abs(bior_r["inv_sqrt"] - ref_inv_sqrt).max(),
            )


if __name__ == "__main__":
    unittest.main()

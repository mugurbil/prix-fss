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

# What a preset may set, by selected method (prix/approximations, prix/luts.py).
ENCODER_KEYS = {"precision_bits", "truncation", "lut_indexing"}
# Read only by Haar 0th-order / wavelet tables (`haar*`, `split`, `bior*`).
HAAR_ENCODER_KEYS = {"haar_sampling"}
# Read only by deferred first-order LUTs (Wave or Step with `lut_defer_shift`).
WAVE_ENCODER_KEYS = {"lut_scale_bits", "lut_defer_shift"}
# Read only by spline gates (a preset with a `spline` method).
SPLINE_DEFER_ENCODER_KEYS = {
    "spline_scale_bits",
    "spline_defer_shift",
    "power_defer_shift",
}
# Read only by spline gates and FuseFSS DMPF gates (a preset with a
# `spline` or `fusefss` method).
GATE_INPUT_ENCODER_KEYS = {"matmul_defer_shift"}
# Read only by spline gates (a preset with a `spline` method).
SPLINE_SELECTOR_KEYS = {"spline_selector"}
HE_KEYS = {
    "he_linear",
    "he_poly_degree",
    "he_plain_bits",
    "he_flood_bits",
    "he_weight_int_bits",
    "he_num_primes",
    "he_allow_insecure_toy",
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
        """default.yaml sets defaults; presets declare required keys."""
        with open(os.path.join(CONFIG_DIR, "default.yaml")) as fh:
            default_enc = (yaml.safe_load(fh) or {}).get("encoder", {})
        for key in ENCODER_KEYS | HAAR_ENCODER_KEYS:
            self.assertIn(
                key, default_enc, f"default.yaml: encoder.{key} must be set"
            )
        for f in PRESET_FILES:
            with open(os.path.join(CONFIG_DIR, f)) as fh:
                enc = (yaml.safe_load(fh) or {}).get("encoder", {})
            for key in ENCODER_KEYS:
                self.assertIn(
                    key, enc, f"{f}: encoder.{key} must be set explicitly"
                )

    def test_presets_only_set_what_their_mode_reads(self):
        """A preset holds its mode's settings; shared ones stay in default."""
        from prix.config.config import METHOD_KEYS

        for f in PRESET_FILES:
            if f == "default.yaml":
                continue
            with open(os.path.join(CONFIG_DIR, f)) as fh:
                preset = yaml.safe_load(fh)
            extra_sections = set(preset) - {"encoder", "functions", "mpc"}
            self.assertFalse(extra_sections, f"{f}: {sorted(extra_sections)}")
            methods = {
                fcfg.get("method") for fcfg in preset["functions"].values()
            }
            wave = preset["encoder"].get("lut_indexing") == "wave" or (
                bool(preset["encoder"].get("lut_defer_shift"))
                and any(
                    m.startswith(("bior", "spline_lut")) for m in methods if m
                )
            )
            uses_haar = any(
                m == "split" or m.startswith(("haar", "bior")) for m in methods
            )
            spline_defer = (
                bool(preset["encoder"].get("spline_defer_shift"))
                or bool(preset["encoder"].get("power_defer_shift"))
            ) and "spline" in methods
            gate_input = bool(
                preset["encoder"].get("matmul_defer_shift")
            ) and bool(methods & {"spline", "fusefss"})
            self.assertEqual(
                set(preset["encoder"]),
                ENCODER_KEYS
                | (HAAR_ENCODER_KEYS if uses_haar else set())
                | (WAVE_ENCODER_KEYS if wave else set())
                | (SPLINE_DEFER_ENCODER_KEYS if spline_defer else set())
                | (GATE_INPUT_ENCODER_KEYS if gate_input else set())
                | (
                    SPLINE_SELECTOR_KEYS
                    if "spline_selector" in preset["encoder"]
                    and "spline" in methods
                    else set()
                ),
                f,
            )
            self.assertLessEqual(
                set(preset["mpc"]) - HE_KEYS,
                {
                    "protocol",
                    "cmp",
                    "fss_bits",
                    "masked_weights",
                    "gate_input_bits",
                },
                f,
            )
            if preset["mpc"]["protocol"] != "fss":
                self.assertNotIn("fss_bits", preset["mpc"], f)
            else:
                self.assertNotIn("cmp", preset["mpc"], f)
            functions = preset["functions"]
            for fn, fcfg in functions.items():
                allowed = (
                    set(METHOD_KEYS[fn].get(fcfg["method"], ()))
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
                    fcfg["method"], METHOD_KEYS[fn], f"{f}: functions.{fn}"
                )
        with open(os.path.join(CONFIG_DIR, "default.yaml")) as fh:
            default_fns = yaml.safe_load(fh)["functions"]
        for fn, methods in METHOD_KEYS.items():
            for param in set().union(*methods.values()):
                if param == "haar_sampling" or (
                    fn == "inv_sqrt" and param in ("nr_iters", "nr_initial")
                ):
                    continue
                self.assertIn(
                    param,
                    default_fns[fn],
                    f"default.yaml: functions.{fn}.{param} missing",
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
            (6, 7, 1, 2, "composite", True),
        )
        _, cfg = _load("sigma")
        self.assertEqual(cfg.encoder.haar_sampling, "left")
        self.assertEqual(cfg.encoder.truncation, "sigma_ars")
        self.assertEqual(
            cfg.functions.inv_sqrt.method, "float_lut"
        )  # SIGMA's 13-bit float rsqrt
        self.assertEqual(
            (cfg.encoder.precision_bits, cfg.mpc.fss_bits), (16, 64)
        )
        self.assertEqual(
            (
                cfg.functions.sigmoid_tanh.haar_size_bits,
                cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
                cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
            ),
            (14, 4, 3),
        )
        _, cfg = _load("wave")
        self.assertEqual(cfg.encoder.truncation, "sigma_ars")
        self.assertEqual(
            (cfg.encoder.lut_scale_bits, cfg.encoder.lut_defer_shift),
            (8, True),
        )
        self.assertEqual(
            list(cfg.functions.inv_sqrt.range_scales), [20, 12, 6, 0]
        )
        self.assertEqual(
            (
                cfg.functions.gelu.bior_size_bits,
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.silu.bior_size_bits,
                cfg.functions.silu.lut_max_bits,
                cfg.functions.erf.bior_size_bits,
                cfg.functions.erf.lut_max_bits,
                cfg.functions.sigmoid_tanh.bior_size_bits,
                cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
                cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
            ),
            (6, 2, 7, 4, 6, 2, 6, 4, 3),
        )
        # Every preset truncates under the standard functionality; the
        # non-FSS ones with Step-ARS (step_ars_sum), exact LUT indexing, and
        # 2-round Step comparisons (TruncPr is the <preset>_prob variants).
        for mode in ("step", "curl", "poly", "crypten", "shaft"):
            _, cfg = _load(mode)
            self.assertEqual(cfg.encoder.truncation, "step_ars_sum", mode)
            self.assertEqual(cfg.encoder.lut_indexing, "exact", mode)
            self.assertEqual(cfg.mpc.cmp, "step_sum", mode)
        _, cfg = _load("crypten")
        self.assertFalse(cfg.functions.reciprocal.all_pos)
        self.assertEqual(cfg.functions.softmax.method, "composite")
        _, cfg = _load("poly", _puma_overrides())
        self.assertEqual(
            (
                cfg.functions.gelu.method,
                cfg.functions.exp.method,
                cfg.functions.inv_sqrt.method,
            ),
            ("puma", "puma", "spu"),
        )
        self.assertEqual(cfg.encoder.truncation, "prob")
        self.assertEqual(cfg.encoder.lut_indexing, "prob")
        _, cfg = _load("fusefss")
        self.assertEqual(cfg.encoder.truncation, "sigma_ars")
        self.assertFalse(cfg.encoder.matmul_defer_shift)
        self.assertEqual(
            (
                cfg.functions.gelu.method,
                cfg.functions.gelu.dmpf_intervals,
                cfg.functions.inv_sqrt.method,
            ),
            ("fusefss", 16, "fusefss"),
        )
        _, cfg = _load("spline")
        self.assertEqual(cfg.encoder.truncation, "sigma_ars")
        self.assertEqual(
            (
                cfg.functions.gelu.method,
                cfg.functions.inv_sqrt.method,
                cfg.functions.log.method,
                cfg.functions.sqrt.method,
                cfg.functions.trigonometry.method,
            ),
            ("spline", "spline", "spline_lut", "spline_lut", "spline_lut"),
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
            "spline_prob",
            "sigma_prob",
            "sigma_mid",
            "sigma_big",
            "spline_narrow",
            "spline_deg2",
            "spline_grotto",
            "fusefss_matched",
            "wave_prob",
            "fusefss_prob",
            "grotto_prob",
            "step_3r",
            "step_2r",
            "step_tele",
            "step_tele_pow2r",
            "step_tele_fast",
            "step_tele_hq",
            "step_prob",
            "curl_gmw",
            "curl_3r",
            "curl_prob",
            "poly_prob",
            "shaft_prob",
            "crypten_prob",
        }
        self.assertEqual(set(ABLATION_VARIANTS), required)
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
            "examples/08_colab_tpu.ipynb mode loop": loop(
                "examples/08_colab_tpu.ipynb"
            ),
            "examples/04_real_model_accuracy.ipynb mode loop": loop(
                "examples/04_real_model_accuracy.ipynb"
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
        self.prix, self.cfg = _load("wave")
        from prix.approximations.luts import LookupTables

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
        t = np.asarray(self.LT.get_lut("inv_sqrt_bior_s20"), dtype=np.float64)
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

    def test_spline_lut_differs_from_bior(self):
        from prix.approximations.luts import LookupTables
        from prix.config import cfg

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

    def test_removed_legacy_keys(self):
        from prix.config import cfg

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


# wave with first-order bior2.2 tables for inv_sqrt (four windows) and erf.
_FSS_LUT_METHODS = {
    "encoder.lut_defer_shift": False,
    "encoder.lut_scale_bits": None,
    "functions.inv_sqrt.method": "bior_scaled",
    "functions.inv_sqrt.bior_size_bits": 12,
    "functions.erf.method": "bior",
    "functions.erf.bior_size_bits": 8,
    "functions.erf.lut_max_bits": 5,
}


def _party_fss_lut(overrides):
    import jax.numpy as jnp

    import prix
    from prix import fss
    from prix.array import Array
    from prix.config import cfg

    prix.set_mode("wave", overrides=overrides)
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
    with cfg.temp_override({"encoder.lut_defer_shift": False}):
        y = fss._lut_final_shift(hat, bvr, j, rank == 0, (1,), None)
    y = Array.from_shares(y.share.reshape(1), precision=0)
    shifted["exact"] = int(np.asarray(y.reconstruct())[0])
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


def _party_range_probe():
    import prix
    from prix.diagnostics import ringprobe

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
        r = _run(_party_fss_lut, "wave", overrides=_FSS_LUT_METHODS)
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
        (`lut_indexing: prob`), which must read the full table size.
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

        # curl_prob: TruncPr products and one-hot `prob` LUT indexing.
        rounds, got = run(
            "curl",
            {
                **_SCALED,
                "encoder.truncation": "prob",
                "encoder.lut_indexing": "prob",
            },
        )
        self.assertLess(np.abs(got / v**-0.5 - 1).max(), 0.02)
        # 4 rounds of LUT + batched 2-round Pi_Cmp comparison + 1 mux round
        self.assertLessEqual(rounds, 8, rounds)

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
        # curl's exp table has 32 bins of width 2 on [-64, 0] (coarse near 0).
        known = {
            "curl_gmw.softmax": (0.20, None),
            "curl_3r.softmax": (0.15, None),
            "curl_prob.softmax": (0.20, None),
            # crypten's 8-term Taylor erf diverges for |x| > ~2 under any
            # truncation (the crypten preset itself returns GeLU(-3.5) ~ -12).
            "crypten_prob.gelu": (0.06, np.abs(_X_ACT) <= 2.0),
        }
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
            cfg.set_mode("sigma")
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
                    "functions.gelu.dmpf_bound": 4.0,
                },
                strict=True,
            ):
                self.assertEqual(cfg.functions.gelu.method, "fusefss")
                self.assertEqual(cfg.functions.gelu.dmpf_bound, 4.0)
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
                cfg.set_mode("sigma")
                self.assertEqual(cfg.unknown_keys({dead: 1}), [dead])
                with self.assertRaisesRegex(ValueError, "Unknown config key"):
                    with cfg.temp_override({dead: True}):
                        pass
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    cfg.validate_overrides({dead: True}, strict=True)
                with self.assertRaisesRegex(ValueError, "Unknown config key"):
                    prix.set_mode("sigma", overrides={dead: True})
        # Preset keys and per-function Haar sampling stay valid in every mode;
        # bare shorthand `{fn: method}` keys are rejected.
        with cfg.temp_override({}):
            cfg.set_mode("sigma")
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
            prix.set_mode("sigma", overrides={"functions.gelu.method": "haar"})
            self.assertEqual(cfg.functions.gelu.method, "haar")
            with self.assertRaisesRegex(ValueError, "Unknown config key"):
                prix.set_mode("sigma", overrides={"gelu": "haar"})

    def test_range_probe_unit_and_mpc(self):
        import warnings

        from prix.diagnostics import ringprobe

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

        stats, raised = _run(_party_range_probe, "curl")
        self.assertIn("gelu.bior-lut-only", stats)
        self.assertEqual(stats["gelu.bior-lut-only"]["violations"], 2)
        self.assertEqual(stats["gelu.bior-lut-only"]["below_lo"], 1)
        self.assertEqual(stats["gelu.bior-lut-only"]["above_hi"], 1)
        self.assertIn("Domain violation", raised or "")


def _party_decor_trig(overrides):
    import prix
    import prix.communicator as comm
    from prix.config import cfg

    x_mid_np = np.linspace(-20.0, 20.0, 33, dtype=np.float32)
    x_wide_np = np.array(
        [
            -100.0,
            -31.4159,
            -math.pi,
            -math.pi / 2.0,
            0.0,
            math.pi / 2.0,
            math.pi,
            31.4159,
            100.0,
        ],
        dtype=np.float32,
    )
    x_scalar_np = np.asarray(1.25, dtype=np.float32)

    with cfg.temp_override(overrides):
        comm.get().set_verbosity(True)
        x_mid = prix.array(x_mid_np, src=0)
        x_wide = prix.array(x_wide_np, src=0)
        x_scalar = prix.array(x_scalar_np, src=0)

        comm.get().reset_communication_stats()
        cs_cos, cs_sin = x_mid.cossin()
        cs_stats = (comm.get().comm_rounds, comm.get().comm_bytes)

        comm.get().reset_communication_stats()
        c_only = x_mid.cos()
        cos_stats = (comm.get().comm_rounds, comm.get().comm_bytes)

        comm.get().reset_communication_stats()
        s_only = x_mid.sin()
        sin_stats = (comm.get().comm_rounds, comm.get().comm_bytes)

        w_cos, w_sin = x_wide.cossin()
        sc_cos, sc_sin = x_scalar.cossin()

        return {
            "x_mid": x_mid_np,
            "x_wide": x_wide_np,
            "x_scalar": x_scalar_np,
            "cs_cos": np.asarray(cs_cos.reconstruct()),
            "cs_sin": np.asarray(cs_sin.reconstruct()),
            "c_only": np.asarray(c_only.reconstruct()),
            "s_only": np.asarray(s_only.reconstruct()),
            "w_cos": np.asarray(w_cos.reconstruct()),
            "w_sin": np.asarray(w_sin.reconstruct()),
            "sc_cos": np.asarray(sc_cos.reconstruct()),
            "sc_sin": np.asarray(sc_sin.reconstruct()),
            "cs_stats": cs_stats,
            "cos_stats": cos_stats,
            "sin_stats": sin_stats,
        }


class TestDecorTrigonometry(unittest.TestCase):
    def _assert_trig_result(self, res, *, expected_rounds, atol_mid=2e-3):
        x_mid = res["x_mid"].astype(np.float64)
        x_wide = res["x_wide"].astype(np.float64)
        x_scalar = float(res["x_scalar"])

        np.testing.assert_allclose(res["cs_cos"], np.cos(x_mid), atol=atol_mid)
        np.testing.assert_allclose(res["cs_sin"], np.sin(x_mid), atol=atol_mid)
        np.testing.assert_allclose(res["c_only"], np.cos(x_mid), atol=atol_mid)
        np.testing.assert_allclose(res["s_only"], np.sin(x_mid), atol=atol_mid)
        np.testing.assert_allclose(res["w_cos"], np.cos(x_wide), atol=1e-2)
        np.testing.assert_allclose(res["w_sin"], np.sin(x_wide), atol=1e-2)
        self.assertEqual(res["sc_cos"].shape, ())
        self.assertEqual(res["sc_sin"].shape, ())
        np.testing.assert_allclose(
            res["sc_cos"], np.cos(x_scalar), atol=atol_mid
        )
        np.testing.assert_allclose(
            res["sc_sin"], np.sin(x_scalar), atol=atol_mid
        )

        cs_r, cs_b = res["cs_stats"]
        c_r, c_b = res["cos_stats"]
        s_r, s_b = res["sin_stats"]
        self.assertEqual(cs_r, expected_rounds)
        self.assertEqual(c_r, expected_rounds)
        self.assertEqual(s_r, expected_rounds)
        self.assertEqual(c_b, s_b)
        self.assertLess(c_b, cs_b)

    def test_decor_trigonometry_modes_and_parties(self):
        import prix

        # 2-party deterministic step (online dealer, 5 rounds).
        res_step = _run(
            functools.partial(
                _party_decor_trig, {"functions.trigonometry.method": "decor"}
            ),
            "step",
        )
        self._assert_trig_result(res_step, expected_rounds=5)

        # 2-party prob truncation (opted-in simulated dealer, 3 rounds).
        with prix.cfg.temp_override(
            {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}
        ):
            res_prob = _run(
                functools.partial(
                    _party_decor_trig,
                    {
                        "functions.trigonometry.method": "decor",
                        "encoder.truncation": "prob",
                    },
                ),
                "step",
            )
        self._assert_trig_result(res_prob, expected_rounds=3, atol_mid=3e-3)

        # 2-party deterministic spline (online dealer, sigma_ars: 3 rounds).
        res_spline = _run(
            functools.partial(
                _party_decor_trig, {"functions.trigonometry.method": "decor"}
            ),
            "spline",
        )
        self._assert_trig_result(res_spline, expected_rounds=3)

        # 3-party deterministic step (online dealer, 5 rounds).
        res_3p = prix.run(
            functools.partial(
                _party_decor_trig, {"functions.trigonometry.method": "decor"}
            ),
            world_size=3,
            mode="step",
            timeout=900,
        )
        self._assert_trig_result(res_3p, expected_rounds=5)

    def test_decor_trigonometry_cost_model(self):
        from prix.diagnostics import cost_model

        for overrides, expected_rounds in (
            ({"functions.trigonometry.method": "decor"}, 5),
            (
                {
                    "functions.trigonometry.method": "decor",
                    "encoder.truncation": "prob",
                },
                3,
            ),
        ):
            rep_cs = cost_model.estimate_cost(
                lambda: cost_model.meta_array((33,)).cossin(),
                mode="step",
                overrides=overrides,
            )
            rep_c = cost_model.estimate_cost(
                lambda: cost_model.meta_array((33,)).cos(),
                mode="step",
                overrides=overrides,
            )
            rep_s = cost_model.estimate_cost(
                lambda: cost_model.meta_array((33,)).sin(),
                mode="step",
                overrides=overrides,
            )
            self.assertEqual(rep_cs.rounds, expected_rounds)
            self.assertEqual(rep_c.rounds, expected_rounds)
            self.assertEqual(rep_s.rounds, expected_rounds)
            self.assertEqual(rep_c.online_bytes, rep_s.online_bytes)
            self.assertLess(rep_c.online_bytes, rep_cs.online_bytes)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration loading and attribute-style access for PriX."""

from contextlib import contextmanager
import copy
import functools
import os
import warnings

import yaml

from prix.runtime.tls import PartyLocal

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
_SPLINE = (
    "spline_degree",
    "spline_intervals",
    "spline_bound",
    "spline_input_bits",
    "spline_coeff_bits",
    "spline_frac_bits",
    "spline_poly_bits",
)
_DMPF = (
    "dmpf_degree",
    "dmpf_intervals",
    "dmpf_bound",
    "dmpf_input_bits",
    "dmpf_coeff_bits",
    "dmpf_poly_bits",
)
# Per-function keys every function accepts (`prix.approximations.luts` reads
# `functions.<fn>.haar_sampling` for any Haar table, before
# `encoder.haar_sampling`).
_ANY_FN_KEYS = ("haar_sampling",)

METHOD_KEYS = {
    "max": {
        "tree": (),
        "radix4_tree": (),
        "log_reduction": (),
        "pairwise": (),
    },
    "exp": {
        "split": ("all_neg", "neg_lut_size", "haar_size_bits", "lut_max_bits"),
        "spline": ("all_neg",) + _SPLINE,
        "step_spline": ("all_neg",) + _SPLINE,
        "step_spline_2r": ("all_neg",) + _SPLINE,
        "fusefss": ("all_neg",) + _DMPF,
        "haar": ("all_neg",) + _HAAR,
        "bior": ("all_neg",) + _BIOR,
        "spline_lut": ("all_neg",) + _SPLINE_LUT,
        "poly": ("all_neg",),
        "limit": ("all_neg", "iterations"),
        "puma": ("all_neg", "iterations", "clip_lb"),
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
        "haar_scaled": (
            "all_pos",
            "range_scales",
            "saturate",
            "window_endpoint_tables",
            "haar_size_bits",
            "lut_max_bits",
            "haar_sampling",
        ),
        "bior_scaled": (
            "all_pos",
            "range_scales",
            "saturate",
            "window_endpoint_tables",
            "bior_size_bits",
            "lut_max_bits",
        ),
        "spline_lut_scaled": (
            "all_pos",
            "range_scales",
            "saturate",
            "window_endpoint_tables",
            "lut_size_bits",
            "lut_max_bits",
        ),
        "spline": ("all_pos", "lut_max_bits", "spline_input_bits"),
        "step_spline_2r": ("all_pos", "lut_max_bits", "range_scales"),
        "NR": ("all_pos", "initial", "nr_iters"),
        "spu": ("all_pos", "spu_iters", "spu_max_bits"),
        "fusefss": (
            "all_pos",
            "lut_max_bits",
            "dmpf_intervals",
            "dmpf_input_bits",
            "dmpf_poly_bits",
        ),
    },
    "sqrt": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "NR": ("nr_iters", "nr_initial"),
    },
    "inv_sqrt": {
        "haar": _HAAR + ("haar_sampling",),
        "bior": _BIOR,
        "haar_scaled": (
            "range_scales",
            "saturate",
            "window_endpoint_tables",
            "haar_size_bits",
            "lut_max_bits",
            "haar_sampling",
        ),
        "spline_lut": _SPLINE_LUT,
        "spline_lut_scaled": (
            "range_scales",
            "saturate",
            "window_endpoint_tables",
            "lut_size_bits",
            "lut_max_bits",
        ),
        "bior_scaled": (
            "range_scales",
            "saturate",
            "window_endpoint_tables",
            "bior_size_bits",
            "lut_max_bits",
        ),
        "tailored_haar": (
            "tailored_0_haar_size_bits",
            "tailored_0_lut_max_bits",
            "tailored_1_haar_size_bits",
            "tailored_1_lut_max_bits",
            "saturate",
            "haar_sampling",
        ),
        "float_lut": ("mantissa_bits", "float_max_bits"),
        "spline": ("lut_max_bits", "spline_input_bits"),
        "step_spline_2r": ("lut_max_bits", "range_scales"),
        "fusefss": (
            "lut_max_bits",
            "dmpf_intervals",
            "dmpf_input_bits",
            "dmpf_poly_bits",
        ),
        "NR": ("nr_iters", "nr_initial"),
        "spu": ("spu_iters", "spu_max_bits"),
    },
    "sigmoid_tanh": {
        "haar": _ST_HAAR,
        "bior": _ST_BIOR,
        "spline_lut": _ST_SPLINE_LUT,
        "haar-lut-only": _ST_HAAR,
        "bior-lut-only": _ST_BIOR,
        "bior-wave": _ST_BIOR,
        "spline_lut-lut-only": _ST_SPLINE_LUT,
        "poly": (),
        "reciprocal": (),
        "fourier": _ST_FS,
        "spline": _SPLINE,
        "step_spline": _SPLINE,
        "step_spline_2r": _SPLINE,
        "fusefss": _DMPF,
    },
    "trigonometry": {
        "haar": ("haar_size_bits",),
        "bior": ("bior_size_bits",),
        "spline_lut": ("lut_size_bits",),
        "haar-lut-only": _HAAR,
        "bior-lut-only": _BIOR,
        "spline_lut-lut-only": _SPLINE_LUT,
        "NR": ("iterations",),
        "decor": (),
    },
    "erf": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "haar-lut-only": _HAAR,
        "bior-lut-only": _BIOR,
        "bior-wave": _BIOR,
        "spline_lut-lut-only": _SPLINE_LUT,
        "Taylor": ("iterations",),
        "poly": (),
        "fourier": _FS,
        "spline": _SPLINE,
        "step_spline": _SPLINE,
        "step_spline_2r": _SPLINE,
        "fusefss": _DMPF,
    },
    "gelu": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "haar-lut-only": _HAAR,
        "bior-lut-only": _BIOR,
        "bior-wave": _BIOR,
        "spline_lut-lut-only": _SPLINE_LUT,
        "spline": _SPLINE,
        "step_spline": _SPLINE,
        "step_spline_2r": _SPLINE,
        "fusefss": _DMPF,
        "poly": (),
        "erf": (),
        "fourier": _FS,
        "puma": (),
    },
    "silu": {
        "haar": _HAAR,
        "bior": _BIOR,
        "spline_lut": _SPLINE_LUT,
        "haar-lut-only": _HAAR,
        "bior-lut-only": _BIOR,
        "bior-wave": _BIOR,
        "spline_lut-lut-only": _SPLINE_LUT,
        "spline": _SPLINE,
        "step_spline": _SPLINE,
        "step_spline_2r": _SPLINE,
        "fusefss": _DMPF,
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
    "layernorm": {"composite": ("prescale_bits",)},
}


_DEALER_MODES = ("online", "offline", "files", "simulated")
_CMP_MODES = ("step_sum", "step_2r", "step_3r", "gmw")
# The single source of truth for `encoder.truncation` modes. Each Step-ARS
# mode maps to the `prix.step.step_ars` keyword arguments it selects.
SIGMA_ARS_MODES = ("sigma_ars", "sigma_ars_floor")
STEP_ARS_MODES = {
    "step_ars": {
        "round_nearest": True,
        "f2_monos": False,
        "sum_mode": False,
    },
    "step_ars_floor": {
        "round_nearest": False,
        "f2_monos": False,
        "sum_mode": False,
    },
    "step_ars_3r": {
        "round_nearest": True,
        "f2_monos": True,
        "sum_mode": False,
    },
    "step_ars_3r_floor": {
        "round_nearest": False,
        "f2_monos": True,
        "sum_mode": False,
    },
    "step_ars_sum": {
        "round_nearest": True,
        "f2_monos": False,
        "sum_mode": True,
    },
    "step_ars_sum_floor": {
        "round_nearest": False,
        "f2_monos": False,
        "sum_mode": True,
    },
}
STEP_TELE_MODES = {
    "step_tele": {"max_chunks": 16},
    "step_tele_bits": {"max_chunks": 0},
    "step_tele_4": {"max_chunks": 4},
    "step_tele_2": {"max_chunks": 2},
}
TRUNCATION_MODES = (
    "prob",
    *SIGMA_ARS_MODES,
    *STEP_ARS_MODES,
    *STEP_TELE_MODES,
)
LUT_INDEXING_MODES = ("exact", "prob", "wave", "sigma")


@functools.cache
def _known_mpc_keys():
    """Returns every `mpc` key that `default.yaml` or a preset defines."""
    return frozenset(
        k.split(".", 1)[1]
        for k in PrixConfig.known_keys()
        if k.startswith("mpc.")
    )


def _validate_mpc_entry(key, value):
    if key not in _known_mpc_keys():
        raise ValueError(
            f"Unknown config key 'mpc.{key}': no preset defines it, so "
            "nothing in PriX would read it."
        )
    if key == "dealer":
        norm = value.strip().lower() if isinstance(value, str) else None
        if norm not in _DEALER_MODES:
            raise ValueError(
                f"unknown cfg.mpc.dealer {value!r} "
                f"(expected one of {_DEALER_MODES})"
            )
        return norm
    if key == "cmp":
        from prix.protocol_registry import get_comparison
        from prix.protocol_registry import list_comparisons

        norm = value.strip().lower() if isinstance(value, str) else None
        if norm not in _CMP_MODES and (
            norm is None or get_comparison(norm) is None
        ):
            valid = (*_CMP_MODES, *list_comparisons())
            raise ValueError(
                f"unknown cfg.mpc.cmp {value!r} (expected one of {valid})"
            )
        return norm
    if key == "cmp_bits":
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 2 <= value <= 64
        ):
            raise ValueError(
                f"cfg.mpc.cmp_bits must be in [2, 64], got {value!r}"
            )
        return value
    if key == "cmp_chunk_bits":
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= 16
        ):
            raise ValueError(
                f"cfg.mpc.cmp_chunk_bits must be in [0, 16], got {value!r}"
            )
        return value
    if key == "gate_input_bits":
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= 63
        ):
            raise ValueError(
                "cfg.mpc.gate_input_bits must be None or an integer in "
                f"[1, 63], got {value!r}"
            )
        return value
    return value


def _validate_encoder_entry(key, value):
    if key == "truncation":
        from prix.protocol_registry import get_truncation
        from prix.protocol_registry import list_truncations

        if value not in TRUNCATION_MODES and (
            not isinstance(value, str) or get_truncation(value) is None
        ):
            valid = (*TRUNCATION_MODES, *list_truncations())
            raise ValueError(
                f"Unknown encoder.truncation {value!r}; expected one of "
                f"{', '.join(valid)}."
            )
    elif key == "lut_indexing":
        if value not in LUT_INDEXING_MODES:
            raise ValueError(
                f"Unknown encoder.lut_indexing {value!r}; expected one of "
                f"{', '.join(LUT_INDEXING_MODES)}."
            )
    elif key == "spline_scale_bits":
        if value is not None:
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    "encoder.spline_scale_bits must be None or a non-negative "
                    f"integer, got {value!r}."
                )
    return value


class ConfigNode(dict):
    """Dictionary wrapper supporting attribute-style dot access."""

    def __init__(self, data=None, _section=None):
        super().__init__()
        object.__setattr__(self, "_section", _section)
        if data:
            for k, v in data.items():
                self[k] = v

    @classmethod
    def _wrap(cls, value, _section=None):
        if isinstance(value, dict) and not isinstance(value, ConfigNode):
            return cls(value, _section=_section)
        return value

    def __setitem__(self, key, value):
        sec = self.__dict__.get("_section")
        if sec == "mpc":
            value = _validate_mpc_entry(key, value)
        elif sec == "encoder":
            value = _validate_encoder_entry(key, value)
        elif (
            sec is None
            and key in ("mpc", "encoder")
            and isinstance(value, dict)
        ):
            if isinstance(value, ConfigNode):
                object.__setattr__(value, "_section", key)
                for k, v in list(value.items()):
                    value[k] = v
            else:
                value = self._wrap(value, _section=key)
        else:
            value = self._wrap(value)
        super().__setitem__(key, value)

    def update(self, other=(), **kwargs):
        """Update entries via ``__setitem__`` so validation runs."""
        for k, v in dict(other, **kwargs).items():
            self[k] = v

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"Config has no attribute '{name}'") from exc

    def __setattr__(self, name, value):
        if "." in name:
            keys = name.split(".")
            node = self
            for i, key in enumerate(keys[:-1]):
                if key not in node or not isinstance(node[key], ConfigNode):
                    child_sec = (
                        key
                        if i == 0
                        and key in ("mpc", "encoder")
                        and node.__dict__.get("_section") is None
                        else None
                    )
                    node[key] = ConfigNode(_section=child_sec)
                node = node[key]
            node[keys[-1]] = value
        else:
            self[name] = value


def _flat_keys(d, prefix=""):
    """Returns every dotted key path in nested dict `d`, including sections."""
    out = set()
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        out.add(key)
        if isinstance(v, dict):
            out |= _flat_keys(v, key + ".")
    return out


def _deep_merge(base, override):
    """Recursively merges `override` dict into a copy of `base` dict."""
    result = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


class PrixConfig:
    """Configuration object used to store configurable parameters for PriX."""

    _PKG_CONFIG_DIR = os.path.normpath(os.path.dirname(__file__))
    # default.yaml holds every key's base value; each preset merges onto it.
    _DEFAULT_CONFIG_PATH = os.path.join(_PKG_CONFIG_DIR, "default.yaml")
    DEFAULT_MODE = "spline"  # the preset used when no mode is given

    _PRESET_FILES = {
        # 2-party FSS: single-DCF spline gates + Wave-indexed spline LUTs
        "spline": "spline.yaml",
        "sigma": "sigma.yaml",  # SIGMA (PETS 2024): f=16, 64-bit comparisons
        "fusefss": "fusefss.yaml",  # FuseFSS (ICML 2026) DMPF gates on sigma
        "wave": "wave.yaml",  # Wave + PriX range-extended LayerNorm
        "grotto": "grotto.yaml",  # Grotto (CCS 2023) one-DPF spline gates
        "step": "step.yaml",  # N-party Step comparisons/ARS + bior LUTs
        "curl": "curl.yaml",  # Curl (CAMLIS 2024) wavelet LUTs + prob trunc
        "poly": "poly.yaml",  # PUMA/BOLT/Nimbus-style piecewise polynomials
        "shaft": "shaft.yaml",
        "crypten": "crypten.yaml",  # CrypTen approximations + prob trunc
    }

    _CUSTOM_PRESETS = {}  # name -> {"base": str, "config": dict | str}
    _PLUGIN_DEFAULTS = {}  # (section, param) -> default value

    @classmethod
    @functools.cache
    def known_keys(cls):
        """Returns every dotted key that `default.yaml` or a preset defines."""
        keys = set()
        for name in set(cls._PRESET_FILES.values()) | {"default.yaml"}:
            path = os.path.join(cls._PKG_CONFIG_DIR, name)
            with open(path, encoding="utf-8") as stream:
                keys |= _flat_keys(yaml.safe_load(stream))
        for entry in cls._CUSTOM_PRESETS.values():
            src = entry["config"]
            if isinstance(src, dict):
                keys |= _flat_keys(src)
            elif isinstance(src, str) and os.path.exists(src):
                with open(src, encoding="utf-8") as stream:
                    keys |= _flat_keys(yaml.safe_load(stream) or {})
        for sec, param in cls._PLUGIN_DEFAULTS:
            keys.add(f"functions.{sec}.{param}")
        return frozenset(keys)

    def _active_config(self):
        tls = object.__getattribute__(self, "_tls")
        local = getattr(tls, "config", None)
        if local is not None:
            return local
        return object.__getattribute__(self, "_base_config")

    def _set_active_config(self, node):
        tls = object.__getattribute__(self, "_tls")
        if getattr(tls, "config", None) is not None:
            tls.config = node
        else:
            object.__setattr__(self, "_base_config", node)

    def enter_thread_config(self, config_dict, mode=None):
        """Activate a thread-local configuration copy for `prix.simulate()`."""
        tls = object.__getattribute__(self, "_tls")
        node = ConfigNode(copy.deepcopy(config_dict))
        if mode is not None:
            object.__setattr__(node, "_mode", mode)
        tls.config = node

    def exit_thread_config(self):
        """Deactivate any thread-local configuration override."""
        tls = object.__getattribute__(self, "_tls")
        tls.config = None

    def unknown_keys(self, override_dict):
        """Returns the keys of `override_dict` that no preset defines.

        Keys present in the active config (e.g. from a custom YAML file) also
        count as known. Overriding such a key has no effect, since nothing in
        PriX reads it.
        """
        current = _flat_keys(self._active_config())
        known = self.known_keys() | current

        def is_known(key):
            if key in known:
                return True
            parts = key.split(".")
            if len(parts) == 3 and parts[0] == "functions":
                methods = METHOD_KEYS.get(parts[1], {})
                return parts[2] in _ANY_FN_KEYS or parts[2] in set().union(
                    *methods.values()
                )
            return False

        return [str(k) for k in override_dict or {} if not is_known(str(k))]

    def check_known_keys(self, override_dict):
        """Raises `ValueError` for a key of `override_dict` no preset has."""
        for k, v in (override_dict or {}).items():
            parts = str(k).split(".")
            if len(parts) == 2 and parts[0] == "mpc":
                _validate_mpc_entry(parts[1], v)
            elif len(parts) == 2 and parts[0] == "encoder":
                _validate_encoder_entry(parts[1], v)
        unknown = self.unknown_keys(override_dict)
        if unknown:
            raise ValueError(
                f"Unknown config key(s) {unknown}: no preset defines them, so "
                "overriding them has no effect"
            )

    def __init__(self, config_file=None):
        object.__setattr__(self, "_tls", PartyLocal())
        object.__setattr__(self, "_base_config", ConfigNode())
        self.load_config(config_file)

    @classmethod
    def _load_raw_dict(cls, config_file=None, _seen=None):
        """Load and deep-merge a preset name, custom preset, or YAML path."""
        with open(cls._DEFAULT_CONFIG_PATH, encoding="utf-8") as stream:
            base_dict = yaml.safe_load(stream)
        funcs = base_dict.setdefault("functions", {})
        for (sec, param), default_val in cls._PLUGIN_DEFAULTS.items():
            sec_dict = funcs.setdefault(sec, {})
            sec_dict.setdefault(param, copy.deepcopy(default_val))
        if config_file is None:
            config_file = cls.DEFAULT_MODE
        key = str(config_file).strip().lower()
        if key in cls._CUSTOM_PRESETS:
            seen = set(_seen or ())
            if key in seen:
                raise ValueError(f"Cyclic custom preset inheritance: {key!r}")
            seen.add(key)
            entry = cls._CUSTOM_PRESETS[key]
            base_name = entry["base"]
            if base_name in (None, "default"):
                merged_base = base_dict
            else:
                merged_base = cls._load_raw_dict(base_name, _seen=seen)
            src = entry["config"]
            if isinstance(src, dict):
                override_dict = copy.deepcopy(src)
            else:
                with open(src, encoding="utf-8") as stream:
                    override_dict = yaml.safe_load(stream) or {}
            return _deep_merge(merged_base, override_dict)
        resolved = cls.resolve_config_path(config_file)
        if os.path.abspath(resolved) != os.path.abspath(
            cls._DEFAULT_CONFIG_PATH
        ):
            with open(resolved, encoding="utf-8") as stream:
                override_dict = yaml.safe_load(stream)
            if override_dict is None:
                override_dict = {}
            elif not isinstance(override_dict, dict):
                raise ValueError(
                    f"Config file {resolved!r} must contain a YAML mapping, "
                    f"got {type(override_dict).__name__}"
                )
            return _deep_merge(base_dict, override_dict)
        return base_dict

    @classmethod
    def resolve_config_path(cls, config_file=None):
        """Resolve a preset name or YAML file path to a config path."""
        if config_file is None:
            config_file = cls.DEFAULT_MODE
        key = str(config_file).strip().lower()
        if key.endswith(".yaml") and not os.path.exists(config_file):
            key = os.path.basename(key)[:-5]
        if key in cls._PRESET_FILES:
            return os.path.join(cls._PKG_CONFIG_DIR, cls._PRESET_FILES[key])
        if key in cls._CUSTOM_PRESETS:
            src = cls._CUSTOM_PRESETS[key]["config"]
            if isinstance(src, str) and os.path.exists(src):
                return src
            return key
        if not os.path.exists(config_file):
            all_presets = sorted(
                set(cls._PRESET_FILES) | set(cls._CUSTOM_PRESETS)
            )
            raise ValueError(
                f"unknown preset or config file {config_file!r}; presets: "
                f"{', '.join(all_presets)}"
            )
        return config_file

    def load_config(self, config_file=None):
        """Load configuration from a preset name or YAML file path."""
        config_dict = self._load_raw_dict(config_file)
        node = ConfigNode(config_dict)
        mode_name = (
            self.DEFAULT_MODE
            if config_file is None
            else str(config_file).strip()
        )
        object.__setattr__(node, "_mode", mode_name)
        self._set_active_config(node)
        return self

    @property
    def current_mode(self):
        """Name of the currently loaded mode/config file."""
        return getattr(self._active_config(), "_mode", None)

    def set_mode(self, mode):
        """Switch PriX's MPC approximation backend preset."""
        return self.load_config(mode)

    def set_config(self, config):
        """Replace the active configuration with `config`."""
        if isinstance(config, PrixConfig):
            self._set_active_config(copy.deepcopy(config._active_config()))
        elif isinstance(config, ConfigNode):
            cloned = copy.deepcopy(config)
            for sec in ("mpc", "encoder"):
                if sec in cloned and isinstance(cloned[sec], ConfigNode):
                    object.__setattr__(cloned[sec], "_section", sec)
            self._set_active_config(cloned)
        elif isinstance(config, dict):
            node = ConfigNode(copy.deepcopy(config))
            prev_mode = getattr(self._active_config(), "_mode", None)
            if prev_mode is not None:
                object.__setattr__(node, "_mode", prev_mode)
            self._set_active_config(node)
        else:
            self._set_active_config(config)

    def __reduce__(self):
        return (_get_global_cfg, ())

    def __getattribute__(self, name):
        if name == "config":
            return object.__getattribute__(self, "_active_config")()
        if name in (
            "_tls",
            "_base_config",
            "_active_config",
            "_set_active_config",
            "_load_raw_dict",
            "enter_thread_config",
            "exit_thread_config",
            "load_config",
            "current_mode",
            "set_mode",
            "set_config",
            "resolve_config_path",
            "temp_override",
            "validate_overrides",
            "known_keys",
            "unknown_keys",
            "check_known_keys",
            "__reduce__",
            "__reduce_ex__",
        ):
            return object.__getattribute__(self, name)
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            cfg_node = object.__getattribute__(self, "_active_config")()
            keys = name.split(".")
            result = cfg_node
            for key in keys:
                result = getattr(result, key)
            return result

    def __getitem__(self, name):
        return self.__getattribute__(name)

    def __setattr__(self, name, value):
        if name == "config":
            self._set_active_config(ConfigNode._wrap(value))
            return
        cfg_node = self._active_config()
        setattr(cfg_node, name, value)

    def __setitem__(self, name, value):
        self.__setattr__(name, value)

    def validate_overrides(self, override_dict, *, strict=False):
        """Checks `override_dict` for unknown keys or method-ignored parameters.

        Args:
          override_dict: Mapping of dotted config keys to values.
          strict: If True, raises `ValueError` when any issue is found;
            otherwise emits a `UserWarning`.

        Returns:
          List of human-readable diagnostic strings (empty when valid).
        """
        if not override_dict:
            return []
        cfg_node = self._active_config()
        funcs_node = cfg_node.get("functions", {})
        issues = []
        for k, v in override_dict.items():
            parts = str(k).split(".")
            if parts[0] not in cfg_node:
                issues.append(f"Unknown top-level config section in {k!r}")
                continue
            if len(parts) == 2 and parts[0] == "mpc":
                try:
                    _validate_mpc_entry(parts[1], v)
                except ValueError as exc:
                    issues.append(str(exc))
                    continue
            elif len(parts) == 2 and parts[0] == "encoder":
                try:
                    _validate_encoder_entry(parts[1], v)
                except ValueError as exc:
                    issues.append(str(exc))
                    continue
            if parts[0] != "functions" and self.unknown_keys({k: v}):
                issues.append(f"Unknown config key {k!r}")
                continue
            if len(parts) == 3 and parts[0] == "functions":
                _, fn_name, param = parts
                if fn_name not in METHOD_KEYS and fn_name not in funcs_node:
                    issues.append(f"Unknown function {fn_name!r} in {k!r}")
                    continue
                m_table = METHOD_KEYS.get(fn_name, {})
                if param == "method":
                    if m_table and v not in m_table:
                        issues.append(
                            f"Unknown method {v!r} for functions.{fn_name} "
                            f"(valid: {sorted(m_table)})"
                        )
                    continue
                if param in _ANY_FN_KEYS:
                    continue
                known_params = set().union(*m_table.values()) | set(
                    funcs_node.get(fn_name, {})
                )
                if param not in known_params:
                    issues.append(
                        f"Unknown parameter {param!r} for functions.{fn_name} "
                        f"in {k!r}"
                    )
                    continue
                eff_method = override_dict.get(
                    f"functions.{fn_name}.method",
                    funcs_node.get(fn_name, {}).get("method"),
                )
                if eff_method in m_table and param not in m_table[eff_method]:
                    issues.append(
                        f"Override {k!r}={v!r} is not read by "
                        f"functions.{fn_name}.method={eff_method!r} "
                        f"(active parameters: {list(m_table[eff_method])})"
                    )
        if issues:
            msg = "; ".join(issues)
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
        return issues

    @contextmanager
    def temp_override(self, override_dict, value=None, *, strict=False):
        """Context manager to temporarily override config parameters."""
        old_config = copy.deepcopy(self._active_config())
        try:
            if isinstance(override_dict, str):
                override_dict = {override_dict: value}
            if strict:
                self.validate_overrides(override_dict, strict=True)
            else:
                self.check_known_keys(override_dict)
            for k, v in override_dict.items():
                self.__setattr__(k, v)
            yield
        finally:
            self._set_active_config(old_config)


def _expand_dotted_dict(mapping):
    """Expand dotted keys like `'functions.gelu.method'` into nested dicts."""
    out = {}
    for k, v in mapping.items():
        if isinstance(k, str) and "." in k:
            parts = k.split(".")
            cur = out
            for part in parts[:-1]:
                nxt = cur.get(part)
                if not isinstance(nxt, dict):
                    nxt = {}
                    cur[part] = nxt
                cur = nxt
            cur[parts[-1]] = copy.deepcopy(v)
        elif isinstance(v, dict):
            expanded = _expand_dotted_dict(v)
            if isinstance(out.get(k), dict):
                out[k] = _deep_merge(out[k], expanded)
            else:
                out[k] = expanded
        else:
            out[k] = copy.deepcopy(v)
    return out


def register_preset(
    name, config_or_path=None, *, base="default", overwrite=False
):
    """Register a custom named preset from a dict or YAML file path.

    Custom presets live separately from built-in `PrixConfig._PRESET_FILES`,
    may inherit from `"default"` or any existing preset via `base=`, and can
    be selected with `mode=name` in `prix.run`, `prix.simulate`, `prix.init`,
    or `prix.set_mode`. Both nested dicts and dotted override dicts are
    accepted.
    """
    key = str(name).strip().lower()
    if not key or key == "default":
        raise ValueError(f"Invalid preset name: {name!r}")
    if key in PrixConfig._PRESET_FILES:
        raise ValueError(f"Cannot overwrite built-in preset {key!r}")
    if not overwrite and key in PrixConfig._CUSTOM_PRESETS:
        raise ValueError(
            f"Preset {key!r} is already registered; pass overwrite=True to "
            "replace it"
        )
    if config_or_path is None:
        parsed = {}
        stored = parsed
    elif isinstance(config_or_path, str):
        if not os.path.exists(config_or_path):
            raise FileNotFoundError(
                f"Preset YAML file not found: {config_or_path!r}"
            )
        with open(config_or_path, encoding="utf-8") as stream:
            parsed = yaml.safe_load(stream) or {}
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Preset file {config_or_path!r} must contain a YAML mapping"
            )
        stored = os.path.abspath(config_or_path)
    elif isinstance(config_or_path, dict):
        parsed = _expand_dotted_dict(config_or_path)
        stored = parsed
    else:
        raise TypeError(
            "config_or_path must be a dict or path to a YAML file, "
            f"got {type(config_or_path).__name__}"
        )
    # Validate mpc / encoder sections eagerly so typos fail at registration.
    for sec, validator in (
        ("mpc", _validate_mpc_entry),
        ("encoder", _validate_encoder_entry),
    ):
        if isinstance(parsed.get(sec), dict):
            for k, v in parsed[sec].items():
                validator(k, v)
    base_key = None if base is None else str(base).strip().lower()
    if (
        base_key is not None
        and base_key != "default"
        and base_key not in PrixConfig._PRESET_FILES
        and base_key not in PrixConfig._CUSTOM_PRESETS
    ):
        raise ValueError(f"Unknown base preset {base!r}")
    PrixConfig._CUSTOM_PRESETS[key] = {
        "base": base_key,
        "config": stored,
    }
    PrixConfig.known_keys.cache_clear()
    return key


def unregister_preset(name):
    """Remove a previously registered custom preset."""
    key = str(name).strip().lower()
    if key in PrixConfig._CUSTOM_PRESETS:
        del PrixConfig._CUSTOM_PRESETS[key]
        PrixConfig.known_keys.cache_clear()
        return True
    return False


def list_presets(*, include_custom=True):
    """Return sorted names of available presets."""
    names = set(PrixConfig._PRESET_FILES)
    if include_custom:
        names |= set(PrixConfig._CUSTOM_PRESETS)
    return sorted(names)


def _get_global_cfg():
    from prix.config import cfg

    return cfg

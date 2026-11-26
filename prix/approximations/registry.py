#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Plugin registry for custom MPC nonlinearity approximations."""

import copy

from prix.config import cfg
from prix.config.config import METHOD_KEYS
from prix.config.config import PrixConfig

# Maps each public function name to its `cfg.functions.<section>` key.
_FN_TO_CFG_SECTION = {
    "gelu": "gelu",
    "silu": "silu",
    "sigmoid": "sigmoid_tanh",
    "tanh": "sigmoid_tanh",
    "erf": "erf",
    "exp": "exp",
    "log": "log",
    "reciprocal": "reciprocal",
    "sqrt": "sqrt",
    "inv_sqrt": "inv_sqrt",
    "cossin": "trigonometry",
    "sin": "trigonometry",
    "cos": "trigonometry",
    "softmax": "softmax",
    "log_softmax": "log_softmax",
    "layernorm": "layernorm",
    "max": "max",
}

# Built-in method snapshot per config section so unregister never strips them.
_BUILTIN_METHODS = {
    sec: frozenset(methods) for sec, methods in METHOD_KEYS.items()
}

# (fn_name, method_name) -> callable(x, *args, **kwargs)
_APPROX_REGISTRY = {}
# (fn_name, method_name) -> optional backward(x, y, grad_output) -> grad_x
_APPROX_BACKWARDS = {}
# (cfg_section, method_name) -> set of fn_names registered with two_party_only
_TWO_PARTY_METHODS = {}
# (fn_name, method_name) -> metadata dict (section, params, added_defaults)
_APPROX_META = {}
# Importable modules that registered custom approximations (for spawn).
_PLUGIN_MODULES = set()


def _record_module(fn):
    mod = getattr(fn, "__module__", None)
    if mod and mod != "__main__" and not mod.startswith("prix."):
        _PLUGIN_MODULES.add(mod)


def registered_plugin_modules():
    """Return sorted names of non-`__main__` modules holding custom plugins."""
    return sorted(_PLUGIN_MODULES)


def register_approximation(
    fn_name,
    method_name,
    handler=None,
    *,
    params=(),
    defaults=None,
    backward=None,
    two_party_only=False,
    overwrite=False,
):
    """Register a custom approximation method for a PriX nonlinearity.

    Can be used as a decorator or a direct call:

        @prix.register_approximation(
            "gelu",
            "quad_gelu",
            params=("quad_scale",),
            defaults={"quad_scale": 0.5},
            backward=lambda x, y, g: g * ...,
        )
        def _quad_gelu(x):
            s = prix.cfg.functions.gelu.quad_scale
            return s * x * (1 + (x * 0.79788456).tanh())

    Once registered, `functions.<section>.method = method_name` is recognized
    by `prix.cfg.temp_override(..., strict=True)`, `prix.set_mode`,
    `prix.register_preset`, `prix.simulate`, and `prix.run`. If `backward` is
    provided (`backward(x, y, grad_output) -> grad_x`), autograd invokes it
    whenever this method is active; otherwise PriX uses the function's built-in
    derivative rule.
    """
    fn_key = str(fn_name).strip()
    if fn_key not in _FN_TO_CFG_SECTION:
        raise ValueError(
            f"Unknown approximation function {fn_name!r}; expected one of "
            f"{sorted(_FN_TO_CFG_SECTION)}"
        )
    method_key = str(method_name).strip()
    if not method_key:
        raise ValueError("method_name must be a non-empty string")
    if backward is not None and not callable(backward):
        raise TypeError(
            f"Approximation backward must be callable, got {type(backward)}"
        )
    section = _FN_TO_CFG_SECTION[fn_key]
    defaults_d = dict(defaults or {})
    if isinstance(params, dict):
        for k, v in params.items():
            defaults_d.setdefault(str(k), v)
        params_t = tuple(str(k) for k in params)
    else:
        params_t = tuple(str(p) for p in params)
    for k in defaults_d:
        if k not in params_t:
            params_t = params_t + (str(k),)

    def _register(fn):
        if not callable(fn):
            raise TypeError(
                "Approximation handler must be callable, "
                f"got {type(fn).__name__}"
            )
        reg_key = (fn_key, method_key)
        is_builtin = method_key in _BUILTIN_METHODS.get(section, ())
        if not overwrite and (reg_key in _APPROX_REGISTRY or is_builtin):
            raise ValueError(
                f"Approximation ({fn_key!r}, {method_key!r}) already exists; "
                "pass overwrite=True to replace it"
            )
        prev_meta = _APPROX_META.get(reg_key)
        _APPROX_REGISTRY[reg_key] = fn
        if backward is not None:
            _APPROX_BACKWARDS[reg_key] = backward
        else:
            _APPROX_BACKWARDS.pop(reg_key, None)
        if prev_meta is not None:
            prev_method_keys = prev_meta.get("prev_method_keys")
            added_defaults = list(prev_meta.get("added_defaults", ()))
        else:
            prev_method_keys = (
                METHOD_KEYS[section][method_key]
                if method_key in METHOD_KEYS[section]
                else None
            )
            added_defaults = []
        if method_key not in METHOD_KEYS[section]:
            METHOD_KEYS[section][method_key] = params_t
        else:
            merged = tuple(
                dict.fromkeys((*METHOD_KEYS[section][method_key], *params_t))
            )
            METHOD_KEYS[section][method_key] = merged
        funcs_node = cfg.config.get("functions", {})
        sec_node = funcs_node.get(section)
        for p, val in defaults_d.items():
            dk = (section, p)
            if (
                dk not in PrixConfig._PLUGIN_DEFAULTS
                and dk not in added_defaults
            ):
                added_defaults.append(dk)
            PrixConfig._PLUGIN_DEFAULTS[dk] = copy.deepcopy(val)
            if sec_node is not None and p not in sec_node:
                sec_node[p] = copy.deepcopy(val)
        if two_party_only:
            _TWO_PARTY_METHODS.setdefault((section, method_key), set()).add(
                fn_key
            )
        else:
            tp = _TWO_PARTY_METHODS.get((section, method_key))
            if tp is not None:
                tp.discard(fn_key)
                if not tp:
                    del _TWO_PARTY_METHODS[(section, method_key)]
        _APPROX_META[reg_key] = {
            "section": section,
            "params": params_t,
            "prev_method_keys": prev_method_keys,
            "added_defaults": added_defaults,
            "two_party_only": bool(two_party_only),
        }
        PrixConfig.known_keys.cache_clear()
        _record_module(fn)
        return fn

    if handler is not None:
        return _register(handler)
    return _register


def unregister_approximation(fn_name, method_name):
    """Remove a previously registered custom approximation method."""
    fn_key = str(fn_name).strip()
    method_key = str(method_name).strip()
    reg_key = (fn_key, method_key)
    if reg_key not in _APPROX_REGISTRY:
        return False
    del _APPROX_REGISTRY[reg_key]
    _APPROX_BACKWARDS.pop(reg_key, None)
    meta = _APPROX_META.pop(reg_key, None)
    if meta is not None:
        section = meta["section"]
        if method_key not in _BUILTIN_METHODS.get(section, ()):
            still_used = any(
                m["section"] == section and mk == method_key
                for (_, mk), m in _APPROX_META.items()
            )
            if not still_used:
                METHOD_KEYS[section].pop(method_key, None)
        elif meta.get("prev_method_keys") is not None:
            METHOD_KEYS[section][method_key] = meta["prev_method_keys"]
        for dk in meta["added_defaults"]:
            PrixConfig._PLUGIN_DEFAULTS.pop(dk, None)
        tp = _TWO_PARTY_METHODS.get((section, method_key))
        if tp is not None:
            tp.discard(fn_key)
            if not tp:
                del _TWO_PARTY_METHODS[(section, method_key)]
        PrixConfig.known_keys.cache_clear()
    return True


def get_approximation(fn_name, method_name):
    """Return the custom handler for `(fn_name, method_name)`, or `None`."""
    return _APPROX_REGISTRY.get((fn_name, method_name))


def get_approximation_backward(fn_name, method_name=None):
    """Return custom `backward(x, y, g)` for active method, or `None`."""
    if method_name is None:
        section = _FN_TO_CFG_SECTION.get(fn_name)
        if section is None:
            return None
        fcfg = getattr(cfg.functions, section, None)
        if fcfg is None:
            return None
        method_name = getattr(fcfg, "method", None)
    return _APPROX_BACKWARDS.get((fn_name, method_name))


def list_approximations(fn_name=None):
    """Return registered custom approximations as `{fn: [methods, ...]}`."""
    if fn_name is not None:
        fn_key = str(fn_name).strip()
        return sorted(m for f, m in _APPROX_REGISTRY if f == fn_key)
    out = {}
    for f, m in sorted(_APPROX_REGISTRY):
        out.setdefault(f, []).append(m)
    return out


def is_two_party_approximation(section, method_name):
    """Return True if `(section, method_name)` is `two_party_only`."""
    return bool(_TWO_PARTY_METHODS.get((section, method_name)))

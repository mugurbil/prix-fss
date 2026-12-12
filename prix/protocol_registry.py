#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Plugin registries for custom comparison and truncation MPC protocols."""

import dataclasses

_FORBIDDEN_TRUNCATION_NAMES = frozenset({"crypten", "local"})
_BUILTIN_CMP_NAMES = frozenset({"step_sum", "step_2r", "step_3r", "gmw", "fss"})
_BUILTIN_TRUNC_NAMES = frozenset(
    {
        "prob",
        "sigma_ars",
        "sigma_ars_floor",
        "step_ars",
        "step_ars_floor",
        "step_ars_3r",
        "step_ars_3r_floor",
        "step_ars_sum",
        "step_ars_sum_floor",
        "step_tele",
        "step_tele_bits",
        "step_tele_4",
        "step_tele_2",
    }
)


@dataclasses.dataclass
class ComparisonSpec:
    """Registered custom comparison protocol handlers."""

    name: str
    ltz: object
    eqz: object = None
    relu: object = None
    ltz_and_abs_lt: object = None
    lt_multi: object = None
    max_pairwise: object = None
    two_party_only: bool = False


@dataclasses.dataclass
class TruncationSpec:
    """Registered custom truncation protocol handlers."""

    name: str
    handler: object
    batch_handler: object = None
    two_party_only: bool = False


_CMP_REGISTRY: dict[str, ComparisonSpec] = {}
_TRUNC_REGISTRY: dict[str, TruncationSpec] = {}
_PROTOCOL_PLUGIN_MODULES: set[str] = set()


def _record_module(fn):
    mod = getattr(fn, "__module__", None)
    if mod and mod != "__main__" and not mod.startswith("prix."):
        _PROTOCOL_PLUGIN_MODULES.add(mod)


def registered_protocol_modules():
    """Return sorted non-`__main__` modules holding custom protocol plugins."""
    return sorted(_PROTOCOL_PLUGIN_MODULES)


def register_comparison(
    name,
    ltz=None,
    *,
    eqz=None,
    relu=None,
    ltz_and_abs_lt=None,
    lt_multi=None,
    max_pairwise=None,
    two_party_only=False,
    overwrite=False,
):
    """Register a custom MPC comparison backend selectable via `mpc.cmp`.

    Only `ltz(x, nbits=None, widen=False)` is required. Any omitted secondary
    operations (`relu`, `eqz`, `ltz_and_abs_lt`, `lt_multi`, `max_pairwise`)
    are automatically synthesized from `ltz` so a new comparison protocol can
    be prototyped in a single function.

    Can be used as a decorator on `ltz` or as a direct call:

        @prix.register_comparison("my_cmp")
        def _my_ltz(x, nbits=None, widen=False):
            ...
    """
    key = str(name).strip().lower()
    if not key:
        raise ValueError("comparison name must be a non-empty string")
    if key in _BUILTIN_CMP_NAMES:
        raise ValueError(f"Cannot overwrite built-in comparison {key!r}")
    if not overwrite and key in _CMP_REGISTRY:
        raise ValueError(
            f"Comparison {key!r} is already registered; pass overwrite=True "
            "to replace it"
        )

    def _register(fn):
        if not callable(fn):
            raise TypeError(
                f"Comparison ltz handler must be callable, got {type(fn)}"
            )
        for opt_name, opt_fn in (
            ("eqz", eqz),
            ("relu", relu),
            ("ltz_and_abs_lt", ltz_and_abs_lt),
            ("lt_multi", lt_multi),
            ("max_pairwise", max_pairwise),
        ):
            if opt_fn is not None and not callable(opt_fn):
                raise TypeError(
                    f"Comparison {opt_name} handler must be callable, "
                    f"got {type(opt_fn)}"
                )
        spec = ComparisonSpec(
            name=key,
            ltz=fn,
            eqz=eqz,
            relu=relu,
            ltz_and_abs_lt=ltz_and_abs_lt,
            lt_multi=lt_multi,
            max_pairwise=max_pairwise,
            two_party_only=bool(two_party_only),
        )
        _CMP_REGISTRY[key] = spec
        _record_module(fn)
        return fn

    if ltz is not None:
        return _register(ltz)
    return _register


def unregister_comparison(name):
    """Remove a previously registered custom comparison backend."""
    key = str(name).strip().lower()
    return _CMP_REGISTRY.pop(key, None) is not None


def get_comparison(name):
    """Return the `ComparisonSpec` for custom comparison `name`, or `None`."""
    return _CMP_REGISTRY.get(str(name).strip().lower())


def list_comparisons(*, include_builtin=False):
    """Return sorted names of registered custom comparison backends."""
    names = set(_CMP_REGISTRY)
    if include_builtin:
        names |= {"step_sum", "step_2r", "step_3r", "gmw"}
    return sorted(names)


def is_two_party_comparison(name):
    """Return True if custom comparison `name` is marked `two_party_only`."""
    spec = get_comparison(name)
    return bool(spec is not None and spec.two_party_only)


def register_truncation(
    name,
    handler=None,
    *,
    batch_handler=None,
    two_party_only=False,
    overwrite=False,
):
    """Register a custom interactive truncation for `encoder.truncation`.

    Can be used as a decorator or a direct call:

        @prix.register_truncation("my_trunc")
        def _my_trunc(x, ring_bits, m):
            ...

    Refuses to overwrite built-in truncation protocols or register forbidden
    local-truncation names (`"crypten"`, `"local"`).
    """
    key = str(name).strip().lower()
    if not key:
        raise ValueError("truncation name must be a non-empty string")
    if key in _FORBIDDEN_TRUNCATION_NAMES:
        raise ValueError(
            f"Refusing to register forbidden truncation name {key!r}: "
            "PriX unconditionally rejects insecure local truncation."
        )
    if key in _BUILTIN_TRUNC_NAMES:
        raise ValueError(f"Cannot overwrite built-in truncation {key!r}")
    if not overwrite and key in _TRUNC_REGISTRY:
        raise ValueError(
            f"Truncation {key!r} is already registered; pass overwrite=True "
            "to replace it"
        )

    def _register(fn):
        if not callable(fn):
            raise TypeError(
                f"Truncation handler must be callable, got {type(fn)}"
            )
        if batch_handler is not None and not callable(batch_handler):
            raise TypeError(
                "Truncation batch_handler must be callable, "
                f"got {type(batch_handler)}"
            )
        spec = TruncationSpec(
            name=key,
            handler=fn,
            batch_handler=batch_handler,
            two_party_only=bool(two_party_only),
        )
        _TRUNC_REGISTRY[key] = spec
        _record_module(fn)
        return fn

    if handler is not None:
        return _register(handler)
    return _register


def unregister_truncation(name):
    """Remove a previously registered custom truncation protocol."""
    key = str(name).strip().lower()
    return _TRUNC_REGISTRY.pop(key, None) is not None


def get_truncation(name):
    """Return the `TruncationSpec` for custom truncation `name`, or `None`."""
    return _TRUNC_REGISTRY.get(str(name).strip().lower())


def list_truncations(*, include_builtin=False):
    """Return sorted names of registered custom truncation protocols."""
    names = set(_TRUNC_REGISTRY)
    if include_builtin:
        names |= set(_BUILTIN_TRUNC_NAMES)
    return sorted(names)


def is_two_party_truncation(name):
    """Return True if custom truncation `name` is marked `two_party_only`."""
    spec = get_truncation(name)
    return bool(spec is not None and spec.two_party_only)

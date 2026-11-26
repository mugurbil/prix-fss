#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Layer-by-layer plaintext-vs-MPC divergence debugger.

DEBUG-ONLY UTILITY: reveals intermediate secret shares via `.reconstruct()`
so researchers can localize fixed-point overflow, LUT domain clipping, or
approximation drift to the exact submodule where it first appears. While
active, `prix.security_profile()` reports `plaintext_diff=True` and
`secure=False`.
"""

import contextlib
from dataclasses import asdict
from dataclasses import dataclass
import json
import threading

import jax.numpy as jnp
import numpy as np

from prix.config import cfg
from prix.nn.base import Module
from prix.nn.base import pop_module_hook
from prix.nn.base import push_module_hook

_DIFF_TLS = threading.local()

_VALID_REF_DTYPES = {
    "float64": (jnp.float64, np.float64),
    "float32": (jnp.float32, np.float32),
}


def is_active() -> bool:
    """Return True if plaintext divergence debugging is active."""
    return bool(getattr(_DIFF_TLS, "active", False))


@dataclass
class LayerDiff:
    """Numerical divergence metrics for one module output."""

    path: str
    module_type: str
    shape: tuple
    mae: float
    rmse: float
    max_abs_err: float
    rel_l2_err: float
    cos_sim: float
    max_ulp: float
    finite_frac: float
    plain_min: float
    plain_max: float
    mpc_min: float
    mpc_max: float
    precision_bits: int

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary."""
        d = asdict(self)
        d["shape"] = list(self.shape)
        return d


class PlaintextDiffReport:
    """Layer-by-layer plaintext vs. MPC numerical comparison report."""

    def __init__(
        self,
        layers: list[LayerDiff],
        *,
        mode=None,
        world_size=None,
        reference_dtype="float64",
    ):
        self.layers = list(layers)
        self.mode = mode
        self.world_size = world_size
        self.reference_dtype = str(reference_dtype)

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def output_diff(self) -> LayerDiff | None:
        """Return the final (root/output) `LayerDiff`, or `None` if empty."""
        return self.layers[-1] if self.layers else None

    def __getitem__(self, idx):
        if isinstance(idx, str):
            for layer in self.layers:
                if layer.path == idx:
                    return layer
            raise KeyError(idx)
        return self.layers[idx]

    def first_divergence(
        self,
        *,
        max_abs: float | None = None,
        rel_l2: float | None = None,
        min_cos: float | None = None,
    ) -> LayerDiff | None:
        """Return the first layer exceeding any divergence threshold, or None.

        If no threshold is provided, defaults to `max_abs=1.0`. Also flags
        non-finite outputs (`finite_frac < 1.0`).
        """
        if max_abs is None and rel_l2 is None and min_cos is None:
            max_abs = 1.0
        for layer in self.layers:
            if layer.finite_frac < 1.0:
                return layer
            if max_abs is not None and (
                np.isnan(layer.max_abs_err) or layer.max_abs_err > max_abs
            ):
                return layer
            if rel_l2 is not None and (
                np.isnan(layer.rel_l2_err) or layer.rel_l2_err > rel_l2
            ):
                return layer
            if min_cos is not None and (
                np.isnan(layer.cos_sim) or layer.cos_sim < min_cos
            ):
                return layer
        return None

    def summary(self, *, fmt: str = "text") -> str:
        """Render a human-readable text or GitHub Markdown report table."""
        headers = [
            "Layer",
            "Type",
            "Shape",
            "MAE",
            "MaxAbs",
            "RelL2",
            "CosSim",
            "Plain Range",
            "MPC Range",
        ]
        rows = []
        for layer in self.layers:
            rows.append(
                [
                    layer.path,
                    layer.module_type,
                    "x".join(str(d) for d in layer.shape)
                    if layer.shape
                    else "()",
                    f"{layer.mae:.3e}",
                    f"{layer.max_abs_err:.3e}",
                    f"{layer.rel_l2_err:.3e}",
                    f"{layer.cos_sim:.6f}",
                    f"[{layer.plain_min:.3g}, {layer.plain_max:.3g}]",
                    f"[{layer.mpc_min:.3g}, {layer.mpc_max:.3g}]",
                ]
            )
        if not rows:
            return "(no comparable layers recorded)"
        if fmt == "markdown":
            lines = [
                "| " + " | ".join(headers) + " |",
                "| "
                + " | ".join(
                    ["---", "---", "---"] + ["---:"] * (len(headers) - 3)
                )
                + " |",
            ]
            for r in rows:
                lines.append("| " + " | ".join(r) + " |")
            return "\n".join(lines)
        widths = [
            max(len(headers[i]), *(len(r[i]) for r in rows))
            for i in range(len(headers))
        ]
        align = ["<", "<", "<", ">", ">", ">", ">", ">", ">"]

        def _fmt_row(r):
            return "  ".join(
                f"{r[i]:{align[i]}{widths[i]}}" for i in range(len(r))
            )

        sep = "-" * len(_fmt_row(headers))
        hdr = (
            f"Plaintext Diff (mode={self.mode}, N={self.world_size}, "
            f"ref={self.reference_dtype})"
        )
        return "\n".join(
            [hdr, _fmt_row(headers), sep, *(_fmt_row(r) for r in rows)]
        )

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        return {
            "mode": self.mode,
            "world_size": self.world_size,
            "reference_dtype": self.reference_dtype,
            "layers": [layer.to_dict() for layer in self.layers],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize this report to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _compute_layer_diff(
    path: str,
    module_type: str,
    plain_arr,
    mpc_arr,
    *,
    precision_bits: int,
) -> LayerDiff:
    p = np.asarray(plain_arr, dtype=np.float64)
    m = np.asarray(mpc_arr, dtype=np.float64)
    shape = tuple(int(d) for d in p.shape)
    if p.size == 0:
        return LayerDiff(
            path=path,
            module_type=module_type,
            shape=shape,
            mae=0.0,
            rmse=0.0,
            max_abs_err=0.0,
            rel_l2_err=0.0,
            cos_sim=1.0,
            max_ulp=0.0,
            finite_frac=1.0,
            plain_min=0.0,
            plain_max=0.0,
            mpc_min=0.0,
            mpc_max=0.0,
            precision_bits=int(precision_bits),
        )
    finite_mask = np.isfinite(m) & np.isfinite(p)
    finite_frac = float(np.mean(finite_mask))
    diff = m - p
    abs_diff = np.abs(diff)
    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs_err = float(np.max(abs_diff))
    p_norm = float(np.linalg.norm(p.ravel()))
    d_norm = float(np.linalg.norm(diff.ravel()))
    rel_l2_err = d_norm / p_norm if p_norm > 0.0 else d_norm
    m_norm = float(np.linalg.norm(m.ravel()))
    if p_norm > 0.0 and m_norm > 0.0:
        cos_sim = float(np.dot(p.ravel(), m.ravel()) / (p_norm * m_norm))
    elif p_norm == 0.0 and m_norm == 0.0:
        cos_sim = 1.0
    else:
        cos_sim = 0.0
    max_ulp = max_abs_err * float(1 << int(precision_bits))
    return LayerDiff(
        path=path,
        module_type=module_type,
        shape=shape,
        mae=mae,
        rmse=rmse,
        max_abs_err=max_abs_err,
        rel_l2_err=rel_l2_err,
        cos_sim=cos_sim,
        max_ulp=max_ulp,
        finite_frac=finite_frac,
        plain_min=float(np.min(p)),
        plain_max=float(np.max(p)),
        mpc_min=float(np.min(m)),
        mpc_max=float(np.max(m)),
        precision_bits=int(precision_bits),
    )


def _extract_arrays(out, *, reveal_private: bool):
    """Extract a list of `(suffix, np_array)` pairs from a module output."""
    from prix.array import Array

    def _one(val):
        if isinstance(val, Array):
            if not reveal_private:
                return None
            return np.asarray(val.reconstruct(), dtype=np.float64)
        if isinstance(val, (jnp.ndarray, np.ndarray)):
            return np.asarray(val, dtype=np.float64)
        return None

    if isinstance(out, (tuple, list)):
        res = []
        for idx, item in enumerate(out):
            arr = _one(item)
            if arr is not None:
                res.append((f"[{idx}]", arr))
        return res
    arr = _one(out)
    return [("", arr)] if arr is not None else []


def _cast_module_dtype(mod: Module, target_dtype) -> None:
    """Recursively cast floating-point parameters and buffers in-place."""
    for name, param in list(mod._parameters.items()):
        if param is not None and hasattr(param, "dtype"):
            if jnp.issubdtype(param.dtype, jnp.floating):
                mod._parameters[name] = jnp.asarray(param, dtype=target_dtype)
    for name, buf in list(mod._buffers.items()):
        if buf is not None and hasattr(buf, "dtype"):
            if jnp.issubdtype(buf.dtype, jnp.floating):
                mod._buffers[name] = jnp.asarray(buf, dtype=target_dtype)
    for child in mod._modules.values():
        if isinstance(child, Module):
            _cast_module_dtype(child, target_dtype)


def _cast_inputs(inputs, target_dtype):
    if isinstance(inputs, tuple):
        return tuple(_cast_inputs(x, target_dtype) for x in inputs)
    if isinstance(inputs, list):
        return [_cast_inputs(x, target_dtype) for x in inputs]
    if isinstance(inputs, (jnp.ndarray, np.ndarray)):
        if jnp.issubdtype(jnp.asarray(inputs).dtype, jnp.floating):
            return jnp.asarray(inputs, dtype=target_dtype)
        return jnp.asarray(inputs)
    return inputs


def _map_module_paths(root: Module) -> dict[int, tuple[str, str]]:
    out = {}
    for path, mod in root.named_modules():
        label = path or type(mod).__name__
        out[id(mod)] = (label, type(mod).__name__)
    return out


class _DiffHandle:
    def __init__(self):
        self.report: PlaintextDiffReport | None = None


@contextlib.contextmanager
def compare_plaintext(
    private_model: Module,
    plain_model: Module | None = None,
    *,
    plain_outputs: dict[str, np.ndarray] | None = None,
    reference_dtype: str = "float64",
    precision_bits: int | None = None,
):
    """Compare intermediate outputs of `private_model` against plaintext.

    DEBUG-ONLY: calls `.reconstruct()` on every submodule output of
    `private_model`, setting `prix.security_profile()["plaintext_diff"] = True`
    and `secure = False` for the duration of the context.

    Usage inside a `prix.simulate()` or `prix.run()` worker:

        with prix.diagnostics.compare_plaintext(priv_model, plain_model) as dbg:
            plain_model(x_plain)
            priv_model(x_priv)
        print(dbg.report.summary())
    """
    if reference_dtype not in _VALID_REF_DTYPES:
        raise ValueError(
            f"reference_dtype must be 'float64' or 'float32', got "
            f"{reference_dtype!r}"
        )
    import prix.communicator as comm

    priv_paths = _map_module_paths(private_model)
    plain_paths = (
        _map_module_paths(plain_model) if plain_model is not None else {}
    )
    recorded_plain: dict[str, list[np.ndarray]] = {}
    if plain_outputs is not None:
        for k, v in plain_outputs.items():
            recorded_plain[k] = list(v) if isinstance(v, list) else [v]
    plain_cursor: dict[str, int] = {}
    layers: list[LayerDiff] = []
    prec = (
        int(cfg.encoder.precision_bits)
        if precision_bits is None
        else int(precision_bits)
    )
    handle = _DiffHandle()

    def _hook(mod, args, kwargs, proceed):
        out = proceed()
        mid = id(mod)
        if mid in plain_paths:
            path, _ = plain_paths[mid]
            for suffix, arr in _extract_arrays(out, reveal_private=False):
                recorded_plain.setdefault(path + suffix, []).append(arr)
        elif mid in priv_paths:
            path, mtype = priv_paths[mid]
            for suffix, mpc_arr in _extract_arrays(out, reveal_private=True):
                key = path + suffix
                refs = recorded_plain.get(key)
                if refs:
                    idx = plain_cursor.get(key, 0)
                    plain_cursor[key] = idx + 1
                    ref_arr = refs[idx] if idx < len(refs) else refs[-1]
                    layers.append(
                        _compute_layer_diff(
                            key,
                            mtype,
                            ref_arr,
                            mpc_arr,
                            precision_bits=prec,
                        )
                    )
        return out

    prev_active = getattr(_DIFF_TLS, "active", False)
    _DIFF_TLS.active = True
    push_module_hook(_hook)
    try:
        yield handle
    finally:
        pop_module_hook(_hook)
        _DIFF_TLS.active = prev_active
        ws = comm.get().get_world_size() if comm.is_initialized() else None
        handle.report = PlaintextDiffReport(
            layers,
            mode=None,
            world_size=ws,
            reference_dtype=reference_dtype,
        )


def diff_plaintext(
    model_fn,
    input_fn,
    *,
    mode: str | None = None,
    world_size: int = 2,
    overrides: dict | None = None,
    reference_dtype: str = "float64",
    seed: int = 0,
    weight_src: int = 0,
    input_src: int = 0,
    dealer: str | None = None,
) -> PlaintextDiffReport:
    """Run `model_fn()` in plaintext and in MPC, returning layer-by-layer diffs.

    Executes the plaintext reference in `float64` (default) or `float32`, then
    runs `prix.simulate()` under `mode` and compares every `nn.Module` output.

    Args:
      model_fn: Zero-argument factory returning a freshly initialized plaintext
        `prix.nn.Module` (must be deterministic across calls, e.g. fixed PRNG
        seed, so plaintext and private runs share identical weights).
      input_fn: Zero-argument factory returning an input array (or tuple of
        arrays).
      mode: PriX preset name (defaults to `PrixConfig.DEFAULT_MODE`).
      world_size: Number of simulated MPC parties (default 2).
      overrides: Optional `prix.cfg` overrides dict.
      reference_dtype: `"float64"` (default) or `"float32"` for plaintext run.
      seed: Deterministic simulation seed passed to `prix.simulate()`.
      weight_src: Party rank owning model weights (default 0).
      input_src: Party rank owning inputs (default 0).
      dealer: Optional dealer mode override (`"online"`, `"simulated"`, etc.).
    """
    if reference_dtype not in _VALID_REF_DTYPES:
        raise ValueError(
            f"reference_dtype must be 'float64' or 'float32', got "
            f"{reference_dtype!r}"
        )
    import prix

    ref_jnp_dtype, _ = _VALID_REF_DTYPES[reference_dtype]

    # 1. Plaintext reference pass with per-module capture.
    plain_model = model_fn()
    _cast_module_dtype(plain_model, ref_jnp_dtype)
    raw_inputs = input_fn()
    inputs_tuple = (
        tuple(raw_inputs) if isinstance(raw_inputs, tuple) else (raw_inputs,)
    )
    plain_inputs = _cast_inputs(inputs_tuple, ref_jnp_dtype)

    plain_paths = _map_module_paths(plain_model)
    plain_outputs: dict[str, list[np.ndarray]] = {}

    def _capture_plain(mod, args, kwargs, proceed):
        out = proceed()
        mid = id(mod)
        if mid in plain_paths:
            path, _ = plain_paths[mid]
            for suffix, arr in _extract_arrays(out, reveal_private=False):
                plain_outputs.setdefault(path + suffix, []).append(arr)
        return out

    push_module_hook(_capture_plain)
    try:
        plain_model(*plain_inputs)
    finally:
        pop_module_hook(_capture_plain)

    # 2. Private MPC pass via prix.simulate() comparing every module output.
    def _worker():
        priv_model = model_fn()
        priv_model.make_private(src=int(weight_src))
        priv_inputs = tuple(
            prix.array(x, src=int(input_src))
            if isinstance(x, (jnp.ndarray, np.ndarray))
            else x
            for x in inputs_tuple
        )
        with compare_plaintext(
            priv_model,
            plain_outputs=plain_outputs,
            reference_dtype=reference_dtype,
        ) as dbg:
            priv_model(*priv_inputs)
        return dbg.report

    report = prix.simulate(
        _worker,
        world_size=world_size,
        mode=mode,
        overrides=overrides,
        seed=seed,
        dealer=dealer,
    )
    report.mode = mode or cfg.DEFAULT_MODE
    report.world_size = int(world_size)
    return report

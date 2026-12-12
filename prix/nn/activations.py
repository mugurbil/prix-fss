#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Activation modules, Dropout, and activation-range calibration."""

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.nn.base import Module

_ACT_OBSERVER = None
# Activation function -> its config node.
_ACT_NODES = {
    "gelu": "gelu",
    "silu": "silu",
    "sigmoid": "sigmoid_tanh",
    "tanh": "sigmoid_tanh",
}


def observe_activation_input(fn_name, x):
    """Records a plaintext activation input for `calibrate_activation_range`.

    Model code that evaluates its own plaintext GeLU, SiLU, sigmoid or tanh
    calls this with the function name so the calibration sees its inputs.
    """
    if _ACT_OBSERVER is not None:
        m = float(jnp.max(jnp.abs(x))) if x.size else 0.0
        _ACT_OBSERVER[fn_name] = max(_ACT_OBSERVER.get(fn_name, 0.0), m)


def _activation_bound(fn_name, precision_bits):
    """Returns the bound `|x| < B` of `fn_name`'s active gate, or `None`."""
    from prix.config import cfg

    fcfg = getattr(cfg.functions, _ACT_NODES[fn_name])
    if fcfg.method == "spline":
        from prix.fss import spline as gates
    elif fcfg.method == "fusefss":
        from prix.fss import fusefss as gates
    elif fcfg.method in ("step_spline", "step_spline_2r"):
        from prix.step import spline as step_spline

        params = step_spline.default_step_spline_params(fn_name, fcfg)
        return float(2 ** int(params["input_bits"]))
    else:
        return None
    return gates.valid_upper_bound(fcfg, int(precision_bits))


def calibrate_activation_range(
    model, *inputs, precision_bits=None, margin_bits=1, strict=True
):
    """Checks plaintext activation inputs against the active gates' domains.

    The `spline` and `fusefss` activation gates are exact for
    `|x| < 2^input_bits` and return wrong values outside, unchecked at run
    time. This runs `model(*inputs)` on plaintext inputs, records the largest
    |input| of every GeLU, SiLU, sigmoid and tanh evaluated through `prix.nn`,
    and compares it with the bound of the method configured for that
    function, keeping `margin_bits` of headroom (`max |x| * 2^margin_bits`
    must stay below the bound).

    Returns `{function: (max |x|, bound, ok)}`; `bound` is `None` and `ok` is
    `True` for a method without a bounded masked-input domain. With `strict`,
    raises `ValueError` naming the functions that fail; widen
    `functions.<fn>.spline_input_bits` (one DCF level per bit) or switch that
    function's method. The check is as good as the calibration inputs:
    inputs unlike them can still leave the domain. Run it before
    `model.make_private()`.
    """
    global _ACT_OBSERVER
    from prix.config import cfg

    f = int(
        precision_bits
        if precision_bits is not None
        else cfg.encoder.precision_bits
    )
    _ACT_OBSERVER = {}
    try:
        model(*inputs)
        seen = dict(_ACT_OBSERVER)
    finally:
        _ACT_OBSERVER = None
    report = {}
    for fn_name, mx in sorted(seen.items()):
        bound = _activation_bound(fn_name, f)
        ok = bound is None or mx * 2.0 ** int(margin_bits) < bound
        report[fn_name] = (mx, bound, ok)
    bad = [k for k, v in report.items() if not v[2]]
    if strict and bad:
        raise ValueError(
            "activation inputs leave the configured gate domain "
            f"(with {int(margin_bits)} margin bit(s)): "
            + ", ".join(
                f"{k}: max |x| = {report[k][0]:.4g}, bound {report[k][1]:.4g}"
                for k in bad
            )
            + ". Widen functions.<fn>.spline_input_bits or change the method."
        )
    return report


class ReLU(Module):
    """Rectified Linear Unit activation."""

    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        """Applies ReLU activation to `x`."""
        return x.relu() if isinstance(x, prix.Array) else jax.nn.relu(x)


class GELU(Module):
    """Gaussian Error Linear Unit activation."""

    def __init__(self, inplace=False, approximate=False):
        super().__init__()
        self.approximate = bool(approximate)

    def forward(self, x):
        """Applies GELU activation to `x`."""
        if isinstance(x, prix.Array):
            return x.gelu()
        observe_activation_input("gelu", x)
        return jax.nn.gelu(x, approximate=self.approximate)


class SiLU(Module):
    """Sigmoid Linear Unit (Swish) activation."""

    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        """Applies SiLU activation to `x`."""
        if isinstance(x, prix.Array):
            return x.silu()
        observe_activation_input("silu", x)
        return jax.nn.silu(x)


SILU = SiLU


class Tanh(Module):
    """Hyperbolic tangent activation."""

    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        """Applies hyperbolic tangent activation to `x`."""
        if isinstance(x, prix.Array):
            return x.tanh()
        observe_activation_input("tanh", x)
        return jnp.tanh(x)


class Hardtanh(Module):
    """Hardtanh activation clamping values to `[min_val, max_val]`."""

    def __init__(self, min_val=-1.0, max_val=1.0, inplace=False):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        """Clamps `x` to `[min_val, max_val]`."""
        if isinstance(x, prix.Array):
            return x.hardtanh(self.min_val, self.max_val)
        return jnp.clip(x, self.min_val, self.max_val)


class ReLU6(Hardtanh):
    """ReLU6 activation clamping values to `[0, 6]`."""

    def __init__(self, inplace=False):
        super().__init__(min_val=0.0, max_val=6.0, inplace=False)


class Sigmoid(Module):
    """Logistic sigmoid activation."""

    def forward(self, x):
        """Applies sigmoid activation to `x`."""
        if isinstance(x, prix.Array):
            return x.sigmoid()
        observe_activation_input("sigmoid", x)
        return jax.nn.sigmoid(x)


class Softmax(Module):
    """Softmax activation along `dim`."""

    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        """Applies softmax along `dim`."""
        return (
            x.softmax(self.dim)
            if isinstance(x, prix.Array)
            else jax.nn.softmax(x, axis=self.dim)
        )


class LogSoftmax(Module):
    """Log-softmax activation along `dim`."""

    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        """Applies log-softmax along `dim`."""
        return (
            x.log_softmax(self.dim)
            if isinstance(x, prix.Array)
            else jax.nn.log_softmax(x, axis=self.dim)
        )


class Dropout(Module):
    """Dropout regularization module."""

    def __init__(self, p=0.5, inplace=False):
        super().__init__()
        self.p = p
        self.inplace = inplace

    def forward(self, x):
        """Applies dropout to `x` during training."""
        if isinstance(x, prix.Array):
            return x.dropout(
                self.p, training=self.training, inplace=self.inplace
            )
        if not self.training or self.p == 0:
            return x
        if self.p == 1.0:
            return jnp.zeros_like(x)
        keep = jnp.asarray(
            np.random.binomial(1, 1.0 - self.p, size=x.shape), dtype=x.dtype
        )
        return x * keep / (1.0 - self.p)


Dropout2d = Dropout
Dropout3d = Dropout

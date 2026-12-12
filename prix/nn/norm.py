#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Normalization layers (`LayerNorm`, `RMSNorm`, `BatchNorm*`)."""

import math

import jax
import jax.numpy as jnp

import prix
from prix.nn.base import Module

_NORM_OBSERVER = None


def _observe_norm_input(module, x):
    if _NORM_OBSERVER is not None:
        m = float(jnp.max(jnp.abs(x)))
        ms = float(
            jnp.max(
                jnp.mean(
                    jnp.square(
                        x
                        - (
                            jnp.mean(x, -1, keepdims=True)
                            if isinstance(module, LayerNorm)
                            else 0.0
                        )
                    ),
                    -1,
                )
            )
        )
        old = _NORM_OBSERVER.get(module, (0.0, 0.0))
        _NORM_OBSERVER[module] = (max(old[0], m), max(old[1], ms))


def _inv_sqrt_var_bits():
    """Returns log2 of the largest mean square the active inv_sqrt handles.

    One bit below the top of the table (or, for Newton-Raphson with CrypTen's
    initial guess, of its accurate range, about 0.15 to 150), so prescaled
    variances stay inside the domain. Methods that cover every positive input
    use 15.
    """
    from prix.config import cfg

    icfg = cfg.functions.inv_sqrt
    method = icfg.method
    if method in ("haar", "bior", "spline_lut", "spline", "fusefss"):
        return int(icfg.lut_max_bits) - 1
    if method in (
        "haar_scaled",
        "bior_scaled",
        "spline_lut_scaled",
        "step_spline_2r",
    ):
        sc = getattr(icfg, "range_scales", None)
        min_scale = min(int(e) for e in sc) if sc else 0
        return int(icfg.lut_max_bits) - min_scale - 1
    if method == "tailored_haar":
        return int(icfg.tailored_1_lut_max_bits) - 1
    if method == "NR":
        return 7
    return 15


def calibrate_norm_prescale(
    model, *inputs, precision_bits=None, safe_bits=13, var_bits=None
):
    """Calibrates LayerNorm / RMSNorm prescaling on plaintext inputs.

    Runs `model(*inputs)` on plaintext inputs, records for every norm module
    the largest |input| and the largest per-row mean square (variance for
    LayerNorm), and sets each module's `prescale_bits` to the smallest s with:
      - max|x| / 2^s < 2^safe_bits (squares stay below the TruncPr bound: at
        f = 16 the bound allows |x| < 2^14.5; 13 leaves a 2.8x margin), and
      - max mean-square / 4^s < 2^var_bits (inside the active inv_sqrt
        method's domain; `None` reads it from `cfg.functions.inv_sqrt`: 15
        for `default`'s table up to 2^16, 0 for `curl`'s [0, 2), 7 for the
        Newton-Raphson `inv_sqrt` of `crypten`, `shaft` and `poly`).
    One s per module: rows much smaller than the largest lose s bits of
    precision (a row with std 1 keeps ~16 - s fractional bits), so calibrate on
    representative inputs. Returns `{module path: (max |x|, prescale_bits)}`.
    Run it before `model.make_private()`.
    """
    global _NORM_OBSERVER
    from prix.config import cfg

    f = int(
        precision_bits
        if precision_bits is not None
        else cfg.encoder.precision_bits
    )
    limit_bits = safe_bits - (
        f - 16
    )  # the bound on |x| / 2^s scales as 2^(30.5 - f)
    if var_bits is None:
        var_bits = _inv_sqrt_var_bits()
    _NORM_OBSERVER = {}
    try:
        model(*inputs)
        seen = dict(_NORM_OBSERVER)
    finally:
        _NORM_OBSERVER = None
    report = {}
    for path, mod in model.named_modules():
        if mod in seen:
            mx, ms = seen[mod]
            d_mod = (
                int(mod.shape[-1])
                if hasattr(mod, "shape") and mod.shape
                else int(mod.weight.shape[-1])
            )
            m_d = math.ceil(math.log2(max(1, d_mod)))
            eff_var_bits = min(var_bits, (59 - 2 * f) - m_d)
            bits_abs = math.ceil(math.log2(mx)) - limit_bits if mx > 0 else 0
            bits_var = (
                math.ceil((math.log2(ms) - eff_var_bits) / 2) if ms > 0 else 0
            )
            bits = max(0, bits_abs, bits_var)
            mod.prescale_bits = bits
            report[path] = (mx, bits)
    return report


class LayerNorm(Module):
    """Layer normalization over the last dimension(s)."""

    def __init__(self, shape, eps=1e-5, bias=True, prescale_bits=None):
        super().__init__()
        shape_tuple = (shape,) if isinstance(shape, int) else tuple(shape)
        self.shape = shape_tuple
        self.eps = eps
        self.prescale_bits = (
            prescale_bits  # None -> cfg.functions.layernorm.prescale_bits
        )
        self.register_parameter(
            "weight", jnp.ones(shape_tuple, dtype=jnp.float32)
        )
        if bias:
            self.register_parameter(
                "bias", jnp.zeros(shape_tuple, dtype=jnp.float32)
            )

    def forward(self, x):
        """Applies layer normalization over the last dimension(s)."""
        b = self.bias if "bias" in self._parameters else None
        if isinstance(x, prix.Array):
            from prix.approximations import layernorm

            return layernorm(
                x,
                self.weight,
                b,
                eps=self.eps,
                prescale_bits=self.prescale_bits,
            )
        _observe_norm_input(self, x)
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.var(x, axis=-1, keepdims=True)
        out = (x - mean) / jnp.sqrt(var + self.eps) * self.weight
        if b is not None:
            out = out + b
        return out


class RMSNorm(Module):
    """Root Mean Square Layer Normalization (used in Llama)."""

    def __init__(self, dim_or_eps, eps_or_size=1e-5):
        super().__init__()
        if isinstance(dim_or_eps, float) and isinstance(eps_or_size, int):
            self.eps = dim_or_eps
            dim = eps_or_size
        else:
            dim = dim_or_eps
            self.eps = eps_or_size
        shape_tuple = (dim,) if isinstance(dim, int) else tuple(dim)
        self.register_parameter(
            "weight", jnp.ones(shape_tuple, dtype=jnp.float32)
        )
        # None -> cfg.functions.layernorm.prescale_bits (see LayerNorm)
        self.prescale_bits = None

    def forward(self, x):
        """Applies root mean square normalization over the last dimension."""
        if isinstance(x, prix.Array):
            from prix.approximations import _prescale_bits
            from prix.approximations import _rms_normalize
            from prix.approximations import norm_prescale

            s = _prescale_bits(self.prescale_bits)
            xs = norm_prescale(
                x, s
            )  # x / 2^s: same result, 4^s times smaller squares
            return _rms_normalize(xs, self.weight, self.eps, s)
        _observe_norm_input(self, x)
        return (
            x
            * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + self.eps)
        ) * self.weight


class _BatchNorm(Module):
    """Batch normalization with running statistics."""

    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
    ):
        super().__init__()
        self.num_features, self.eps, self.momentum = num_features, eps, momentum
        self.track_running_stats = track_running_stats
        if affine:
            self.register_parameter(
                "weight", jnp.ones((num_features,), dtype=jnp.float32)
            )
            self.register_parameter(
                "bias", jnp.zeros((num_features,), dtype=jnp.float32)
            )
        self.register_buffer(
            "running_mean", jnp.zeros((num_features,), dtype=jnp.float32)
        )
        self.register_buffer(
            "running_var", jnp.ones((num_features,), dtype=jnp.float32)
        )

    def _dims(self, x):
        return (0,) + tuple(range(2, len(x.shape)))

    def _bshape(self, x):
        return (1, self.num_features) + (1,) * (len(x.shape) - 2)

    def forward(self, x):
        dims, bshape = self._dims(x), self._bshape(x)
        w = self.weight if "weight" in self._parameters else None
        b = self.bias if "bias" in self._parameters else None
        if isinstance(x, prix.Array):
            use_batch = self.training or not self.track_running_stats
            if use_batch:
                mean = x.mean(dim=dims, keepdim=True)
                d = x - mean
                var = d.square().mean(dim=dims, keepdim=True)
                if self.track_running_stats and self.training:
                    with prix.no_grad():
                        m = float(self.momentum)
                        rm, rv = self.running_mean, self.running_var
                        new_m = mean.reshape(self.num_features) * m + rm * (
                            1 - m
                        )
                        new_v = var.reshape(self.num_features) * m + rv * (
                            1 - m
                        )
                        self.set_buffer("running_mean", new_m.detach())
                        self.set_buffer("running_var", new_v.detach())
            else:
                d = x - self.running_mean.reshape(bshape)
                var = self.running_var.reshape(bshape)
            inv_std = (var + self.eps).inv_sqrt()
            if w is not None:
                # Fuse C-element scale before multiplying the NCHW tensor.
                scale = inv_std * w.reshape(bshape)
                return d * scale + b.reshape(bshape)
            return d * inv_std
        if self.training or not self.track_running_stats:
            mean = jnp.mean(x, axis=dims, keepdims=True)
            var = jnp.var(x, axis=dims, keepdims=True)
        else:
            mean = jnp.reshape(self.running_mean, bshape)
            var = jnp.reshape(self.running_var, bshape)
        out = (x - mean) / jnp.sqrt(var + self.eps)
        if w is not None:
            out = out * jnp.reshape(w, bshape) + jnp.reshape(b, bshape)
        return out


class BatchNorm1d(_BatchNorm):
    """1D batch normalization module."""


class BatchNorm2d(_BatchNorm):
    """2D batch normalization module."""


def linear_residual_layernorm(linear, x, residual, norm):
    """Compute `norm(linear(x) + residual)`, batching `mean` with linear.

    Before truncating `raw_y = x @ W^T + b + residual` back to precision `f`,
    this computes `raw_sum = sum(raw_y, dim=-1, keepdim=True)` locally and
    truncates `(raw_y, raw_sum)` together via `_trunc_pr_batch`, saving
    LayerNorm's separate mean truncation round(s) (2 rounds under Step-ARS,
    1 round under TruncPr / SIGMA ARS).
    """
    import numpy as np

    from prix import protocols
    from prix.approximations.activations import _has_named_sharding
    from prix.approximations.activations import layernorm
    from prix.approximations.registry import get_approximation
    from prix.array import Array
    from prix.config import cfg
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.distributed.pipeline import get_active_pipeline
    from prix.distributed.pipeline import in_staggered_lane
    from prix.encoder import encode
    from prix.ring import _eval_ring_op

    def _fallback():
        return norm(linear(x) + residual)

    if not isinstance(x, Array) or not isinstance(residual, Array):
        return _fallback()
    if cfg.mpc.get("he_linear", False) or getattr(
        cfg.mpc, "active_security", False
    ):
        return _fallback()
    ln_cfg = getattr(cfg.functions, "layernorm", None)
    method = ln_cfg.method if ln_cfg is not None else "composite"
    if (
        method != "composite"
        or get_approximation("layernorm", "composite") is not None
    ):
        return _fallback()

    linear_b = (
        linear.bias
        if ("bias" in linear._parameters and linear.bias is not None)
        else None
    )
    norm_b = (
        norm.bias
        if ("bias" in norm._parameters and norm.bias is not None)
        else None
    )
    if prix.is_grad_enabled() and any(
        isinstance(t, Array) and t.requires_grad
        for t in (x, residual, linear.weight, linear_b, norm.weight, norm_b)
    ):
        return _fallback()
    if any(
        isinstance(t, Array) and _has_named_sharding(t)
        for t in (x, residual, linear.weight, linear_b)
    ):
        return _fallback()
    if not in_staggered_lane():
        pipe = get_active_pipeline()
        if (
            pipe is not None
            and pipe.num_microbatches > 1
            and x.ndim > 0
            and x.shape[pipe.active_dim % x.ndim] >= pipe.num_microbatches
        ):
            return _fallback()

    f = int(cfg.encoder.precision_bits)
    d = int(linear.out_features)
    norm_shape = getattr(norm, "shape", None)
    if (
        f <= 0
        or x.dim() < 2
        or int(x.nelement()) == 0
        or d <= 1
        or norm_shape is None
        or len(norm_shape) != 1
        or int(norm_shape[0]) != d
    ):
        return _fallback()
    y_shape = tuple(x.shape[:-1]) + (d,)
    if tuple(residual.shape) != y_shape:
        return _fallback()

    w_t = (
        linear.weight.t()
        if isinstance(linear.weight, Array)
        else jnp.swapaxes(linear.weight, -1, -2)
    )
    p_x = int(x.precision)
    p_w = int(w_t.precision) if isinstance(w_t, Array) else f
    p_raw = p_x + p_w
    shift_y = p_raw - f
    p_res = int(residual.precision)
    p_b = (
        (int(linear_b.precision) if isinstance(linear_b, Array) else f)
        if linear_b is not None
        else 0
    )
    if (
        shift_y <= 0
        or (p_x > f and p_w > f)
        or p_raw > 52
        or p_res > p_raw
        or (linear_b is not None and p_b > p_raw)
    ):
        return _fallback()

    from prix.approximations import _prescale_bits

    is_tele_2 = str(getattr(cfg.encoder, "truncation", "")) == "step_tele_2"
    shift_cap = 24 if is_tele_2 else 61
    prescale_b = max(0, int(_prescale_bits(getattr(norm, "prescale_bits", 0))))
    p2 = (d & -d).bit_length() - 1
    d_odd = d >> p2
    if d_odd == 1:
        k_odd = 0
        c_odd = 1
        if p_raw + p2 > 54 - prescale_b or shift_y + p2 > shift_cap:
            return _fallback()
    else:
        k_odd = min(12, 57 - prescale_b - p_raw - p2)
        if k_odd < 8 or shift_y + p2 + k_odd > shift_cap:
            return _fallback()
        c_odd = int(round((1 << k_odd) / float(d_odd)))
        if (
            c_odd <= 0
            or abs(c_odd * d_odd - (1 << k_odd)) / float(1 << k_odd) > 5e-3
        ):
            return _fallback()
    shift_m = shift_y + p2 + k_odd

    sym = is_symbolic_mode() or isinstance(x.share, _MetaShare)
    if isinstance(w_t, Array):
        raw_mm = protocols._beaver_protocol("matmul", x, w_t)
        raw_mm_sh = raw_mm.share
    elif sym:
        raw_mm_sh = _MetaShare(y_shape, np.int64)
    else:
        w_enc = encode(w_t, precision=f, device=x.device)
        raw_mm_sh = _eval_ring_op("matmul", x.share, w_enc)

    if sym or isinstance(raw_mm_sh, _MetaShare):
        raw_y_sh = _MetaShare(y_shape, np.int64)
        raw_sum_sh = _MetaShare(y_shape[:-1] + (1,), np.int64)
    else:
        res_sh = (
            residual.share * jnp.int64(1 << (p_raw - p_res))
            if p_res < p_raw
            else residual.share
        )
        raw_y_sh = raw_mm_sh + res_sh
        if linear_b is not None:
            if isinstance(linear_b, Array):
                b_sh = (
                    linear_b.share * jnp.int64(1 << (p_raw - p_b))
                    if p_b < p_raw
                    else linear_b.share
                )
                raw_y_sh = raw_y_sh + b_sh
            elif x.rank == 0:
                b_enc = encode(linear_b, precision=f, device=x.device)
                if p_raw > f:
                    b_enc = b_enc * jnp.int64(1 << (p_raw - f))
                raw_y_sh = raw_y_sh + b_enc
        raw_sum_sh = raw_y_sh.sum(axis=-1, keepdims=True)
        if c_odd != 1:
            raw_sum_sh = raw_sum_sh * jnp.int64(c_odd)

    raw_y = Array.from_shares(raw_y_sh, precision=p_raw, device=x.device)
    raw_sum = Array.from_shares(
        raw_sum_sh, precision=p_raw + p2 + k_odd, device=x.device
    )
    y, mean = protocols._trunc_pr_batch([(raw_y, shift_y), (raw_sum, shift_m)])
    y.precision = f
    mean.precision = f
    return layernorm(
        y,
        weight=norm.weight,
        bias=norm_b,
        eps=norm.eps,
        prescale_bits=norm.prescale_bits,
        _precomputed_mean=mean,
    )

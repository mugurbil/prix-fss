#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Elementary and transcendental MPC function approximations."""

import builtins
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix import comparisons
from prix.approximations.dispatch import _FIRST_ORDER_LUT_METHODS
from prix.approximations.dispatch import _LUT_METHODS
from prix.approximations.dispatch import _eval_bior_lut
from prix.approximations.dispatch import _eval_haar_lut
from prix.approximations.dispatch import _float_kmax
from prix.approximations.dispatch import _fss_gated_wave_active
from prix.approximations.dispatch import _lut_size_bits
from prix.approximations.dispatch import _msb_onehot_normalize
from prix.approximations.dispatch import _mul_pow2_factor
from prix.approximations.dispatch import _onehot_combine
from prix.approximations.dispatch import _shl
from prix.approximations.dispatch import lut_and_lt_multi
from prix.approximations.dispatch import multi_window_bior_lut_and_lt_multi
from prix.approximations.luts import LookupTables
from prix.approximations.registry import get_approximation
import prix.communicator as comm
from prix.config import cfg
from prix.diagnostics import ringprobe
from prix.diagnostics.breakdown import cost_scope
from prix.diagnostics.breakdown import scoped
from prix.encoder import DATATYPE
from prix.encoder import replicated_device
from prix.encoder import to_jax
import prix.fss as fss

_SCALED_LUT_CACHE: dict = {}


@jax.jit
def _scale_lut_table_jit(tbl, out_s):
    """Scale an int64 LUT tensor on-device without D2H/H2D syncs."""
    scaled = jnp.rint(tbl.astype(jnp.float64) * out_s)
    return jnp.clip(
        scaled, jnp.float64(-(2**62)), jnp.float64(2**62 - 1)
    ).astype(jnp.int64)


def _get_scaled_lut_table(tbl, out_s: float, device):
    """Return cached on-device `round(tbl * out_s)` preserving object id."""
    if out_s == 1.0:
        return tbl
    dev_key = replicated_device(device)
    key = (id(tbl), out_s, dev_key)
    cached = _SCALED_LUT_CACHE.get(key)
    if cached is not None and cached[0] is tbl:
        return cached[1]
    scaled = _scale_lut_table_jit(tbl, np.float64(out_s))
    if len(_SCALED_LUT_CACHE) >= 128:
        _SCALED_LUT_CACHE.clear()
    _SCALED_LUT_CACHE[key] = (tbl, scaled)
    return scaled


def norm_prescale(x, bits):
    """Return `x / 2^bits` at base fixed-point precision `f`.

    Uses [EGK+20] TruncPr. Used by LayerNorm / RMSNorm so that squaring large
    activations stays inside the ring (see `layernorm`). Folds any deferred
    precision above `f` into the same truncation round.
    """
    from prix.array import Array
    from prix.array import Ptype

    b = max(0, int(bits))
    f = int(cfg.encoder.precision_bits)
    extra = (
        x.precision - f
        if (
            isinstance(x, Array)
            and x.ptype == Ptype.arithmetic
            and x.precision > f
        )
        else 0
    )
    shift = b + extra
    if shift <= 0:
        return x
    y = x.trunc_pr(62, shift)
    if extra > 0:
        y.precision = f
    return y


def _nexp_lut(self, method):
    """Approximate exp(-x) for x >= 0 using LUTs."""
    ringprobe.record_range(f"exp.nexp_{method}", self, 0.0, None)
    luts = LookupTables(self.device)
    precision = 2**cfg.encoder.precision_bits
    size = cfg.functions.exp.neg_lut_size

    if method == "split":
        size = int(size)
        step = builtins.max(1, int((precision * 16) // (size * size)))
        step_bits = int(round(math.log2(step))) if step > 1 else 0
        size_bits = int(round(math.log2(size)))
        if step_bits > 0 and comm.fss_active(
            cfg.encoder.lut_indexing == "sigma"
        ):
            # SIGMA's nExp reduces its input with one Truncate-Reduce
            # (Pi^TR, 1 round, j-level DCF). TR is exact modulo 2^(64-j);
            # only the low 2*log2(size) bits of x are used below (as the two
            # LUT indices), so that is enough.
            x = fss.sigma_tr_trunc(self, step_bits)
        else:
            x = self.trunc_pr(62, step_bits) if step_bits > 0 else self.clone()
        d = self < 16
        c = d * x + (1 - d) * (float(size * size - 1) / float(precision))
        if comm.fss_active(cfg.encoder.lut_indexing == "sigma"):
            c_high = fss.sigma_tr_trunc(c, size_bits)
            low_lut = luts.get_lut("nexp_low", self.device)
            high_lut = luts.get_lut("nexp_high", self.device)
            t01 = fss.wave_haar_lut(
                prix.stack([c, c_high]),
                jnp.stack([low_lut, high_lut], axis=0),
                0,
            )
            t0, t1 = t01[0], t01[1]
        else:
            t0 = _eval_haar_lut(c, luts.get_lut("nexp_low", self.device), 0)
            t1 = _eval_haar_lut(
                c, luts.get_lut("nexp_high", self.device), size_bits
            )
        return t0 * t1
    elif method in _LUT_METHODS:
        width = float(2**cfg.functions.exp.lut_max_bits)
        truncation = (
            cfg.functions.exp.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.exp, method)
        )
        if _fss_gated_wave_active(method):
            return fss.fss_gated_lut(
                self,
                width,
                luts.get_lut(f"nexp_{method}", self.device),
                truncation,
                kind=method,
                gate_mode="lt_mul",
            )
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        table = luts.get_lut(f"nexp_{method}", self.device)
        if lut_fn is _eval_bior_lut:
            from prix.step import lut2r

            if lut2r.step_y0_gate_active(
                self,
                "nexp",
                int(table.shape[-1]),
                truncation,
                width=float(width),
                one_sided=True,
            ):
                return lut2r.step_y0_gate(
                    self,
                    "nexp",
                    float(width),
                    int(table.shape[-1]),
                    truncation,
                    one_sided=True,
                )
        nbits = (
            comparisons.gate_cmp_bits(self)
            if comparisons.step_active()
            else None
        )
        if nbits is not None:
            nbits = max(
                nbits,
                int(cfg.functions.exp.lut_max_bits) + int(self.precision) + 2,
            )
        if lut_fn is _eval_bior_lut:
            trunc_mode = str(getattr(cfg.encoder, "truncation", ""))
            exp_s_cap = (
                min(8, max(0, 54 - 2 * int(cfg.encoder.precision_bits)))
                if (
                    (
                        trunc_mode.startswith(("step_ars", "step_tele"))
                        or cfg.functions.reciprocal.method == "step_spline_2r"
                    )
                    and bool(getattr(cfg.encoder, "lut_defer_shift", False))
                )
                else None
            )
            lut, lt = lut_and_lt_multi(
                self,
                table,
                truncation,
                self,
                [width],
                nbits,
                s_out_cap=exp_s_cap,
            )
            check = lt[0]
        else:
            check = (
                comparisons.lt_multi(self, [width], nbits=nbits)[0]
                if nbits is not None
                else (self < width)
            )
            lut = lut_fn(self, table, truncation)
        from prix import protocols

        return protocols.bit_mul(lut, check)
    else:
        raise ValueError(f"Invalid method {method} given for nexp function")


def _puma_exp(self):
    """Evaluate PUMA / BumbleBee's exp (Dong et al., 2023; Lu et al., 2025).

    Returns 0 for x < T_exp (`exp.clip_lb`, PUMA: -14), else the limit
    approximation (1 + x / 2^t)^(2^t) with t = `exp.iterations` (8). Intended
    for non-positive softmax logits; the range check is one comparison.
    """
    ecfg = cfg.functions.exp
    lb = float(getattr(ecfg, "clip_lb", -14.0))
    iters = int(ecfg.iterations)
    below = self < lb
    result = 1 + norm_prescale(self, iters)
    for _ in range(iters):
        result = result.square()
    return result - below * result


@scoped("exp")
def exp(self):
    """Approximates the exponential function."""
    method = cfg.functions.exp.method
    custom = get_approximation("exp", method)
    if custom is not None:
        return custom(self)

    if method == "spline":
        from prix.fss import spline

        fcfg = cfg.functions.exp
        if not fcfg.all_neg:
            raise ValueError(
                "functions.exp.method 'spline' evaluates exp on x <= 0 "
                "(softmax inputs); set functions.exp.all_neg: True"
            )
        w = float(2 ** int(fcfg.spline_input_bits))
        ringprobe.record_range("exp.spline", self, -w, 0.0)
        return spline.spline_gate(self, "exp", spline.params_from_cfg(fcfg))
    if method == "fusefss":
        from prix.fss import fusefss

        fcfg = cfg.functions.exp
        if not fcfg.all_neg:
            raise ValueError(
                "functions.exp.method 'fusefss' evaluates exp on x <= 0 "
                "(softmax inputs); set functions.exp.all_neg: True"
            )
        w = float(2 ** int(fcfg.dmpf_input_bits))
        ringprobe.record_range("exp.fusefss", self, -w, 0.0)
        return fusefss.dmpf_gate(self, "exp", fusefss.params_from_cfg(fcfg))
    if method in ("step_spline", "step_spline_2r"):
        from prix.step import spline as step_spline

        fcfg = cfg.functions.exp
        if not fcfg.all_neg:
            raise ValueError(
                f"functions.exp.method {method!r} evaluates exp on x <= 0 "
                "(softmax inputs); set functions.exp.all_neg: True"
            )
        return step_spline.step_spline_gate(
            self, "exp", fcfg, force_2r=(method == "step_spline_2r")
        )
    if method in ("split", "haar", "bior", "spline_lut"):
        if cfg.functions.exp.all_neg:
            return _nexp_lut(-self, method)
        if method == "split":
            method = "haar"
        w = float(2**cfg.functions.exp.lut_max_bits)
        ringprobe.record_range(f"exp.{method}", self, -w, w)
        luts = LookupTables(self.device)
        shifted = self + (2**cfg.functions.exp.lut_max_bits)
        truncation = (
            cfg.functions.exp.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.exp, method)
        )
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            shifted, luts.get_lut(f"exp_{method}", self.device), truncation
        )
    elif method == "limit":
        iters = cfg.functions.exp.iterations
        result = 1 + self.div(2**iters)
        for _ in range(iters):
            result = result.square()
        return result
    elif method == "puma":
        return _puma_exp(self)
    elif method == "poly":
        neg_coeffs = [0.90939454, 0.35179902, 0.06433797, 0.00451738]
        neg_c0 = 0.98636898
        if cfg.functions.exp.all_neg:
            do_poly = (-5.0 - self)._ltz()
            poly_neg = self.polynomial(neg_coeffs) + neg_c0
            return do_poly * poly_neg
        pos_coeffs = [0.87648823, 0.82507053, -0.14632820, 0.15607787]
        pos_c0 = 1.01072671
        ltz_pair = prix.stack([self, -5.0 - self])._ltz()
        is_neg, gt_neg5 = ltz_pair[0], ltz_pair[1]
        in_pos = 1 - is_neg
        in_neg = is_neg + gt_neg5 - 1
        x2 = self.square()
        x1_x2 = prix.stack([self, x2])
        terms = prix.cat([x1_x2, x1_x2 * x2])
        bcast_shape = (2, 4) + (1,) * self.dim()
        coeffs_enc = prix.encoder.encode(
            jnp.reshape(
                jnp.asarray([pos_coeffs, neg_coeffs], dtype=jnp.float32),
                bcast_shape,
            ),
            precision=terms.precision,
            device=terms.device,
        )
        both = self.clone()
        from prix.diagnostics.cost_model import _MetaShare

        if isinstance(terms.share, _MetaShare):
            both.share = _MetaShare((2,) + self.size(), np.int64)
        else:
            both.share = jnp.sum(
                jnp.expand_dims(terms.share, axis=0) * coeffs_enc, axis=1
            )
        both.precision = terms.precision
        if both.precision > 0:
            both = both.trunc_pr(62, both.precision)
        c0_bcast = jnp.reshape(
            jnp.asarray([pos_c0, neg_c0], dtype=jnp.float32),
            (2,) + (1,) * self.dim(),
        )
        both = both + c0_bcast
        return (prix.stack([in_pos, in_neg]) * both).sum(0)
    else:
        raise ValueError(f"Invalid method {method} given for exp function")


@scoped("log")
def log(self, input_in_01=False, at_least_one=False):
    """Approximate the natural logarithm.

    `at_least_one`: the input is known to be >= 1 (a softmax denominator);
    LUT methods then return log(max(x, 1)), so fixed-point noise that puts
    the input just below 1 cannot select a table bin below 1.
    """
    ge1 = "_ge1" if at_least_one else ""
    if input_in_01:
        factor = 32 if cfg.functions.log.method in _LUT_METHODS else 100
        return log(self.mul(factor)) - math.log(factor)

    iterations = cfg.functions.log.iterations
    exp_iterations = cfg.functions.log.exp_iterations
    order = cfg.functions.log.order
    method = cfg.functions.log.method
    custom = get_approximation("log", method)
    if custom is not None:
        return custom(self, input_in_01=input_in_01, at_least_one=at_least_one)

    if method in _LUT_METHODS:
        ringprobe.record_range(
            f"log.{method}",
            self,
            2.0 ** (-int(cfg.encoder.precision_bits)),
            float(2**cfg.functions.log.lut_max_bits),
        )
        luts = LookupTables(self.device)
        log_truncation = (
            cfg.functions.log.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.log, method)
        )
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            self,
            luts.get_lut(f"log_{method}{ge1}", self.device),
            log_truncation,
        )
    elif method == "iter":
        term1 = self.div(120)
        term2 = exp(self.mul(2).add(1.0).neg()).mul(20)
        y = term1 - term2 + 3.0

        with cfg.temp_override(
            {
                "functions.exp.iterations": exp_iterations,
                "functions.exp.method": "limit",
            }
        ):
            for _ in range(iterations):
                h = 1 - self * exp(-y)
                y = y - h.polynomial([1 / (i + 1) for i in range(order)])
        return y
    else:
        raise ValueError(f"Invalid method {method} given for log function")


def _spu_reciprocal(self):
    """Evaluate SPU-style reciprocal on [2^-f, 2^spu_max_bits).

    Uses MSB normalisation x = u * 2^(k+1), u in [0.5, 1), initial guess
    2.9142 - 2u, `spu_iters` Newton steps w <- w (2 - u w), times 2^-(k+1).
    """
    rcfg = cfg.functions.reciprocal
    f = int(cfg.encoder.precision_bits)
    kmax = _float_kmax(int(getattr(rcfg, "spu_max_bits", 30)))
    ringprobe.record_range("reciprocal.spu", self, 2.0 ** (-f), float(2**kmax))
    onehot, ks, u = _msb_onehot_normalize(self, -f, kmax, f)
    w = 2.9142 - 2 * u
    for _ in range(int(getattr(rcfg, "spu_iters", 2))):
        w = w * (2 - u * w)
    q = 60 - 2 * f
    factor = _onehot_combine(
        onehot, ks, lambda k: int(round(2.0 ** (q - (k + 1))))
    )
    return _mul_pow2_factor(w, factor, q)


@scoped("reciprocal")
def reciprocal(self, input_in_01=False, at_least_one=False):
    """Computes the reciprocal of the input tensor.

    `at_least_one`: the input is known to be >= 1 (a softmax denominator);
    LUT methods then return 1 / max(x, 1) at no extra online cost.
    """
    ge1 = "_ge1" if at_least_one else ""
    pos_override = {"functions.reciprocal.all_pos": True}
    if input_in_01:
        with cfg.temp_override(pos_override):
            rec = reciprocal(self.mul(64)).mul(64)
        return rec

    method = cfg.functions.reciprocal.method
    custom = get_approximation("reciprocal", method)
    if custom is not None:
        return custom(self, input_in_01=input_in_01, at_least_one=at_least_one)
    all_pos = cfg.functions.reciprocal.all_pos
    initial = cfg.functions.reciprocal.initial

    if not all_pos:
        sgn = self.sign()
        pos = sgn * self
        with cfg.temp_override(pos_override):
            return sgn * reciprocal(pos)

    if method in _LUT_METHODS:
        ringprobe.record_range(
            f"reciprocal.{method}",
            self,
            2.0 ** (-int(cfg.encoder.precision_bits)),
            float(2**cfg.functions.reciprocal.lut_max_bits),
        )
        luts = LookupTables(self.device)
        reciprocal_truncation = (
            cfg.functions.reciprocal.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.reciprocal, method)
        )
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            self,
            luts.get_lut(f"reciprocal_{method}{ge1}", self.device),
            reciprocal_truncation,
        )
    elif method in ("bior_scaled", "spline_lut_scaled", "haar_scaled"):
        return _range_ext_reciprocal(
            self, method[: -len("_scaled")], at_least_one=at_least_one
        )
    elif method == "spline":
        from prix.fss import spline

        fcfg = cfg.functions.reciprocal
        lo = 1.0 if at_least_one else 2.0 ** (-int(cfg.encoder.precision_bits))
        ringprobe.record_range(
            "reciprocal.spline", self, lo, float(2**fcfg.spline_input_bits)
        )
        name = "reciprocal_ge1" if at_least_one else "reciprocal"
        return spline.power_gate(self, name, fcfg)
    elif method == "step_spline_2r":
        from prix.step import spline as step_spline

        fcfg = cfg.functions.reciprocal
        name = "reciprocal_ge1" if at_least_one else "reciprocal"
        return step_spline.step_spline_power_2r(self, name, fcfg)
    elif method == "fusefss":
        from prix.fss import fusefss

        fcfg = cfg.functions.reciprocal
        lo = 1.0 if at_least_one else 2.0 ** (-int(cfg.encoder.precision_bits))
        ringprobe.record_range(
            "reciprocal.fusefss", self, lo, float(2**fcfg.dmpf_input_bits)
        )
        name = "reciprocal_ge1" if at_least_one else "reciprocal"
        return fusefss.power_gate(self, name, fcfg)
    elif method == "NR":
        nr_iters = cfg.functions.reciprocal.nr_iters
        if initial is None:
            with cfg.temp_override({"functions.exp.method": "limit"}):
                result = 3 * (1 - 2 * self).exp() + 0.003
        else:
            result = initial
        for _ in range(nr_iters):
            if hasattr(result, "square"):
                result = result + result - result.square().mul(self)
            else:
                result = 2 * result - result * result * self
        return result
    elif method == "spu":
        return _spu_reciprocal(self)
    else:
        raise ValueError(
            f"Invalid method {method} given for reciprocal function"
        )


@functools.partial(jax.jit, static_argnames=("is_rank0", "saturate"))
def _range_ext_inv_sqrt_prep_jit(
    lt_sh, ys_sh, x_hi_enc, x_lo_enc, is_rank0: bool, saturate: bool
):
    """Fused `(sel, vals)` assembly for range-extended `inv_sqrt`."""
    k_wins = ys_sh.shape[0]
    sel_parts = [lt_sh[: k_wins - 1]]
    val_parts = [ys_sh[1:] - ys_sh[:-1]]
    if saturate:
        one = jnp.int64(1) if is_rank0 else jnp.int64(0)
        sel_parts.append(
            jnp.stack([one - lt_sh[k_wins - 1], lt_sh[k_wins]], axis=0)
        )
        hi_c = x_hi_enc if is_rank0 else jnp.int64(0)
        lo_c = x_lo_enc if is_rank0 else jnp.int64(0)
        val_parts.append(
            jnp.stack([hi_c - ys_sh[0], lo_c - ys_sh[k_wins - 1]], axis=0)
        )
    return jnp.concatenate(sel_parts, axis=0), jnp.concatenate(
        val_parts, axis=0
    )


@jax.jit
def _range_ext_inv_sqrt_finish_jit(y0_sh, prod_sh):
    """Fused `ys[0] + sum(sel * vals, axis=0)` for range-extended `inv_sqrt`."""
    return y0_sh + jnp.sum(prod_sh, axis=0)


def _range_ext_select_output_gen(
    x, ys, lt, x_hi_val: float, x_lo_val: float, saturate: bool
):
    """Round generator: select range-extended window output via `bit_mul`."""
    from prix import protocols
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare

    k_wins = int(ys.size(0))
    use_bit_mul = lt.precision == 0 and not (
        prix.is_grad_enabled() and (lt.requires_grad or ys.requires_grad)
    )
    if (
        use_bit_mul
        and not isinstance(lt.share, _MetaShare)
        and not isinstance(ys.share, _MetaShare)
    ):
        out_prec = int(ys.precision)
        is_rank0 = comm.get().get_rank() == 0
        scale_out = float(1 << out_prec)
        x_hi_enc = jnp.int64(LookupTables._to_int64_np(x_hi_val * scale_out))
        x_lo_enc = jnp.int64(LookupTables._to_int64_np(x_lo_val * scale_out))
        sel_sh, val_sh = _range_ext_inv_sqrt_prep_jit(
            lt.share, ys.share, x_hi_enc, x_lo_enc, is_rank0, saturate
        )
        sel_arr = Array.from_shares(sel_sh, precision=0, device=x.device)
        val_arr = Array.from_shares(val_sh, precision=out_prec, device=x.device)
        prod = yield from protocols.bit_mul_gen(val_arr, sel_arr)
        return Array.from_shares(
            _range_ext_inv_sqrt_finish_jit(ys.share[0], prod.share),
            precision=int(prod.precision),
            device=x.device,
        )
    if use_bit_mul and (
        isinstance(lt.share, _MetaShare) or isinstance(ys.share, _MetaShare)
    ):
        out_prec = int(ys.precision)
        m_sel = (k_wins + 1) if saturate else max(1, k_wins - 1)
        sel_arr = Array.from_shares(
            _MetaShare((m_sel,) + x.shape, np.int64),
            precision=0,
            device=x.device,
        )
        val_arr = Array.from_shares(
            _MetaShare((m_sel,) + x.shape, np.int64),
            precision=out_prec,
            device=x.device,
        )
        prod = yield from protocols.bit_mul_gen(val_arr, sel_arr)
        return Array.from_shares(
            _MetaShare(x.shape, np.int64),
            precision=int(prod.precision),
            device=x.device,
        )

    sel = [lt[k] for k in range(k_wins - 1)]
    vals = [ys[k + 1] - ys[k] for k in range(k_wins - 1)]
    if saturate:
        sel += [1 - lt[k_wins - 1], lt[k_wins]]
        vals += [float(x_hi_val) - ys[0], float(x_lo_val) - ys[k_wins - 1]]
    return ys[0] + (prix.stack(sel) * prix.stack(vals)).sum(0)


def _range_ext_select_output(
    x, ys, lt, x_hi_val: float, x_lo_val: float, saturate: bool
):
    """Select active range-extended window output `ys` using `lt`."""
    from prix.communicator.lockstep import drive

    return drive(
        _range_ext_select_output_gen(x, ys, lt, x_hi_val, x_lo_val, saturate)
    )


def _range_ext_eval_windows(
    x,
    kind,
    fcfg,
    prefix: str,
    x_lo_val: float,
    x_hi_out: float,
    x_lo_out: float,
    probe_name: str,
    *,
    out_scale: float = 1.0,
    s_out_cap: int | None = None,
):
    """Evaluate scaled window tables and select the active window."""
    f = int(cfg.encoder.precision_bits)
    luts = LookupTables(x.device)
    if getattr(fcfg, "range_scales", None) is None:
        raise ValueError(
            f"range_scales must be set for range-extended {prefix!r}"
        )
    scales = sorted(set(int(e) for e in fcfg.range_scales))
    max_bits = int(fcfg.lut_max_bits)
    size_bits = _lut_size_bits(fcfg, kind)
    truncation = max_bits + f - size_bits
    evaluate = (
        _eval_bior_lut if kind in _FIRST_ORDER_LUT_METHODS else _eval_haar_lut
    )
    saturate = bool(getattr(fcfg, "saturate", True))
    x_hi = float(2 ** (max_bits - scales[0]))
    ringprobe.record_range(probe_name, x, float(x_lo_val), x_hi)
    out_s = float(out_scale)

    def _scale_tbl(tbl):
        return _get_scaled_lut_table(tbl, out_s, x.device)

    if len(scales) == 1 and not saturate:
        e = scales[0]
        tbl = _scale_tbl(luts.get_lut(f"{prefix}{e}", x.device))
        if evaluate is _eval_bior_lut:
            return evaluate(_shl(x, e), tbl, truncation, s_out_cap=s_out_cap)
        return evaluate(_shl(x, e), tbl, truncation)

    tables = _scale_tbl(
        luts.get_stacked_luts([f"{prefix}{e}" for e in scales], device=x.device)
    )
    k_wins = len(scales)
    cmp_thresholds = [
        float(2 ** (max_bits - scales[k + 1])) for k in range(k_wins - 1)
    ]
    if saturate:
        cmp_thresholds += [x_hi, float(x_lo_val)]

    if _fss_gated_wave_active(kind) and all(
        int(truncation) >= int(e) for e in scales
    ):
        j_depths = [int(truncation) - int(e) for e in scales]
        ys, lt = fss.fss_multi_lut_and_lt(
            x,
            x,
            tables,
            truncation,
            cmp_thresholds,
            kind=kind,
            j_depths=j_depths,
            all_unshifted=True,
        )
    elif comm.fss_active(
        cfg.encoder.lut_indexing == "wave"
        and getattr(cfg.mpc, "protocol", "beaver") == "fss"
    ):
        xs = prix.stack([_shl(x, e) for e in scales])
        ys, lt = fss.fss_multi_lut_and_lt(
            x, xs, tables, truncation, cmp_thresholds, kind=kind
        )
    elif evaluate is _eval_bior_lut:
        if prefix.startswith(("inv_sqrt_", "reciprocal_")):
            from prix.step import lut2r

            fn_y0 = (
                "inv_sqrt" if prefix.startswith("inv_sqrt_") else "reciprocal"
            )
            jd_y0 = tuple(max_bits + f - size_bits - e for e in scales)
            y0_nb = min(
                int(getattr(cfg.mpc, "cmp_bits", 48)),
                max(lut2r._y0_cmp_nbits(x_hi, f, True), max_bits + f + 2),
            )
            if lut2r.step_y0_multi_gate_active(
                x,
                fn_y0,
                int(tables.shape[-1]),
                jd_y0,
                y0_nb,
                k_cmp=len(cmp_thresholds),
            ):
                return lut2r.step_y0_multi_gate(
                    x,
                    fn_y0,
                    max_bits,
                    tuple(scales),
                    int(tables.shape[-1]),
                    cmp_thresholds,
                    y0_nb,
                    x_hi_out=x_hi_out,
                    x_lo_out=x_lo_out,
                    saturate=saturate,
                    out_scale=out_s,
                    at_least_one="_ge1" in prefix,
                    s_out_cap=s_out_cap,
                )
        ys, lt = multi_window_bior_lut_and_lt_multi(
            x,
            scales,
            tables,
            truncation,
            cmp_thresholds,
            None,
            s_out_cap=s_out_cap,
        )
    else:
        xs = prix.stack([_shl(x, e) for e in scales])
        ys = evaluate(xs, tables, truncation)
        lt = comparisons.lt_multi(x, cmp_thresholds)
    return _range_ext_select_output(
        x, ys, lt, x_hi_out * out_s, x_lo_out * out_s, saturate
    )


def _range_ext_reciprocal(self, kind, at_least_one=False):
    """Compute range-extended 1/x from scaled window tables."""
    rcfg = cfg.functions.reciprocal
    f = int(cfg.encoder.precision_bits)
    raw_scales = getattr(rcfg, "range_scales", None)
    if not raw_scales:
        raise ValueError(
            f"range_scales must be set for range-extended 'reciprocal_{kind}'"
        )
    scales = sorted(set(int(e) for e in raw_scales))
    x_hi = float(2 ** (int(rcfg.lut_max_bits) - scales[0]))
    x_lo_val = 1.0 if at_least_one else 2.0 ** (-f)
    ge1 = "_ge1" if at_least_one else ""
    ls = getattr(cfg.encoder, "lut_scale_bits", None)
    s_exp = int(ls) if ls is not None else 12
    s_cap = (
        max(0, 58 - 2 * f - s_exp)
        if bool(getattr(cfg.encoder, "lut_defer_shift", False))
        else None
    )
    return _range_ext_eval_windows(
        self,
        kind,
        rcfg,
        f"reciprocal_{kind}{ge1}_s",
        x_lo_val,
        1.0 / x_hi,
        1.0 if at_least_one else float(1 << f),
        f"reciprocal.{kind}_scaled",
        s_out_cap=s_cap,
    )


def _range_ext_inv_sqrt(self, kind, out_scale: float = 1.0):
    """Compute range-extended 1/sqrt(x) from scaled window tables."""
    icfg = cfg.functions.inv_sqrt
    f = int(cfg.encoder.precision_bits)
    raw_scales = getattr(icfg, "range_scales", None)
    if not raw_scales:
        raise ValueError(
            f"range_scales must be set for range-extended 'inv_sqrt_{kind}'"
        )
    scales = sorted(set(int(e) for e in raw_scales))
    x_hi = float(2 ** (int(icfg.lut_max_bits) - scales[0]))
    s_cap = (
        max(0, 52 - 2 * f)
        if bool(getattr(cfg.encoder, "lut_defer_shift", False))
        else None
    )
    return _range_ext_eval_windows(
        self,
        kind,
        icfg,
        f"inv_sqrt_{kind}_s",
        2.0 ** (-f),
        x_hi**-0.5,
        2.0 ** (f / 2.0),
        f"inv_sqrt.{kind}_scaled",
        out_scale=out_scale,
        s_out_cap=s_cap,
    )


def _float_lut_inv_sqrt(self):
    """Evaluate SIGMA-style float LUT rsqrt (Gupta et al., PoPETs 2024)."""
    icfg = cfg.functions.inv_sqrt
    f = int(cfg.encoder.precision_bits)
    mb = int(getattr(icfg, "mantissa_bits", 7))
    fmax = getattr(icfg, "float_max_bits", None)
    kmax = _float_kmax((64 - f) if fmax is None else int(fmax))
    ringprobe.record_range(
        "inv_sqrt.float_lut", self, 2.0 ** (-f), float(2**kmax)
    )
    onehot, ks, t = _msb_onehot_normalize(
        self, -f, kmax, mb + 1, below=True, round_nearest=True
    )
    base = _onehot_combine(
        onehot, ks, lambda k: 0 if k is None else (k + f - 1) * (1 << mb)
    )
    t.precision = 0
    idx = base + t
    luts = LookupTables(self.device)
    return _eval_haar_lut(idx, luts.get_lut("inv_sqrt_float", self.device), 0)


_SPU_RSQRT_INIT = [
    2.2229581551902253,
    -2.045630522738089,
    0.8277218000442713,
]


def _spu_inv_sqrt(self):
    """Evaluate SPU-style fixed-point rsqrt (as used by PUMA)."""
    icfg = cfg.functions.inv_sqrt
    f = int(cfg.encoder.precision_bits)
    kmax = _float_kmax(int(getattr(icfg, "spu_max_bits", 30)))
    ringprobe.record_range("inv_sqrt.spu", self, 2.0 ** (-f), float(2**kmax))
    onehot, ks, u = _msb_onehot_normalize(self, -f, kmax, f)
    r = u.polynomial(_SPU_RSQRT_INIT[1:]) + _SPU_RSQRT_INIT[0]
    uh = u * 0.5
    for _ in range(int(getattr(icfg, "spu_iters", 2))):
        r = r * (1.5 - uh * r.square())
    q = int(60 - 1.5 * f)
    factor = _onehot_combine(
        onehot, ks, lambda k: int(round(2.0 ** (q - (k + 1) / 2.0)))
    )
    return _mul_pow2_factor(r, factor, q)


@scoped("inv_sqrt")
def inv_sqrt(self, *, _out_scale: float = 1.0):
    """Computes the inverse square root of the input."""
    method = cfg.functions.inv_sqrt.method
    custom = get_approximation("inv_sqrt", method)
    if custom is not None:
        res = custom(self)
        return res * float(_out_scale) if float(_out_scale) != 1.0 else res
    if (
        method
        not in ("spline", "step_spline_2r", "bior_scaled", "spline_lut_scaled")
        and float(_out_scale) != 1.0
    ):
        return inv_sqrt(self) * float(_out_scale)

    if method in (
        "haar",
        "haar_scaled",
        "bior",
        "bior_scaled",
        "spline_lut",
        "spline_lut_scaled",
        "tailored_haar",
    ):
        luts = LookupTables(self.device)
        if method in _LUT_METHODS:
            ringprobe.record_range(
                f"inv_sqrt.{method}",
                self,
                2.0 ** (-int(cfg.encoder.precision_bits)),
                float(2**cfg.functions.inv_sqrt.lut_max_bits),
            )
            truncation = (
                cfg.functions.inv_sqrt.lut_max_bits
                + cfg.encoder.precision_bits
                - _lut_size_bits(cfg.functions.inv_sqrt, method)
            )
            lut_fn = (
                _eval_bior_lut
                if method in _FIRST_ORDER_LUT_METHODS
                else _eval_haar_lut
            )
            return lut_fn(
                self,
                luts.get_lut(f"inv_sqrt_{method}", self.device),
                truncation,
            )
        elif method == "haar_scaled":
            return _range_ext_inv_sqrt(self, "haar")
        elif method == "bior_scaled":
            return _range_ext_inv_sqrt(
                self, "bior", out_scale=float(_out_scale)
            )
        elif method == "spline_lut_scaled":
            return _range_ext_inv_sqrt(
                self, "spline_lut", out_scale=float(_out_scale)
            )
        elif method == "tailored_haar":
            icfg = cfg.functions.inv_sqrt
            f = int(cfg.encoder.precision_bits)
            ringprobe.record_range(
                "inv_sqrt.tailored_haar",
                self,
                2.0 ** (-f),
                float(2 ** int(icfg.tailored_1_lut_max_bits)),
            )
            truncation_0 = (
                icfg.tailored_0_lut_max_bits
                + f
                - icfg.tailored_0_haar_size_bits
            )
            truncation_1 = (
                icfg.tailored_1_lut_max_bits
                + f
                - icfg.tailored_1_haar_size_bits
            )
            y_0 = _eval_haar_lut(
                self,
                luts.get_lut("inv_sqrt_tailored_haar_0", self.device),
                truncation_0,
            )
            y_1 = _eval_haar_lut(
                self,
                luts.get_lut("inv_sqrt_tailored_haar_1", self.device),
                truncation_1,
            )
            x_mid = float(2 ** int(icfg.tailored_0_lut_max_bits))
            if not bool(getattr(icfg, "saturate", True)):
                b = self < x_mid
                return b * y_0 + (1 - b) * y_1
            x_hi = float(2 ** int(icfg.tailored_1_lut_max_bits))
            bits = (
                prix.stack([self - x_mid, self - x_hi, self - 2.0 ** (-f)]) < 0
            )
            sel = prix.stack([bits[0], 1 - bits[1], bits[2]])
            vals = prix.stack(
                [y_0 - y_1, x_hi**-0.5 - y_1, 2.0 ** (f / 2.0) - y_0]
            )
            return y_1 + (sel * vals).sum(0)
    elif method == "spline":
        from prix.fss import spline

        f = int(cfg.encoder.precision_bits)
        ringprobe.record_range(
            "inv_sqrt.spline",
            self,
            2.0 ** (-f),
            float(2**cfg.functions.inv_sqrt.spline_input_bits),
        )
        return spline.power_gate(
            self,
            "inv_sqrt",
            cfg.functions.inv_sqrt,
            out_scale=_out_scale,
        )
    elif method == "step_spline_2r":
        from prix.step import spline as step_spline

        return step_spline.step_spline_power_2r(
            self,
            "inv_sqrt",
            cfg.functions.inv_sqrt,
            out_scale=float(_out_scale),
        )
    elif method == "fusefss":
        from prix.fss import fusefss

        f = int(cfg.encoder.precision_bits)
        ringprobe.record_range(
            "inv_sqrt.fusefss",
            self,
            2.0 ** (-f),
            float(2**cfg.functions.inv_sqrt.dmpf_input_bits),
        )
        return fusefss.power_gate(self, "inv_sqrt", cfg.functions.inv_sqrt)
    elif method == "float_lut":
        return _float_lut_inv_sqrt(self)
    elif method == "spu":
        return _spu_inv_sqrt(self)
    elif method == "NR":
        from prix import protocols

        initial = getattr(
            cfg.functions.inv_sqrt, "nr_initial", cfg.functions.sqrt.nr_initial
        )
        iters = int(
            getattr(
                cfg.functions.inv_sqrt, "nr_iters", cfg.functions.sqrt.nr_iters
            )
        )
        need_grad = prix.is_grad_enabled() and self.requires_grad
        if initial is None:
            if need_grad:
                half_x = self.div(2)
                x_1024 = self.div(1024)
            else:
                half_x, x_1024 = protocols._trunc_pr_batch(
                    [(self, 1), (self, 10)]
                )
            with cfg.temp_override({"functions.exp.method": "limit"}):
                y = exp(half_x.add(0.2).neg()).mul(2.2).add(0.2)
            y = y - x_1024
        else:
            half_x = self.div(2) if iters > 0 else None
            y = initial

        for _ in range(iters):
            # y <- y * (1.5 - 0.5 * x * y^2): avoids a standalone .div(2)
            # truncation round on every Newton iteration.
            y = y.mul(1.5 - half_x * y.square())
        return y
    else:
        raise ValueError(f"Invalid method {method} given for inv_sqrt function")


@scoped("sqrt")
def sqrt(self):
    """Computes the square root of the input."""
    method = cfg.functions.sqrt.method
    custom = get_approximation("sqrt", method)
    if custom is not None:
        return custom(self)

    if method in _LUT_METHODS:
        ringprobe.record_range(
            f"sqrt.{method}",
            self,
            0.0,
            float(2**cfg.functions.sqrt.lut_max_bits),
        )
        luts = LookupTables(self.device)
        truncation = (
            cfg.functions.sqrt.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.sqrt, method)
        )
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            self, luts.get_lut(f"sqrt_{method}", self.device), truncation
        )
    elif method == "NR":
        with cfg.temp_override({"functions.inv_sqrt.method": "NR"}):
            return inv_sqrt(self).mul(self)
    else:
        raise ValueError(f"Invalid method {method} given for sqrt function")


def _eix(self):
    """Computes e^(i * self) = (cos(self), sin(self))."""
    iterations = cfg.functions.trigonometry.iterations

    re = 1
    im = self.div(2**iterations)

    re = re - im.square()
    im = im * 2

    for _ in range(iterations - 1):
        a2 = re.square()
        b2 = im.square()
        im = im.mul(re) * 2
        re = a2 - b2

    return re, im


@jax.jit
def _decor_cossin_comb_jit(u_share, v_share, delta_int, period_mask, scale_f):
    """Combine public `delta = (x - t) mod 1` with trig-triple shares."""
    delta_f64 = (
        jnp.bitwise_and(delta_int, period_mask).astype(jnp.float64) / scale_f
    )
    theta = delta_f64 * (2.0 * math.pi)
    s_enc = jnp.round(jnp.sin(theta) * scale_f).astype(DATATYPE)
    c_enc = jnp.round(jnp.cos(theta) * scale_f).astype(DATATYPE)
    u0 = u_share[0]
    v0 = v_share[0]
    cos_2f = c_enc * v0 - s_enc * u0
    sin_2f = s_enc * v0 + c_enc * u0
    return jnp.stack([cos_2f, sin_2f], axis=0)


@jax.jit
def _decor_cos_comb_jit(u_share, v_share, delta_int, period_mask, scale_f):
    """Combine public `delta = (x - t) mod 1` into `cos(2*pi*x)` at 2f."""
    delta_f64 = (
        jnp.bitwise_and(delta_int, period_mask).astype(jnp.float64) / scale_f
    )
    theta = delta_f64 * (2.0 * math.pi)
    s_enc = jnp.round(jnp.sin(theta) * scale_f).astype(DATATYPE)
    c_enc = jnp.round(jnp.cos(theta) * scale_f).astype(DATATYPE)
    return c_enc * v_share[0] - s_enc * u_share[0]


@jax.jit
def _decor_sin_comb_jit(u_share, v_share, delta_int, period_mask, scale_f):
    """Combine public `delta = (x - t) mod 1` into `sin(2*pi*x)` at 2f."""
    delta_f64 = (
        jnp.bitwise_and(delta_int, period_mask).astype(jnp.float64) / scale_f
    )
    theta = delta_f64 * (2.0 * math.pi)
    s_enc = jnp.round(jnp.sin(theta) * scale_f).astype(DATATYPE)
    c_enc = jnp.round(jnp.cos(theta) * scale_f).astype(DATATYPE)
    return s_enc * v_share[0] + c_enc * u_share[0]


def _decor_cossin(self, *, need_cos: bool = True, need_sin: bool = True):
    """Evaluate `cos` and/or `sin` via Decor Algorithm 2 (trig triples).

    Scales `x` by `1 / (2*pi)` so the `2*pi` period aligns with `2^f` in the
    ring, opens `x/(2*pi) - t` masked by a full-ring trig triple with period
    `1.0` (`period * 2^f = 2^f` divides `2^64`), applies the angle-addition
    identities locally, and truncates back to `f` fractional bits.
    """
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    f = int(cfg.encoder.precision_bits)
    x_in = self
    if x_in.precision == 0:
        x_in = x_in.clone()
        if not isinstance(x_in.share, _MetaShare):
            x_in.share = x_in.share << f
        x_in.precision = f
    x = x_in * (1.0 / (2.0 * math.pi))
    if x.precision != f:
        if x.precision > f:
            x = x.trunc_pr(62, x.precision - f)
        elif not isinstance(x.share, _MetaShare):
            x = x.clone()
            x.share = x.share << (f - x.precision)
        x.precision = f

    t, u, v = prix.get_dealer().generate_trig_triple(
        x.size(), 1.0, 1, device=x.device
    )

    if is_symbolic_mode() or isinstance(x.share, _MetaShare):
        comm.get().all_reduce(x.share - t.share)
        if need_cos and need_sin:
            stacked = x.clone()
            stacked.share = _MetaShare((2,) + x.size(), np.int64)
            stacked.precision = f
            if f > 0:
                stacked.trunc_pr(62, f)
            cos_out = x.clone()
            cos_out.share = _MetaShare(x.size(), np.int64)
            cos_out.precision = f
            sin_out = x.clone()
            sin_out.share = _MetaShare(x.size(), np.int64)
            sin_out.precision = f
            return cos_out, sin_out
        out = x.clone()
        out.share = _MetaShare(x.size(), np.int64)
        out.precision = f
        if f > 0:
            out = out.trunc_pr(62, f)
        return out

    delta_int = to_jax(
        comm.get().all_reduce(x.share - t.share),
        device=x.device,
        dtype=DATATYPE,
    ).reshape(x.size())
    period_mask = jnp.int64((1 << f) - 1)
    scale_f = jnp.float64(1 << f)

    if need_cos and need_sin:
        stacked_2f = _decor_cossin_comb_jit(
            u.share, v.share, delta_int, period_mask, scale_f
        )
        stacked = x.clone()
        stacked.share = stacked_2f
        stacked.precision = f
        if f > 0:
            stacked = stacked.trunc_pr(62, f)
        return stacked[0], stacked[1]

    comb_fn = _decor_cos_comb_jit if need_cos else _decor_sin_comb_jit
    out_2f = comb_fn(u.share, v.share, delta_int, period_mask, scale_f)
    out = x.clone()
    out.share = out_2f
    out.precision = f
    if f > 0:
        out = out.trunc_pr(62, f)
    return out


@scoped("cossin")
def cossin(self):
    """Computes cosine and sine of input."""
    method = cfg.functions.trigonometry.method
    custom = get_approximation("cossin", method)
    if custom is not None:
        return custom(self)
    if method == "decor":
        return _decor_cossin(self, need_cos=True, need_sin=True)
    if method in _LUT_METHODS:
        luts = LookupTables(self.device)
        sgn = self.sign()
        x = sgn * self
        x = x * (1.0 / (2 * np.pi))
        x = x.mod(2**cfg.encoder.precision_bits)
        trig_truncation = cfg.encoder.precision_bits - _lut_size_bits(
            cfg.functions.trigonometry, method
        )
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        cos_val = lut_fn(
            x, luts.get_lut(f"cos_{method}", self.device), trig_truncation
        )
        sin_val = lut_fn(
            x, luts.get_lut(f"sin_{method}", self.device), trig_truncation
        )
        sin_val = sgn * sin_val
        return cos_val, sin_val
    elif method in ("haar-lut-only", "bior-lut-only", "spline_lut-lut-only"):
        kind = method[: -len("-lut-only")]
        w = float(2**cfg.functions.trigonometry.lut_max_bits)
        ringprobe.record_range(f"cossin.{method}", self, -w, w)
        luts = LookupTables(self.device)
        x = self + (2**cfg.functions.trigonometry.lut_max_bits)
        truncation = (
            cfg.functions.trigonometry.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.trigonometry, kind)
        )
        lut_fn = (
            _eval_bior_lut
            if kind in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        cos_val = lut_fn(
            x, luts.get_lut(f"cos_{kind}_lut_only", self.device), truncation
        )
        sin_val = lut_fn(
            x, luts.get_lut(f"sin_{kind}_lut_only", self.device), truncation
        )
        return cos_val, sin_val
    elif method == "NR":
        return self._eix()
    else:
        raise ValueError(f"Invalid method {method} given for cossin function")


def cos(self):
    """Computes the cosine of the input."""
    method = cfg.functions.trigonometry.method
    custom = get_approximation("cos", method)
    if custom is not None:
        return custom(self)
    if method == "decor":
        with cost_scope("cossin"):
            return _decor_cossin(self, need_cos=True, need_sin=False)
    return cossin(self)[0]


def sin(self):
    """Computes the sine of the input."""
    method = cfg.functions.trigonometry.method
    custom = get_approximation("sin", method)
    if custom is not None:
        return custom(self)
    if method == "decor":
        with cost_scope("cossin"):
            return _decor_cossin(self, need_cos=False, need_sin=True)
    return cossin(self)[1]


def pow(self, p, **kwargs):
    """Computes an element-wise integer power `p` of a tensor."""
    if isinstance(p, float) and int(p) == p:
        p = int(p)

    if not isinstance(p, int):
        raise TypeError(
            "pow must take an integer exponent. For non-integer powers, use"
            " pos_pow with positive-valued base."
        )
    if p < -1:
        return self.reciprocal().pow(-p)
    elif p == -1:
        return self.reciprocal()
    elif p == 0:
        return self.new(jnp.ones_like(self.share, dtype=jnp.float32))
    elif p == 1:
        return self.clone()
    elif p == 2:
        return self.square()
    elif p % 2 == 0:
        return self.square().pow(p // 2)
    else:
        return self.square().pow((p - 1) // 2).mul(self)


def pos_pow(self, p):
    """Approximates self ** p by computing exp(p * log(self))."""
    if isinstance(p, int) or (isinstance(p, float) and int(p) == p):
        return self.pow(int(p))
    return self.log().mul(p).exp()


def polynomial(self, coeffs, func="mul"):
    """Computes a polynomial function on a tensor with given coefficients."""
    if isinstance(coeffs, list):
        coeffs = jnp.asarray(coeffs, dtype=jnp.float32)
    assert isinstance(coeffs, (jnp.ndarray, np.ndarray, prix.Array)), (
        "Polynomial coefficients must be a list or tensor"
    )
    assert coeffs.ndim == 1, "Polynomial coefficients must be a 1-D tensor"

    if coeffs.shape[0] == 1:
        return self.mul(coeffs)

    terms = prix.stack([self, self.square()])
    while terms.size(0) < coeffs.shape[0]:
        highest_term = terms.index_select(0, jnp.asarray([terms.size(0) - 1]))
        new_terms = getattr(terms, func)(highest_term)
        terms = prix.cat([terms, new_terms])

    terms = terms[: coeffs.shape[0]]
    if not isinstance(coeffs, prix.Array):
        bcast_shape = (coeffs.shape[0],) + (1,) * (terms.dim() - 1)
        coeffs_enc = prix.encoder.encode(
            jnp.reshape(jnp.asarray(coeffs, dtype=jnp.float32), bcast_shape),
            precision=terms.precision,
            device=terms.device,
        )
        res = self.clone()
        from prix.diagnostics.cost_model import _MetaShare

        if isinstance(terms.share, _MetaShare):
            res.share = _MetaShare(self.size(), np.int64)
        else:
            res.share = jnp.sum(terms.share * coeffs_enc, axis=0)
        res.precision = terms.precision
        if res.precision > 0:
            res = res.trunc_pr(62, res.precision)
        return res

    for _ in range(terms.dim() - 1):
        coeffs = coeffs.unsqueeze(1)

    return terms.mul(coeffs).sum(0)


def norm(self, p="fro", dim=None, keepdim=False):
    """Computes the p-norm of the input tensor."""
    if p == "fro":
        p = 2

    if isinstance(p, (int, float)):
        assert p >= 1, "p-norm requires p >= 1"
        if p == 1:
            if dim is None:
                return self.abs().sum()
            return self.abs().sum(dim, keepdim=keepdim)
        elif p == 2:
            if dim is None:
                return self.square().sum().sqrt()
            return self.square().sum(dim, keepdim=keepdim).sqrt()
        elif p == float("inf"):
            if dim is None:
                return self.abs().max()
            return self.abs().max(dim=dim, keepdim=keepdim)[0]
        else:
            if dim is None:
                return self.abs().pos_pow(p).sum().pos_pow(1 / p)
            return (
                self.abs().pos_pow(p).sum(dim, keepdim=keepdim).pos_pow(1 / p)
            )
    elif p == "nuc":
        raise NotImplementedError("Nuclear norm is not implemented")
    else:
        raise ValueError(f"Improper value p ({p}) for p-norm")

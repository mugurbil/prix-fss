#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Elementary and transcendental MPC function approximations."""

import builtins
import math

import jax.numpy as jnp
import numpy as np

import prix
from prix import ringprobe
from prix.approximations.dispatch import _eval_bior_lut
from prix.approximations.dispatch import _eval_haar_lut
from prix.approximations.dispatch import _float_kmax
from prix.approximations.dispatch import _fss_spline_wave_active
from prix.approximations.dispatch import _msb_onehot_normalize
from prix.approximations.dispatch import _mul_pow2_factor
from prix.approximations.dispatch import _onehot_combine
from prix.approximations.dispatch import _shl
from prix.approximations.dispatch import permute_reveal_evaluate_share
import prix.communicator as comm
from prix.config import cfg
import prix.fss as fss
from prix.luts import LookupTables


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
            and cfg.encoder.truncation == "egk"
            and x.precision > f
        )
        else 0
    )
    shift = b + extra
    if shift <= 0:
        return x
    y = x.egk_trunc_pr(62, shift)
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
            x = (
                self.egk_trunc_pr(62, step_bits)
                if step_bits > 0
                else self.clone()
            )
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
    elif method in ("haar", "bior"):
        width = float(2**cfg.functions.exp.lut_max_bits)
        truncation = (
            cfg.functions.exp.lut_max_bits
            + cfg.encoder.precision_bits
            - (
                cfg.functions.exp.bior_size_bits
                if method == "bior"
                else cfg.functions.exp.haar_size_bits
            )
        )
        if _fss_spline_wave_active():
            return fss.fss_gated_lut(
                self,
                width,
                luts.get_lut(f"nexp_{method}", self.device),
                truncation,
                kind=method,
                gate_mode="lt_mul",
            )
        if cfg.encoder.lut_indexing == "exact":
            from prix.protocols import _exact_truncmod_with_onehot_cmp
            from prix.protocols import _onehot_active

            if _onehot_active():
                msb, lsb, check_m = _exact_truncmod_with_onehot_cmp(
                    self, truncation, self, "multi", thresholds=[width]
                )
                tbl = luts.get_lut(f"nexp_{method}", self.device)
                lut = (
                    msb.evaluate_bior_lut(tbl, lsb, truncation)
                    if method == "bior"
                    else msb.evaluate_lut(tbl)
                )
                return lut * check_m[0]
        check = self < width
        lut_fn = _eval_bior_lut if method == "bior" else _eval_haar_lut
        lut = lut_fn(
            self, luts.get_lut(f"nexp_{method}", self.device), truncation
        )
        return check * lut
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


def exp(self):
    """Approximates the exponential function."""
    method = cfg.functions.exp.method

    if method == "fusefss":
        from prix.fss import spline

        fcfg = cfg.functions.exp
        if not fcfg.all_neg:
            raise ValueError(
                "functions.exp.method 'fusefss' evaluates exp on x <= 0 "
                "(softmax inputs); set functions.exp.all_neg: True"
            )
        w = float(2 ** int(fcfg.spline_input_bits))
        ringprobe.record_range("exp.fusefss", self, -w, 0.0)
        return spline.spline_gate(self, "exp", spline.params_from_cfg(fcfg))
    if method in ("split", "haar", "bior"):
        if cfg.functions.exp.all_neg:
            return _nexp_lut(-self, method)
        if method == "split":
            method = "haar"
        w = float(2**cfg.functions.exp.lut_max_bits)
        ringprobe.record_range(f"exp.{method}", self, -w, w)
        luts = LookupTables(self.device)
        shifted = self + (2**cfg.functions.exp.lut_max_bits)
        if method == "haar":
            truncation = (
                cfg.functions.exp.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.exp.haar_size_bits
            )
            return _eval_haar_lut(
                shifted, luts.get_lut("exp_haar", self.device), truncation
            )
        elif method == "bior":
            truncation = (
                cfg.functions.exp.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.exp.bior_size_bits
            )
            return _eval_bior_lut(
                shifted, luts.get_lut("exp_bior", self.device), truncation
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
        trunc_method = cfg.encoder.truncation
        if trunc_method != "egk":
            poly_pos = self.polynomial(pos_coeffs) + pos_c0
            poly_neg = self.polynomial(neg_coeffs) + neg_c0
            return (
                prix.stack([in_pos, in_neg]) * prix.stack([poly_pos, poly_neg])
            ).sum(0)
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
        both = self.shallow_copy()
        both.share = jnp.sum(
            jnp.expand_dims(terms.share, axis=0) * coeffs_enc, axis=1
        )
        both.precision = terms.precision
        if both.precision > 0:
            both = both.egk_trunc_pr(62, both.precision)
        c0_bcast = jnp.reshape(
            jnp.asarray([pos_c0, neg_c0], dtype=jnp.float32),
            (2,) + (1,) * self.dim(),
        )
        both = both + c0_bcast
        return (prix.stack([in_pos, in_neg]) * both).sum(0)
    elif method == "fission":
        return permute_reveal_evaluate_share(self, "exp")
    else:
        raise ValueError(f"Invalid method {method} given for exp function")


def log(self, input_in_01=False, at_least_one=False):
    """Approximate the natural logarithm.

    `at_least_one`: the input is known to be >= 1 (a softmax denominator);
    LUT methods then return log(max(x, 1)), so fixed-point noise that puts
    the input just below 1 cannot select a table bin below 1.
    """
    ge1 = "_ge1" if at_least_one else ""
    if input_in_01:
        factor = 32 if cfg.functions.log.method in ("haar", "bior") else 100
        return log(self.mul(factor)) - math.log(factor)

    iterations = cfg.functions.log.iterations
    exp_iterations = cfg.functions.log.exp_iterations
    order = cfg.functions.log.order
    method = cfg.functions.log.method

    if method in ("haar", "bior"):
        ringprobe.record_range(
            f"log.{method}",
            self,
            2.0 ** (-int(cfg.encoder.precision_bits)),
            float(2**cfg.functions.log.lut_max_bits),
        )
        luts = LookupTables(self.device)
        if method == "haar":
            log_truncation = (
                cfg.functions.log.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.log.haar_size_bits
            )
            return _eval_haar_lut(
                self,
                luts.get_lut(f"log_haar{ge1}", self.device),
                log_truncation,
            )
        elif method == "bior":
            log_truncation = (
                cfg.functions.log.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.log.bior_size_bits
            )
            return _eval_bior_lut(
                self,
                luts.get_lut(f"log_bior{ge1}", self.device),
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
    elif method == "fission":
        return permute_reveal_evaluate_share(self, "log")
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
    all_pos = cfg.functions.reciprocal.all_pos
    initial = cfg.functions.reciprocal.initial

    if not all_pos and method != "fission":
        sgn = self.sign()
        pos = sgn * self
        with cfg.temp_override(pos_override):
            return sgn * reciprocal(pos)

    if method in ("haar", "bior"):
        ringprobe.record_range(
            f"reciprocal.{method}",
            self,
            2.0 ** (-int(cfg.encoder.precision_bits)),
            float(2**cfg.functions.reciprocal.lut_max_bits),
        )
        luts = LookupTables(self.device)
        if method == "haar":
            reciprocal_truncation = (
                cfg.functions.reciprocal.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.reciprocal.haar_size_bits
            )
            return _eval_haar_lut(
                self,
                luts.get_lut(f"reciprocal_haar{ge1}", self.device),
                reciprocal_truncation,
            )
        elif method == "bior":
            reciprocal_truncation = (
                cfg.functions.reciprocal.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.reciprocal.bior_size_bits
            )
            return _eval_bior_lut(
                self,
                luts.get_lut(f"reciprocal_bior{ge1}", self.device),
                reciprocal_truncation,
            )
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
    elif method == "log":
        log_iters = cfg.functions.reciprocal.log_iters
        with cfg.temp_override({"functions.log.iterations": log_iters}):
            return exp(-log(self))
    elif method == "fission":
        return permute_reveal_evaluate_share(self, "reciprocal")
    else:
        raise ValueError(
            f"Invalid method {method} given for reciprocal function"
        )


def _range_ext_inv_sqrt(self, kind):
    """Compute range-extended 1/sqrt(x) from scaled window tables."""
    icfg = cfg.functions.inv_sqrt
    f = int(cfg.encoder.precision_bits)
    luts = LookupTables(self.device)
    if getattr(icfg, "range_scales", None) is None:
        raise ValueError(
            "functions.inv_sqrt.range_scales must be set for range-extended "
            "inv_sqrt"
        )
    scales = sorted(set(int(e) for e in icfg.range_scales))
    max_bits = int(icfg.lut_max_bits)
    size_bits = int(
        icfg.bior_size_bits if kind == "bior" else icfg.haar_size_bits
    )
    truncation = max_bits + f - size_bits
    evaluate = _eval_bior_lut if kind == "bior" else _eval_haar_lut
    prefix = "inv_sqrt_bior_s" if kind == "bior" else "inv_sqrt_haar_s"
    saturate = bool(getattr(icfg, "saturate", True))
    ringprobe.record_range(
        f"inv_sqrt.{kind}_scaled",
        self,
        2.0 ** (-f),
        float(2 ** (max_bits - scales[0])),
    )

    if len(scales) == 1 and not saturate:
        e = scales[0]
        return evaluate(
            _shl(self, e), luts.get_lut(f"{prefix}{e}", self.device), truncation
        )
    # One batched LUT call with one table per window, under FSS and one-hot
    # LUTs alike.
    tables = jnp.stack(
        [luts.get_lut(f"{prefix}{e}", self.device) for e in scales]
    )

    K = len(scales)
    cmp_thresholds = [
        float(2 ** (max_bits - scales[k + 1])) for k in range(K - 1)
    ]
    x_hi = float(2 ** (max_bits - scales[0]))
    if saturate:
        cmp_thresholds += [x_hi, 2.0 ** (-f)]

    if _fss_spline_wave_active() and all(
        int(truncation) >= int(e) for e in scales
    ):
        j_depths = [int(truncation) - int(e) for e in scales]
        ys, lt = fss.fss_multi_lut_and_lt(
            self,
            self,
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
        xs = prix.stack([_shl(self, e) for e in scales])
        ys, lt = fss.fss_multi_lut_and_lt(
            self, xs, tables, truncation, cmp_thresholds, kind=kind
        )
    else:
        xs = prix.stack([_shl(self, e) for e in scales])
        from prix.protocols import _exact_truncmod_with_onehot_cmp
        from prix.protocols import _onehot_active

        if cfg.encoder.lut_indexing == "exact" and _onehot_active():
            msb, lsb, lt = _exact_truncmod_with_onehot_cmp(
                xs, truncation, self, "multi", thresholds=cmp_thresholds
            )
            ys = (
                msb.evaluate_bior_lut(tables, lsb, truncation)
                if kind == "bior"
                else msb.evaluate_lut(tables)
            )
        else:
            ys = evaluate(xs, tables, truncation)
            if comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss"):
                lt = fss.fss_lt_multi_const(self, cmp_thresholds)
            else:
                cmp = [self - t for t in cmp_thresholds]
                lt = prix.stack(cmp) < 0
    sel = [lt[k] for k in range(K - 1)]
    vals = [ys[k + 1] - ys[k] for k in range(K - 1)]
    if saturate:
        sel += [1 - lt[K - 1], lt[K]]
        vals += [x_hi**-0.5 - ys[0], 2.0 ** (f / 2.0) - ys[K - 1]]
    return ys[0] + (prix.stack(sel) * prix.stack(vals)).sum(0)


def _float_lut_inv_sqrt(self):
    """Evaluate SIGMA-style float LUT rsqrt (Gupta et al., PoPETs 2024)."""
    icfg = cfg.functions.inv_sqrt
    f = int(cfg.encoder.precision_bits)
    mb = int(getattr(icfg, "mantissa_bits", 7))
    kmax = _float_kmax(int(getattr(icfg, "float_max_bits", 64 - f)))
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


def inv_sqrt(self):
    """Computes the inverse square root of the input."""
    method = cfg.functions.inv_sqrt.method

    if method in (
        "haar",
        "haar_scaled",
        "bior",
        "bior_scaled",
        "tailored_haar",
    ):
        luts = LookupTables(self.device)
        if method == "haar":
            ringprobe.record_range(
                "inv_sqrt.haar",
                self,
                2.0 ** (-int(cfg.encoder.precision_bits)),
                float(2**cfg.functions.inv_sqrt.lut_max_bits),
            )
            truncation = (
                cfg.functions.inv_sqrt.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.inv_sqrt.haar_size_bits
            )
            return _eval_haar_lut(
                self, luts.get_lut("inv_sqrt_haar", self.device), truncation
            )
        elif method == "haar_scaled":
            return _range_ext_inv_sqrt(self, "haar")
        elif method == "bior":
            ringprobe.record_range(
                "inv_sqrt.bior",
                self,
                2.0 ** (-int(cfg.encoder.precision_bits)),
                float(2**cfg.functions.inv_sqrt.lut_max_bits),
            )
            truncation = (
                cfg.functions.inv_sqrt.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.inv_sqrt.bior_size_bits
            )
            return _eval_bior_lut(
                self, luts.get_lut("inv_sqrt_bior", self.device), truncation
            )
        elif method == "bior_scaled":
            return _range_ext_inv_sqrt(self, "bior")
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
    elif method == "fusefss":
        from prix.fss import spline

        f = int(cfg.encoder.precision_bits)
        ringprobe.record_range(
            "inv_sqrt.fusefss",
            self,
            2.0 ** (-f),
            float(2**cfg.functions.inv_sqrt.spline_input_bits),
        )
        # The gate's 50-bit coefficient scale is too wide to defer whole:
        # truncate to f + spline_scale_bits and let the next product
        # (LayerNorm's diff * inv_std) absorb the rest.
        s_cfg = getattr(cfg.encoder, "spline_scale_bits", None)
        defer = (
            bool(getattr(cfg.encoder, "spline_defer_shift", False))
            and cfg.encoder.truncation == "egk"
            and s_cfg is not None
        )
        return spline.spline_gate(
            self,
            "inv_sqrt",
            spline.inv_sqrt_params(cfg.functions.inv_sqrt, f),
            out_bits=int(s_cfg) if defer else 0,
        )
    elif method == "float_lut":
        return _float_lut_inv_sqrt(self)
    elif method == "spu":
        return _spu_inv_sqrt(self)
    elif method == "NR":
        initial = getattr(
            cfg.functions.inv_sqrt, "nr_initial", cfg.functions.sqrt.nr_initial
        )
        iters = getattr(
            cfg.functions.inv_sqrt, "nr_iters", cfg.functions.sqrt.nr_iters
        )
        if initial is None:
            with cfg.temp_override({"functions.exp.method": "limit"}):
                y = exp(self.div(2).add(0.2).neg()).mul(2.2).add(0.2)
            y = y - self.div(1024)
        else:
            y = initial

        for _ in range(iters):
            y = y.mul(3 - self * y.square()).div(2)
        return y
    elif method == "fission":
        return permute_reveal_evaluate_share(self, "inv_sqrt")
    else:
        raise ValueError(f"Invalid method {method} given for inv_sqrt function")


def sqrt(self):
    """Computes the square root of the input."""
    method = cfg.functions.sqrt.method

    if method in ("haar", "bior"):
        ringprobe.record_range(
            f"sqrt.{method}",
            self,
            0.0,
            float(2**cfg.functions.sqrt.lut_max_bits),
        )
        luts = LookupTables(self.device)
        if method == "haar":
            truncation = (
                cfg.functions.sqrt.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.sqrt.haar_size_bits
            )
            return _eval_haar_lut(
                self, luts.get_lut("sqrt_haar", self.device), truncation
            )
        elif method == "bior":
            truncation = (
                cfg.functions.sqrt.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.sqrt.bior_size_bits
            )
            return _eval_bior_lut(
                self, luts.get_lut("sqrt_bior", self.device), truncation
            )
    elif method == "NR":
        with cfg.temp_override({"functions.inv_sqrt.method": "NR"}):
            return inv_sqrt(self).mul(self)
    elif method == "fission":
        return permute_reveal_evaluate_share(self, "sqrt")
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


def cossin(self):
    """Computes cosine and sine of input."""
    method = cfg.functions.trigonometry.method
    if method in ("haar", "bior"):
        luts = LookupTables(self.device)
        sgn = self.sign()
        x = sgn * self
        x = x * (1.0 / (2 * np.pi))
        x = x.mod(2**cfg.encoder.precision_bits)
        if method == "haar":
            trig_truncation = (
                cfg.encoder.precision_bits
                - cfg.functions.trigonometry.haar_size_bits
            )
            cos_val = _eval_haar_lut(
                x, luts.get_lut("cos_haar", self.device), trig_truncation
            )
            sin_val = _eval_haar_lut(
                x, luts.get_lut("sin_haar", self.device), trig_truncation
            )
        elif method == "bior":
            trig_truncation = (
                cfg.encoder.precision_bits
                - cfg.functions.trigonometry.bior_size_bits
            )
            cos_val = _eval_bior_lut(
                x, luts.get_lut("cos_bior", self.device), trig_truncation
            )
            sin_val = _eval_bior_lut(
                x, luts.get_lut("sin_bior", self.device), trig_truncation
            )
        sin_val = sgn * sin_val
        return cos_val, sin_val
    elif method in ("haar-lut-only", "bior-lut-only"):
        w = float(2**cfg.functions.trigonometry.lut_max_bits)
        ringprobe.record_range(f"cossin.{method}", self, -w, w)
        luts = LookupTables(self.device)
        x = self + (2**cfg.functions.trigonometry.lut_max_bits)
        if method == "haar-lut-only":
            truncation = (
                cfg.functions.trigonometry.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.trigonometry.haar_size_bits
            )
            cos_val = _eval_haar_lut(
                x, luts.get_lut("cos_haar_lut_only", self.device), truncation
            )
            sin_val = _eval_haar_lut(
                x, luts.get_lut("sin_haar_lut_only", self.device), truncation
            )
            return cos_val, sin_val
        elif method == "bior-lut-only":
            truncation = (
                cfg.functions.trigonometry.lut_max_bits
                + cfg.encoder.precision_bits
                - cfg.functions.trigonometry.bior_size_bits
            )
            cos_val = _eval_bior_lut(
                x, luts.get_lut("cos_bior_lut_only", self.device), truncation
            )
            sin_val = _eval_bior_lut(
                x, luts.get_lut("sin_bior_lut_only", self.device), truncation
            )
            return cos_val, sin_val
    elif method == "NR":
        return self._eix()
    elif method == "fission":
        return (
            permute_reveal_evaluate_share(self, "cos"),
            permute_reveal_evaluate_share(self, "sin"),
        )
    else:
        raise ValueError(f"Invalid method {method} given for cossin function")


def cos(self):
    """Computes the cosine of the input."""
    return cossin(self)[0]


def sin(self):
    """Computes the sine of the input."""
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
    if (
        not isinstance(coeffs, prix.Array)
        and cfg.encoder.truncation != "fission"
    ):
        bcast_shape = (coeffs.shape[0],) + (1,) * (terms.dim() - 1)
        coeffs_enc = prix.encoder.encode(
            jnp.reshape(jnp.asarray(coeffs, dtype=jnp.float32), bcast_shape),
            precision=terms.precision,
            device=terms.device,
        )
        res = self.shallow_copy()
        res.share = jnp.sum(terms.share * coeffs_enc, axis=0)
        res.precision = terms.precision
        if res.precision > 0:
            res = res.egk_trunc_pr(62, res.precision)
        return res

    for _ in range(terms.dim() - 1):
        coeffs = (
            jnp.expand_dims(coeffs, 1)
            if not isinstance(coeffs, prix.Array)
            else coeffs.unsqueeze(1)
        )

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

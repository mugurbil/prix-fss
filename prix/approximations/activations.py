#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Neural network activation and normalization approximations for PriX."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix import comparisons
from prix import protocols
from prix.approximations.dispatch import _FIRST_ORDER_LUT_METHODS
from prix.approximations.dispatch import _LUT_METHODS
from prix.approximations.dispatch import _bior_lut_finish_state_gen
from prix.approximations.dispatch import _bior_lut_gen
from prix.approximations.dispatch import _bior_lut_prob_gen
from prix.approximations.dispatch import _cached_fourier_coeffs
from prix.approximations.dispatch import _eval_bior_lut
from prix.approximations.dispatch import _eval_haar_lut
from prix.approximations.dispatch import _fourier_series
from prix.approximations.dispatch import _fss_gated_wave_active
from prix.approximations.dispatch import _lut_size_bits
from prix.approximations.dispatch import _multi_window_bior_finish_gen
from prix.approximations.dispatch import _multi_window_bior_lut_gen
from prix.approximations.dispatch import _on_sum_of_exps
from prix.approximations.dispatch import _poly_rows
from prix.approximations.dispatch import _shl
from prix.approximations.dispatch import _step_exact_index_active
from prix.approximations.dispatch import lut_and_lt_multi
from prix.approximations.elementary import _puma_exp
from prix.approximations.elementary import norm_prescale
from prix.approximations.luts import LookupTables
from prix.approximations.registry import get_approximation
import prix.communicator as comm
from prix.config import cfg
from prix.diagnostics import ringprobe
from prix.diagnostics.breakdown import scoped
import prix.fss as fss

# PUMA / BumbleBee GeLU (Dong et al., 2023; Lu et al., NDSS 2025):
# 0 | F0 [-4,-1.95) | F1 [-1.95,3] | x
_PUMA_GELU_F0 = (
    -0.5054031199708174,
    [
        -0.42226581151983866,
        -0.11807612951181953,
        -0.011034134030615728,
        0.0,
        0.0,
        0.0,
    ],
)
_PUMA_GELU_F1 = (
    0.008526321541038084,
    [
        0.5,
        0.3603292692789629,
        0.0,
        -0.037688200365904236,
        0.0,
        0.0018067462606141187,
    ],
)


def _puma_gelu(self):
    """Evaluate PUMA / BumbleBee 4-segment GeLU with batched comparisons."""
    bits = comparisons.lt_multi(self, [-4.0, -1.95, 3.0])
    polys = _poly_rows(
        self,
        [_PUMA_GELU_F0[1], _PUMA_GELU_F1[1]],
        [_PUMA_GELU_F0[0], _PUMA_GELU_F1[0]],
    )
    sel = prix.stack([bits[1] - bits[0], bits[2] - bits[1], 1 - bits[2]])
    return (sel * prix.stack([polys[0], polys[1], self])).sum(0)


def _puma_sigmoid(self):
    """Evaluate sigmoid(x) = 1 / (1 + exp(-|x|)) for x >= 0 via PUMA exp.

    Uses 1 - sigma(-x) for x < 0, with PUMA's exp and an NR reciprocal on
    [1, 2]. PUMA does not publish a SiLU/sigmoid polynomial; this is the exp +
    reciprocal sigmoid of SPU, which PUMA runs on.
    """
    abs_x, ltz = comparisons.abs_val(self, return_ltz=True)
    e = _puma_exp(-abs_x)
    d = 1 + e  # in [1, 2]
    w = 1.4571 - 0.5 * d  # (2.9142 - 2 (d/2)) / 2: initial 1/d on [1, 2]
    for _ in range(3):
        w = w * (2 - d * w)
    return w + ltz * (1 - 2 * w)


def _ltz_and_abs_lt(self, width, return_neg_part=False):
    """Computes (self < 0, |self| < width) in a single batched comparison."""
    return comparisons.ltz_and_abs_lt(
        self, width, return_neg_part=return_neg_part
    )


@functools.partial(jax.jit, static_argnames=("is_rank0", "lift_bits"))
def _two_sided_gate_prep_jit(
    x_sh, lut_sh, lt_sh, is_rank0: bool, lift_bits: int = 0
):
    """Fused `([x, lut], [1 - inside, inside - below])` for GeLU/SiLU."""
    one = jnp.int64(1) if is_rank0 else jnp.int64(0)
    below = lt_sh[0]
    inside = lt_sh[1]
    x_eff = (x_sh << jnp.int64(lift_bits)) if lift_bits > 0 else x_sh
    vals = jnp.stack([x_eff, lut_sh], axis=0)
    sels = jnp.stack([one - inside, inside - below], axis=0)
    return vals, sels


@jax.jit
def _two_sided_gate_finish_jit(both_sh):
    """Fused `both[0] + both[1]` after `_two_sided_gate` Beaver multiply."""
    return both_sh[0] + both_sh[1]


@functools.partial(
    jax.jit, static_argnames=("is_rank0", "left_neg_one", "out_prec")
)
def _two_sided_const_tail_finish_jit(
    prod_sh, lt_sh, is_rank0: bool, left_neg_one: bool, out_prec: int
):
    """Fused `lut * (inside - below) + tail(1 - inside[, -below])`."""
    one = jnp.int64(1) if is_rank0 else jnp.int64(0)
    tail = one - lt_sh[1] - (lt_sh[0] if left_neg_one else jnp.int64(0))
    return prod_sh + (tail << jnp.int64(out_prec))


def _two_sided_gate(
    x,
    width,
    table,
    truncation,
    eval_fn,
    *,
    left_tail: str = "zero",
    right_tail: str = "x",
    fn_name: str | None = None,
):
    """Two-sided gate on `[-w, w)` with one 2-threshold comparison.

    Supports `("zero", "x")` (GeLU/SiLU), `("zero", "one")` (sigmoid), and
    `("neg_one", "one")` (tanh/erf). One batched `lt_multi` at `[-w, w]` is
    narrowed by `mpc.gate_input_bits` under Step and runs in lockstep with a
    first-order table's index and opening (`lut_and_lt_multi`). Constant-tail
    gates use one scalar product `lut * (inside - below)` and add the tail
    indicator locally. Under `step_prob` (`truncation="prob"`,
    `lut_indexing="exact"`, `mpc.cmp="step_sum"`), dispatches to the 2-round
    centered optimal-tangent `step_y0_gate`.
    """
    act_s_cap = max(0, 41 - 2 * int(cfg.encoder.precision_bits))
    if str(getattr(cfg.encoder, "truncation", "")).startswith(
        "step_ars"
    ) and bool(getattr(cfg.encoder, "lut_defer_shift", False)):
        act_s_cap = min(8, act_s_cap)
    if eval_fn is _eval_bior_lut and fn_name is not None:
        from prix.step import lut2r

        if lut2r.step_y0_gate_active(
            x, fn_name, int(table.shape[-1]), truncation, width=float(width)
        ):
            return lut2r.step_y0_gate(
                x,
                fn_name,
                float(width),
                int(table.shape[-1]),
                truncation,
                left_tail=left_tail,
                right_tail=right_tail,
                one_sided=False,
                s_out_cap=act_s_cap,
            )

    nbits = comparisons.gate_cmp_bits(x) if comparisons.step_active() else None
    thresholds = [-float(width), float(width)]
    if eval_fn is _eval_bior_lut:
        lut, lt = lut_and_lt_multi(
            x,
            table,
            truncation,
            x,
            thresholds,
            nbits,
            x_lut_offset=width,
            s_out_cap=act_s_cap,
        )
    else:
        lut = eval_fn(x + width, table, truncation)
        lt = comparisons.lt_multi(x, thresholds, nbits=nbits)
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare

    fused_ok = (
        not isinstance(x.share, _MetaShare)
        and not isinstance(lut.share, _MetaShare)
        and not isinstance(lt.share, _MetaShare)
        and lt.precision == 0
        and not (
            prix.is_grad_enabled()
            and (x.requires_grad or lut.requires_grad or lt.requires_grad)
        )
    )
    lift_bits = max(0, int(lut.precision) - int(x.precision))
    sym_gate = (
        isinstance(x.share, _MetaShare)
        and lt.precision == 0
        and not (
            prix.is_grad_enabled()
            and (x.requires_grad or lut.requires_grad or lt.requires_grad)
        )
    )
    if (left_tail, right_tail) == ("zero", "x"):
        if fused_ok:
            is_rank0 = comm.get().get_rank() == 0
            vals_sh, sels_sh = _two_sided_gate_prep_jit(
                x.share, lut.share, lt.share, is_rank0, lift_bits=lift_bits
            )
            vals_arr = Array.from_shares(
                vals_sh, precision=lut.precision, device=x.device
            )
            sels_arr = Array.from_shares(sels_sh, precision=0, device=x.device)
            both = protocols.bit_mul(vals_arr, sels_arr)
            return Array.from_shares(
                _two_sided_gate_finish_jit(both.share),
                precision=both.precision,
                device=x.device,
            )
        if sym_gate:
            x_eff = Array.from_shares(
                _MetaShare(x.shape, np.int64),
                precision=lut.precision,
                device=x.device,
            )
            vals_arr = prix.stack([x_eff, lut])
            sels_arr = Array.from_shares(
                _MetaShare((2,) + x.shape, np.int64),
                precision=0,
                device=x.device,
            )
            both = protocols.bit_mul(vals_arr, sels_arr)
            return both[0] + both[1]

        below, inside = lt[0], lt[1]
        if lift_bits > 0 and prix.is_grad_enabled() and x.requires_grad:
            return x * (1 - inside) + lut * (inside - below)
        x_eff = x
        if lift_bits > 0 and not isinstance(x.share, _MetaShare):
            x_eff = Array.from_shares(
                x.share << jnp.int64(lift_bits),
                precision=lut.precision,
                device=x.device,
            )
        both = prix.stack([x_eff, lut]) * prix.stack(
            [1 - inside, inside - below]
        )
        return both[0] + both[1]

    left_neg_one = left_tail == "neg_one"
    if fused_ok:
        in_band = Array.from_shares(
            lt.share[1] - lt.share[0], precision=0, device=x.device
        )
        prod = protocols.bit_mul(lut, in_band)
        is_rank0 = comm.get().get_rank() == 0
        out_prec = int(prod.precision)
        return Array.from_shares(
            _two_sided_const_tail_finish_jit(
                prod.share, lt.share, is_rank0, left_neg_one, out_prec
            ),
            precision=out_prec,
            device=x.device,
        )
    if sym_gate:
        in_band = Array.from_shares(
            _MetaShare(x.shape, np.int64), precision=0, device=x.device
        )
        prod = protocols.bit_mul(lut, in_band)
        return Array.from_shares(
            _MetaShare(x.shape, np.int64),
            precision=int(prod.precision),
            device=x.device,
        )

    below, inside = lt[0], lt[1]
    prod = lut * (inside - below)
    tail_bit = (1 - inside - below) if left_neg_one else (1 - inside)
    if tail_bit.precision != prod.precision:
        scale = jnp.int64(1 << (int(prod.precision) - int(tail_bit.precision)))
        if isinstance(tail_bit.share, _MetaShare):
            tail_bit = tail_bit.clone()
        else:
            tail_bit = Array.from_shares(
                tail_bit.share * scale,
                precision=prod.precision,
                device=x.device,
            )
        tail_bit.precision = prod.precision
    return prod + tail_bit


def _bior_wave(x, name, max_bits, size_cfg, left, right):
    """Wave Section 6.2: a bior(5,3) table window plus exact tails.

    One full-domain DPF selects among the `2^J` bins on `[-2^m, 2^m)` and the
    two tails `c + d x` (`left` below, `right` above), 2 rounds
    (`prix.fss.wave_full.wave_bior_full_lut`). 2 parties.
    """
    from prix.fss import wave_full

    comm.check_fss_parties()
    w = float(2**max_bits)
    luts = LookupTables(x.device)
    truncation = (
        int(max_bits)
        + int(cfg.encoder.precision_bits)
        - _lut_size_bits(size_cfg, "bior")
    )

    def shifted(tail):  # c + d x = (c - d w) + d (x + w)
        c, d = tail
        return (c - d * w, d)

    return wave_full.wave_bior_full_lut(
        x + w,
        luts.get_lut(f"{name}_bior_lut_only", x.device),
        truncation,
        shifted(left),
        shifted(right),
    )


@scoped("sigmoid")
def sigmoid(self):
    """Computes the sigmoid function."""
    method = cfg.functions.sigmoid_tanh.method
    custom = get_approximation("sigmoid", method)
    if custom is not None:
        return custom(self)

    if method == "spline":
        from prix.fss import spline

        fcfg = cfg.functions.sigmoid_tanh
        w = spline.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("sigmoid.spline", self, -w, w)
        return spline.spline_gate(self, "sigmoid", spline.params_from_cfg(fcfg))
    if method == "fusefss":
        from prix.fss import fusefss

        fcfg = cfg.functions.sigmoid_tanh
        w = fusefss.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("sigmoid.fusefss", self, -w, w)
        return fusefss.dmpf_gate(self, "sigmoid", fusefss.params_from_cfg(fcfg))
    if method in ("step_spline", "step_spline_2r"):
        from prix.step import spline as step_spline

        return step_spline.step_spline_gate(
            self,
            "sigmoid",
            cfg.functions.sigmoid_tanh,
            force_2r=(method == "step_spline_2r"),
        )
    if method in _LUT_METHODS:
        fcfg = cfg.functions.sigmoid_tanh
        st_truncation = (
            fcfg.sigmoid_lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(fcfg, method)
        )
        luts = LookupTables(self.device)
        if _fss_gated_wave_active(method):
            width = float(2**fcfg.sigmoid_lut_max_bits)
            return fss.fss_gated_lut(
                self,
                width,
                luts.get_lut(f"sigmoid_{method}_lut_only", self.device),
                st_truncation,
                kind=method,
                gate_mode="sym_sigmoid",
            )
        if method in _FIRST_ORDER_LUT_METHODS and not comm.fss_active(
            getattr(cfg.mpc, "protocol", "beaver") == "fss"
        ):
            width = float(2**fcfg.sigmoid_lut_max_bits)
            return _two_sided_gate(
                self,
                width,
                luts.get_lut(f"sigmoid_{method}_lut_only", self.device),
                st_truncation,
                _eval_bior_lut,
                left_tail="zero",
                right_tail="one",
                fn_name="sigmoid",
            )
        ltz, check, neg_part = _ltz_and_abs_lt(
            self,
            2**fcfg.sigmoid_lut_max_bits - 1,
            return_neg_part=True,
        )
        sgn = 1 - 2 * ltz
        abs_val = self - 2 * neg_part
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        lut = lut_fn(
            abs_val,
            luts.get_lut(f"sigmoid_{method}", self.device),
            st_truncation,
        )
        eval_val = ltz + sgn * lut
        limit = 1 - ltz
        return limit + check * (eval_val - limit)
    elif method == "bior-wave":
        return _bior_wave(
            self,
            "sigmoid",
            cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
            cfg.functions.sigmoid_tanh,
            (0.0, 0.0),
            (1.0, 0.0),
        )
    elif method in ("haar-lut-only", "bior-lut-only", "spline_lut-lut-only"):
        kind = method[: -len("-lut-only")]
        w = float(2**cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits)
        ringprobe.record_range(f"sigmoid.{method}", self, -w, w)
        luts = LookupTables(self.device)
        x = self + (2**cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits)
        truncation = (
            cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.sigmoid_tanh, kind)
        )
        lut_fn = (
            _eval_bior_lut
            if kind in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            x,
            luts.get_lut(f"sigmoid_{kind}_lut_only", self.device),
            truncation,
        )
    elif method == "reciprocal":
        pos_input, ltz = comparisons.abs_val(self, return_ltz=True)
        with cfg.temp_override(
            {
                "functions.exp.method": "limit",
                "functions.exp.iterations": 9,
                "functions.reciprocal.method": "NR",
                "functions.reciprocal.nr_iters": 3,
                "functions.reciprocal.all_pos": True,
                "functions.reciprocal.initial": 0.75,
            }
        ):
            denominator = pos_input.neg().exp().add(1)
            pos_output = denominator.reciprocal()

        return pos_output.where(1 - ltz, 1 - pos_output)
    elif method == "poly":
        return tanh(self.div(2)).div(2) + 0.5
    elif method == "fourier":
        period = getattr(cfg.functions.sigmoid_tanh, "sigmoid_fs_period", 16)
        width = period / 2.0
        ringprobe.record_range("sigmoid.fourier", self, -width, width)
        terms = getattr(cfg.functions.sigmoid_tanh, "sigmoid_fs_terms", 8)
        alpha, _, beta_sin = _cached_fourier_coeffs(
            "sigmoid", float(width), int(terms)
        )
        return _fourier_series(
            self, terms, period, alpha=alpha, beta_sin=beta_sin
        )
    else:
        raise ValueError(f"Unrecognized method {method} for sigmoid")


@scoped("tanh")
def tanh(self):
    """Computes the hyperbolic tangent function."""
    method = cfg.functions.sigmoid_tanh.method
    custom = get_approximation("tanh", method)
    if custom is not None:
        return custom(self)

    if method == "spline":
        from prix.fss import spline

        fcfg = cfg.functions.sigmoid_tanh
        w = spline.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("tanh.spline", self, -w, w)
        return spline.spline_gate(self, "tanh", spline.params_from_cfg(fcfg))
    if method == "fusefss":
        from prix.fss import fusefss

        fcfg = cfg.functions.sigmoid_tanh
        w = fusefss.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("tanh.fusefss", self, -w, w)
        return fusefss.dmpf_gate(self, "tanh", fusefss.params_from_cfg(fcfg))
    if method in ("step_spline", "step_spline_2r"):
        from prix.step import spline as step_spline

        return step_spline.step_spline_gate(
            self,
            "tanh",
            cfg.functions.sigmoid_tanh,
            force_2r=(method == "step_spline_2r"),
        )
    if method in _LUT_METHODS:
        fcfg = cfg.functions.sigmoid_tanh
        st_truncation = (
            fcfg.tanh_lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(fcfg, method)
        )
        luts = LookupTables(self.device)
        if _fss_gated_wave_active(method):
            width = float(2**fcfg.tanh_lut_max_bits)
            return fss.fss_gated_lut(
                self,
                width,
                luts.get_lut(f"tanh_{method}_lut_only", self.device),
                st_truncation,
                kind=method,
                gate_mode="sym_signed",
            )
        if method in _FIRST_ORDER_LUT_METHODS and not comm.fss_active(
            getattr(cfg.mpc, "protocol", "beaver") == "fss"
        ):
            width = float(2**fcfg.tanh_lut_max_bits)
            return _two_sided_gate(
                self,
                width,
                luts.get_lut(f"tanh_{method}_lut_only", self.device),
                st_truncation,
                _eval_bior_lut,
                left_tail="neg_one",
                right_tail="one",
                fn_name="tanh",
            )
        ltz, check, neg_part = _ltz_and_abs_lt(
            self,
            2**fcfg.tanh_lut_max_bits - 1,
            return_neg_part=True,
        )
        sgn = 1 - 2 * ltz
        abs_val = self - 2 * neg_part
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        lut = lut_fn(
            abs_val, luts.get_lut(f"tanh_{method}", self.device), st_truncation
        )
        return sgn * (1 - check + lut * check)
    elif method == "bior-wave":
        return _bior_wave(
            self,
            "tanh",
            cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
            cfg.functions.sigmoid_tanh,
            (-1.0, 0.0),
            (1.0, 0.0),
        )
    elif method in ("haar-lut-only", "bior-lut-only", "spline_lut-lut-only"):
        kind = method[: -len("-lut-only")]
        w = float(2**cfg.functions.sigmoid_tanh.tanh_lut_max_bits)
        ringprobe.record_range(f"tanh.{method}", self, -w, w)
        luts = LookupTables(self.device)
        x = self + (2**cfg.functions.sigmoid_tanh.tanh_lut_max_bits)
        truncation = (
            cfg.functions.sigmoid_tanh.tanh_lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.sigmoid_tanh, kind)
        )
        lut_fn = (
            _eval_bior_lut
            if kind in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            x, luts.get_lut(f"tanh_{kind}_lut_only", self.device), truncation
        )
    elif method == "reciprocal":
        return self.mul(2).sigmoid().mul(2).sub(1)
    elif method == "poly":
        ltz, do_poly, neg_part = _ltz_and_abs_lt(
            self, 2.95, return_neg_part=True
        )
        sgn = 1 - 2 * ltz
        abs_x = self - 2 * neg_part
        poly_x = (
            abs_x.polynomial([1.1950192, -0.49313435, 0.0737858, -0.00147019])
            - 0.01758266
        )
        return sgn * (do_poly * (poly_x - 1) + 1)
    elif method == "fourier":
        period = getattr(cfg.functions.sigmoid_tanh, "tanh_fs_period", 16)
        width = period / 2.0
        ringprobe.record_range("tanh.fourier", self, -width, width)
        terms = getattr(cfg.functions.sigmoid_tanh, "tanh_fs_terms", 8)
        _, _, beta_sin = _cached_fourier_coeffs(
            "tanh", float(width), int(terms)
        )
        return _fourier_series(self, terms, period, beta_sin=beta_sin)
    else:
        raise ValueError(f"Unrecognized method {method} for tanh")


@scoped("erf")
def erf(self):
    """Approximates the error function of the input tensor."""
    method = cfg.functions.erf.method
    custom = get_approximation("erf", method)
    if custom is not None:
        return custom(self)

    if method == "spline":
        from prix.fss import spline

        fcfg = cfg.functions.erf
        w = spline.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("erf.spline", self, -w, w)
        return spline.spline_gate(self, "erf", spline.params_from_cfg(fcfg))
    if method == "fusefss":
        from prix.fss import fusefss

        fcfg = cfg.functions.erf
        w = fusefss.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("erf.fusefss", self, -w, w)
        return fusefss.dmpf_gate(self, "erf", fusefss.params_from_cfg(fcfg))
    if method in ("step_spline", "step_spline_2r"):
        from prix.step import spline as step_spline

        return step_spline.step_spline_gate(
            self,
            "erf",
            cfg.functions.erf,
            force_2r=(method == "step_spline_2r"),
        )
    if method in _LUT_METHODS:
        fcfg = cfg.functions.erf
        erf_truncation = (
            fcfg.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(fcfg, method)
        )
        luts = LookupTables(self.device)
        if _fss_gated_wave_active(method):
            width = float(2**fcfg.lut_max_bits)
            return fss.fss_gated_lut(
                self,
                width,
                luts.get_lut(f"erf_{method}_lut_only", self.device),
                erf_truncation,
                kind=method,
                gate_mode="sym_signed",
            )
        if method in _FIRST_ORDER_LUT_METHODS and not comm.fss_active(
            getattr(cfg.mpc, "protocol", "beaver") == "fss"
        ):
            width = float(2**fcfg.lut_max_bits)
            return _two_sided_gate(
                self,
                width,
                luts.get_lut(f"erf_{method}_lut_only", self.device),
                erf_truncation,
                _eval_bior_lut,
                left_tail="neg_one",
                right_tail="one",
                fn_name="erf",
            )
        ltz, check, neg_part = _ltz_and_abs_lt(
            self, 2**fcfg.lut_max_bits - 1, return_neg_part=True
        )
        sgn = 1 - 2 * ltz
        abs_val = self - 2 * neg_part
        lut_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        lut = lut_fn(
            abs_val, luts.get_lut(f"erf_{method}", self.device), erf_truncation
        )
        return sgn * (1 - check + lut * check)
    elif method == "bior-wave":
        return _bior_wave(
            self,
            "erf",
            cfg.functions.erf.lut_max_bits,
            cfg.functions.erf,
            (-1.0, 0.0),
            (1.0, 0.0),
        )
    elif method in ("haar-lut-only", "bior-lut-only", "spline_lut-lut-only"):
        kind = method[: -len("-lut-only")]
        w = float(2**cfg.functions.erf.lut_max_bits)
        ringprobe.record_range(f"erf.{method}", self, -w, w)
        luts = LookupTables(self.device)
        x = self + (2**cfg.functions.erf.lut_max_bits)
        truncation = (
            cfg.functions.erf.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.erf, kind)
        )
        lut_fn = (
            _eval_bior_lut
            if kind in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            x, luts.get_lut(f"erf_{kind}_lut_only", self.device), truncation
        )
    elif method == "Taylor":
        iters = int(cfg.functions.erf.iterations)
        scale_c = 2.0 / math.sqrt(math.pi)
        if iters <= 0:
            return self.mul(scale_c)
        # Share odd powers [x, x^3, ..., x^(2*iters+1)] via O(log iters)
        # doubling, then one linear combination + single truncation.
        x = self
        base_f = int(cfg.encoder.precision_bits)
        if x.precision > base_f:
            x = x.trunc_pr(62, x.precision - base_f)
            x.precision = base_f
        n_terms = iters + 1
        coeffs = np.asarray(
            [
                scale_c * ((-1) ** n) / (math.factorial(n) * (2 * n + 1))
                for n in range(n_terms)
            ],
            dtype=np.float64,
        )
        x2 = x.square()
        if n_terms == 2:
            odd = prix.stack([x, x * x2])
        else:
            p34 = prix.stack([x, x2]) * x2
            odd = prix.stack([x, p34[0]])
            p_even = p34[1]  # x^4
            while odd.size(0) < n_terms:
                rem = n_terms - odd.size(0)
                if rem <= odd.size(0):
                    take = odd[:rem]
                    odd = prix.cat([odd, take * p_even])
                else:
                    batched = prix.cat([odd, p_even.unsqueeze(0)]) * p_even
                    odd = prix.cat([odd, batched[:-1]])
                    p_even = batched[-1]
        bcast_shape = (n_terms,) + (1,) * (odd.dim() - 1)
        if prix.is_grad_enabled() and self.requires_grad:
            return (odd * coeffs.reshape(bcast_shape)).sum(dim=0)
        coeffs_enc = prix.encoder.encode(
            coeffs.reshape(bcast_shape),
            precision=odd.precision,
            device=odd.device,
        )
        res = x.clone()
        from prix.diagnostics.cost_model import _MetaShare

        if isinstance(odd.share, _MetaShare):
            res.share = _MetaShare(x.size(), np.int64)
        else:
            res.share = jnp.sum(odd.share * coeffs_enc, axis=0)
        res.precision = odd.precision
        if res.precision > 0:
            res = res.trunc_pr(62, res.precision)
        return res
    elif method == "poly":
        ltz, do_poly, neg_part = _ltz_and_abs_lt(
            self, 2.5, return_neg_part=True
        )
        sgn = 1 - 2 * ltz
        abs_x = self - 2 * neg_part
        poly_x = (
            abs_x.polynomial([1.30561301, -0.45803194, -0.01699669, 0.02278162])
            - 0.01501806
        )
        return sgn * (do_poly * (poly_x - 1) + 1)
    elif method == "fourier":
        period = getattr(cfg.functions.erf, "fs_period", 16)
        width = period / 2.0
        ringprobe.record_range("erf.fourier", self, -width, width)
        terms = getattr(cfg.functions.erf, "fs_terms", 5)
        _, _, beta_sin = _cached_fourier_coeffs("erf", float(width), int(terms))
        return _fourier_series(self, terms, period, beta_sin=beta_sin)
    else:
        raise ValueError(f"Unrecognized method {method} for erf")


@scoped("gelu")
def gelu(self):
    """Approximates the GELU function of the input tensor."""
    method = cfg.functions.gelu.method
    custom = get_approximation("gelu", method)
    if custom is not None:
        return custom(self)

    if method == "spline":
        from prix.fss import spline

        fcfg = cfg.functions.gelu
        w = spline.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("gelu.spline", self, -w, w)
        return spline.spline_gate(self, "gelu", spline.params_from_cfg(fcfg))
    if method == "fusefss":
        from prix.fss import fusefss

        fcfg = cfg.functions.gelu
        w = fusefss.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("gelu.fusefss", self, -w, w)
        return fusefss.dmpf_gate(self, "gelu", fusefss.params_from_cfg(fcfg))
    if method in ("step_spline", "step_spline_2r"):
        from prix.step import spline as step_spline

        return step_spline.step_spline_gate(
            self,
            "gelu",
            cfg.functions.gelu,
            force_2r=(method == "step_spline_2r"),
        )
    if method in _LUT_METHODS:
        luts = LookupTables(self.device)
        fcfg = cfg.functions.gelu
        width = float(2**fcfg.lut_max_bits)
        truncation = (
            fcfg.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(fcfg, method)
        )
        eval_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        if comm.fss_active(
            cfg.encoder.lut_indexing == "wave"
            and getattr(cfg.mpc, "protocol", "beaver") == "fss"
        ):
            return fss.fss_gated_lut(
                self,
                width,
                luts.get_lut(f"gelu_{method}_sym", self.device),
                truncation,
                kind=method,
            )
        elif cfg.encoder.lut_indexing == "exact":
            if comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss"):
                _, check, neg_part = _ltz_and_abs_lt(
                    self, width, return_neg_part=True
                )
                lut = eval_fn(
                    self + width,
                    luts.get_lut(f"gelu_{method}_sym", self.device),
                    truncation,
                )
                return (self - neg_part) - lut * check
            return _two_sided_gate(
                self,
                width,
                luts.get_lut(f"gelu_{method}_lut_only", self.device),
                truncation,
                eval_fn,
                fn_name="gelu",
            )
        elif (
            cfg.encoder.lut_indexing == "prob"
            and method in _FIRST_ORDER_LUT_METHODS
            and not comm.fss_active(
                getattr(cfg.mpc, "protocol", "beaver") == "fss"
            )
        ):
            return _two_sided_gate(
                self,
                width,
                luts.get_lut(f"gelu_{method}_lut_only", self.device),
                truncation,
                eval_fn,
                fn_name="gelu",
            )
        _, check, neg_part = _ltz_and_abs_lt(
            self, 2**cfg.functions.gelu.lut_max_bits, return_neg_part=True
        )
        abs_val = self - 2 * neg_part
        relu_val = self - neg_part
        lut = eval_fn(
            abs_val, luts.get_lut(f"gelu_{method}", self.device), truncation
        )
        return relu_val - lut * check
    elif method == "bior-wave":
        return _bior_wave(
            self,
            "gelu",
            cfg.functions.gelu.lut_max_bits,
            cfg.functions.gelu,
            (0.0, 0.0),
            (0.0, 1.0),
        )
    elif method in ("haar-lut-only", "bior-lut-only", "spline_lut-lut-only"):
        kind = method[: -len("-lut-only")]
        w = float(2**cfg.functions.gelu.lut_max_bits)
        ringprobe.record_range(f"gelu.{method}", self, -w, w)
        luts = LookupTables(self.device)
        x = self + (2**cfg.functions.gelu.lut_max_bits)
        truncation = (
            cfg.functions.gelu.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.gelu, kind)
        )
        lut_fn = (
            _eval_bior_lut
            if kind in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            x, luts.get_lut(f"gelu_{kind}_lut_only", self.device), truncation
        )
    elif method == "erf":
        return self * (1 + (self / math.sqrt(2)).erf()) / 2
    elif method == "puma":
        return _puma_gelu(self)
    elif method == "poly":
        _, do_poly, neg_part = _ltz_and_abs_lt(self, 3, return_neg_part=True)
        abs_x = self - 2 * neg_part
        relu_x = self - neg_part
        poly_x = (
            abs_x.polynomial([-0.55386347, 0.5658561, -0.19719836, 0.02328962])
            + 0.00410626
        )
        return relu_x + do_poly * poly_x
    elif method == "fourier":
        period = getattr(cfg.functions.gelu, "fs_period", 8)
        width = period / 2.0
        terms = getattr(cfg.functions.gelu, "fs_terms", 8)
        _, do_fs, neg_part = _ltz_and_abs_lt(self, width, return_neg_part=True)
        abs_x = self - 2 * neg_part
        relu_x = self - neg_part
        _, _, beta_sin = _cached_fourier_coeffs(
            "gelu", float(width), int(terms)
        )
        return relu_x + do_fs * _fourier_series(
            abs_x, terms, period, beta_sin=beta_sin
        )
    else:
        raise ValueError(f"Unrecognized method {method} for gelu")


def gated_act_and_trunc_up(gate, up, act_name: str):
    """Evaluate `act(gate)` and truncate deferred `up` in lockstep."""
    from prix.array import Array
    from prix.communicator.lockstep import run_concurrently
    from prix.diagnostics.breakdown import cost_scope
    from prix.step import lut2r

    fn_name = "gelu" if act_name == "gelu_tanh" else act_name
    if (
        fn_name not in ("gelu", "silu")
        or not isinstance(gate, Array)
        or not isinstance(up, Array)
        or (prix.is_grad_enabled() and (gate.requires_grad or up.requires_grad))
        or _has_named_sharding(gate)
        or _has_named_sharding(up)
        or getattr(cfg.mpc, "active_security", False)
        or get_approximation(fn_name, getattr(cfg.functions, fn_name).method)
        is not None
    ):
        return getattr(gate, fn_name)(), up

    f = int(cfg.encoder.precision_bits)
    up_prec = int(up.precision)
    fcfg = getattr(cfg.functions, fn_name)
    method = fcfg.method
    if method in ("step_spline", "step_spline_2r"):
        from prix.step import spline as step_spline

        if f <= 0 or up_prec <= f or comm.get().get_world_size() < 2:
            return getattr(gate, fn_name)(), up
        if method == "step_spline_2r" and int(gate.precision) == f:
            with cost_scope(fn_name):
                return run_concurrently(
                    step_spline.step_spline_2r_gate_gen(
                        gate, fn_name, exact=True
                    ),
                    protocols._trunc_shift_gen(
                        up, up_prec - f, out_precision=f
                    ),
                )
        if (
            method == "step_spline"
            and cfg.encoder.truncation == "prob"
            and (
                int(gate.precision) == f
                or step_spline.step_spline_accepts_precision(
                    fn_name,
                    int(gate.precision),
                    f,
                    fcfg,
                    requires_grad=bool(gate.requires_grad),
                )
            )
        ):
            with cost_scope(fn_name):
                return run_concurrently(
                    step_spline.step_spline_2r_gate_gen(gate, fn_name),
                    protocols._trunc_shift_gen(
                        up, up_prec - f, out_precision=f
                    ),
                )
        if (
            method == "step_spline"
            and cfg.encoder.truncation != "prob"
            and int(gate.precision) == f
        ):
            with cost_scope(fn_name):
                return run_concurrently(
                    step_spline.step_spline_f2_gate_gen(gate, fn_name),
                    protocols._trunc_shift_gen(
                        up, up_prec - f, out_precision=f
                    ),
                )
        return getattr(gate, fn_name)(), up
    if (
        f <= 0
        or up_prec <= f
        or method not in _FIRST_ORDER_LUT_METHODS
        or comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss")
    ):
        return getattr(gate, fn_name)(), up

    w = float(2 ** int(fcfg.lut_max_bits))
    size_bits = _lut_size_bits(fcfg, method)
    lut_size = 1 << (size_bits + 1)
    truncation = int(fcfg.lut_max_bits) + f - size_bits
    if not lut2r.step_y0_gate_active(
        gate, fn_name, lut_size, truncation, width=w
    ):
        return getattr(gate, fn_name)(), up

    ringprobe.record_range(f"{fn_name}.{method}", gate, -w, w)
    act_s_cap = max(0, 41 - 2 * f)

    def _act_gen():
        return (
            yield from lut2r.step_y0_gate_gen(
                gate,
                fn_name,
                w,
                lut_size,
                truncation,
                left_tail="zero",
                right_tail="x",
                one_sided=False,
                s_out_cap=act_s_cap,
            )
        )

    with cost_scope(fn_name):
        return run_concurrently(
            _act_gen(),
            protocols._trunc_shift_gen(up, up_prec - f, out_precision=f),
        )


@scoped("silu")
def silu(self):
    """Approximates the SiLU (Swish) function of the input tensor."""
    method = cfg.functions.silu.method
    custom = get_approximation("silu", method)
    if custom is not None:
        return custom(self)

    if method == "spline":
        from prix.fss import spline

        fcfg = cfg.functions.silu
        w = spline.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("silu.spline", self, -w, w)
        return spline.spline_gate(self, "silu", spline.params_from_cfg(fcfg))
    if method == "fusefss":
        from prix.fss import fusefss

        fcfg = cfg.functions.silu
        w = fusefss.valid_upper_bound(fcfg, int(self.precision))
        ringprobe.record_range("silu.fusefss", self, -w, w)
        return fusefss.dmpf_gate(self, "silu", fusefss.params_from_cfg(fcfg))
    if method in ("step_spline", "step_spline_2r"):
        from prix.step import spline as step_spline

        return step_spline.step_spline_gate(
            self,
            "silu",
            cfg.functions.silu,
            force_2r=(method == "step_spline_2r"),
        )
    if method in _LUT_METHODS:
        luts = LookupTables(self.device)
        fcfg = cfg.functions.silu
        width = float(2**fcfg.lut_max_bits)
        truncation = (
            fcfg.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(fcfg, method)
        )
        eval_fn = (
            _eval_bior_lut
            if method in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        if comm.fss_active(
            cfg.encoder.lut_indexing == "wave"
            and getattr(cfg.mpc, "protocol", "beaver") == "fss"
        ):
            return fss.fss_gated_lut(
                self,
                width,
                luts.get_lut(f"silu_{method}_sym", self.device),
                truncation,
                kind=method,
            )
        elif cfg.encoder.lut_indexing == "exact":
            if comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss"):
                _, check, neg_part = _ltz_and_abs_lt(
                    self, width, return_neg_part=True
                )
                lut = eval_fn(
                    self + width,
                    luts.get_lut(f"silu_{method}_sym", self.device),
                    truncation,
                )
                return (self - neg_part) - lut * check
            return _two_sided_gate(
                self,
                width,
                luts.get_lut(f"silu_{method}_lut_only", self.device),
                truncation,
                eval_fn,
                fn_name="silu",
            )
        elif (
            cfg.encoder.lut_indexing == "prob"
            and method in _FIRST_ORDER_LUT_METHODS
            and not comm.fss_active(
                getattr(cfg.mpc, "protocol", "beaver") == "fss"
            )
        ):
            return _two_sided_gate(
                self,
                width,
                luts.get_lut(f"silu_{method}_lut_only", self.device),
                truncation,
                eval_fn,
                fn_name="silu",
            )
        _, check, neg_part = _ltz_and_abs_lt(
            self, 2**cfg.functions.silu.lut_max_bits - 1, return_neg_part=True
        )
        abs_val = self - 2 * neg_part
        relu_val = self - neg_part
        lut = eval_fn(
            abs_val, luts.get_lut(f"silu_{method}", self.device), truncation
        )
        return relu_val - lut * check
    elif method == "bior-wave":
        return _bior_wave(
            self,
            "silu",
            cfg.functions.silu.lut_max_bits,
            cfg.functions.silu,
            (0.0, 0.0),
            (0.0, 1.0),
        )
    elif method in ("haar-lut-only", "bior-lut-only", "spline_lut-lut-only"):
        kind = method[: -len("-lut-only")]
        w = float(2**cfg.functions.silu.lut_max_bits)
        ringprobe.record_range(f"silu.{method}", self, -w, w)
        luts = LookupTables(self.device)
        x = self + (2**cfg.functions.silu.lut_max_bits)
        truncation = (
            cfg.functions.silu.lut_max_bits
            + cfg.encoder.precision_bits
            - _lut_size_bits(cfg.functions.silu, kind)
        )
        lut_fn = (
            _eval_bior_lut
            if kind in _FIRST_ORDER_LUT_METHODS
            else _eval_haar_lut
        )
        return lut_fn(
            x, luts.get_lut(f"silu_{kind}_lut_only", self.device), truncation
        )
    elif method == "sigmoid":
        return self * self.sigmoid()
    elif method == "puma":
        return self * _puma_sigmoid(self)
    elif method == "poly":
        _, do_poly, neg_part = _ltz_and_abs_lt(self, 6, return_neg_part=True)
        abs_x = self - 2 * neg_part
        relu_x = self - neg_part
        poly_x = (
            abs_x.polynomial([-0.47465521, 0.27018027, -0.05269808, 0.00348313])
            - 0.00951912
        )
        return relu_x + do_poly * poly_x
    elif method == "fourier":
        period = getattr(cfg.functions.silu, "fs_period", 16)
        width = period / 2.0
        terms = getattr(cfg.functions.silu, "fs_terms", 12)
        _, do_fs, neg_part = _ltz_and_abs_lt(self, width, return_neg_part=True)
        abs_x = self - 2 * neg_part
        relu_x = self - neg_part
        _, _, beta_sin = _cached_fourier_coeffs(
            "silu", float(width), int(terms)
        )
        return relu_x + do_fs * _fourier_series(
            abs_x, terms, period, beta_sin=beta_sin
        )
    else:
        raise ValueError(f"Unrecognized method {method} for silu")


def relu(self):
    """Computes a Rectified Linear function on the input tensor."""
    return comparisons.relu(self)


def hardtanh(self, min_value=-1, max_value=1):
    """Applies the HardTanh function element-wise."""
    intermediate = prix.stack([self - min_value, self - max_value]).relu()
    intermediate = intermediate[0].sub(intermediate[1])
    return intermediate.add(min_value)


@scoped("softmax")
def softmax(self, dim=-1, mask=None, **kwargs):
    """Computes the softmax of a tensor's elements along a given dimension."""
    if mask is not None:
        mask = jnp.broadcast_to(jnp.asarray(mask, dtype=bool), self.shape)
    if self.dim() == 0:
        assert dim in (0, -1), "Improper dim argument"
        return self.new(jnp.ones_like(self.share, dtype=jnp.float32))

    if self.size(dim) == 1:
        return self.new(jnp.ones_like(self.share, dtype=jnp.float32))

    method = cfg.functions.softmax.method
    custom = get_approximation("softmax", method)
    if custom is not None:
        return custom(self, dim=dim, mask=mask, **kwargs)
    if mask is not None and method != "ode":
        from prix.nn.attention import causal_mask_value

        self = self + jnp.where(mask, 0.0, causal_mask_value()).astype(
            jnp.float32
        )
    if method == "composite":

        def _inv_den(s, upper):
            return _on_sum_of_exps(s, "reciprocal", upper)

        maximum_value = self.max(
            dim,
            keepdim=True,
            return_argmax=False,
            _cmp_nbits=(
                comparisons.max_cmp_bits(self)
                if comparisons.step_active()
                else None
            ),
        )
        logits = self - maximum_value
        if mask is not None and not bool(jnp.all(mask)):
            idx_keep = jnp.flatnonzero(mask)
            if idx_keep.size == 0:
                return self.from_shares(
                    jnp.zeros_like(self.share),
                    precision=cfg.encoder.precision_bits,
                    device=self.device,
                )
            logits_keep = logits.flatten()[idx_keep]
            with cfg.temp_override({"functions.exp.all_neg": True}):
                num_keep = logits_keep.exp()
            from prix.diagnostics.cost_model import _MetaShare

            if isinstance(self.share, _MetaShare):
                num_share = _MetaShare(self.shape, np.int64)
            else:
                num_share = (
                    jnp.zeros_like(self.share)
                    .reshape(-1)
                    .at[idx_keep]
                    .set(num_keep.share)
                    .reshape(self.shape)
                )
            numerator = self.from_shares(
                num_share, precision=num_keep.precision, device=self.device
            )
            row_sum = numerator.sum(dim, keepdim=True)
            row_any = jnp.any(mask, axis=dim, keepdims=True)
            if not bool(jnp.all(row_any)):
                row_sum = row_sum + jnp.where(row_any, 0.0, 1.0).astype(
                    jnp.float32
                )
            inv_denominator = _inv_den(row_sum, int(self.size(dim)))
            inv_den_keep = inv_denominator.expand(*self.shape).flatten()[
                idx_keep
            ]
            out_keep = num_keep._mul_unit_bounded(inv_den_keep)
            if isinstance(self.share, _MetaShare):
                out_share = _MetaShare(self.shape, np.int64)
            else:
                out_share = (
                    jnp.zeros_like(self.share)
                    .reshape(-1)
                    .at[idx_keep]
                    .set(out_keep.share)
                    .reshape(self.shape)
                )
            return self.from_shares(
                out_share, precision=out_keep.precision, device=self.device
            )
        with cfg.temp_override({"functions.exp.all_neg": True}):
            numerator = logits.exp()
        inv_denominator = _inv_den(
            numerator.sum(dim, keepdim=True), int(self.size(dim))
        )
        return numerator._mul_unit_bounded(inv_denominator)
    elif method == "ode":
        iter_num = int(getattr(cfg.functions.softmax, "ode_iter_num", 16))
        clip = bool(getattr(cfg.functions.softmax, "ode_clip", True))
        upper = float(getattr(cfg.functions.softmax, "ode_ub", 12))
        lower = float(getattr(cfg.functions.softmax, "ode_lb", -4))

        logits = self
        if clip:
            diff = prix.stack([logits - upper, lower - logits]).relu()
            logits = logits + diff[1] - diff[0]

        x = logits.div(iter_num)
        if mask is None:
            g0 = jnp.full(self.shape, 1.0 / self.size(dim), dtype=jnp.float32)
        else:
            m = mask.astype(jnp.float32)
            g0 = m / jnp.maximum(jnp.sum(m, axis=dim, keepdims=True), 1.0)
        g = self.new(g0, device=self.device)
        from prix.diagnostics.cost_model import _MetaShare

        use_fast_dot = (
            not (prix.is_grad_enabled() and self.requires_grad)
            and not getattr(cfg.mpc, "active_security", False)
            and int(cfg.encoder.precision_bits) > 0
            and x.precision <= int(cfg.encoder.precision_bits)
            and g.precision + x.precision <= 52
            and int(self.size(dim)) <= (1 << 16)
        )
        dim_pos = dim % self.dim()
        red_shape = tuple(
            1 if i == dim_pos else s for i, s in enumerate(self.shape)
        )
        for _ in range(iter_num):
            if use_fast_dot:
                # Sum untruncated g * x along dim first, truncating only the
                # reduced tensor (dim_len x fewer truncations per iteration).
                gx = protocols._beaver_protocol("mul", g, x)
                dot_sh = (
                    _MetaShare(red_shape, np.int64)
                    if isinstance(gx.share, _MetaShare)
                    else gx.share.sum(axis=dim, keepdims=True)
                )
                dot = self.from_shares(
                    dot_sh,
                    precision=g.precision + x.precision,
                    device=self.device,
                )
                dot = dot.trunc_pr(62, g.precision)
                dot.precision = x.precision
                g = g + (x - dot) * g
            else:
                g = g + (x - g.mul(x).sum(dim=dim, keepdim=True)) * g
        return g
    else:
        raise ValueError(f"Unrecognized method {method} for softmax")


@scoped("softmax_matmul")
def softmax_matmul(scores, v, mask=None):
    """Compute `softmax(scores, dim=-1, mask=mask) @ v` associatively.

    Evaluates `(E @ V) * (1 / sum(E))` so the matmul with `sum(E)` overlaps in
    lockstep with `reciprocal(sum(E))`, and the final scaling operates on
    `(B, H, T_q, d_v)` rather than `(B, H, T_q, T_k)`.
    """
    from prix.array import Array
    from prix.array import _defer_gemm_shift
    from prix.array import _to_base_precision
    from prix.communicator.lockstep import concurrent_gen
    from prix.communicator.lockstep import run_concurrently
    from prix.diagnostics.cost_model import _MetaShare
    from prix.protocol_registry import get_comparison

    scores = _to_base_precision(scores)
    method = cfg.functions.softmax.method
    f = int(cfg.encoder.precision_bits)
    if (
        method != "composite"
        or get_approximation("softmax", "composite") is not None
        or get_approximation("reciprocal", cfg.functions.reciprocal.method)
        is not None
        or (
            prix.is_grad_enabled() and (scores.requires_grad or v.requires_grad)
        )
        or getattr(cfg.mpc, "active_security", False)
        or _has_named_sharding(scores)
        or _has_named_sharding(v)
        or comm.get().get_world_size() < 2
        or scores.dim() < 2
        or v.dim() < 2
        or int(scores.size(-1)) <= 1
        or int(scores.nelement()) == 0
        or int(v.nelement()) == 0
        or f <= 0
    ):
        return scores.softmax(dim=-1, mask=mask).matmul(v)

    t_k = int(scores.size(-1))
    if mask is not None:
        mask = jnp.broadcast_to(jnp.asarray(mask, dtype=bool), scores.shape)
        from prix.nn.attention import causal_mask_value

        scores = scores + jnp.where(mask, 0.0, causal_mask_value()).astype(
            jnp.float32
        )

    maximum_value = scores.max(
        -1,
        keepdim=True,
        return_argmax=False,
        _cmp_nbits=(
            comparisons.max_cmp_bits(scores)
            if comparisons.step_active()
            else None
        ),
    )
    logits = scores - maximum_value

    if mask is not None and not bool(jnp.all(mask)):
        idx_keep = jnp.flatnonzero(mask)
        if idx_keep.size == 0:
            out_batch = np.broadcast_shapes(scores.shape[:-2], v.shape[:-2])
            out_shape = tuple(out_batch) + (
                int(scores.shape[-2]),
                int(v.shape[-1]),
            )
            sh = (
                _MetaShare(out_shape, np.int64)
                if isinstance(scores.share, _MetaShare)
                else jnp.zeros(out_shape, dtype=scores.share.dtype)
            )
            return Array.from_shares(sh, precision=f, device=scores.device)
        logits_keep = logits.flatten()[idx_keep]
        with cfg.temp_override({"functions.exp.all_neg": True}):
            num_keep = logits_keep.exp()
        if isinstance(scores.share, _MetaShare):
            num_share = _MetaShare(scores.shape, np.int64)
        else:
            num_share = (
                jnp.zeros_like(scores.share)
                .reshape(-1)
                .at[idx_keep]
                .set(num_keep.share)
                .reshape(scores.shape)
            )
        numerator = scores.from_shares(
            num_share, precision=num_keep.precision, device=scores.device
        )
        row_sum = numerator.sum(-1, keepdim=True)
        row_any = jnp.any(mask, axis=-1, keepdims=True)
        if not bool(jnp.all(row_any)):
            row_sum = row_sum + jnp.where(row_any, 0.0, 1.0).astype(jnp.float32)
    else:
        idx_keep = None
        num_keep = None
        with cfg.temp_override({"functions.exp.all_neg": True}):
            numerator = logits.exp()
        row_sum = numerator.sum(-1, keepdim=True)

    p_e = int(numerator.precision)
    p_v = int(v.precision)
    if (
        p_e <= 0
        or p_v <= 0
        or p_e + p_v + int(math.ceil(math.log2(max(2, t_k)))) + 8 > 61
        or p_e > f + 12
        or p_v > f + 8
        or _defer_gemm_shift("matmul", p_e + p_v)
    ):
        row_sum = _to_base_precision(row_sum)
        inv_d = _on_sum_of_exps(row_sum, "reciprocal", t_k)
        if idx_keep is not None:
            inv_den_keep = inv_d.expand(*scores.shape).flatten()[idx_keep]
            out_keep = num_keep._mul_unit_bounded(inv_den_keep)
            if isinstance(scores.share, _MetaShare):
                out_share = _MetaShare(scores.shape, np.int64)
            else:
                out_share = (
                    jnp.zeros_like(scores.share)
                    .reshape(-1)
                    .at[idx_keep]
                    .set(out_keep.share)
                    .reshape(scores.shape)
                )
            probs = scores.from_shares(
                out_share, precision=out_keep.precision, device=scores.device
            )
        else:
            probs = numerator._mul_unit_bounded(inv_d)
        return probs.matmul(v)

    rmethod = cfg.functions.reciprocal.method
    exact_step = (
        cfg.encoder.lut_indexing == "exact" and _step_exact_index_active()
    )
    prob_step = (
        cfg.encoder.lut_indexing == "prob" and cfg.encoder.truncation == "prob"
    )
    backend = comparisons.active_backend()

    if (
        rmethod == "step_spline_2r"
        and get_approximation("reciprocal", rmethod) is None
        and comm.get().get_world_size() >= 2
    ):
        from prix.step import spline as step_spline

        nb = max(2, int(math.ceil(math.log2(t_k + 1))))
        out_p = min(36, max(f, 52 - f))
        if cfg.encoder.truncation == "step_tele_2":
            out_p = min(out_p, 24)
        ev, inv_d = run_concurrently(
            protocols._beaver_matmul_trunc_gen(numerator, v, f),
            step_spline.step_spline_power_2r_gen(
                row_sum,
                "reciprocal_ge1",
                bound=float(1 << nb),
                out_prec=out_p,
            ),
        )
        return ev * inv_d

    if (
        rmethod in ("bior_scaled", "spline_lut_scaled")
        and (exact_step or prob_step)
        and backend in ("step_sum", "step_2r", "step_3r")
        and get_comparison(backend) is None
    ):
        from prix.approximations import elementary
        from prix.step import comparisons as step_comparisons

        kind = rmethod[: -len("_scaled")]
        nb = max(2, int(math.ceil(math.log2(t_k + 1))))
        scales_desc = sorted(
            set(list(range(0, max(0, nb - 2) + 1, 2)) + [nb - 2]),
            reverse=True,
        )
        scales = sorted(scales_desc)
        override = {
            "functions.reciprocal.all_pos": True,
            "functions.reciprocal.lut_max_bits": nb,
            "functions.reciprocal.range_scales": scales_desc,
            "functions.reciprocal.saturate": False,
        }
        with cfg.temp_override(override):
            rcfg = cfg.functions.reciprocal
            size_bits = _lut_size_bits(rcfg, kind)
            truncation = max(0, int(rcfg.lut_max_bits) + f - size_bits)
            luts = LookupTables(row_sum.device)
            from prix.step import lut2r

            s_cap = max(0, min(22, 54 - 2 * f))
            if cfg.encoder.truncation == "step_tele_2":
                s_cap = min(s_cap, max(0, 24 - f))
            rs_extra_p = max(0, int(row_sum.precision) - f)
            if (
                str(getattr(cfg.encoder, "truncation", "")).startswith(
                    "step_ars"
                )
                and rs_extra_p > 0
            ):
                s_cap = min(s_cap, rs_extra_p + 10)
            cmp_max = int(getattr(cfg.mpc, "cmp_bits", 48))
            defer_lut = bool(getattr(cfg.encoder, "lut_defer_shift", False))

            def _direct_bior2r_hp_ok(rs, tbl_obj, sc_tuple):
                extra_p = max(0, int(rs.precision) - f)
                if extra_p == 0:
                    return True
                return (
                    defer_lut
                    and extra_p <= s_cap - 6
                    and nb + int(rs.precision) + 2 <= cmp_max
                    and lut2r.step_bior2r_active(
                        rs, tbl_obj, truncation, scales=sc_tuple
                    )
                )

            if len(scales) == 1:
                e = scales[0]

                def _inv_d_single_gen():
                    rs = row_sum
                    tbl = luts.get_lut(f"reciprocal_{kind}_ge1_s{e}", rs.device)
                    if _direct_bior2r_hp_ok(rs, tbl, (e,)) and (
                        lut2r.step_bior2r_active(
                            rs, tbl, truncation, scales=(e,)
                        )
                    ):
                        return (
                            yield from lut2r.step_bior2r_gen(
                                rs,
                                tbl,
                                truncation,
                                scales=(e,),
                                s_out_cap=s_cap,
                            )
                        )
                    if rs.precision > f:
                        rs = yield from protocols._to_base_precision_gen(rs)
                    if lut2r.step_bior2r_active(
                        rs, tbl, truncation, scales=(e,)
                    ):
                        return (
                            yield from lut2r.step_bior2r_gen(
                                rs,
                                tbl,
                                truncation,
                                scales=(e,),
                                s_out_cap=s_cap,
                            )
                        )
                    x_s = _shl(rs, e)
                    state = yield from (
                        _bior_lut_gen(x_s, tbl, truncation)
                        if exact_step
                        else _bior_lut_prob_gen(x_s, tbl, truncation)
                    )
                    return (
                        yield from _bior_lut_finish_state_gen(state, truncation)
                    )

                ev, inv_d = run_concurrently(
                    protocols._beaver_matmul_trunc_gen(numerator, v, f),
                    _inv_d_single_gen(),
                )
            else:
                tables = luts.get_stacked_luts(
                    [f"reciprocal_{kind}_ge1_s{e}" for e in scales],
                    device=row_sum.device,
                )
                cmp_thresholds = [
                    float(2 ** (nb - scales[k + 1]))
                    for k in range(len(scales) - 1)
                ]
                x_hi = float(2 ** (nb - scales[0]))

                def _inv_d_multi_gen():
                    rs = row_sum
                    sc_t = tuple(scales)
                    size_s = 1 << size_bits
                    jd_m = tuple(truncation - e for e in sc_t)
                    y0_nb = min(
                        cmp_max,
                        max(lut2r._y0_cmp_nbits(x_hi, f, True), nb + f + 2),
                    )
                    y0_cap = min(12, max(0, 54 - 2 * f))
                    if lut2r.step_y0_multi_gate_active(
                        rs,
                        "reciprocal",
                        size_s,
                        jd_m,
                        y0_nb,
                        k_cmp=len(cmp_thresholds),
                    ):
                        return (
                            yield from lut2r.step_y0_multi_gate_gen(
                                rs,
                                "reciprocal",
                                nb,
                                sc_t,
                                size_s,
                                cmp_thresholds,
                                y0_nb,
                                x_hi_out=1.0 / x_hi,
                                x_lo_out=1.0,
                                saturate=False,
                                out_scale=1.0,
                                at_least_one=True,
                                s_out_cap=y0_cap,
                            )
                        )
                    if _direct_bior2r_hp_ok(rs, tables, sc_t) and (
                        lut2r.step_bior2r_active(
                            rs, tables, truncation, scales=sc_t
                        )
                    ):
                        ys, lt = yield from lut2r.step_bior2r_gen(
                            rs,
                            tables,
                            truncation,
                            scales=sc_t,
                            cmp_thresholds=cmp_thresholds,
                            cmp_nbits=nb + int(rs.precision) + 2,
                            s_out_cap=s_cap,
                        )
                        return (
                            yield from elementary._range_ext_select_output_gen(
                                rs, ys, lt, 1.0 / x_hi, 1.0, False
                            )
                        )
                    if rs.precision > f:
                        rs = yield from protocols._to_base_precision_gen(rs)
                    if lut2r.step_bior2r_active(
                        rs, tables, truncation, scales=sc_t
                    ):
                        ys, lt = yield from lut2r.step_bior2r_gen(
                            rs,
                            tables,
                            truncation,
                            scales=sc_t,
                            cmp_thresholds=cmp_thresholds,
                            cmp_nbits=nb + int(rs.precision) + 2,
                            s_out_cap=s_cap,
                        )
                    else:
                        if exact_step:
                            lut_gen = _multi_window_bior_lut_gen(
                                rs, scales, tables, truncation
                            )
                        else:
                            xs = prix.stack([_shl(rs, e) for e in scales])
                            lut_gen = _bior_lut_prob_gen(xs, tables, truncation)
                        state, lt = yield from concurrent_gen(
                            lut_gen,
                            step_comparisons.step_lt_multi_gen(
                                rs,
                                cmp_thresholds,
                                nbits=None,
                                f2_monos=(backend == "step_3r"),
                                sum_mode=(backend == "step_sum"),
                            ),
                        )
                        ys = yield from (
                            _multi_window_bior_finish_gen(
                                state, rs, scales, truncation
                            )
                            if exact_step
                            else _bior_lut_finish_state_gen(state, truncation)
                        )
                    return (
                        yield from elementary._range_ext_select_output_gen(
                            rs, ys, lt, 1.0 / x_hi, 1.0, False
                        )
                    )

                ev, inv_d = run_concurrently(
                    protocols._beaver_matmul_trunc_gen(numerator, v, f),
                    _inv_d_multi_gen(),
                )
        return ev._mul_unit_bounded(inv_d)

    if rmethod in _FIRST_ORDER_LUT_METHODS and (exact_step or prob_step):
        rcfg = cfg.functions.reciprocal
        override = {"functions.reciprocal.all_pos": True}
        need_bits = int(math.ceil(math.log2(t_k + 1)))
        extra = need_bits - int(rcfg.lut_max_bits)
        if extra > 0:
            override["functions.reciprocal.lut_max_bits"] = need_bits
            key = (
                "functions.reciprocal.lut_size_bits"
                if rmethod == "spline_lut"
                else "functions.reciprocal.bior_size_bits"
            )
            cur = int(
                rcfg.lut_size_bits
                if rmethod == "spline_lut"
                else rcfg.bior_size_bits
            )
            override[key] = cur + extra
        with cfg.temp_override(override):
            rcfg_o = cfg.functions.reciprocal
            truncation = max(
                0,
                int(rcfg_o.lut_max_bits) + f - _lut_size_bits(rcfg_o, rmethod),
            )
            tbl = LookupTables(row_sum.device).get_lut(
                f"reciprocal_{rmethod}_ge1", row_sum.device
            )

            def _inv_d_plain_gen():
                from prix.step import lut2r

                rs = row_sum
                if rs.precision > f:
                    rs = yield from protocols._to_base_precision_gen(rs)
                if lut2r.step_bior2r_active(rs, tbl, truncation):
                    return (
                        yield from lut2r.step_bior2r_gen(rs, tbl, truncation)
                    )
                state = yield from (
                    _bior_lut_gen(rs, tbl, truncation)
                    if exact_step
                    else _bior_lut_prob_gen(rs, tbl, truncation)
                )
                return (
                    yield from _bior_lut_finish_state_gen(state, truncation)
                )

            ev, inv_d = run_concurrently(
                protocols._beaver_matmul_trunc_gen(numerator, v, f),
                _inv_d_plain_gen(),
            )
        return ev * inv_d

    ev = numerator.matmul(v)
    inv_d = _on_sum_of_exps(row_sum, "reciprocal", t_k)
    return ev * inv_d


@scoped("log_softmax")
def log_softmax(self, dim=-1, **kwargs):
    """Applies a softmax followed by a logarithm."""
    if self.dim() == 0:
        assert dim in (0, -1), "Improper dim argument"
        return self.new(jnp.zeros((), dtype=jnp.float32))

    if self.size(dim) == 1:
        return self.new(jnp.zeros_like(self.share, dtype=jnp.float32))

    method = cfg.functions.log_softmax.method
    custom = get_approximation("log_softmax", method)
    if custom is not None:
        return custom(self, dim=dim, **kwargs)
    if method == "composite":
        maximum_value = self.max(
            dim,
            keepdim=True,
            return_argmax=False,
            _cmp_nbits=(
                comparisons.max_cmp_bits(self)
                if comparisons.step_active()
                else None
            ),
        )
        logits = self - maximum_value
        with cfg.temp_override({"functions.exp.all_neg": True}):
            normalize_term = logits.exp().sum(dim, keepdim=True)
        return logits - _on_sum_of_exps(
            normalize_term, "log", int(self.size(dim))
        )
    else:
        raise ValueError(f"Unrecognized method {method} for log_softmax")


def _prescale_bits(prescale_bits):
    if prescale_bits is not None:
        return int(prescale_bits)
    ln_cfg = getattr(cfg.functions, "layernorm", None)
    return (
        int(getattr(ln_cfg, "prescale_bits", 0) or 0)
        if ln_cfg is not None
        else 0
    )


def _has_named_sharding(arr):
    return isinstance(
        getattr(arr, "device", None), jax.sharding.NamedSharding
    ) or isinstance(
        getattr(arr.share, "sharding", None), jax.sharding.NamedSharding
    )


def _mul_inv_std_ratio(dw, v_tilde, ratio, eps, s, f):
    """Compute `dw / sqrt(v_tilde / ratio + eps / 4^s)` at precision f.

    `v_tilde = ratio * variance` is a sum of squares shifted by a power of
    two. The public `1 / ratio` is applied after the truncations, so `dw`
    keeps the headroom of a plain product: on the `inv_sqrt` input where the
    gate reads a wider input directly, in the `inv_sqrt` spline gate's public
    table when `inv_sqrt` already keeps deferred output bits, or otherwise as
    `sqrt(ratio)` folded into the product's truncation when the bits fit.
    """
    from prix.array import Array
    from prix.array import _gate_reads_deferred

    k = min(f, 14)
    v_wide = (
        Array.from_shares(
            v_tilde.share * jnp.int64(int(round((1 << k) / ratio))),
            precision=f + k,
            device=v_tilde.device,
        )
        + eps / 4.0**s
    )
    if _gate_reads_deferred("inv_sqrt", v_wide):
        return dw * v_wide.inv_sqrt()

    alpha = math.sqrt(ratio)
    if cfg.functions.inv_sqrt.method in (
        "spline",
        "step_spline_2r",
        "bior_scaled",
        "spline_lut_scaled",
    ):
        inv_std = (v_tilde + eps * ratio / 4.0**s).inv_sqrt(_out_scale=alpha)
        return dw * inv_std

    inv_std = (v_tilde + eps * ratio / 4.0**s).inv_sqrt()
    p_inv = int(inv_std.precision)
    k_out = min(k, 46 - f - p_inv)
    if k_out < 12:
        return (dw * inv_std) * alpha
    inv_scaled = Array.from_shares(
        inv_std.share * jnp.int64(int(round(alpha * (1 << k_out)))),
        precision=p_inv + k_out,
        device=inv_std.device,
    )
    return dw * inv_scaled


def _rms_normalize(diff, weight, eps, s):
    """Compute `(diff / sqrt(mean(diff^2) + eps / 4^s)) * weight`.

    Sums untruncated squares before a single power-of-two shift and opens and
    truncates `diff * weight` in the same rounds as the variance path.
    """
    from prix.array import Array
    from prix.array import _to_base_precision
    from prix.encoder import encode

    has_weight = weight is not None and not (
        isinstance(weight, (int, float, np.number)) and float(weight) == 1.0
    )
    need_grad = prix.is_grad_enabled() and (
        diff.requires_grad
        or (isinstance(weight, Array) and weight.requires_grad)
    )
    f = int(cfg.encoder.precision_bits)
    if (
        need_grad
        or getattr(cfg.mpc, "active_security", False)
        or f <= 0
        or diff.dim() == 0
        or diff.size(-1) <= 1
        or int(diff.nelement()) == 0
        or _has_named_sharding(diff)
        or (isinstance(weight, Array) and _has_named_sharding(weight))
    ):
        variance = diff.square().mean(-1, keepdim=True)
        inv_std = (variance + eps / 4.0**s).inv_sqrt()
        out = diff * inv_std
        if has_weight:
            out = out * weight
        return out

    diff_f = _to_base_precision(diff)
    if diff_f.precision < f:
        diff_f = diff_f.clone()
        diff_f.encode_(f)

    d = int(diff_f.size(-1))
    m_d = int(math.ceil(math.log2(d)))
    ratio = d / float(1 << m_d)
    alpha = math.sqrt(ratio)
    s_alpha = min(f, 14)
    eps_scaled = (float(eps) * ratio) / (4.0**s)

    def _try_y0_multi_inv_sqrt(
        sq_sum_arr, dw_arr, shift_dw: int, out_scale: float
    ):
        from prix.communicator.lockstep import run_concurrently
        from prix.diagnostics.breakdown import cost_scope
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode
        from prix.step import lut2r

        icfg = cfg.functions.inv_sqrt
        imethod = icfg.method
        if (
            imethod not in ("bior_scaled", "spline_lut_scaled")
            or get_approximation("inv_sqrt", imethod) is not None
            or not getattr(icfg, "saturate", True)
            or getattr(icfg, "range_scales", None) is None
        ):
            return None
        sc_t = tuple(sorted(set(int(e) for e in icfg.range_scales)))
        mb = int(icfg.lut_max_bits)
        b_s = int(_lut_size_bits(icfg, imethod))
        size_s = 1 << b_s
        jd_m = tuple(mb + f - b_s - e for e in sc_t)
        c_nb = min(
            int(getattr(cfg.mpc, "cmp_bits", 48)),
            max(lut2r._y0_cmp_nbits(float(1 << mb), f, True), mb + f + 2),
        )
        s_in = f + m_d
        if not lut2r.step_y0_multi_gate_active(
            sq_sum_arr,
            "inv_sqrt",
            size_s,
            jd_m,
            c_nb,
            k_cmp=len(sc_t) + 1,
            s_in=s_in,
        ):
            return None

        x_hi = float(2 ** (mb - sc_t[0]))
        cmp_thrs = [
            float(2 ** (mb - sc_t[k + 1])) for k in range(len(sc_t) - 1)
        ]
        cmp_thrs += [x_hi, 2.0 ** (-f)]
        s_cap = max(0, 52 - 2 * f)

        if is_symbolic_mode() or isinstance(sq_sum_arr.share, _MetaShare):
            sq_in_sh = _MetaShare(sq_sum_arr.shape, np.int64)
        else:
            eps_enc = int(round(eps_scaled * float(1 << (2 * f + m_d))))
            is_r0 = comm.get().get_rank() == 0
            sq_in_sh = (
                sq_sum_arr.share + jnp.int64(eps_enc)
                if is_r0
                else sq_sum_arr.share
            )
        sq_in = Array.from_shares(
            sq_in_sh, precision=2 * f + m_d, device=diff_f.device
        )
        ringprobe.record_range(f"inv_sqrt.{imethod}", sq_in, 2.0 ** (-f), x_hi)

        def _inv_gen():
            return (
                yield from lut2r.step_y0_multi_gate_gen(
                    sq_in,
                    "inv_sqrt",
                    mb,
                    sc_t,
                    size_s,
                    cmp_thrs,
                    c_nb,
                    x_hi_out=x_hi**-0.5,
                    x_lo_out=2.0 ** (f / 2.0),
                    saturate=True,
                    out_scale=out_scale,
                    at_least_one=False,
                    s_out_cap=s_cap,
                )
            )

        with cost_scope("inv_sqrt"):
            if dw_arr is not None and shift_dw > 0:
                inv_std, dw_trunc = run_concurrently(
                    _inv_gen(),
                    protocols._trunc_shift_gen(
                        dw_arr, shift_dw, out_precision=f
                    ),
                )
                return dw_trunc, inv_std
            from prix.communicator.lockstep import drive

            inv_std = drive(_inv_gen())
            return dw_arr, inv_std

    def _try_spline2r_inv_sqrt(
        sq_sum_arr, dw_arr, shift_dw: int, out_scale: float
    ):
        from prix.communicator.lockstep import drive
        from prix.communicator.lockstep import run_concurrently
        from prix.diagnostics.breakdown import cost_scope
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode
        from prix.step import spline as step_spline

        icfg = cfg.functions.inv_sqrt
        if (
            icfg.method != "step_spline_2r"
            or get_approximation("inv_sqrt", icfg.method) is not None
            or comm.get().get_world_size() < 2
        ):
            return None
        sc_list = getattr(icfg, "range_scales", None)
        sc0 = min(int(e) for e in sc_list) if sc_list else 0
        mb = int(icfg.lut_max_bits)
        in_p = 2 * f + m_d
        raw_hi = float(2 ** max(1, mb - sc0))
        x_hi = min(raw_hi, float(2 ** max(2, 60 - in_p)))
        s_cap = min(20, max(0, 52 - 2 * f))
        if cfg.encoder.truncation == "step_tele_2":
            s_cap = min(s_cap, max(0, 24 - f))

        if is_symbolic_mode() or isinstance(sq_sum_arr.share, _MetaShare):
            sq_in_sh = _MetaShare(sq_sum_arr.shape, np.int64)
        else:
            eps_enc = int(round(eps_scaled * float(1 << in_p)))
            is_r0 = comm.get().get_rank() == 0
            sq_in_sh = (
                sq_sum_arr.share + jnp.int64(eps_enc)
                if is_r0
                else sq_sum_arr.share
            )
        sq_in = Array.from_shares(
            sq_in_sh, precision=in_p, device=diff_f.device
        )

        def _inv_gen():
            return (
                yield from step_spline.step_spline_power_2r_gen(
                    sq_in,
                    "inv_sqrt",
                    bound=x_hi,
                    out_prec=f + s_cap,
                    out_scale=float(out_scale),
                )
            )

        with cost_scope("inv_sqrt"):
            if dw_arr is not None and shift_dw > 0:
                inv_std, dw_trunc = run_concurrently(
                    _inv_gen(),
                    protocols._trunc_shift_gen(
                        dw_arr, shift_dw, out_precision=f
                    ),
                )
                return dw_trunc, inv_std
            inv_std = drive(_inv_gen())
            return dw_arr, inv_std

    def _try_bior2r_tele_inv_sqrt(
        sq_sum_arr, dw_arr, shift_dw: int, out_scale: float
    ):
        from prix.approximations import elementary
        from prix.communicator.lockstep import drive
        from prix.communicator.lockstep import run_concurrently
        from prix.config.config import STEP_TELE_MODES
        from prix.diagnostics.breakdown import cost_scope
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode
        from prix.step import lut2r

        if cfg.encoder.truncation not in STEP_TELE_MODES:
            return None
        icfg = cfg.functions.inv_sqrt
        imethod = icfg.method
        if (
            imethod not in ("bior_scaled", "spline_lut_scaled")
            or get_approximation("inv_sqrt", imethod) is not None
            or not getattr(icfg, "saturate", True)
            or getattr(icfg, "range_scales", None) is None
        ):
            return None

        sc_t = tuple(sorted(set(int(e) for e in icfg.range_scales)))
        mb = int(icfg.lut_max_bits)
        b_s = int(_lut_size_bits(icfg, imethod))
        t_i = mb + f - b_s
        rem_s = f + m_d
        if mb - sc_t[0] + 2 * f + m_d >= 61:
            return None
        x_hi = float(2 ** (mb - sc_t[0]))
        c_nb = min(
            62,
            max(
                lut2r._y0_cmp_nbits(float(1 << mb), 2 * f + m_d, True),
                mb + 2 * f + m_d + 2,
            ),
        )

        if is_symbolic_mode() or isinstance(sq_sum_arr.share, _MetaShare):
            sq_in_sh = _MetaShare(sq_sum_arr.shape, np.int64)
        else:
            eps_enc = int(round(eps_scaled * float(1 << (2 * f + m_d))))
            is_r0 = comm.get().get_rank() == 0
            sq_in_sh = (
                sq_sum_arr.share + jnp.int64(eps_enc)
                if is_r0
                else sq_sum_arr.share
            )
        sq_in = Array.from_shares(
            sq_in_sh, precision=2 * f + m_d, device=diff_f.device
        )
        luts = LookupTables(sq_in.device)
        out_s = float(out_scale)
        kind = "bior" if imethod == "bior_scaled" else "spline_lut"
        tables = elementary._get_scaled_lut_table(
            luts.get_stacked_luts(
                [f"inv_sqrt_{kind}_s{e}" for e in sc_t],
                device=sq_in.device,
            ),
            out_s,
            sq_in.device,
        )
        if not lut2r.step_bior2r_active(
            sq_in, tables, t_i, scales=sc_t, rem_shift=rem_s
        ):
            return None

        cmp_thrs = [
            float(2 ** (mb - sc_t[k + 1])) for k in range(len(sc_t) - 1)
        ]
        cmp_thrs += [x_hi, 2.0 ** (-f)]
        s_cap = max(0, 52 - 2 * f)
        if cfg.encoder.truncation == "step_tele_2":
            s_cap = min(s_cap, max(0, 24 - f))
        ringprobe.record_range(f"inv_sqrt.{imethod}", sq_in, 2.0 ** (-f), x_hi)

        def _inv_gen():
            ys, lt = yield from lut2r.step_bior2r_gen(
                sq_in,
                tables,
                t_i,
                scales=sc_t,
                cmp_thresholds=cmp_thrs,
                cmp_nbits=c_nb,
                s_out_cap=s_cap,
                rem_shift=rem_s,
            )
            return (
                yield from elementary._range_ext_select_output_gen(
                    sq_in,
                    ys,
                    lt,
                    (x_hi**-0.5) * out_s,
                    (2.0 ** (f / 2.0)) * out_s,
                    True,
                )
            )

        with cost_scope("inv_sqrt"):
            if dw_arr is not None and shift_dw > 0:
                inv_std, dw_trunc = run_concurrently(
                    _inv_gen(),
                    protocols._trunc_shift_gen(
                        dw_arr, shift_dw, out_precision=f
                    ),
                )
                return dw_trunc, inv_std
            inv_std = drive(_inv_gen())
            return dw_arr, inv_std

    if has_weight and isinstance(weight, Array):
        w_f = _to_base_precision(weight)
        if w_f.precision < f:
            w_f = w_f.clone()
            w_f.encode_(f)
        sq_2f, dw_2f = protocols._square_and_mul_untruncated(diff_f, w_f)
        sq_sum = Array.from_shares(
            sq_2f.share.sum(axis=-1, keepdims=True),
            precision=2 * f,
            device=diff_f.device,
        )
        y0_res = _try_spline2r_inv_sqrt(sq_sum, dw_2f, f, alpha)
        if y0_res is None:
            y0_res = _try_y0_multi_inv_sqrt(sq_sum, dw_2f, f, alpha)
        if y0_res is None:
            y0_res = _try_bior2r_tele_inv_sqrt(sq_sum, dw_2f, f, alpha)
        if y0_res is not None:
            dw_trunc, inv_std = y0_res
            return dw_trunc * inv_std
        v_tilde, dw_trunc = protocols._trunc_pr_batch(
            [(sq_sum, f + m_d), (dw_2f, f)]
        )
        v_tilde.precision = f
        dw_trunc.precision = f
        if ratio == 1.0:
            return dw_trunc * (v_tilde + eps_scaled).inv_sqrt()
        return _mul_inv_std_ratio(dw_trunc, v_tilde, ratio, eps, s, f)

    sq_2f = protocols._square(diff_f)
    sq_sum = Array.from_shares(
        sq_2f.share.sum(axis=-1, keepdims=True),
        precision=2 * f,
        device=diff_f.device,
    )
    if has_weight:
        w_eff = jnp.asarray(weight, dtype=jnp.float32) * np.float32(alpha)
        w_enc = encode(w_eff, precision=f, device=diff_f.device)
        dw_2f = Array.from_shares(
            diff_f.share * w_enc, precision=2 * f, device=diff_f.device
        )
        y0_res = _try_spline2r_inv_sqrt(sq_sum, dw_2f, f, 1.0)
        if y0_res is None:
            y0_res = _try_y0_multi_inv_sqrt(sq_sum, dw_2f, f, 1.0)
        if y0_res is None:
            y0_res = _try_bior2r_tele_inv_sqrt(sq_sum, dw_2f, f, 1.0)
        if y0_res is not None:
            dw_trunc, inv_std = y0_res
            return dw_trunc * inv_std
        v_tilde, dw_trunc = protocols._trunc_pr_batch(
            [(sq_sum, f + m_d), (dw_2f, f)]
        )
        v_tilde.precision = f
        dw_trunc.precision = f
        inv_std = (v_tilde + eps_scaled).inv_sqrt()
        return dw_trunc * inv_std

    if ratio != 1.0:
        alpha_int = int(round(alpha * (1 << s_alpha)))
        dw_2f = Array.from_shares(
            diff_f.share * jnp.int64(alpha_int),
            precision=f + s_alpha,
            device=diff_f.device,
        )
        y0_res = _try_spline2r_inv_sqrt(sq_sum, dw_2f, s_alpha, 1.0)
        if y0_res is None:
            y0_res = _try_y0_multi_inv_sqrt(sq_sum, dw_2f, s_alpha, 1.0)
        if y0_res is None:
            y0_res = _try_bior2r_tele_inv_sqrt(sq_sum, dw_2f, s_alpha, 1.0)
        if y0_res is not None:
            dw_trunc, inv_std = y0_res
            return dw_trunc * inv_std
        v_tilde, dw_trunc = protocols._trunc_pr_batch(
            [(sq_sum, f + m_d), (dw_2f, s_alpha)]
        )
        v_tilde.precision = f
        dw_trunc.precision = f
        inv_std = (v_tilde + eps_scaled).inv_sqrt()
        return dw_trunc * inv_std

    y0_res = _try_spline2r_inv_sqrt(sq_sum, diff_f, 0, 1.0)
    if y0_res is None:
        y0_res = _try_y0_multi_inv_sqrt(sq_sum, diff_f, 0, 1.0)
    if y0_res is None:
        y0_res = _try_bior2r_tele_inv_sqrt(sq_sum, diff_f, 0, 1.0)
    if y0_res is not None:
        _, inv_std = y0_res
        return diff_f * inv_std
    v_tilde = sq_sum.trunc_pr(62, f + m_d)
    v_tilde.precision = f
    inv_std = (v_tilde + eps_scaled).inv_sqrt()
    return diff_f * inv_std


@scoped("layernorm")
def layernorm(
    self,
    weight=None,
    bias=None,
    eps=1e-5,
    prescale_bits=None,
    _precomputed_mean=None,
):
    """Computes layer normalization over the last dimension."""
    ln_cfg = getattr(cfg.functions, "layernorm", None)
    method = ln_cfg.method if ln_cfg is not None else "composite"
    custom = get_approximation("layernorm", method)
    if custom is not None:
        return custom(
            self,
            weight=weight,
            bias=bias,
            eps=eps,
            prescale_bits=prescale_bits,
        )
    if method == "composite":
        s = _prescale_bits(prescale_bits)
        mean = (
            self.mean(-1, keepdim=True)
            if _precomputed_mean is None
            else _precomputed_mean
        )
        diff = norm_prescale(self - mean, s)
        out = _rms_normalize(diff, weight, eps, s)
    else:
        raise ValueError(f"Unrecognized method {method} for layernorm")

    if bias is not None and not (isinstance(bias, (int, float)) and bias == 0):
        out = out + bias
    return out

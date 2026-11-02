#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""MPC approximations for nonlinear functions, comparisons, and reductions."""

from prix.approximations.activations import _clipped_lut_only  # noqa: F401
from prix.approximations.activations import _ltz_and_abs_lt  # noqa: F401
from prix.approximations.activations import _prescale_bits  # noqa: F401
from prix.approximations.activations import _puma_gelu  # noqa: F401
from prix.approximations.activations import _puma_sigmoid  # noqa: F401
from prix.approximations.activations import erf
from prix.approximations.activations import gelu
from prix.approximations.activations import hardtanh
from prix.approximations.activations import layernorm
from prix.approximations.activations import log_softmax
from prix.approximations.activations import relu
from prix.approximations.activations import sigmoid
from prix.approximations.activations import silu
from prix.approximations.activations import softmax
from prix.approximations.activations import tanh
from prix.approximations.dispatch import _cached_fourier_coeffs  # noqa: F401
from prix.approximations.dispatch import _chebyshev_polynomials  # noqa: F401
from prix.approximations.dispatch import _eval_bior_lut  # noqa: F401
from prix.approximations.dispatch import _eval_haar_lut  # noqa: F401
from prix.approximations.dispatch import _float_kmax  # noqa: F401
from prix.approximations.dispatch import _fourier_series
from prix.approximations.dispatch import _fresh_perm_np  # noqa: F401
from prix.approximations.dispatch import _fresh_row_perms_np  # noqa: F401
from prix.approximations.dispatch import _fss_cmp_max_real_bits  # noqa: F401
from prix.approximations.dispatch import _msb_onehot_normalize  # noqa: F401
from prix.approximations.dispatch import _mul_pow2_factor  # noqa: F401
from prix.approximations.dispatch import _on_sum_of_exps  # noqa: F401
from prix.approximations.dispatch import _onehot_combine  # noqa: F401
from prix.approximations.dispatch import _poly_rows  # noqa: F401
from prix.approximations.dispatch import _shl  # noqa: F401
from prix.approximations.dispatch import permute_reveal_evaluate_share
from prix.approximations.elementary import _eix
from prix.approximations.elementary import _float_lut_inv_sqrt  # noqa: F401
from prix.approximations.elementary import _nexp_lut  # noqa: F401
from prix.approximations.elementary import _puma_exp  # noqa: F401
from prix.approximations.elementary import _range_ext_inv_sqrt  # noqa: F401
from prix.approximations.elementary import _spu_inv_sqrt  # noqa: F401
from prix.approximations.elementary import _spu_reciprocal  # noqa: F401
from prix.approximations.elementary import cos
from prix.approximations.elementary import cossin
from prix.approximations.elementary import exp
from prix.approximations.elementary import inv_sqrt
from prix.approximations.elementary import log
from prix.approximations.elementary import norm
from prix.approximations.elementary import norm_prescale  # noqa: F401
from prix.approximations.elementary import polynomial
from prix.approximations.elementary import pos_pow
from prix.approximations.elementary import pow
from prix.approximations.elementary import reciprocal
from prix.approximations.elementary import sin
from prix.approximations.elementary import sqrt
from prix.approximations.reductions import _argmax_helper  # noqa: F401
from prix.approximations.reductions import _at_base_precision  # noqa: F401
from prix.approximations.reductions import _max_helper_all_tree_reductions  # noqa: F401
from prix.approximations.reductions import _one_hot_to_index  # noqa: F401
from prix.approximations.reductions import _pool2d_reshape  # noqa: F401
from prix.approximations.reductions import abs
from prix.approximations.reductions import adaptive_avg_pool2d
from prix.approximations.reductions import adaptive_max_pool2d
from prix.approximations.reductions import argmax
from prix.approximations.reductions import argmin
from prix.approximations.reductions import bernoulli
from prix.approximations.reductions import dropout
from prix.approximations.reductions import eq
from prix.approximations.reductions import ge
from prix.approximations.reductions import gt
from prix.approximations.reductions import le
from prix.approximations.reductions import lt
from prix.approximations.reductions import max
from prix.approximations.reductions import max_pool2d
from prix.approximations.reductions import min
from prix.approximations.reductions import ne
from prix.approximations.reductions import randn
from prix.approximations.reductions import sign
from prix.approximations.reductions import topk_mask
from prix.approximations.reductions import weighted_index
from prix.approximations.reductions import weighted_sample
from prix.approximations.reductions import where
from prix.luts import LookupTables
from prix.random import PRNGGenerator  # noqa: F401
from prix.random import generate_random_ring_element  # noqa: F401

__all__ = [
    "LookupTables",
    "permute_reveal_evaluate_share",
    "_fourier_series",
    "exp",
    "log",
    "reciprocal",
    "inv_sqrt",
    "sqrt",
    "_eix",
    "cossin",
    "cos",
    "sin",
    "sigmoid",
    "tanh",
    "erf",
    "gelu",
    "silu",
    "softmax",
    "log_softmax",
    "layernorm",
    "ge",
    "gt",
    "le",
    "lt",
    "eq",
    "ne",
    "sign",
    "abs",
    "relu",
    "hardtanh",
    "where",
    "argmax",
    "argmin",
    "max",
    "min",
    "pow",
    "pos_pow",
    "polynomial",
    "norm",
    "dropout",
    "topk_mask",
    "weighted_index",
    "weighted_sample",
    "bernoulli",
    "randn",
    "max_pool2d",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
]

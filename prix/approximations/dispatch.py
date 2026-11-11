#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared dispatch, LUT, Fourier/Chebyshev, and normalization helpers."""

import builtins
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

try:
    from scipy.special import erf as _scipy_erf
except ImportError:
    _scipy_erf = None

import prix
import prix.communicator as comm
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import to_jax
from prix.evaluator import EvaluatorClient
from prix.evaluator import check_supported as check_evaluator_supported
import prix.fss as fss
from prix.random import _invert_permutation
from prix.random import fourier_series

_LUT_METHODS = ("haar", "bior")


def _fresh_perm_np(n):
    """Sample a fresh permutation shared by all MPC parties.

    Uses the jointly-seeded "global" generator, unknown to the Fission
    evaluator. Never cached or reused.
    """
    gen = prix.generators.get("global")
    if gen is None:
        raise RuntimeError(
            "prix.init() must be called before Fission evaluation"
        )
    perm = gen.next_permutation(int(n))
    return perm, _invert_permutation(perm)


def _fresh_row_perms_np(rows, cols):
    """Sample one fresh, independent column permutation per row and its inverse.

    Row-wise Fission ops (layernorm / softmax / log_softmax) only need each
    row's multiset, so each row gets its own column permutation. A single
    column permutation shared by every row (as before) let the evaluator line
    up columns across rows and learn the activation matrix up to one row and
    one column permutation, e.g. the token Gram matrix X X^T and per-feature
    statistics.
    """
    gen = prix.generators.get("global")
    if gen is None:
        raise RuntimeError(
            "prix.init() must be called before Fission evaluation"
        )
    keys = gen.next_uint64((int(rows), int(cols)))
    perm = np.argsort(keys, axis=1, kind="stable").astype(np.int64)
    inv = np.argsort(perm, axis=1, kind="stable").astype(np.int64)
    return perm, inv


def permute_reveal_evaluate_share(self, func, **extra):
    """Apply permute-and-split-reveal evaluation via Fission EvaluatorClient.

    `extra` holds plaintext function parameters (e.g. layernorm `eps`) that
    are forwarded to the evaluator in the request message.

    What the evaluator sees: elementwise functions get the flattened tensor
    under one uniformly random permutation; row-wise functions get the rows
    under a random row permutation with an independent random column
    permutation per row. Values are permuted, not masked: the evaluator learns
    the multiset of each row (row-wise ops) or of the whole tensor
    (elementwise ops).
    """
    check_evaluator_supported(func)
    shape = self.size()
    communicator = comm.get()
    if communicator.get_evaluators_size() < 1:
        raise ValueError(
            f"Fission evaluation ({func!r}) requires at least one evaluator "
            "process (evaluator_size >= 1), but this session was initialized "
            "with evaluator_size=0. Launch with mode='fission' or pass "
            "evaluator_size=1 to prix.run() / prix.init()."
        )
    if (
        communicator.get_evaluators_size() == 1
        and hasattr(communicator, "_put_to_mailbox")
        and cfg.mpc.dealer == "simulated"
        and prix.dealer.active() is None
    ):
        arr_np = np.asarray(self.share)
        if func in ("layernorm", "softmax", "log_softmax") and arr_np.ndim > 1:
            flat_np = arr_np.reshape(-1, arr_np.shape[-1])
            perm_np, inv_perm_np = _fresh_perm_np(flat_np.shape[0])
            col_perm_np, inv_col_perm_np = _fresh_row_perms_np(
                flat_np.shape[0], flat_np.shape[1]
            )
            shuffled_np = np.take_along_axis(
                flat_np[perm_np], col_perm_np, axis=1
            )
        else:
            flat_np = arr_np.reshape(-1)
            perm_np, inv_perm_np = _fresh_perm_np(flat_np.shape[0])
            inv_col_perm_np = None
            shuffled_np = flat_np[perm_np]

        eval_rank = communicator.get_world_size() + communicator.dealer_offset
        if communicator.get_rank() == 0:
            communicator.send_obj(
                {
                    "function": func,
                    "scale": self.scale,
                    "array_size": shuffled_np.shape,
                    **extra,
                },
                eval_rank,
                EvaluatorClient.get().eval_comm_group,
            )
        communicator._put_to_mailbox(eval_rank, shuffled_np)
        _, recv_np = communicator._get_from_mailbox(src=eval_rank)
        if inv_col_perm_np is not None:
            out_np = np.take_along_axis(
                np.asarray(recv_np), inv_col_perm_np, axis=1
            )[inv_perm_np].reshape(shape)
        else:
            out_np = recv_np[inv_perm_np].reshape(shape)
        out = self.shallow_copy()
        out.share = to_jax(out_np, device=self.device, dtype=DATATYPE)
        out.precision = cfg.encoder.precision_bits
        return out

    if func in ("layernorm", "softmax", "log_softmax") and self.dim() > 1:
        result = self.flatten(0, -2)
        col_perm_np, inv_col_perm_np = _fresh_row_perms_np(
            result.size(0), result.size(-1)
        )
        result = result.shallow_copy()
        result.share = jnp.take_along_axis(
            result.share, jnp.asarray(col_perm_np), axis=1
        )
    else:
        result = self.flatten()
        inv_col_perm_np = None
    result, inv_perm = result.shuffle()
    result = EvaluatorClient.get().evaluator_request(func, result, **extra)
    result = result.unshuffle(inv_perm)
    if inv_col_perm_np is not None:
        result = result.shallow_copy()
        result.share = jnp.take_along_axis(
            result.share, jnp.asarray(inv_col_perm_np), axis=1
        )
    return result.reshape(shape)


def _eval_haar_lut(x, lut_table, truncation):
    """Evaluate a Haar Wavelet LUT via Wave, SIGMA, or Curl protocol."""
    if comm.fss_active(cfg.encoder.lut_indexing == "wave"):
        from prix import fss

        return fss.wave_haar_lut(x, lut_table, truncation=truncation)
    if comm.fss_active(cfg.encoder.lut_indexing == "sigma"):
        from prix import fss

        msb = fss.sigma_tr_trunc(x, truncation) if truncation > 0 else x
        return fss.wave_haar_lut(msb, lut_table, truncation=0)
    if cfg.encoder.lut_indexing == "exact":
        msb, _ = _exact_truncmod(x, truncation)
    elif cfg.encoder.lut_indexing in ("egk", "fission"):
        msb = x.egk_trunc_pr(62, truncation)
    else:
        raise ValueError(
            f"Unsupported lut_indexing {cfg.encoder.lut_indexing!r}"
        )
    return msb.evaluate_lut(lut_table)


def _eval_bior_lut(x, lut_table, truncation):
    """Evaluate a Bior(5,3) Wavelet LUT via Wave, SIGMA, or Curl protocol."""
    if comm.fss_active(cfg.encoder.lut_indexing in ("wave", "sigma")):
        from prix import fss

        return fss.wave_bior_lut(x, lut_table, truncation=truncation)
    if cfg.encoder.lut_indexing == "exact":
        msb, lsb = _exact_truncmod(x, truncation)
    elif cfg.encoder.lut_indexing in ("egk", "fission"):
        msb, lsb = x.egk_truncmod_pr(62, truncation)
    else:
        raise ValueError(
            f"Unsupported lut_indexing {cfg.encoder.lut_indexing!r}"
        )
    return msb.evaluate_bior_lut(lut_table, lsb, truncation)


def _exact_truncmod(x, m):
    """Returns (floor(x / 2^m), x mod 2^m) without FSS (`lut_indexing: exact`).

    [EGK+20] TruncPr rounds up with probability (x mod 2^m) / 2^m, which sends
    a one-hot lookup to the neighbouring bin, whose line is then extrapolated
    across this bin (Curl's boundary error). TruncPr's remainder x - 2^m * q
    lies in (-2^m, 2^m), so an (m + 1)-bit comparison of it corrects q to the
    floor: 2 extra rounds with `mpc.cmp: onehot`, exact unless TruncPr itself
    wraps (|x| >= 2^61).
    """
    q, rem = x.egk_truncmod_pr(62, m)
    if m <= 0:
        return q, rem
    # On the raw share: |rem| < 2^m, so m + 1 bits suffice for the sign.
    neg = rem._ltz(nbits=int(m) + 1, widen=True)
    q, rem = q.clone(), rem.clone()
    q.share = q.share - neg.share
    rem.share = rem.share + neg.share * jnp.int64(1 << int(m))
    return q, rem


def _poly_rows(x, rows, consts):
    """Evaluate polynomials sharing powers of `x` with one truncation.

    Computes p_i(x) = consts[i] + sum_j rows[i][j] x^(j+1) and returns a
    stacked Array of shape (len(rows), ...).
    """
    rows = np.asarray(rows, dtype=np.float64)
    deg = rows.shape[1]
    terms = prix.stack([x, x.square()])
    while terms.size(0) < deg:
        highest = terms.index_select(0, jnp.asarray([terms.size(0) - 1]))
        terms = prix.cat([terms, terms * highest])
    terms = terms[:deg]
    trunc_method = cfg.encoder.truncation
    if trunc_method != "egk":
        outs = []
        for i in range(rows.shape[0]):
            outs.append(x.polynomial(list(rows[i])) + float(consts[i]))
        return prix.stack(outs)
    coeffs_enc = prix.encoder.encode(
        rows.reshape(rows.shape + (1,) * (terms.dim() - 1)),
        precision=terms.precision,
        device=terms.device,
    )
    res = x.shallow_copy()
    res.share = jnp.sum(jnp.expand_dims(terms.share, 0) * coeffs_enc, axis=1)
    res.precision = terms.precision
    if res.precision > 0:
        res = res.egk_trunc_pr(62, res.precision)
    c = jnp.asarray(
        np.asarray(consts, dtype=np.float64).reshape((-1,) + (1,) * x.dim())
    )
    return res + c


def _shl(arr, k):
    """Multiply a share by the public power of two 2^k without truncation."""
    return (
        arr.from_shares(
            arr.share * (1 << k), precision=arr.precision, device=arr.device
        )
        if k
        else arr
    )


def _fss_cmp_max_real_bits():
    """Return max `b` where comparisons are exact for |x| < 2^b."""
    f = int(cfg.encoder.precision_bits)
    if getattr(cfg.mpc, "protocol", "beaver") == "fss":
        nbits = int(getattr(cfg.mpc, "fss_bits", 64) or 64)
        return nbits - 2 - f
    cmp_mode = (
        str(getattr(cfg.mpc, "cmp", "onehot") or "onehot").strip().lower()
    )
    if cmp_mode == "onehot":
        nbits = int(getattr(cfg.mpc, "cmp_bits", 48) or 48)
        return nbits - 1 - f
    return None


def _fss_spline_wave_active() -> bool:
    """Return True if 2PC Wave-indexed minimax spline FSS is active."""
    return comm.fss_active(
        cfg.encoder.lut_indexing == "wave"
        and getattr(cfg.mpc, "protocol", "beaver") == "fss"
        and str(getattr(cfg.encoder, "wavelet_method", "minimax")).lower()
        != "pywt"
    )


def _msb_onehot_normalize(
    x, kmin, kmax, out_bits, below=False, round_nearest=False
):
    """Normalize `x` by MSB bucket using one batched comparison.

    Buckets are [2^k, 2^(k+1)) for k in [kmin, kmax) in real units (the top
    bucket also takes x >= 2^kmax).

    Returns:
      onehot: stacked precision-0 Array (B, ...) with onehot[b] = 1 for x's
              bucket.
      ks:     bucket exponents (None for optional `below` bucket x < 2^kmin).
      t:      floor(x / 2^(k+1) * 2^out_bits) at precision `out_bits`, i.e.
              mantissa u = x / 2^(k+1) in [0.5, 1) (0 for `below` bucket).
    The scale factor S = sum_b onehot_b * 2^(P - k_b - 1) is a local public
    combination of bits, and t = TruncPr(x * S, f + P - out_bits): 1 Beaver
    round + 1 TruncPr round. Needs kmin >= -f and kmax <= 60 - f.
    """
    from prix.array import Array
    from prix.array import IgnoreEncodings

    f = int(cfg.encoder.precision_bits)
    if x.precision != f:
        if x.precision > f:
            x = x.egk_trunc_pr(62, x.precision - f)
            x.precision = f
        else:
            x = x.clone()
            x.encode_(f)
    kmin, kmax = int(kmin), int(kmax)
    if kmin < -f or kmax > 60 - f or kmax - kmin < 2:
        raise ValueError(
            f"MSB normalisation range [{kmin}, {kmax}) unsupported at f={f}"
        )
    thr = list(range(kmin if below else kmin + 1, kmax))
    from prix.protocols import _onehot_active

    if comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss"):
        raw_thr = [1 << (k + f) for k in thr]
        ge = 1 - fss.fss_lt_multi_const(x, raw_thr, thresholds_are_raw=True)
    elif _onehot_active():
        from prix.protocols import _onehot_lt_multi

        raw_thr = [1 << (k + f) for k in thr]
        ge = 1 - _onehot_lt_multi(x, raw_thr, thresholds_are_raw=True)
    else:
        ge = 1 - (
            prix.stack([x - float(2.0**k) for k in thr]) < 0
        )  # ge[i] = [x >= 2^thr[i]]
    if len(thr) > 1:
        onehot = prix.cat([1 - ge[0:1], ge[:-1] - ge[1:], ge[-1:]])
    else:
        onehot = prix.cat([1 - ge[0:1], ge[0:1]])
    ks = ([None] if below else []) + list(range(kmin, kmax))
    P = kmax
    weights = np.asarray(
        [0 if k is None else (1 << (P - k - 1)) for k in ks], dtype=np.int64
    )
    w = jnp.asarray(
        weights.reshape((-1,) + (1,) * (onehot.dim() - 1)), dtype=DATATYPE
    )
    S = Array.from_shares(
        jnp.sum(onehot.share * w, axis=0), precision=0, device=x.device
    )
    xs = x.clone()
    with IgnoreEncodings([xs, S]):
        prod = xs * S
    shift = f + P - int(out_bits)
    if (
        round_nearest
        and shift > 0
        and comm.fss_active(
            getattr(cfg.encoder, "trunc_pr", "egk") == "sigma_ars"
        )
    ):
        if comm.get().get_rank() == 0:
            prod.share = prod.share + jnp.int64(1 << (shift - 1))
    t = prod.egk_trunc_pr(62, shift)
    t.precision = int(out_bits)
    return onehot, ks, t


def _onehot_combine(onehot, ks, fn):
    """Compute local public combination sum_b onehot_b * fn(k_b)."""
    from prix.array import Array

    coeffs = np.asarray([int(fn(k)) for k in ks], dtype=np.int64)
    w = jnp.asarray(
        coeffs.reshape((-1,) + (1,) * (onehot.dim() - 1)), dtype=DATATYPE
    )
    return Array.from_shares(
        jnp.sum(onehot.share * w, axis=0), precision=0, device=onehot.device
    )


def _mul_pow2_factor(r, factor, q):
    """Multiply `r` (precision f) by precision-`q` `factor` to precision f."""
    from prix.array import IgnoreEncodings

    f = int(cfg.encoder.precision_bits)
    rr = r.clone()
    with IgnoreEncodings([rr, factor]):
        y = rr * factor
    y = y.egk_trunc_pr(62, int(q))
    y.precision = f
    return y


def _float_kmax(default):
    f = int(cfg.encoder.precision_bits)
    kmax = builtins.min(int(default), 60 - f)
    lim = _fss_cmp_max_real_bits()
    if lim is not None:
        kmax = builtins.min(kmax, lim)
    return kmax


def _erf_np(x):
    if _scipy_erf is not None:
        return _scipy_erf(x)
    return np.asarray(jax.scipy.special.erf(jnp.asarray(x, dtype=jnp.float64)))


def _diff_gelu_np(x):
    gelu_x = 0.5 * x * (1.0 + _erf_np(x / math.sqrt(2.0)))
    relu_x = np.maximum(x, 0.0)
    return np.sign(x) * (gelu_x - relu_x)


def _diff_silu_np(x):
    silu_x = x / (1.0 + np.exp(-x))
    relu_x = np.maximum(x, 0.0)
    return np.sign(x) * (silu_x - relu_x)


@functools.lru_cache(maxsize=64)
def _cached_fourier_coeffs(func_name, width, terms):
    if func_name == "gelu" and width == 4.0 and terms == 8:
        return (
            0.0,
            np.zeros(8, dtype=np.float32),
            np.array(
                [
                    -0.0818,
                    -0.0809,
                    -0.0424,
                    -0.0176,
                    -0.0079,
                    -0.0043,
                    -0.0026,
                    -0.0017,
                ],
                dtype=np.float32,
            ),
        )
    if func_name == "silu" and width == 8.0 and terms == 12:
        return (
            0.0,
            np.zeros(12, dtype=np.float32),
            np.array(
                [
                    -0.1299,
                    -0.1220,
                    -0.0743,
                    -0.0394,
                    -0.0216,
                    -0.0118,
                    -0.0074,
                    -0.0044,
                    -0.0033,
                    -0.0021,
                    -0.0018,
                    -0.0011,
                ],
                dtype=np.float32,
            ),
        )
    fn_map = {
        "erf": _erf_np,
        "tanh": np.tanh,
        "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
        "gelu": _diff_gelu_np,
        "silu": _diff_silu_np,
    }
    return fourier_series(fn_map[func_name], width, terms)


@jax.jit
def _fourier_linear_comb_jit(
    u_share,
    v_share,
    delta_int,
    period_scaled,
    inv_scale_f,
    k_arr,
    beta_sin_scaled,
):
    delta = jnp.mod(delta_int, period_scaled).astype(jnp.float32) * inv_scale_f
    angles = k_arr * jnp.expand_dims(delta, axis=0)
    wv = jnp.round(jnp.sin(angles) * beta_sin_scaled).astype(DATATYPE)
    wu = jnp.round(jnp.cos(angles) * beta_sin_scaled).astype(DATATYPE)
    return jnp.sum(v_share * wv + u_share * wu, axis=0)


@jax.jit
def _fourier_linear_comb_cos_jit(
    u_share,
    v_share,
    delta_int,
    period_scaled,
    inv_scale_f,
    k_arr,
    beta_sin_scaled,
    beta_cos_scaled,
):
    delta = jnp.mod(delta_int, period_scaled).astype(jnp.float32) * inv_scale_f
    angles = k_arr * jnp.expand_dims(delta, axis=0)
    s = jnp.sin(angles)
    c = jnp.cos(angles)
    wv = jnp.round(s * beta_sin_scaled + c * beta_cos_scaled).astype(DATATYPE)
    wu = jnp.round(c * beta_sin_scaled - s * beta_cos_scaled).astype(DATATYPE)
    return jnp.sum(v_share * wv + u_share * wu, axis=0)


def _fourier_series(
    self, terms, period, alpha=None, beta_cos=None, beta_sin=None
):
    """Evaluate a Fourier series at `self` in 1 round using trig triples."""
    if beta_sin is None and beta_cos is None:
        raise ValueError(
            "At least one of beta_sin or beta_cos must be provided"
        )

    x = self
    if x.precision > cfg.encoder.precision_bits:
        x = x.egk_trunc_pr(62, x.precision - cfg.encoder.precision_bits)
        x.precision = cfg.encoder.precision_bits

    terms_int = int(terms)
    period_f = float(period)
    scale_f = float(1 << x.precision)
    inv_scale_f = jnp.float32(1.0 / scale_f)
    period_scaled = jnp.int64(int(round(period_f * scale_f)))
    dealer = prix.get_dealer()
    t, u, v = dealer.generate_trig_triple(
        x.size(), period_f, terms_int, device=x.device
    )

    delta_int = to_jax(
        comm.get().all_reduce(x.share - t.share),
        device=x.device,
        dtype=DATATYPE,
    )
    bcast_shape = (terms_int,) + (1,) * x.dim()
    k_arr = to_jax(
        np.arange(1, terms_int + 1, dtype=np.float32).reshape(bcast_shape)
        * np.float32(2.0 * math.pi / period_f),
        device=x.device,
        dtype=jnp.float32,
    )
    if beta_sin is not None:
        beta_sin_scaled = to_jax(
            np.asarray(beta_sin, dtype=np.float32).reshape(bcast_shape)
            * scale_f,
            device=x.device,
            dtype=jnp.float32,
        )
    else:
        beta_sin_scaled = jnp.zeros(bcast_shape, dtype=jnp.float32)

    if beta_cos is None:
        sum_share = _fourier_linear_comb_jit(
            u.share,
            v.share,
            delta_int,
            period_scaled,
            inv_scale_f,
            k_arr,
            beta_sin_scaled,
        )
    else:
        beta_cos_scaled = to_jax(
            np.asarray(beta_cos, dtype=np.float32).reshape(bcast_shape)
            * scale_f,
            device=x.device,
            dtype=jnp.float32,
        )
        sum_share = _fourier_linear_comb_cos_jit(
            u.share,
            v.share,
            delta_int,
            period_scaled,
            inv_scale_f,
            k_arr,
            beta_sin_scaled,
            beta_cos_scaled,
        )

    res = x.shallow_copy()
    res.share = sum_share
    res.precision = x.precision
    if res.precision > 0:
        trunc_method = cfg.encoder.truncation
        if trunc_method == "egk":
            res = res.egk_trunc_pr(62, res.precision)
        elif trunc_method == "fission":
            res.precision = 2 * res.precision
        else:
            raise ValueError(f"Unsupported truncation method {trunc_method}")

    if alpha is not None and float(alpha) != 0.0:
        res = res + float(alpha)
    return res


def _chebyshev_polynomials(self, terms):
    """Evaluates odd degree Chebyshev polynomials at x."""
    if terms % 2 != 0 or terms < 6:
        raise ValueError("Chebyshev terms must be even and >= 6")

    polynomials = [self.clone()]
    y = 4 * self.square() - 2
    z = y - 1
    polynomials.append(z.mul(self))

    for k in range(2, terms // 2):
        next_polynomial = y * polynomials[k - 1] - polynomials[k - 2]
        polynomials.append(next_polynomial)

    return prix.stack(polynomials)


def _on_sum_of_exps(x, fn_name, upper):
    """Evaluate log(x) or 1/x on [1, upper] (e.g. a softmax denominator).

    LUT methods: the table domain [0, 2^lut_max_bits) is widened to cover
    `upper` and enlarged by the same factor, so the accuracy near 1 is
    unchanged (SIGMA Sec. 5.2.3 sizes the inverse table from the softmax
    length). Iterative methods (CrypTen's NR reciprocal and iterative log) are
    valid on about (0.01, 250): for larger `upper`, both x and x / 2^k are
    evaluated and one is selected with a secure comparison (x < 128).
    """
    fcfg = getattr(cfg.functions, fn_name)
    method = fcfg.method
    # The registered (precision-normalizing) functions, as Array methods use.
    from prix import approximations

    lut_fn = (
        approximations.log if fn_name == "log" else approximations.reciprocal
    )

    def fn(v):
        return lut_fn(v, at_least_one=True)

    override = (
        {"functions.reciprocal.all_pos": True}
        if fn_name == "reciprocal"
        else {}
    )
    need_bits = int(math.ceil(math.log2(upper + 1)))
    if method == "fusefss" and need_bits > int(fcfg.lut_max_bits):
        override[f"functions.{fn_name}.lut_max_bits"] = need_bits
    if method in _LUT_METHODS:
        extra = need_bits - int(fcfg.lut_max_bits)
        if extra > 0:
            override[f"functions.{fn_name}.lut_max_bits"] = need_bits
            override[f"functions.{fn_name}.bior_size_bits"] = (
                int(fcfg.bior_size_bits) + extra
            )
            override[f"functions.{fn_name}.haar_size_bits"] = (
                int(fcfg.haar_size_bits) + extra
            )
        with cfg.temp_override(override):
            return fn(x)
    if method in ("iter", "NR") and upper > 128:
        k = need_bits - 7
        with cfg.temp_override(override):
            small = fn(x)
            large = fn(x.div(2**k))
        large = (
            large + k * math.log(2.0) if fn_name == "log" else large.div(2**k)
        )
        return large + (x < 128) * (small - large)
    with cfg.temp_override(override):
        return fn(x)

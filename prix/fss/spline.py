#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""FuseFSS-style fused spline gates (Ma, Li and Schmid, ICML 2026).

FuseFSS compiles a scalar nonlinearity `F` into one gate on the opened masked
input `x_hat = x + r_in`: a piecewise polynomial over a public partition of
the ring, evaluated by one vector interval lookup that returns additive shares
of the active interval's coefficients, followed by local arithmetic and one
truncation. This module implements that gate for PriX's 2-party FSS stack:

- `vdcf_gen_jit` / `vdcf_eval_jit`: Boyle et al. (2021) DCF for `1{x < alpha}`
  with a vector payload `beta in Z_{2^64}^p` (p <= 3). Per tree level it adds
  one domain-separated PRG call that expands the parent seed to `2p` payload
  words (`_vconvert`), so the tree, the seed correction words and the PRG
  (`cfg.mpc.fss_prg`) are those of the scalar DCF.
- `spline_gen_jit`: the dealer's key for one spline gate. The payload of
  interval `i` is linear in `rho = (1, -r, r^2, ...)` with public
  coefficients (`spline_tables`), so one vector DCF for `rho 1{z < r_k}` (the
  mask's low `k` bits as threshold) serves every interval start `a_i`: with
  `u = x_hat_k - r_k (mod 2^k)` and `z_i = x_hat_k - a_i (mod 2^k)`,
  `1{u < a_i} = 1{z_i < r_k} - 1{x_hat_k < r_k} + 1{x_hat_k < a_i}` (the
  interval-containment identity of Boyle et al. 2021). The key is that DCF
  plus shares of `r` and `rho`, independent of the interval count `m`.
- Unlike FuseFSS, which looks up the coefficients of `P_i(x)` and evaluates
  them by Horner's rule with Beaver multiplications, the lookup returns the
  coefficients of `P_i(x_hat - r)` as a polynomial in the public `x_hat`
  (the spline-gate encoding of Boyle et al. 2021, Sec. 4.2). The output
  `y = sum_j x_hat^j v_{i*, j}` is then local: the gate costs the opening of
  `x_hat` and one truncation, with no Beaver multiplications.
- `spline_gate`: the online protocol, `fusefss_spec`: the public partitions
  and fitted coefficients for GELU, SiLU and nExp.

Interval selection uses the low `k = nbits` bits of `x_hat`, so it is exact
for `|x| < 2^(k-1)` (input range `2^(input_bits)` at `f` fractional bits); the
polynomial uses the full 64-bit `x_hat`, so the result is exact ring arithmetic
on the fixed-point coefficients. Like every LUT mode, inputs outside the
documented range return wrong values silently.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _aes128_prg4_jax
from prix.fss.primitives import _chacha_block
from prix.fss.primitives import _chacha_rounds
from prix.fss.primitives import _cw_pack
from prix.fss.primitives import _cw_unpack
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _prg4
from prix.fss.primitives import _smask
from prix.fss.primitives import _u64
from prix.fss.primitives import _use_aes_fss

VDCF_MAX_PAYLOAD = 3
# Lanes (elements x interval starts) per spline-evaluation pass; bounds the
# evaluation's working memory at roughly 100 B per lane.
_EVAL_LANES = 1 << 22
_VDCF_NONCE = 0x46434456  # ChaCha nonce "VDCF" (the tree uses "PRG4")
# AES-MMO domain tweaks XORed into the seed's high lane: inputs never collide
# with tree seeds except with negligible probability.
_VDCF_AES_TWEAKS = (0x5644434601000000, 0x5644434602000000)


def _vconvert(seed):
    """Expands tree seeds `(2, N)` to payload words `(wL, wR)`, each (N, 3)."""
    if _use_aes_fss():
        outs = []
        for tweak in _VDCF_AES_TWEAKS:
            lane = jax.lax.broadcasted_iota(jnp.int32, seed.shape, 0)
            tw = jnp.where(lane == 1, jnp.uint64(tweak), jnp.uint64(0))
            sL, _, vL, sR, _, vR = _aes128_prg4_jax(seed ^ tw)
            outs.append((sL[1], vL, sR[1], vR))
        (sL1, vL1, sR1, vR1), (_, vL2, _, vR2) = outs
        bc = functools.partial(jax.lax.bitcast_convert_type, new_dtype=DATATYPE)
        wL = jnp.stack([vL1, bc(sL1), vL2], axis=-1)
        wR = jnp.stack([vR1, bc(sR1), vR2], axis=-1)
        return wL, wR
    w = _chacha_block(seed, _VDCF_NONCE, _chacha_rounds())

    def word(i):
        return jax.lax.bitcast_convert_type(_u64(w[i], w[i + 1]), DATATYPE)

    wL = jnp.stack([word(0), word(2), word(4)], axis=-1)
    wR = jnp.stack([word(6), word(8), word(10)], axis=-1)
    return wL, wR


def _prg4_and_vconvert(seed):
    """Combines PRG4 tree expansion and VDCF conversion for `seed` (2, ...).

    Returns `(sL, tL, sR, tR, wL, wR)`.
    """
    sL, tL, _, sR, tR, _ = _prg4(seed, False)
    wL, wR = _vconvert(seed)
    return sL, tL, sR, tR, wL, wR


@_fss_jit(static_argnames=("nbits",), eager_aes=False)
def vdcf_gen_jit(alpha, beta, k0_0, k1_0, nbits: int):
    """Generates vector-payload DCF keys for `beta * 1{x < alpha}`.

    Args:
        alpha: (N,) uint64 thresholds in `[0, 2^nbits)`.
        beta: (N, p) int64 payloads, `p <= VDCF_MAX_PAYLOAD`.
        k0_0: (2, N) party 0 root seeds.
        k1_0: (2, N) party 1 root seeds.
        nbits: input bit-width.

    Returns:
        `(cw_all, v_cw_all, g_cw)` of shapes (nbits, 2, N), (nbits, N, p) and
        (N, p).
    """
    p = beta.shape[-1]
    s0 = _smask(k0_0, True)
    s1 = _smask(k1_0, True)
    t0 = jnp.zeros_like(alpha)
    t1 = jnp.ones_like(alpha)
    V = jnp.zeros(beta.shape, dtype=DATATYPE)

    def scan_lanes(carry, shift):
        s0, t0, s1, t1, V = carry
        alpha_i = (alpha >> shift) & jnp.uint64(1)
        go_right = alpha_i == jnp.uint64(1)
        gr = go_right[:, None]

        sL, tL, sR, tR, wL, wR = _prg4_and_vconvert(jnp.stack([s0, s1], axis=1))
        s0L, s1L = sL[:, 0], sL[:, 1]
        t0L, t1L = tL[0], tL[1]
        s0R, s1R = sR[:, 0], sR[:, 1]
        t0R, t1R = tR[0], tR[1]
        w0L, w1L = wL[0], wL[1]
        w0R, w1R = wR[0], wR[1]
        v0L, v0R = w0L[:, :p], w0R[:, :p]
        v1L, v1R = w1L[:, :p], w1R[:, :p]

        s_lose_0 = jnp.where(go_right, s0L, s0R)
        s_lose_1 = jnp.where(go_right, s1L, s1R)
        s_cw = s_lose_0 ^ s_lose_1

        t_cw_L = t0L ^ t1L ^ alpha_i ^ jnp.uint64(1)
        t_cw_R = t0R ^ t1R ^ alpha_i
        cw_packed = _cw_pack(s_cw, t_cw_L, t_cw_R, True)

        v0_lose = jnp.where(gr, v0L, v0R)
        v1_lose = jnp.where(gr, v1L, v1R)
        v0_keep = jnp.where(gr, v0R, v0L)
        v1_keep = jnp.where(gr, v1R, v1L)

        sign_t1 = jnp.where(t1 == jnp.uint64(1), jnp.int64(-1), jnp.int64(1))
        sign_t1 = sign_t1[:, None]
        target_lose = alpha_i.astype(DATATYPE)[:, None] * beta
        v_cw = sign_t1 * (target_lose - V - (v0_lose - v1_lose))
        V_next = V + (v0_keep - v1_keep) + sign_t1 * v_cw

        s0_keep = jnp.where(go_right, s0R, s0L)
        s1_keep = jnp.where(go_right, s1R, s1L)
        t0_keep = jnp.where(go_right, t0R, t0L)
        t1_keep = jnp.where(go_right, t1R, t1L)
        t_cw_keep = jnp.where(go_right, t_cw_R, t_cw_L)

        s0_next = s0_keep ^ jnp.where(t0 == jnp.uint64(1), s_cw, jnp.uint64(0))
        s1_next = s1_keep ^ jnp.where(t1 == jnp.uint64(1), s_cw, jnp.uint64(0))
        t0_next = t0_keep ^ (t0 & t_cw_keep)
        t1_next = t1_keep ^ (t1 & t_cw_keep)
        return (s0_next, t0_next, s1_next, t1_next, V_next), (cw_packed, v_cw)

    shifts = jnp.arange(nbits - 1, -1, -1, dtype=jnp.uint64)
    (_, _, _, t1_end, V_end), (cw_all, v_cw_all) = jax.lax.scan(
        scan_lanes, (s0, t0, s1, t1, V), shifts
    )
    sign_end = jnp.where(t1_end == jnp.uint64(1), jnp.int64(-1), jnp.int64(1))
    g_cw = sign_end[:, None] * (-V_end)
    return cw_all, v_cw_all, g_cw


@_fss_jit(static_argnames=("party_id", "nbits"), eager_aes=False)
def vdcf_eval_jit(x, s_init, cw_all, v_cw_all, g_cw, party_id: int, nbits: int):
    """Evaluates a vector-payload DCF on `x` (R * N,) uint64.

    The `N` keys are evaluated at `R` points each (`x` is point-major); each
    level's correction words are broadcast to the `R * N` lanes on the fly, so
    the keys are never materialized `R` times.

    Returns (R * N, p) additive shares with
    `share_0 + share_1 = beta 1{x < alpha}`.
    """
    p = g_cw.shape[-1]
    reps = x.shape[0] // g_cw.shape[0]

    def rep(a, axis):
        return a if reps == 1 else jnp.concatenate([a] * reps, axis=axis)

    s = _smask(rep(s_init, 1), True)
    t = jnp.full_like(x, jnp.uint64(party_id))
    acc = jnp.zeros((x.shape[0], p), dtype=DATATYPE)
    sign = jnp.int64(-1 if party_id == 1 else 1)

    def body(i, carry):
        s, t, acc = carry
        shift = jnp.uint64(nbits - 1) - i.astype(jnp.uint64)
        x_i = (x >> shift) & jnp.uint64(1)
        go_right = x_i == jnp.uint64(1)

        sL, tL, sR, tR, wL, wR = _prg4_and_vconvert(s)
        s_cw, t_cw_L, t_cw_R = _cw_unpack(rep(cw_all[i], 1), True)
        v_cw = rep(v_cw_all[i], 0)

        s_next_raw = jnp.where(go_right, sR, sL)
        t_next_raw = jnp.where(go_right, tR, tL)
        v_raw = jnp.where(go_right[:, None], wR[:, :p], wL[:, :p])
        t_cw = jnp.where(go_right, t_cw_R, t_cw_L)

        on = (t == jnp.uint64(1))[:, None]
        acc = acc + sign * (v_raw + jnp.where(on, v_cw, jnp.int64(0)))
        s_next = s_next_raw ^ jnp.where(t == jnp.uint64(1), s_cw, jnp.uint64(0))
        t_next = t_next_raw ^ (t & t_cw)
        return s_next, t_next, acc

    _, t_end, acc = jax.lax.fori_loop(0, nbits, body, (s, t, acc))
    on = (t_end == jnp.uint64(1))[:, None]
    return acc + sign * jnp.where(on, rep(g_cw, 0), jnp.int64(0))


def _binom_table(p):
    return [
        [math.comb(k, j) if j <= k else 0 for j in range(p)] for k in range(p)
    ]


def _wrap64(v):
    """Python int to the int64 ring representative of `v mod 2^64`."""
    v %= 1 << 64
    return v - (1 << 64) if v >= 1 << 63 else v


def spline_tables(offsets, coeffs):
    """Public lookup tables `(W, A_last)` of the single-key spline gate.

    Interval `i` evaluates `P_i(X) = sum_k C_{i,k} (X - O_i)^k`. With
    `X = x_hat - r`, its coefficients in `x_hat` are
    `v_{i,j} = sum_s A_{i,j,s} (-r)^s` where
    `A_{i,j,s} = sum_k C_{i,k} binom(k, j) binom(k - j, s) (-O_i)^(k-j-s)`
    (mod 2^64). Summation by parts over the interval indicators gives
    `v_{i*} = A_{m-1} rho + sum_{i >= 1} (A_{i-1} - A_i) q_i` with
    `q_i = rho 1{u < a_i}`.

    Args:
        offsets: (m,) int64 expansion points `O_i`.
        coeffs: (m, p) int64 coefficients `C_{i,k}`.

    Returns:
        `W` (m, p, p) int64 with `W[0] = 0` and `W[i] = A_{i-1} - A_i`, and
        `A_last` (p, p) int64, both indexed `[j, s]`.
    """
    offsets = np.asarray(offsets)
    coeffs = np.asarray(coeffs)
    m, p = coeffs.shape
    A = [[[0] * p for _ in range(p)] for _ in range(m)]
    for i in range(m):
        neg_o = -int(offsets[i])
        for j in range(p):
            for s_ in range(p - j):
                acc = 0
                for k in range(j + s_, p):
                    acc += (
                        int(coeffs[i, k])
                        * math.comb(k, j)
                        * math.comb(k - j, s_)
                        * neg_o ** (k - j - s_)
                    )
                A[i][j][s_] = acc
    W = np.zeros((m, p, p), dtype=np.int64)
    for i in range(1, m):
        for j in range(p):
            for s_ in range(p):
                W[i, j, s_] = _wrap64(A[i - 1][j][s_] - A[i][j][s_])
    a_last = np.array(
        [[_wrap64(v) for v in row] for row in A[m - 1]], dtype=np.int64
    )
    return W, a_last


def _rho(r, p):
    """`(1, -r, r^2, ...)` (N, p) for masks `r` (N,) int64."""
    neg = -r
    pows = [jnp.ones_like(r)]
    for _ in range(1, p):
        pows.append(pows[-1] * neg)
    return jnp.stack(pows, axis=-1)


@_fss_jit(static_argnames=("nbits", "p"), eager_aes=False)
def spline_gen_jit(r, k0_0, k1_0, nbits: int, p: int):
    """Dealer key generation for one spline gate per element.

    Args:
        r: (N,) int64 input masks.
        k0_0: (2, N) party 0 DCF root seeds.
        k1_0: (2, N) party 1 DCF root seeds.
        nbits: comparison bit-width `k`.
        p: payload width (`degree + 1`).

    Returns:
        `(rho, cw_all, v_cw_all, g_cw)`: the payload `rho = (1, -r, r^2, ...)`
        (N, p) (to be secret-shared) and the `N` vector-DCF keys for
        `rho 1{z < r mod 2^k}`.
    """
    mask = jnp.uint64((1 << nbits) - 1) if nbits < 64 else ~jnp.uint64(0)
    r_k = jax.lax.bitcast_convert_type(r, jnp.uint64) & mask
    rho = _rho(r, p)
    cw_all, v_cw_all, g_cw = vdcf_gen_jit(r_k, rho, k0_0, k1_0, nbits)
    return rho, cw_all, v_cw_all, g_cw


@_fss_jit(static_argnames=("party_id", "nbits"), eager_aes=False)
def spline_eval_jit(
    x_hat,
    rho_sh,
    s_init,
    cw_all,
    v_cw_all,
    g_cw,
    starts,
    W,
    a_last,
    party_id: int,
    nbits: int,
):
    """Local spline evaluation from the opened `x_hat` (N,) int64.

    Evaluates the gate's one vector DCF at the `m` points
    `z_i = x_hat - a_i (mod 2^k)` (`a_0 = 0`) a group at a time, forms
    shares of `q_i = rho 1{u < a_i}` and of the active interval's
    coefficients `v_{i*}` (`spline_tables`), then Horner in the public
    `x_hat`.

    Returns (N,) int64 shares of `P_{i*}(x)` at the coefficient scale.
    """
    mask = jnp.uint64((1 << nbits) - 1) if nbits < 64 else ~jnp.uint64(0)
    xk = jax.lax.bitcast_convert_type(x_hat, jnp.uint64) & mask

    n = xk.shape[0]

    def dcf(z):  # z (R, N) -> (R, N, p)
        out = vdcf_eval_jit(
            z.reshape(-1), s_init, cw_all, v_cw_all, g_cw, party_id, nbits
        )
        return out.reshape(z.shape[0], n, -1)

    d0 = dcf(xk[None])[0]  # rho 1{x_hat < r}

    # The m - 1 nonzero starts in groups of `g` per step: one DCF pass over
    # g * N lanes (at most `_EVAL_LANES`), so memory stays O(g N).
    m1 = starts.shape[0] - 1
    g = max(1, min(m1, _EVAL_LANES // max(n, 1)))
    steps = -(-m1 // g)
    pad = steps * g - m1  # padded starts a = 0 with W = 0 contribute 0
    a_grp = jnp.pad(starts[1:], (0, pad)).reshape(steps, g)
    w_grp = jnp.pad(W[1:], ((0, pad), (0, 0), (0, 0)))
    w_grp = w_grp.reshape(steps, g, *W.shape[1:])

    def step(e, a_w):
        a, w = a_w  # (g,), (g, p, p)
        below = (xk[None, :] < a[:, None]).astype(DATATYPE)  # 1{x_hat < a_i}
        z = (xk[None, :] - a[:, None]) & mask
        q = dcf(z) - d0[None] + below[:, :, None] * rho_sh[None]
        return e + jnp.einsum("gns,gjs->nj", q, w), None

    e0 = jnp.einsum("ns,js->nj", rho_sh, a_last)
    e, _ = jax.lax.scan(step, e0, (a_grp, w_grp))
    y = e[:, -1]
    for j in range(e.shape[-1] - 2, -1, -1):  # Horner in the public x_hat
        y = y * x_hat + e[:, j]
    return y


# ------------------------------------------------------------------------------
# Public spline specifications.
# ------------------------------------------------------------------------------


def _gelu(x):
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _fit(fn, a, b, degree):
    """Near-minimax fit of `fn` on `[a, b]` in powers of `z = x - a`.

    Least squares on 256 Chebyshev nodes; local coefficients keep the
    fixed-point rounding error at `O(2^-scale (b - a)^k)` per term.
    """
    k = np.arange(256)
    t = np.cos(np.pi * (k + 0.5) / 256)
    xs = 0.5 * (a + b) + 0.5 * (b - a) * t
    poly = np.polynomial.Polynomial.fit(
        xs - a, fn(xs), degree, domain=[0.0, b - a]
    )
    return poly.convert().coef  # ascending powers of (x - a)


def _edges(fn_name, params, f):
    """Interior breakpoints, rounded to the fixed-point grid."""
    m_in = int(params["intervals"])
    bound = float(params["bound"])
    d = int(params["degree"])
    if fn_name in ("gelu", "silu", "erf", "sigmoid", "tanh"):
        if m_in % 2:
            raise ValueError(f"functions.{fn_name}.intervals must be even")
        if fn_name == "gelu":
            fn = _gelu
        elif fn_name == "silu":
            fn = _silu
        elif fn_name == "erf":
            from scipy.special import erf

            fn = erf
        elif fn_name == "sigmoid":
            fn = _sigmoid
        else:
            fn = np.tanh

        grid = np.linspace(-bound, bound, 4097)
        dx = grid[1] - grid[0]
        deriv = fn(grid)
        for _ in range(d + 1):
            deriv = np.gradient(deriv, dx)
        density = (np.abs(deriv) + 1e-4) ** (1.0 / (d + 1))
        cdf = np.cumsum(density) - density[0]
        cdf = cdf / cdf[-1]
        u = np.linspace(0.0, 1.0, m_in + 1)
        edges = np.interp(u, cdf, grid)
        edges = 0.5 * (edges - edges[::-1])
    elif fn_name == "exp":
        # nExp: widths grow as exp(-x / 3), which equalizes the degree-2 error
        # term h^3 exp(x) across [-bound, 0].
        u = np.linspace(np.exp(-bound / 3.0), 1.0, m_in + 1)
        edges = 3.0 * np.log(u)
        edges[0], edges[-1] = -bound, 0.0
    else:
        raise ValueError(f"no FuseFSS spline for {fn_name!r}")
    return np.round(edges * (1 << f)) / (1 << f)


def _pieces(fn_name, params, f):
    """Pieces `[(start, origin, coef), ...]`: `P(x) = sum_k coef_k (x - o)^k`.

    `start = -inf` marks the piece that wraps through `-2^(input_bits)`.
    """
    d = int(params["degree"])
    edges = _edges(fn_name, params, f)
    lo, hi = float(edges[0]), float(edges[-1])
    if fn_name in ("gelu", "silu"):
        fn = _gelu if fn_name == "gelu" else _silu
        tail_lo = np.zeros(1)  # x < -bound: 0
        tail_hi = np.array([hi, 1.0])  # x >= bound: x
    elif fn_name == "sigmoid":
        fn = _sigmoid
        tail_lo = np.zeros(1)  # x < -bound: 0
        tail_hi = np.array([1.0])  # x >= bound: 1
    elif fn_name == "tanh":
        fn = np.tanh
        tail_lo = np.array([-1.0])  # x < -bound: -1
        tail_hi = np.array([1.0])  # x >= bound: 1
    elif fn_name == "erf":
        from scipy.special import erf

        fn = erf
        tail_lo = np.array([-1.0])  # x < -bound: -1
        tail_hi = np.array([1.0])  # x >= bound: 1
    else:
        fn = np.exp
        tail_lo = np.zeros(1)  # x < -bound: 0
        tail_hi = np.array([1.0])  # x >= 0 (out of domain): exp(0)
    pieces = [(-np.inf, lo, tail_lo)]
    pieces += [
        (edges[i], edges[i], _fit(fn, edges[i], edges[i + 1], d))
        for i in range(len(edges) - 1)
    ]
    pieces.append((hi, hi, tail_hi))
    return pieces


@functools.lru_cache(maxsize=64)
def _spec_cached(fn_name, items, precision_bits):
    params = dict(items)
    f = int(precision_bits)
    d = int(params["degree"])
    if not 1 <= d <= VDCF_MAX_PAYLOAD - 1:
        raise ValueError(
            f"functions.{fn_name}.degree must be in [1, "
            f"{VDCF_MAX_PAYLOAD - 1}], got {d}"
        )
    in_bits = int(params["input_bits"])
    nbits = f + in_bits + 1
    if nbits > 64:
        raise ValueError(f"f + input_bits + 1 = {nbits} exceeds 64")
    scale = d * f + int(params["coeff_bits"])  # coefficient scale F
    if scale > 61:
        raise ValueError(f"coefficient scale {scale} exceeds 61 bits")
    half = 1 << (nbits - 1)
    starts, offsets, coeffs = [], [], []
    for start, origin, coef in _pieces(fn_name, params, f):
        o_int = int(round(origin * (1 << f)))
        if not -half <= o_int < half:
            raise ValueError(f"functions.{fn_name}.bound exceeds 2^input_bits")
        s_int = -half if np.isinf(start) else o_int
        row = [0] * (d + 1)
        for k, c in enumerate(coef[: d + 1]):
            # C_k = round(c_k 2^(F - k f)): sum_k C_k (X - O)^k = P(x) 2^F.
            row[k] = int(round(float(c) * 2.0 ** (scale - k * f)))
        starts.append(s_int % (1 << nbits))
        offsets.append(o_int)
        coeffs.append(row)
    order = np.argsort(np.array(starts, dtype=np.uint64))
    starts = np.array(starts, dtype=np.uint64)[order]
    offsets = np.array(offsets, dtype=np.int64)[order]
    coeffs = np.array(coeffs, dtype=np.int64)[order]
    if starts[0] != 0:
        raise ValueError(f"{fn_name}: partition must have a start at 0")
    return starts, offsets, coeffs, nbits, scale


SPEC_KEYS = ("degree", "intervals", "bound", "input_bits", "coeff_bits")


def spec_args(fn_name, params, precision_bits):
    """Plain scalar arguments that identify a spline gate (dealer requests)."""
    return (
        str(fn_name),
        int(params["degree"]),
        int(params["intervals"]),
        float(params["bound"]),
        int(params["input_bits"]),
        int(params["coeff_bits"]),
        int(precision_bits),
    )


def fusefss_spec(fn_name, params, precision_bits):
    """Returns `(starts, offsets, coeffs, nbits, scale)` for a spline gate."""
    items = tuple((k, params[k]) for k in SPEC_KEYS)
    return _spec_cached(fn_name, items, int(precision_bits))


def spec_from_args(
    fn_name, degree, intervals, bound, input_bits, coeff_bits, f
):
    """Inverse of `spec_args`: the gate's public partition and coefficients."""
    vals = (degree, intervals, bound, input_bits, coeff_bits)
    params = dict(zip(SPEC_KEYS, vals, strict=True))
    return fusefss_spec(fn_name, params, f)


def spline_key_bits(n, p, nbits):
    """One party's key size in bits for `n` gates (128-bit seeds).

    One vector DCF of `nbits` levels (a seed CW and `p` value CWs per level,
    `p` final CWs) plus shares of the input mask and of `rho`; independent of
    the interval count.
    """
    per_dcf = nbits * 128 + (nbits + 1) * p * 64
    return n * (per_dcf + (1 + p) * 64)


@functools.lru_cache(maxsize=64)
def _tables_cached(fn_name, *args):
    _, offsets, coeffs, _, _ = spec_from_args(fn_name, *args)
    return spline_tables(offsets, coeffs)


def params_from_cfg(fcfg):
    """Spline parameters from a `cfg.functions.<fn>` node (`spline_*` keys)."""
    return {k: getattr(fcfg, f"spline_{k}") for k in SPEC_KEYS}


def spline_gate(x, fn_name, params):
    """Evaluates the FuseFSS spline gate for `fn_name` on `Array` `x`.

    - Round 1: open `x_hat = x + r_in` (8 B/elem); evaluate the gate's vector
      DCF at the `m` interval starts and the polynomial in `x_hat` locally.
    - Truncation by `scale - f` (`x.egk_trunc_pr`, SIGMA's ARS under `fss`).
    """
    from prix.array import Array
    from prix.array import Ptype
    from prix.provider import get_default_provider

    f = int(x.precision)
    starts, offsets, coeffs, nbits, scale = fusefss_spec(fn_name, params, f)
    shape = x.size()
    flat = x.share.reshape(-1)
    if int(flat.size) == 0:
        return x.clone()
    W, a_last = _tables_cached(fn_name, *spec_args(fn_name, params, f)[1:])
    party_id = comm.get().get_rank()
    r_sh, rho_sh, s_init, cw_all, v_cw_all, g_cw = (
        get_default_provider().generate_spline_key(
            tuple(shape), *spec_args(fn_name, params, f), device=x.device
        )
    )
    x_hat = comm.get().all_reduce(flat + r_sh.reshape(-1), op="sum")
    y = spline_eval_jit(
        x_hat,
        rho_sh,
        s_init,
        cw_all,
        v_cw_all,
        g_cw,
        jnp.asarray(starts),
        jnp.asarray(W),
        jnp.asarray(a_last),
        party_id,
        nbits,
    )
    out = Array.from_shares(
        y.reshape(shape), precision=f, device=x.device, ptype=Ptype.arithmetic
    )
    return out.egk_trunc_pr(62, scale - f)

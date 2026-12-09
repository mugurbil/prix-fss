#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Grotto (Storrier et al., CCS 2023) piece selection for PriX spline gates.

`encoder.spline_selector: "grotto"` evaluates the same pieces, tables and
output scale as the `spline` gate (`prix.fss.spline`), but selects the active
piece the way Grotto does: with one DPF instead of one vector DCF.

- Dealer: a mask `r`, one `k`-level DPF key for the point `r_k` (the mask's
  index bits, as in `spline_gen_jit`), and a correlation for the
  sign-corrected product: uniform `V`, `W_0..W_{p-1}` and shares of
  `rho = (1, -r_p, r_p^2)`, `rho_s W_s`, `rho_s V` and `rho_s V W_s`.
- Round 1 (8 B/elem): open `x_hat = x + r`. Locally, Grotto's prefix parity
  (`dpf_eval_lt_jit`) gives XOR shares of `b_i = 1{z_i < r_k}` at the gate's
  `m` public points `z_i = (x_hat >> s) - a_i`. Sorted by `z_i`, the bits are
  `1...10...0`, so `q_c = b_(c-1) ^ b_(c)` is one-hot in the count `c` of
  ones. Each count `c` fixes every `b_i`, hence the spline's coefficient
  matrix `A_c` (public given `x_hat`); signed extension of `q` gives shares of
  `v = sigma` and `w_s = sigma * sum_j x_hat^j A_c[j, s]` for one unknown sign
  `sigma = +-1`.
- Round 2 (8 (1 + p) B/elem): open `v + V` and `w + W`; then
  `y = sum_s rho_s (v_hat - V)(w_hat_s - W_s) = sum_s rho_s sigma^2 M_s` is
  local. It equals the spline gate's output exactly (mod 2^64).

Grotto calls the sign-correction round inherent to DPFs with one-bit outputs
(Section 8); the spline gate's vector-DCF payload removes it.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.fss.comparisons import _dpf_eval_lt_batched_soa
from prix.fss.comparisons import _dpf_eval_lt_prefix_soa
from prix.fss.comparisons import dpf_eval_lt_jit
from prix.fss.comparisons import dpf_gen_jit
from prix.fss.primitives import DATATYPE
from prix.fss.primitives import _fss_eval_lanes
from prix.fss.primitives import _fss_jit
from prix.fss.primitives import _static_prefix_plan
from prix.fss.primitives import _u64_mask
from prix.fss.primitives import _use_aes_fss
from prix.fss.primitives import _use_metal_fss
from prix.fss.primitives import metal_min_elems


def tuple_words(p: int) -> int:
    """Words of the sign-corrected product correlation per element.

    Layout: `V`, `W_0..W_{p-1}`, `rho_1..rho_{p-1}`, `rho_s W_s` (s >= 1),
    `rho_s V` (s >= 1), `rho_s V W_s` (s >= 0); `rho_0 = 1`.
    """
    return 5 * int(p) - 2


def grotto_key_bits(n, p, nbits):
    """One party's key size in bits for `n` gates (128-bit seeds).

    A `nbits`-level DPF (two 64-bit correction words per level), plus shares
    of the input mask and of the product correlation; independent of the
    number of pieces.
    """
    return n * (int(nbits) * 128 + (1 + tuple_words(p)) * 64)


def _index_mask(nbits: int):
    return _u64_mask(nbits)


@_fss_jit(
    static_argnames=("nbits", "p", "index_shift", "poly_shift", "poly_nbits"),
    eager_aes=False,
)
def grotto_gen_jit(
    r,
    k0_0,
    k1_0,
    v_mask,
    w_mask,
    nbits: int,
    p: int,
    index_shift: int = 0,
    poly_shift: int = 0,
    poly_nbits: int = 64,
):
    """Dealer key generation for one Grotto-selected spline gate per element.

    Args:
        r: (N,) int64 input masks.
        k0_0: (2, N) party 0 DPF root seeds.
        k1_0: (2, N) party 1 DPF root seeds.
        v_mask: (N,) int64 uniform mask `V` of the opened sign.
        w_mask: (p, N) int64 uniform masks `W_s` of the opened coefficients.
        nbits: comparison bit-width `k`.
        p: payload width (`degree + 1`).
        index_shift: coarse index shift `f - eff_frac`.
        poly_shift: shift for reduced-precision polynomial evaluation.
        poly_nbits: bit-width for reduced-precision polynomial evaluation.

    Returns:
        `(cw_all, t_plain)`: the DPF correction words for the point `r_k` and
        the product correlation (`tuple_words(p)`, N) to be secret-shared.
    """
    mask = _index_mask(nbits)
    r_u = jax.lax.bitcast_convert_type(r, jnp.uint64)
    if poly_shift > 0:
        r_k = (r_u >> jnp.uint64(index_shift)) & mask
        p_mask = _index_mask(poly_nbits)
        r_poly = jax.lax.bitcast_convert_type(
            (r_u >> jnp.uint64(poly_shift)) & p_mask, DATATYPE
        )
    else:
        r_idx = (r >> jnp.int64(index_shift)) if index_shift > 0 else r
        r_k = jax.lax.bitcast_convert_type(r_idx, jnp.uint64) & mask
        r_poly = r
    neg = -r_poly
    rho = [jnp.ones_like(r_poly)]
    for _ in range(1, p):
        rho.append(rho[-1] * neg)
    rows = [v_mask] + [w_mask[s] for s in range(p)]
    rows += rho[1:]
    rows += [rho[s] * w_mask[s] for s in range(1, p)]
    rows += [rho[s] * v_mask for s in range(1, p)]
    rows += [rho[s] * v_mask * w_mask[s] for s in range(p)]
    cw_all = dpf_gen_jit(r_k, k0_0, k1_0, nbits)
    return cw_all, jnp.stack(rows, axis=0)


@functools.lru_cache(maxsize=64)
def _cached_grotto_prefix_plan(starts_bytes: bytes, nbits: int):
    starts_np = np.frombuffer(starts_bytes, dtype=np.uint64).copy()
    return _static_prefix_plan(starts_np, int(nbits), int(nbits), leaf_cost=0.0)


@_fss_jit(
    static_argnames=(
        "party_id",
        "nbits",
        "index_shift",
        "poly_shift",
        "poly_nbits",
        "prefix_spec",
    ),
    eager_aes=False,
)
def _grotto_select_impl_jit(
    x_hat,
    s_init,
    cw_all,
    starts,
    W,
    W_lo,
    W_hi,
    a_last,
    party_id: int,
    nbits: int,
    index_shift: int,
    poly_shift: int,
    poly_nbits: int,
    prefix_spec,
    prefix_vals,
):
    mask = _index_mask(nbits)
    if poly_shift > 0:
        p_mask = _index_mask(poly_nbits)
        bias_u64 = jnp.uint64(1) << jnp.uint64(poly_shift + poly_nbits - 1)
        zh_u = jax.lax.bitcast_convert_type(x_hat, jnp.uint64) + bias_u64
        xk = (zh_u >> jnp.uint64(index_shift)) & mask
        xh_poly = jax.lax.bitcast_convert_type(
            (zh_u >> jnp.uint64(poly_shift)) & p_mask, DATATYPE
        )
    else:
        xh_idx = (x_hat >> jnp.int64(index_shift)) if index_shift > 0 else x_hat
        xk = jax.lax.bitcast_convert_type(xh_idx, jnp.uint64) & mask
        xh_poly = x_hat
    n = xk.shape[0]
    m = starts.shape[0]
    p = a_last.shape[-1]

    suffix = jnp.cumsum(W[::-1], axis=0)[::-1]
    b_tab = a_last[None] + jnp.concatenate(
        [suffix, jnp.zeros((1, *a_last.shape), dtype=DATATYPE)], axis=0
    )
    sign = jnp.int64(1 - 2 * int(party_id))
    first = jnp.uint64(1 if int(party_id) == 0 else 0)

    def tile(xk_t, xh_t, s_t, cw_t):
        nt = xk_t.shape[0]
        pows = [jnp.ones_like(xh_t)]
        for _ in range(1, p):
            pows.append(pows[-1] * xh_t)
        pw = jnp.stack(pows, axis=-1)  # (nt, p)
        cnt = jnp.searchsorted(starts, xk_t, side="right")
        g0 = (pw[:, :, None] * b_tab[cnt]).sum(axis=1)
        z = (xk_t[None, :] - starts[:, None]) & mask  # (m, nt)
        if poly_shift > 0:
            below = (xk_t[None, :] < starts[:, None])[:, :, None, None]
            e = jnp.where(below, W_hi[:, None], W_lo[:, None])
            f_i = (pw[None, :, :, None] * e).sum(axis=2)
        else:
            f_i = (pw[None, :, :, None] * W[:, None, :, :]).sum(axis=2)
        if _use_aes_fss():
            # One call for all m points: shared prefixes expanded once.
            b = dpf_eval_lt_jit(
                z,
                s_t[:, None, :],
                cw_t[:, :, None, :],
                party_id,
                nbits,
                shared_prefix=True,
            )
        elif _use_metal_fss() and z.size >= metal_min_elems():
            b = dpf_eval_lt_jit(
                z, s_t[:, None, :], cw_t[:, :, None, :], party_id, nbits
            )
        elif prefix_spec is not None:
            b = _dpf_eval_lt_prefix_soa(
                xk_t,
                starts,
                s_t[0],
                s_t[1],
                cw_t[:, 0],
                cw_t[:, 1],
                party_id,
                nbits,
                False,
                prefix_spec,
                prefix_vals,
            )
        else:
            b = _dpf_eval_lt_batched_soa(
                z,
                s_t[0],
                s_t[1],
                cw_t[:, 0],
                cw_t[:, 1],
                party_id,
                nbits,
                False,
            )
        order = jnp.argsort(z, axis=0)
        b_s = jnp.take_along_axis(b, order, axis=0)
        f_s = jnp.take_along_axis(f_i, order[:, :, None], axis=0)
        mats = g0[None] + jnp.concatenate(
            [jnp.zeros((1, nt, p), dtype=DATATYPE), jnp.cumsum(f_s, axis=0)],
            axis=0,
        )  # (m + 1, nt, p): count c of ones -> M_c
        b_ext = jnp.concatenate(
            [
                jnp.full((1, nt), first, dtype=jnp.uint64),
                b_s,
                jnp.zeros((1, nt), dtype=jnp.uint64),
            ],
            axis=0,
        )
        q = (b_ext[:-1] ^ b_ext[1:]).astype(DATATYPE) * sign  # (m + 1, nt)
        return q.sum(axis=0), (q[:, :, None] * mats).sum(axis=0)

    if n == 0:
        return (
            jnp.zeros((0,), dtype=DATATYPE),
            jnp.zeros((0, p), dtype=DATATYPE),
        )
    tile_n = max(1, _fss_eval_lanes() // max(m, 1))
    if n <= tile_n:
        return tile(xk, xh_poly, s_init, cw_all)
    steps = -(-n // tile_n)
    pad = steps * tile_n - n
    xk_t = jnp.pad(xk, (0, pad)).reshape(steps, tile_n)
    xh_t = jnp.pad(xh_poly, (0, pad)).reshape(steps, tile_n)
    s_t = (
        jnp.pad(s_init, ((0, 0), (0, pad)))
        .reshape(2, steps, tile_n)
        .swapaxes(0, 1)
    )
    cw_t = jnp.moveaxis(
        jnp.pad(cw_all, ((0, 0), (0, 0), (0, pad))).reshape(
            cw_all.shape[0], 2, steps, tile_n
        ),
        2,
        0,
    )

    def scan_body(_, xs):
        return None, tile(*xs)

    _, (v_t, w_t) = jax.lax.scan(scan_body, None, (xk_t, xh_t, s_t, cw_t))
    return v_t.reshape(-1)[:n], w_t.reshape(-1, p)[:n]


def grotto_select_jit(
    x_hat,
    s_init,
    cw_all,
    starts,
    W,
    W_lo,
    W_hi,
    a_last,
    party_id: int,
    nbits: int,
    index_shift: int = 0,
    poly_shift: int = 0,
    poly_nbits: int = 64,
):
    """Round-1 local step: shares of `(v, w)` from the opened `x_hat` (N,).

    Uses the spline gate's index and polynomial coordinates
    (`spline_eval_jit`) and its public tables, so `sum_s rho_s v w_s` is the
    spline gate's output.

    Returns `v` (N,) and `w` (N, p) int64 shares.
    """
    from prix.encoder import cached_device_tree

    dev_ref = getattr(x_hat, "sharding", None)
    prefix_spec = None
    prefix_vals = None
    starts_np = None
    starts_bytes = None
    if (
        not _use_aes_fss()
        and not _use_metal_fss()
        and not isinstance(starts, jax.core.Tracer)
    ):
        starts_np = np.asarray(starts, dtype=np.uint64)
        starts_bytes = starts_np.tobytes()
        prefix_spec, pv_np = _cached_grotto_prefix_plan(
            starts_bytes, int(nbits)
        )
        if prefix_spec is not None:
            v0_lo, rest_v_lo, q_rem = pv_np
            prefix_vals = cached_device_tree(
                "grotto_prefix",
                (starts_bytes, int(nbits)),
                (
                    np.asarray(v0_lo, dtype=np.uint64),
                    tuple(np.asarray(v, dtype=np.uint64) for v in rest_v_lo),
                    np.asarray(q_rem, dtype=np.uint64),
                ),
                device=dev_ref,
            )
    if isinstance(starts, (jax.Array, jax.core.Tracer)):
        starts_jax = starts
    else:
        if starts_np is None:
            starts_np = np.asarray(starts, dtype=np.uint64)
            starts_bytes = starts_np.tobytes()
        starts_jax = cached_device_tree(
            "grotto_starts",
            starts_bytes,
            starts_np,
            device=dev_ref,
        )
    return _grotto_select_impl_jit(
        x_hat,
        s_init,
        cw_all,
        starts_jax,
        W,
        W_lo,
        W_hi,
        a_last,
        int(party_id),
        int(nbits),
        int(index_shift),
        int(poly_shift),
        int(poly_nbits),
        prefix_spec,
        prefix_vals,
    )


@jax.jit
def _combine_jit(v_hat, w_hat, t_sh, is_rank0):
    """Round-2 local step: shares of `sum_s rho_s (v_hat - V)(w_hat - W)_s`."""
    p = w_hat.shape[1]
    vw = v_hat[:, None] * w_hat  # (n, p)
    V = t_sh[0]
    Ws = t_sh[1 : 1 + p]
    rho = t_sh[1 + p : 2 * p]
    rW = t_sh[2 * p : 3 * p - 1]
    rV = t_sh[3 * p - 1 : 4 * p - 2]
    rVW = t_sh[4 * p - 2 : 5 * p - 2]
    y = jnp.where(is_rank0, vw[:, 0], jnp.int64(0))
    y = y - v_hat * Ws[0] - w_hat[:, 0] * V + rVW[0]
    for s in range(1, p):
        y = (
            y
            + vw[:, s] * rho[s - 1]
            - v_hat * rW[s - 1]
            - w_hat[:, s] * rV[s - 1]
            + rVW[s]
        )
    return y


def grotto_eval(
    flat,
    shape,
    spec,
    starts,
    W,
    W_lo,
    W_hi,
    a_last,
    nbits,
    index_shift,
    poly_shift,
    poly_nbits,
    device,
):
    """Online protocol on flat shares `flat` (N,); returns (N,) output shares.

    Two rounds: open `x_hat` (8 B/elem), then open `(v + V, w + W)`
    (8 (1 + p) B/elem). The output has the spline gate's scale.
    """
    from prix.dealer import get_dealer

    party_id = comm.get().get_rank()
    p = int(a_last.shape[-1])
    r_sh, s_init, cw_all, t_sh = get_dealer().generate_grotto_key(
        tuple(shape), *spec, device=device
    )
    x_hat = comm.get().all_reduce(flat + r_sh.reshape(-1), op="sum")
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        n = int(flat.size)
        comm.get().all_reduce(_MetaShare((n, 1 + p), np.int64), op="sum")
        return _MetaShare((n,), np.int64)
    from prix.encoder import cached_device_tree

    starts_np = np.asarray(starts, dtype=np.uint64)
    W_np = np.asarray(W)
    W_lo_np = np.asarray(W_lo)
    W_hi_np = np.asarray(W_hi)
    a_last_np = np.asarray(a_last)
    W_d, W_lo_d, W_hi_d, a_last_d = cached_device_tree(
        "grotto_tables",
        (
            tuple(spec),
            W_np.shape,
            W_np.tobytes(),
            W_lo_np.tobytes(),
            W_hi_np.tobytes(),
            a_last_np.tobytes(),
        ),
        (W_np, W_lo_np, W_hi_np, a_last_np),
        device=device,
    )
    # Pass host `starts_np` so `grotto_select_jit` builds the prefix-plan cache
    # key without a D2H sync (it device-caches `starts_jax` internally).
    v, w = grotto_select_jit(
        x_hat,
        s_init,
        cw_all,
        starts_np,
        W_d,
        W_lo_d,
        W_hi_d,
        a_last_d,
        party_id,
        nbits,
        index_shift,
        poly_shift,
        poly_nbits,
    )
    masked = jnp.concatenate(
        [(v + t_sh[0])[:, None], w + t_sh[1 : 1 + p].T], axis=1
    )
    opened = comm.get().all_reduce(masked, op="sum")
    return _combine_jit(opened[:, 0], opened[:, 1:], t_sh, party_id == 0)

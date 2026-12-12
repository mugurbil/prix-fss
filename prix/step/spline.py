#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""N-party Step Spline Gate protocols over Z_{2^64} (N >= 2, 0 PRGs).

Combines FuseFSS/SplineX Chebyshev piece-independent spline polynomials with
weighted chunk-sum Step protocols sharing one CDF per element across all T
cutpoints:

- `step_spline_f2_gate` (Protocol Pi^F2_Spline, 3 rounds, exact):
  Realizes standard deterministic security for any N >= 2 with zero local
  input shifts. Round 1 opens `c = x + r`; Round 2 reveals compact `r2_bits`
  block sums over a shared CDF; Round 3 evaluates bit-packed F2 LUTs and
  XOR-opens blinded threshold bits; local assembly emits the polynomial output
  and, optionally, the exact derivative share at zero extra communication.
- `step_spline_2r_gate` (Protocol Pi^2r_Spline, 2r, `truncation == "prob"`):
  Targets Curl's cutoff-revealing functionality via coarse cutpoint indexing,
  folding signed indicator products directly into Round-2 Step comparison
  tables over 2 wide chunks (L_0 = 2, 2 bits/cutpoint) and natively consuming
  untruncated deferred matmul outputs (`s_in > 0`).
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from prix import protocols
import prix.communicator as comm
from prix.communicator.bits import _unpack_bits_1d_jit
from prix.communicator.bits import reveal_packed_mod
from prix.config import cfg
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.encoder import DATATYPE
from prix.encoder import replicated_device
from prix.encoder import to_jax
from prix.fss import spline as fss_spline
from prix.step import lut2r as step_lut2r
from prix.step import sum_kernels

STEP_SPLINE_FNS = frozenset({"gelu", "silu", "sigmoid", "tanh", "erf", "exp"})
STEP_SPLINE_POWER_FNS = frozenset({"reciprocal", "reciprocal_ge1", "inv_sqrt"})

_DEFAULT_BOUNDS = {
    "gelu": 4.0,
    "silu": 8.0,
    "sigmoid": 6.0,
    "tanh": 6.0,
    "erf": 4.0,
    "exp": 12.0,
}

_DEFAULT_INTERVALS = {
    "gelu": 16,
    "silu": 24,
    "sigmoid": 16,
    "tanh": 16,
    "erf": 16,
    "exp": 24,
}


def default_step_spline_params(
    fn_name: str, fcfg, *, prob: bool | None = None
) -> dict:
    """Resolve spline parameters for `method: step_spline` from `fcfg`."""
    if fn_name not in STEP_SPLINE_FNS:
        raise ValueError(
            f"step_spline supports {sorted(STEP_SPLINE_FNS)}, got {fn_name!r}"
        )
    f = int(cfg.encoder.precision_bits)
    is_prob = (
        (str(getattr(cfg.encoder, "truncation", "")) == "prob")
        if prob is None
        else bool(prob)
    )

    def _opt_int(attr, default):
        v = getattr(fcfg, attr, None)
        return int(default) if v is None else int(v)

    def _opt_float(attr, default):
        v = getattr(fcfg, attr, None)
        return float(default) if v is None else float(v)

    bound = _opt_float("spline_bound", _DEFAULT_BOUNDS[fn_name])
    in_bits = _opt_int("spline_input_bits", 12)
    # `default.yaml` sets `spline_degree: 2` for FSS; step_spline uses deg-1.
    intervals = _opt_int("spline_intervals", _DEFAULT_INTERVALS[fn_name])
    coeff_bits = _opt_int("spline_coeff_bits", 8)
    raw_fb = getattr(fcfg, "spline_frac_bits", None)
    frac_bits = (6 if is_prob else f) if raw_fb is None else int(raw_fb)
    if not is_prob and frac_bits < f:
        frac_bits = f
    raw_pb = getattr(fcfg, "spline_poly_bits", None)
    poly_bits = f if raw_pb is None else int(raw_pb)
    return {
        "degree": 1,
        "intervals": intervals,
        "bound": bound,
        "input_bits": in_bits,
        "coeff_bits": coeff_bits,
        "frac_bits": min(f, frac_bits),
        "poly_bits": min(f, poly_bits),
    }


def _to_i64(val: int) -> int:
    u = int(val) & ((1 << 64) - 1)
    return u - (1 << 64) if u >= (1 << 63) else u


@functools.lru_cache(maxsize=128)
def _step_spline_spec_cached(
    fn_name: str, items: tuple, precision_bits: int, s_out: int
):
    """Build telescoping spline breakpoints and `Z_{2^64}` line params."""
    params = dict(items)
    f = int(precision_bits)
    s_o = int(s_out)
    in_bits = int(params["input_bits"])
    eff_frac = min(f, int(params["frac_bits"]))
    scale = f + s_o
    if scale > 60:
        raise ValueError(f"step_spline target scale {scale} exceeds 60 bits")
    index_shift = f - eff_frac
    cmp_nbits = eff_frac + in_bits + 2
    if cmp_nbits > 62:
        raise ValueError(
            f"step_spline cmp_nbits={cmp_nbits} exceeds safe 62-bit limit"
        )

    pieces = fss_spline._pieces(fn_name, params, f, eff_frac, out_scale=1.0)
    t_cnt = len(pieces) - 1
    tau_ints = []
    a0_list = []
    a1_list = []
    for idx, (st, orig, coef) in enumerate(pieces):
        if idx > 0:
            tau_ints.append(int(round(float(st) * float(1 << eff_frac))))
        o_int = int(round(float(orig) * float(1 << f)))
        c0_f = float(coef[0])
        c1_f = float(coef[1]) if len(coef) > 1 else 0.0
        q0 = int(round(c0_f * float(1 << scale)))
        q1 = int(round(c1_f * float(1 << (scale - f))))
        a0_list.append(_to_i64(q0 - q1 * o_int))
        a1_list.append(_to_i64(q1))

    if len(set(tau_ints)) != len(tau_ints) or any(
        tau_ints[i] >= tau_ints[i + 1] for i in range(t_cnt - 1)
    ):
        raise ValueError(f"Non-monotonic breakpoints for {fn_name}: {tau_ints}")

    da0 = [_to_i64(a0_list[t] - a0_list[t + 1]) for t in range(t_cnt)]
    da1 = [_to_i64(a1_list[t] - a1_list[t + 1]) for t in range(t_cnt)]
    return (
        np.asarray(tau_ints, dtype=np.int64),
        np.asarray(da0, dtype=np.int64),
        np.asarray(da1, dtype=np.int64),
        int(a0_list[-1]),
        int(a1_list[-1]),
        cmp_nbits,
        index_shift,
        scale,
    )


def step_spline_poly_spec(
    fn_name: str, params: dict, precision_bits: int, s_out: int
):
    """Return `(tau, da0, da1, aT0, aT1, cmp_nbits, index_shift, scale)`."""
    items = tuple((k, params.get(k)) for k in fss_spline.SPEC_KEYS)
    return _step_spline_spec_cached(
        str(fn_name), items, int(precision_bits), int(s_out)
    )


def _best_f2_spline_blocks(chunks: tuple[int, ...], bit_cap: int):
    c_chunks = len(chunks)
    best = None
    best_key = None
    cur: list[int] = []

    def _dfs(u: int, used_bits: int):
        nonlocal best, best_key
        if u == c_chunks:
            blocks = tuple(cur)
            bparams = sum_kernels._sum_block_params(blocks, "ltz")
            l_ks = [bp[4] for bp in bparams]
            r2_bits = sum(l_ks)
            flb = sum(1 << lk for lk in l_ks)
            cls = sum_kernels._chunk_bitwidths(blocks, "ltz")
            cdf_w = sum_kernels._pack_chunks_by_width(chunks, cls)[-1]
            key = (r2_bits, flb, cdf_w, len(blocks))
            if best_key is None or key < best_key:
                best_key = key
                best = blocks
            return
        base_l = math.ceil(math.log2(u + 2))
        for tk in range(1, c_chunks - u + 1):
            lk = tk - 1 + base_l
            nb = used_bits + (1 << lk)
            if nb > bit_cap:
                break
            cur.append(tk)
            _dfs(u + tk, nb)
            cur.pop()

    _dfs(0, 0)
    return best


@functools.cache
def _resolve_step_spline_f2_layout_cached(
    nb: int, w_cap: int
) -> sum_kernels.SumLayout:
    """Cached F2 Step layout lookup keyed by `(nbits, w_cap)`."""
    span = nb - 1
    if span < 1 or nb > 62:
        raise ValueError(f"Unsupported nbits={nb} for Step Spline F2 layout")
    if not (1 <= w_cap <= 16):
        raise ValueError(f"max_chunk_bits must be in [1, 16], got {w_cap}")

    c_min = max(1, (span + w_cap - 1) // w_cap)
    for c_chunks in range(c_min, min(span, 14) + 1):
        w_lo, rem = divmod(span, c_chunks)
        chunks = (w_lo,) * (c_chunks - rem) + (w_lo + 1,) * rem
        for cap in (64, 128, 256):
            blocks = _best_f2_spline_blocks(chunks, cap)
            if blocks is not None:
                return sum_kernels._make_sum_layout("ltz", nb, chunks, blocks)
    raise ValueError(
        f"Failed to resolve Step Spline F2 layout for nbits={nb}, "
        f"max_chunk_bits={w_cap}"
    )


def resolve_step_spline_f2_layout(
    nbits: int, max_chunk_bits: int = 0
) -> sum_kernels.SumLayout:
    """Resolve shared-CDF F2 Step layout minimizing per-threshold cost."""
    w_cap = int(max_chunk_bits)
    if w_cap <= 0:
        w_cap = int(getattr(cfg.mpc, "cmp_chunk_bits", 0)) or 6
    return _resolve_step_spline_f2_layout_cached(int(nbits), w_cap)


def f2_spline_lut_packing(
    lay: sum_kernels.SumLayout, k_thresh: int
) -> tuple[int, int, int, int]:
    """Return `(f2_bits, f2_w1, per_word, n_f2_words)` for `k_thresh`."""
    f2_b = sum_kernels.f2_lut_bits(lay)
    f2_w1 = sum_kernels.f2_lut_words(lay)
    k_t = int(k_thresh)
    if f2_w1 == 1 and f2_b <= 64:
        per_w = 64 // f2_b
        n_words = (k_t + per_w - 1) // per_w
        return f2_b, f2_w1, per_w, n_words
    return f2_b, f2_w1, 1, k_t * f2_w1


def pack_f2_spline_luts_jax(f2_raw, f2_b: int, per_w: int, n_words: int):
    """Pack `(k_t, f2_w1, n)` uint64 F2 LUTs into `(n_words, n)` uint64."""
    k_t, f2_w1, n = f2_raw.shape
    if f2_w1 != 1 or per_w <= 1:
        return f2_raw.reshape(n_words, n)
    words = []
    for w_idx in range(n_words):
        t0 = w_idx * per_w
        t1 = min(k_t, t0 + per_w)
        acc = f2_raw[t0, 0]
        for s_idx in range(1, t1 - t0):
            acc = acc | (f2_raw[t0 + s_idx, 0] << jnp.uint64(s_idx * f2_b))
        words.append(acc)
    return jnp.stack(words, axis=0)


def pack_f2_spline_luts_np(f2_raw, f2_b: int, per_w: int, n_words: int):
    """NumPy version of `pack_f2_spline_luts_jax` for online server."""
    k_t, f2_w1, n = f2_raw.shape
    if f2_w1 != 1 or per_w <= 1:
        return np.ascontiguousarray(f2_raw.reshape(n_words, n), dtype=np.uint64)
    out = np.zeros((n_words, n), dtype=np.uint64)
    for t in range(k_t):
        w_idx = t // per_w
        slot = t % per_w
        if slot == 0:
            out[w_idx] = f2_raw[t, 0]
        else:
            out[w_idx] |= f2_raw[t, 0] << np.uint64(slot * f2_b)
    return out


def unpack_f2_spline_luts_jax(
    f2_packed, k_thresh: int, f2_b: int, f2_w1: int, per_w: int
):
    """Unpack `(n_words, n)` int64 F2 LUT shares to `(k_thresh, f2_w1, n)`."""
    n = int(f2_packed.shape[1])
    if f2_w1 != 1 or per_w <= 1:
        return f2_packed.reshape(int(k_thresh), f2_w1, n)
    p_u = jax.lax.bitcast_convert_type(f2_packed, jnp.uint64)
    mask_u = jnp.uint64((1 << f2_b) - 1) if f2_b < 64 else ~jnp.uint64(0)
    rows = []
    for t in range(int(k_thresh)):
        w_idx = t // per_w
        slot = t % per_w
        val = (
            (p_u[w_idx] >> jnp.uint64(slot * f2_b)) & mask_u
            if slot > 0
            else (p_u[w_idx] & mask_u)
        )
        rows.append(jax.lax.bitcast_convert_type(val, DATATYPE))
    return jnp.stack(rows, axis=0).reshape(int(k_thresh), 1, n)


@functools.cache
def resolve_step_spline_2r_layout(
    nbits: int,
    k_thresh: int,
    k_scales: int,
    max_chunk_bits: int = 0,
) -> sum_kernels.SumLayout:
    """Resolve shared-CDF 2-round Ring Step layout for `k_thresh` cutpoints."""
    nb = int(nbits)
    span = nb - 1
    if span < 1 or nb > 62:
        raise ValueError(f"Unsupported nbits={nb} for 2-round Step Spline")
    w_cap = int(max_chunk_bits)
    if w_cap <= 0:
        w_cap = 10
    if not (1 <= w_cap <= 16):
        raise ValueError(f"max_chunk_bits must be in [1, 16], got {w_cap}")

    kt = max(1, int(k_thresh))
    ks = max(1, int(k_scales))
    c_min = max(1, (span + w_cap - 1) // w_cap)
    best_lay = None
    best_cost = None
    for c_chunks in range(c_min, min(span, 14) + 1):
        w_lo, rem = divmod(span, c_chunks)
        chunks = (w_lo,) * (c_chunks - rem) + (w_lo + 1,) * rem
        blocks, _lmax, cdf_w, lut_w, _ = sum_kernels._best_blocks_for_chunks(
            chunks, "ltz", k_masks=kt, k_lut=kt * ks, base_words=ks
        )
        lay = sum_kernels._make_sum_layout("ltz", nb, chunks, blocks)
        online_bits = kt * lay.r2_bits
        # Weight online bytes lightly as tie-breaker alongside storage.
        stor_words = cdf_w + kt * ks * lut_w
        cost = (online_bits, stor_words, len(blocks))
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_lay = lay
    return best_lay


@functools.partial(
    jax.jit,
    static_argnames=("lay", "f2_b", "f2_w1", "per_w", "k_thresh", "is_rank0"),
)
def _spline_f2_r2_wire_jit(
    c,
    tau_i64,
    s_k,
    f2_packed,
    lay: sum_kernels.SumLayout,
    f2_b: int,
    f2_w1: int,
    per_w: int,
    k_thresh: int,
    is_rank0: bool,
):
    """Evaluate `k_thresh` F2 LUTs and pack XOR shares for Round 3."""
    c_in = c[None, :] - tau_i64[:, None]
    f2_unpacked = unpack_f2_spline_luts_jax(
        f2_packed, k_thresh, f2_b, f2_w1, per_w
    )
    return sum_kernels.sum_f2_output_xor_bits_packed(
        c_in, s_k, f2_unpacked, lay, is_rank0
    )


@functools.partial(
    jax.jit,
    static_argnames=("lay", "f2_b", "f2_w1", "per_w", "k_thresh", "is_rank0"),
)
def _spline_f2_r2_wire_ffi(
    c,
    tau_i64,
    s_k,
    f2_packed,
    lay: sum_kernels.SumLayout,
    f2_b: int,
    f2_w1: int,
    per_w: int,
    k_thresh: int,
    is_rank0: bool,
):
    n = int(c.shape[0])
    n_words = (int(k_thresh) * n + 63) // 64
    flags = jnp.asarray([f2_b, f2_w1, per_w, int(is_rank0)], dtype=DATATYPE)
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_spline_f2_r2_wire",
        jax.ShapeDtypeStruct((n_words,), DATATYPE),
        vmap_method="sequential",
    )(c, tau_i64, s_k, f2_packed, flags, meta)


def _spline_f2_r2_wire(
    c,
    tau_i64,
    s_k,
    f2_packed,
    lay: sum_kernels.SumLayout,
    f2_b: int,
    f2_w1: int,
    per_w: int,
    k_thresh: int,
    is_rank0: bool,
    *,
    sharded: bool = False,
):
    if not sharded and sum_kernels._step_sum_ffi_ok(lay):
        return _spline_f2_r2_wire_ffi(
            c,
            tau_i64,
            s_k,
            f2_packed,
            lay,
            f2_b,
            f2_w1,
            per_w,
            k_thresh,
            is_rank0,
        )
    return _spline_f2_r2_wire_jit(
        c, tau_i64, s_k, f2_packed, lay, f2_b, f2_w1, per_w, k_thresh, is_rank0
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "k_thresh",
        "a_last_0",
        "a_last_1",
        "is_rank0",
        "return_deriv",
    ),
)
def _spline_f2_assemble_jit(
    x_flat,
    c,
    r_sh,
    m_sh,
    rm_sh,
    z_packed,
    tau_i64,
    da0_i64,
    da1_i64,
    a_last_0: int,
    a_last_1: int,
    k_thresh: int,
    is_rank0: bool,
    return_deriv: bool,
):
    """Local telescoping spline assembly after Round-3 XOR open."""
    n = int(x_flat.shape[0])
    z = _unpack_bits_1d_jit(z_packed, k_thresh * n).reshape(k_thresh, n)
    sgn = jnp.int64(1) - jnp.int64(2) * z
    ct0 = da0_i64[:, None] + da1_i64[:, None] * c[None, :]
    z_da1_sum = jnp.sum(da1_i64[:, None] * z, axis=0)
    y = (
        jnp.int64(a_last_1) * x_flat
        - z_da1_sum * r_sh
        + jnp.sum(ct0 * sgn * m_sh, axis=0)
        + jnp.sum(da1_i64[:, None] * sgn * rm_sh, axis=0)
    )
    if is_rank0:
        y = jnp.int64(a_last_0) + y + jnp.sum(ct0 * z, axis=0)
    if not return_deriv:
        return y, None
    dy = jnp.sum(da1_i64[:, None] * sgn * m_sh, axis=0)
    if is_rank0:
        dy = jnp.int64(a_last_1) + z_da1_sum + dy
    return y, dy


@functools.partial(
    jax.jit,
    static_argnames=("a_last_0", "a_last_1", "is_rank0", "return_deriv"),
)
def _spline_f2_assemble_ffi(
    x_flat,
    c,
    r_sh,
    m_sh,
    rm_sh,
    z_packed,
    da0_i64,
    da1_i64,
    a_last_0: int,
    a_last_1: int,
    is_rank0: bool,
    return_deriv: bool,
):
    n = int(x_flat.shape[0])
    flags = jnp.asarray(
        [int(a_last_0), int(a_last_1), int(is_rank0), int(return_deriv)],
        dtype=DATATYPE,
    )
    y_out, dy_out = jax.ffi.ffi_call(
        "prix_step_spline_f2_assemble",
        (
            jax.ShapeDtypeStruct((n,), DATATYPE),
            jax.ShapeDtypeStruct((n if return_deriv else 0,), DATATYPE),
        ),
        vmap_method="sequential",
    )(x_flat, c, r_sh, m_sh, rm_sh, z_packed, da0_i64, da1_i64, flags)
    return y_out, (dy_out if return_deriv else None)


def _spline_f2_assemble(
    x_flat,
    c,
    r_sh,
    m_sh,
    rm_sh,
    z_packed,
    tau_i64,
    da0_i64,
    da1_i64,
    a_last_0: int,
    a_last_1: int,
    k_thresh: int,
    is_rank0: bool,
    return_deriv: bool,
    *,
    sharded: bool = False,
):
    if (
        not sharded
        and jax.default_backend() == "cpu"
        and sum_kernels.step_c_enabled()
        and sum_kernels.ensure_step_sum_ffi()
    ):
        return _spline_f2_assemble_ffi(
            x_flat,
            c,
            r_sh,
            m_sh,
            rm_sh,
            z_packed,
            da0_i64,
            da1_i64,
            a_last_0,
            a_last_1,
            is_rank0,
            return_deriv,
        )
    return _spline_f2_assemble_jit(
        x_flat,
        c,
        r_sh,
        m_sh,
        rm_sh,
        z_packed,
        tau_i64,
        da0_i64,
        da1_i64,
        a_last_0,
        a_last_1,
        k_thresh,
        is_rank0,
        return_deriv,
    )


@functools.partial(
    jax.jit, static_argnames=("c_nb", "shift_idx", "s_in", "is_rank0")
)
def _spline_2r_r1_prep_jit(
    c_open_or_cf,
    x_flat,
    r_sh,
    bw_sh,
    c_nb: int,
    shift_idx: int,
    s_in: int,
    is_rank0: bool,
):
    """Extract `c_f`, `c_eff`, `c_idx`, `x_f_sh`, `c_pl` after Round 1."""
    if s_in == 0:
        c_f = c_open_or_cf
        c_eff = c_f
        x_f_sh = x_flat
        c_pl = jnp.zeros_like(c_f)
    else:
        c_f, x_f_sh = step_lut2r._y0_trunc_post_reveal_jit(
            c_open_or_cf, r_sh, bw_sh, s_in, is_rank0
        )
        c_p_u = jax.lax.bitcast_convert_type(c_open_or_cf, jnp.uint64)
        c_pl = ((c_p_u >> jnp.uint64(63)) & jnp.uint64(1)).astype(DATATYPE)
        c_eff = c_f + (c_pl << jnp.int64(62 - s_in))
    c_f_u = jax.lax.bitcast_convert_type(c_f, jnp.uint64)
    c_idx_u = (c_f_u >> jnp.uint64(shift_idx)) & jnp.uint64((1 << c_nb) - 1)
    c_idx = jax.lax.bitcast_convert_type(c_idx_u, DATATYPE)
    return c_eff, c_idx, x_f_sh, c_pl


@functools.partial(
    jax.jit,
    static_argnames=(
        "lay",
        "k_thresh",
        "k_scales",
        "a_last_0",
        "a_last_1",
        "is_rank0",
        "chunk_size",
    ),
)
def _spline_2r_assemble_jit(
    c_eff,
    c_idx,
    c_pl,
    x_f_sh,
    neg_r_sh,
    bw_scaled_sh,
    s_cmp,
    blk_sh,
    tau_c_i64,
    da0_i64,
    da1_i64,
    lay: sum_kernels.SumLayout,
    k_thresh: int,
    k_scales: int,
    a_last_0: int,
    a_last_1: int,
    is_rank0: bool,
    chunk_size: int = 0,
):
    """Evaluate Round-2 Step comparison LUTs and assemble telescoping spline."""
    n = c_idx.shape[0]
    cdf_w = lay.cdf_words
    lw = lay.lut_words
    cols = k_scales + k_thresh * k_scales * lw
    sub_all = blk_sh[cdf_w : cdf_w + cols]
    m_blocks = len(lay.l_ks)
    one_r0 = jnp.int64(1) if is_rank0 else jnp.int64(0)
    nb_sh = jnp.uint64(lay.nbits - 1)
    bws_arr = bw_scaled_sh if k_scales == 3 else neg_r_sh

    def _one(ce_b, ci_b, cpl_b, xf_b, nr_b, bws_b, s_b, sub):
        n_b = ci_b.shape[0]
        q = sub[0]
        neg_r_q = sub[1]
        one_vec = jnp.full((n_b,), one_r0, dtype=DATATYPE)
        if k_scales == 3:
            bw_q = sub[2]
            alphas = jnp.stack([one_vec, nr_b, bws_b], axis=0)
            aqs = jnp.stack([q, neg_r_q, bw_q], axis=0)
            sign_pl = jnp.int64(1) - jnp.int64(2) * cpl_b
        else:
            alphas = jnp.stack([one_vec, nr_b], axis=0)
            aqs = jnp.stack([q, neg_r_q], axis=0)
            sign_pl = None

        acc = jnp.int64(a_last_1) * xf_b + (
            jnp.int64(a_last_0) if is_rank0 else jnp.int64(0)
        )
        if k_thresh > 8:
            lut_end = k_scales + k_thresh * k_scales * lw
            lut_3d = sub[k_scales:lut_end].reshape(k_thresh, k_scales * lw, n_b)

            def _step_t(acc_in, it):
                tau_t, d0_t, d1_t, s_t, lut_t = it
                c_t = ci_b - tau_t
                p_t = (
                    (jax.lax.bitcast_convert_type(c_t, jnp.uint64) >> nb_sh)
                    & jnp.uint64(1)
                ).astype(DATATYPE)
                vals = step_lut2r._eval_scaled_ltz_batched(
                    p_t, s_t, lut_t, lay, 0, alphas, aqs
                )
                ct0_t = d0_t + d1_t * ce_b
                acc_out = acc_in + ct0_t * vals[0] + d1_t * vals[1]
                if k_scales == 3:
                    acc_out = acc_out + (sign_pl * d1_t) * vals[2]
                return acc_out, None

            acc, _ = jax.lax.scan(
                _step_t,
                acc,
                (tau_c_i64, da0_i64, da1_i64, s_b, lut_3d),
            )
        else:
            for t in range(k_thresh):
                c_t = ci_b - tau_c_i64[t]
                p_t = (
                    (jax.lax.bitcast_convert_type(c_t, jnp.uint64) >> nb_sh)
                    & jnp.uint64(1)
                ).astype(DATATYPE)
                off_t = k_scales + t * k_scales * lw
                vals = step_lut2r._eval_scaled_ltz_batched(
                    p_t, s_b[t], sub, lay, off_t, alphas, aqs
                )
                ct0_t = da0_i64[t] + da1_i64[t] * ce_b
                acc = acc + ct0_t * vals[0] + da1_i64[t] * vals[1]
                if k_scales == 3:
                    acc = acc + (sign_pl * da1_i64[t]) * vals[2]
        return acc

    if chunk_size <= 0 or n <= chunk_size:
        return _one(
            c_eff, c_idx, c_pl, x_f_sh, neg_r_sh, bws_arr, s_cmp, sub_all
        )
    n_full = n // chunk_size
    tail = n % chunk_size
    n_main = n_full * chunk_size
    xs = (
        c_eff[:n_main].reshape((n_full, chunk_size)),
        c_idx[:n_main].reshape((n_full, chunk_size)),
        c_pl[:n_main].reshape((n_full, chunk_size)),
        x_f_sh[:n_main].reshape((n_full, chunk_size)),
        neg_r_sh[:n_main].reshape((n_full, chunk_size)),
        bws_arr[:n_main].reshape((n_full, chunk_size)),
        jnp.moveaxis(
            s_cmp[:, :, :n_main].reshape(
                (k_thresh, m_blocks, n_full, chunk_size)
            ),
            2,
            0,
        ),
        sub_all[:, :n_main].reshape((cols, n_full, chunk_size)).swapaxes(0, 1),
    )
    _, ys = jax.lax.scan(lambda _, it: (None, _one(*it)), None, xs)
    out = ys.reshape((n_main,))
    if tail > 0:
        res = _one(
            c_eff[n_main:],
            c_idx[n_main:],
            c_pl[n_main:],
            x_f_sh[n_main:],
            neg_r_sh[n_main:],
            bws_arr[n_main:],
            s_cmp[:, :, n_main:],
            sub_all[:, n_main:],
        )
        out = jnp.concatenate([out, res], axis=0)
    return out


@functools.partial(
    jax.jit,
    static_argnames=(
        "lay",
        "k_scales",
        "a_last_0",
        "a_last_1",
        "is_rank0",
    ),
)
def _spline_2r_assemble_ffi(
    c_eff,
    c_idx,
    c_pl,
    x_f_sh,
    neg_r_sh,
    bw_scaled_sh,
    s_cmp,
    blk_sh,
    tau_c_i64,
    da0_i64,
    da1_i64,
    lay: sum_kernels.SumLayout,
    k_scales: int,
    a_last_0: int,
    a_last_1: int,
    is_rank0: bool,
):
    n = int(c_idx.shape[0])
    bws_arr = bw_scaled_sh if int(k_scales) == 3 else neg_r_sh
    flags = jnp.asarray(
        [int(k_scales), int(a_last_0), int(a_last_1), int(is_rank0)],
        dtype=DATATYPE,
    )
    meta = jnp.asarray(sum_kernels._sum_layout_meta_np(lay))
    return jax.ffi.ffi_call(
        "prix_step_spline_2r_assemble",
        jax.ShapeDtypeStruct((n,), DATATYPE),
        vmap_method="sequential",
    )(
        c_eff,
        c_idx,
        c_pl,
        x_f_sh,
        neg_r_sh,
        bws_arr,
        s_cmp,
        blk_sh,
        tau_c_i64,
        da0_i64,
        da1_i64,
        flags,
        meta,
    )


def _spline_2r_assemble(
    c_eff,
    c_idx,
    c_pl,
    x_f_sh,
    neg_r_sh,
    bw_scaled_sh,
    s_cmp,
    blk_sh,
    tau_c_i64,
    da0_i64,
    da1_i64,
    lay: sum_kernels.SumLayout,
    k_thresh: int,
    k_scales: int,
    a_last_0: int,
    a_last_1: int,
    is_rank0: bool,
    *,
    sharded: bool = False,
):
    if not sharded and sum_kernels._step_sum_ffi_ok(lay):
        return _spline_2r_assemble_ffi(
            c_eff,
            c_idx,
            c_pl,
            x_f_sh,
            neg_r_sh,
            bw_scaled_sh,
            s_cmp,
            blk_sh,
            tau_c_i64,
            da0_i64,
            da1_i64,
            lay,
            k_scales,
            a_last_0,
            a_last_1,
            is_rank0,
        )
    return _spline_2r_assemble_jit(
        c_eff,
        c_idx,
        c_pl,
        x_f_sh,
        neg_r_sh,
        bw_scaled_sh,
        s_cmp,
        blk_sh,
        tau_c_i64,
        da0_i64,
        da1_i64,
        lay,
        k_thresh,
        k_scales,
        a_last_0,
        a_last_1,
        is_rank0,
        sum_kernels._step_eval_chunk(),
    )


def _resolve_spline_defer(fn_name: str) -> tuple[int, bool]:
    """Return `(s_work, defer_shift)` preserving slope precision & caps."""
    f = int(cfg.encoder.precision_bits)
    defer = bool(
        getattr(cfg.encoder, "lut_defer_shift", False)
        or getattr(cfg.encoder, "spline_defer_shift", False)
    )
    raw_sb = getattr(cfg.encoder, "spline_scale_bits", None)
    if raw_sb is None:
        raw_sb = getattr(cfg.encoder, "lut_scale_bits", 10)
    s_raw = max(0, int(raw_sb)) if defer else 8
    s_cap = 10 if fn_name == "exp" else min(8, max(0, 41 - 2 * f))
    return min(s_raw, s_cap), defer


def step_spline_f2_gate_gen(
    x,
    fn_name: str,
    params: dict | None = None,
    *,
    max_chunk_bits: int = 0,
    out_bits: int | None = None,
    return_deriv: bool = False,
):
    """Round generator: 3-round exact F2-Step Spline Gate."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.array import _to_base_precision
    from prix.diagnostics.cost_model import _acct_compute
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.step.comparisons import _open_masked_c
    from prix.step.comparisons import _open_masked_c_symbolic

    f = int(cfg.encoder.precision_bits)
    if int(x.precision) != f:
        x = _to_base_precision(x)
        if int(x.precision) < f:
            x = x.clone()
            x.encode_(f)

    fcfg = getattr(
        cfg.functions,
        "sigmoid_tanh" if fn_name in ("sigmoid", "tanh") else fn_name,
    )
    eff_params = (
        default_step_spline_params(fn_name, fcfg, prob=False)
        if params is None
        else dict(params)
    )
    eff_params["frac_bits"] = f
    eff_params["poly_bits"] = f
    if out_bits is None:
        s_out, defer = _resolve_spline_defer(fn_name)
    else:
        s_out = max(0, int(out_bits))
        defer = True

    tau, da0, da1, aT0, aT1, c_nb, _idx_sh, out_prec = step_spline_poly_spec(
        fn_name, eff_params, f, s_out
    )
    k_thresh = int(tau.shape[0])
    w_bound = float(2 ** int(eff_params["input_bits"]))
    ringprobe.record_range(f"{fn_name}.step_spline", x, -w_bound, w_bound)

    shape = x.size()
    n = int(x.nelement())
    if n == 0:
        out_arr = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=out_prec if defer else f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if not return_deriv:
            return out_arr
        dy_arr = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=s_out,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return out_arr, dy_arr

    ringprobe.record("cmp", x.share)
    mcb = int(max_chunk_bits) or int(getattr(cfg.mpc, "cmp_chunk_bits", 0)) or 6
    lay = resolve_step_spline_f2_layout(c_nb, mcb)
    f2_b, f2_w1, per_w, _n_f2w = f2_spline_lut_packing(lay, k_thresh)

    dealer = get_dealer()
    r_sh, cdf_sh, rho_sh, f2_lut_sh, m_sh, rm_sh = (
        dealer.generate_step_spline_f2(
            n, c_nb, k_thresh, max_chunk_bits=mcb, device=x.device
        )
    )

    if is_symbolic_mode():
        _acct_compute(elem_ops=k_thresh * n * (len(lay.chunks) + 4))
        yield _open_masked_c_symbolic(
            n, c_nb, needs_full_ring=True, async_op=True
        )
        yield reveal_packed_mod(
            _MetaShare((k_thresh, len(lay.l_ks), n), np.int64),
            lay.l_ks,
            async_op=True,
        )
        n_words = (k_thresh * n + 63) // 64
        yield comm.get().all_reduce(
            _MetaShare((n_words,), np.int64), op="bxor", async_op=True
        )
        out_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if not defer and s_out > 0:
            out_arr = yield from protocols._trunc_shift_gen(
                out_arr, s_out, out_precision=f
            )
        if not return_deriv:
            return out_arr
        dy_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=s_out,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return out_arr, dy_arr

    is_rank0 = comm.get().get_rank() == 0
    dev = replicated_device(x.device)
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = yield _open_masked_c(
        x_flat, r_sh.share, c_nb, needs_full_ring=True, async_op=True
    )
    tau_d = jax.device_put(jnp.asarray(tau, dtype=DATATYPE), dev)
    da0_d = jax.device_put(jnp.asarray(da0, dtype=DATATYPE), dev)
    da1_d = jax.device_put(jnp.asarray(da1, dtype=DATATYPE), dev)
    s_k = yield reveal_packed_mod(
        sum_kernels.sum_multi_masked_sums_wire(
            c, tau_d, cdf_sh.share, rho_sh.share, lay, is_rank0
        ),
        lay.l_ks,
        async_op=True,
        already_packed=True,
        prefix_shape=(k_thresh, n),
    )
    sharded = isinstance(x.device, jax.sharding.NamedSharding)
    xor_wire = _spline_f2_r2_wire(
        c,
        tau_d,
        s_k,
        f2_lut_sh.share,
        lay,
        f2_b,
        f2_w1,
        per_w,
        k_thresh,
        is_rank0,
        sharded=sharded,
    )
    z_packed = yield comm.get().all_reduce(xor_wire, op="bxor", async_op=True)
    y_flat, dy_flat = _spline_f2_assemble(
        x_flat,
        c,
        r_sh.share,
        m_sh.share,
        rm_sh.share,
        z_packed,
        tau_d,
        da0_d,
        da1_d,
        aT0,
        aT1,
        k_thresh,
        is_rank0,
        return_deriv,
        sharded=sharded,
    )
    out_arr = Array.from_shares(
        y_flat.reshape(shape),
        precision=out_prec,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if not defer and s_out > 0:
        out_arr = yield from protocols._trunc_shift_gen(
            out_arr, s_out, out_precision=f
        )
    if not return_deriv:
        return out_arr
    dy_arr = Array.from_shares(
        dy_flat.reshape(shape),
        precision=s_out,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    return out_arr, dy_arr


def step_spline_f2_gate(
    x,
    fn_name: str,
    params: dict | None = None,
    *,
    max_chunk_bits: int = 0,
    out_bits: int | None = None,
    return_deriv: bool = False,
):
    """Evaluate 3-round exact F2-Step Spline Gate (standard security)."""
    from prix.communicator.lockstep import drive

    return drive(
        step_spline_f2_gate_gen(
            x,
            fn_name,
            params,
            max_chunk_bits=max_chunk_bits,
            out_bits=out_bits,
            return_deriv=return_deriv,
        )
    )


def _step_spline_2r_from_spec_gen(
    x,
    fn_name: str,
    tau_c,
    da0,
    da1,
    aT0: int,
    aT1: int,
    c_nb: int,
    shift_idx: int,
    out_prec: int,
    s_out: int,
    defer: bool,
    w_bound_lo: float,
    w_bound_hi: float,
    *,
    max_chunk_bits: int = 0,
    s_in: int = 0,
):
    """Shared 2-round Ring Step Spline engine from precomputed spec."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _acct_compute
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.step.comparisons import _open_masked_c
    from prix.step.comparisons import _open_masked_c_symbolic

    f = int(cfg.encoder.precision_bits)
    k_thresh = int(tau_c.shape[0])
    k_scales = 3 if s_in > 0 else 2
    ringprobe.record_range(f"{fn_name}.step_spline", x, w_bound_lo, w_bound_hi)

    shape = x.size()
    n = int(x.nelement())
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=out_prec if defer else f,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    mcb = int(max_chunk_bits)
    lay = resolve_step_spline_2r_layout(c_nb, k_thresh, k_scales, mcb)
    dealer = get_dealer()
    r_sh, rho_sh, blk_sh, r_mask_sh, b_wrap_sh = dealer.generate_step_spline_2r(
        n,
        c_nb,
        shift_idx,
        k_thresh,
        s_in=s_in,
        max_chunk_bits=mcb,
        device=x.device,
    )

    if is_symbolic_mode():
        _acct_compute(elem_ops=k_thresh * n * (len(lay.chunks) + 4))
        if s_in == 0:
            yield _open_masked_c_symbolic(
                n, 64, needs_full_ring=True, async_op=True
            )
        else:
            yield comm.get().all_reduce(
                _MetaShare((n,), np.int64), op="sum", async_op=True
            )
        yield reveal_packed_mod(
            _MetaShare((k_thresh, len(lay.l_ks), n), np.int64),
            lay.l_ks,
            async_op=True,
        )
        out_arr = Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if not defer and s_out > 0:
            out_arr = yield from protocols._trunc_shift_gen(
                out_arr, s_out, out_precision=f
            )
        return out_arr

    is_rank0 = comm.get().get_rank() == 0
    dev = replicated_device(x.device)
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    if s_in == 0:
        ringprobe.record("cmp", x.share)
        c_open = yield _open_masked_c(
            x_flat, r_sh.share, 64, needs_full_ring=True, async_op=True
        )
        r_arg = None
        bw_arg = None
    else:
        a_p = (x_flat + jnp.int64(1 << 61)) if is_rank0 else x_flat
        c_open = yield comm.get().all_reduce(
            (a_p + r_mask_sh.share) << jnp.int64(1), op="sum", async_op=True
        )
        r_arg = r_sh.share
        bw_arg = b_wrap_sh.share
        if ringprobe.enabled():
            _, x_f_probe = step_lut2r._y0_trunc_post_reveal_jit(
                c_open, r_sh.share, b_wrap_sh.share, s_in, is_rank0
            )
            ringprobe.record("cmp", x_f_probe.reshape(shape))

    c_eff, c_idx, x_f_sh, c_pl = _spline_2r_r1_prep_jit(
        c_open, x_flat, r_arg, bw_arg, c_nb, shift_idx, s_in, is_rank0
    )
    tau_d = jax.device_put(jnp.asarray(tau_c, dtype=DATATYPE), dev)
    da0_d = jax.device_put(jnp.asarray(da0, dtype=DATATYPE), dev)
    da1_d = jax.device_put(jnp.asarray(da1, dtype=DATATYPE), dev)
    s_k = yield reveal_packed_mod(
        sum_kernels.sum_multi_masked_sums_wire(
            c_idx,
            tau_d,
            blk_sh.share[: lay.cdf_words],
            rho_sh.share,
            lay,
            is_rank0,
        ),
        lay.l_ks,
        async_op=True,
        already_packed=True,
        prefix_shape=(k_thresh, n),
    )
    neg_r_sh = -r_sh.share
    bw_scaled_sh = (
        (b_wrap_sh.share << jnp.int64(62 - s_in)) if s_in > 0 else None
    )
    y_flat = _spline_2r_assemble(
        c_eff,
        c_idx,
        c_pl,
        x_f_sh,
        neg_r_sh,
        bw_scaled_sh,
        s_k,
        blk_sh.share,
        tau_d,
        da0_d,
        da1_d,
        lay,
        k_thresh,
        k_scales,
        aT0,
        aT1,
        is_rank0,
        sharded=isinstance(x.device, jax.sharding.NamedSharding),
    )
    out_arr = Array.from_shares(
        y_flat.reshape(shape),
        precision=out_prec,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if not defer and s_out > 0:
        out_arr = yield from protocols._trunc_shift_gen(
            out_arr, s_out, out_precision=f
        )
    return out_arr


def step_spline_2r_gate_gen(
    x,
    fn_name: str,
    params: dict | None = None,
    *,
    max_chunk_bits: int = 0,
    out_bits: int | None = None,
    exact: bool = False,
):
    """Round generator: 2-round Ring Step Spline (`prob` or `exact=True`)."""
    from prix.array import _to_base_precision

    f = int(cfg.encoder.precision_bits)
    if exact and int(x.precision) > f:
        x = yield from protocols._to_base_precision_gen(x)

    s_in = max(0, int(x.precision) - f)
    fcfg = getattr(
        cfg.functions,
        "sigmoid_tanh" if fn_name in ("sigmoid", "tanh") else fn_name,
    )
    eff_params = (
        default_step_spline_params(fn_name, fcfg, prob=not exact)
        if params is None
        else dict(params)
    )
    if exact:
        eff_params["frac_bits"] = f
    eff_params["poly_bits"] = f

    if out_bits is None:
        s_out, defer = _resolve_spline_defer(fn_name)
    else:
        s_out = max(0, int(out_bits))
        defer = True

    tau_c, da0, da1, aT0, aT1, c_nb, shift_idx, out_prec = (
        step_spline_poly_spec(fn_name, eff_params, f, s_out)
    )
    if (shift_idx > 0 or s_in > 0) and cfg.encoder.truncation != "prob":
        raise ValueError(
            "2-round coarse-indexed Ring Step Spline (step_spline_2r) shifts "
            "the opened masked input locally and realizes only Curl's "
            "cutoff-revealing functionality; set encoder.truncation='prob', "
            "pass exact=True (method='step_spline_2r'), or use 3-round exact "
            "step_spline_f2_gate."
        )
    if s_in > 0 and (c_nb + shift_idx > 62 - s_in):
        x = _to_base_precision(x)
        s_in = max(0, int(x.precision) - f)

    w_bound = float(2 ** int(eff_params["input_bits"]))
    return (
        yield from _step_spline_2r_from_spec_gen(
            x,
            fn_name,
            tau_c,
            da0,
            da1,
            aT0,
            aT1,
            c_nb,
            shift_idx,
            out_prec,
            s_out,
            defer,
            -w_bound,
            w_bound,
            max_chunk_bits=max_chunk_bits,
            s_in=s_in,
        )
    )


def step_spline_2r_gate(
    x,
    fn_name: str,
    params: dict | None = None,
    *,
    max_chunk_bits: int = 0,
    out_bits: int | None = None,
    exact: bool = False,
):
    """Evaluate 2-round Ring Step Spline (`prob` or `exact=True`)."""
    from prix.communicator.lockstep import drive

    return drive(
        step_spline_2r_gate_gen(
            x,
            fn_name,
            params,
            max_chunk_bits=max_chunk_bits,
            out_bits=out_bits,
            exact=exact,
        )
    )


def step_spline_accepts_precision(
    fn_name: str,
    x_prec: int,
    f: int,
    fcfg,
    *,
    requires_grad: bool = False,
) -> bool:
    """Return True if 2-round Step Spline can read deferred `p_in > f`."""
    import prix

    if prix.is_grad_enabled() and requires_grad:
        return False
    if fn_name not in ("gelu", "silu", "sigmoid", "tanh", "erf"):
        return False
    if cfg.encoder.truncation != "prob":
        return False
    if comm.is_initialized() and comm.get().get_world_size() < 2:
        return False
    s_in = int(x_prec) - int(f)
    if s_in <= 0 or s_in > int(f):
        return False
    params = default_step_spline_params(fn_name, fcfg, prob=True)
    eff_frac = min(int(f), int(params["frac_bits"]))
    c_nb = eff_frac + int(params["input_bits"]) + 2
    shift_idx = int(f) - eff_frac
    return eff_frac < int(f) and (c_nb + shift_idx <= 62 - s_in)


def step_spline_gate(
    x,
    fn_name: str,
    fcfg,
    *,
    out_bits: int | None = None,
    force_2r: bool = False,
):
    """Dispatch `method: step_spline[_2r]` to 2r Ring or 3r F2."""
    if comm.get().get_world_size() < 2:
        raise ValueError(
            "Step spline gates (method: 'step_spline') require world_size >= 2"
        )
    if force_2r:
        params = default_step_spline_params(fn_name, fcfg, prob=False)
        return step_spline_2r_gate(
            x, fn_name, params, out_bits=out_bits, exact=True
        )
    if cfg.encoder.truncation == "prob":
        params = default_step_spline_params(fn_name, fcfg, prob=True)
        return step_spline_2r_gate(x, fn_name, params, out_bits=out_bits)
    params = default_step_spline_params(fn_name, fcfg, prob=False)
    return step_spline_f2_gate(x, fn_name, params, out_bits=out_bits)


@functools.lru_cache(maxsize=128)
def _step_power_spec_cached(
    fn_name: str,
    bound: float,
    in_prec: int,
    out_prec: int,
    rel_tol: float,
    out_scale: float,
    deg0_intervals: int,
):
    """Build exact 2-round deg-1 or deg-0 Step spline spec for power gates."""
    if fn_name not in STEP_SPLINE_POWER_FNS:
        raise ValueError(f"Unsupported power gate {fn_name!r}")
    in_p = int(in_prec)
    out_p = int(out_prec)
    bnd = float(bound)
    os_f = float(out_scale)
    tol = float(rel_tol)
    power = -0.5 if fn_name == "inv_sqrt" else -1.0
    if fn_name == "reciprocal_ge1":
        lo = 1.0
    elif fn_name == "inv_sqrt":
        lo = 2.0 ** (-min(12, in_p))
    else:
        lo = 2.0 ** (-min(8, in_p))
    if bnd <= lo:
        bnd = lo * 2.0

    bound_bits = max(1, math.ceil(math.log2(max(2.0, bnd))))
    c_nb = min(62, in_p + bound_bits + 2)
    scale_y = float(1 << out_p)
    scale_x = float(2.0**-in_p)

    def _fval(v):
        return os_f * (v**power)

    if out_p - in_p >= 12:
        a_u = max(1, int(round(lo * float(1 << in_p))))
        hi_u = max(a_u + 1, int(round(bnd * float(1 << in_p))))
        max_u = (1 << (c_nb - 2)) - 1
        hi_u = min(hi_u, max_u)
        if hi_u <= a_u:
            hi_u = a_u + 1

        taus = [a_u]
        a0_list = [_to_i64(int(round(_fval(lo) * scale_y)))]
        a1_list = [0]

        def _deg1_ok(a: int, b: int):
            pts = (
                np.arange(a, b + 1, dtype=np.float64)
                if (b - a) <= 32
                else np.linspace(a, b, 33)
            )
            vs = pts * scale_x
            ys = _fval(vs)
            for deg in (1, 0):
                a1 = (
                    int(round(((ys[-1] - ys[0]) / (b - a)) * scale_y))
                    if deg == 1
                    else 0
                )
                rem = ys * scale_y - float(a1) * pts
                lo_a0 = float(np.max(rem - tol * ys * scale_y))
                hi_a0 = float(np.min(rem + tol * ys * scale_y))
                a0_lo = math.ceil(lo_a0)
                a0_hi = math.floor(hi_a0)
                if a0_lo <= a0_hi:
                    return (a0_lo + a0_hi) // 2, a1
            return None

        a = a_u
        while a < hi_u:
            step = max(1, a >> 4)
            best_b = a + 1
            best_coef = _deg1_ok(a, best_b)
            if best_coef is None:
                v_mid = _fval((a + 0.5) * scale_x)
                best_coef = (int(round(v_mid * scale_y)), 0)
            else:
                hi_s = min(hi_u, a + step)
                while hi_s < hi_u:
                    cand = _deg1_ok(a, hi_s)
                    if cand is None:
                        break
                    best_b, best_coef = hi_s, cand
                    step *= 2
                    hi_s = min(hi_u, a + step)
                if hi_s == hi_u:
                    cand = _deg1_ok(a, hi_u)
                    if cand is not None:
                        best_b, best_coef = hi_u, cand
                if best_b < hi_s:
                    l_b, r_b = best_b, hi_s
                    while r_b - l_b > max(1, (l_b - a) // 32):
                        m_b = (l_b + r_b) // 2
                        cand = _deg1_ok(a, m_b)
                        if cand is not None:
                            l_b, best_b, best_coef = m_b, m_b, cand
                        else:
                            r_b = m_b
            a0_i, a1_i = best_coef
            taus.append(best_b)
            a0_list.append(_to_i64(a0_i))
            a1_list.append(_to_i64(a1_i))
            a = best_b

        a0_list.append(
            _to_i64(int(round(_fval(float(hi_u) * scale_x) * scale_y)))
        )
        a1_list.append(0)
        t_cnt = len(taus)
        da0 = [_to_i64(a0_list[t] - a0_list[t + 1]) for t in range(t_cnt)]
        da1 = [_to_i64(a1_list[t] - a1_list[t + 1]) for t in range(t_cnt)]
        return (
            "deg1",
            np.asarray(taus, dtype=np.int64),
            np.asarray(da0, dtype=np.int64),
            np.asarray(da1, dtype=np.int64),
            int(a0_list[-1]),
            int(a1_list[-1]),
            c_nb,
        )

    if int(deg0_intervals) == 0 and fn_name == "inv_sqrt":
        t1 = min(bnd, max(lo, 2.0**-6))
        t2 = min(bnd, max(t1, 256.0))
        segments = []
        if t1 > lo * 1.001:
            segments.append(
                (lo, t1, max(4, int(round(10.0 * math.log2(t1 / lo)))))
            )
        if t2 > t1 * 1.001:
            segments.append(
                (t1, t2, max(16, int(round(48.0 * math.log2(t2 / t1)))))
            )
        if bnd > t2 * 1.001:
            segments.append(
                (t2, bnd, max(4, int(round(10.0 * math.log2(bnd / t2)))))
            )
        if not segments:
            segments = [(lo, bnd, 160)]
        raw_edges = [segments[0][0]]
        for s_lo, s_hi, n_seg in segments:
            r_seg = s_hi / s_lo
            for i in range(1, n_seg + 1):
                raw_edges.append(s_lo * (r_seg ** (i / n_seg)))
    else:
        k_iv = max(16, int(deg0_intervals) if int(deg0_intervals) > 0 else 160)
        ratio = bnd / lo
        raw_edges = [lo * (ratio ** (i / k_iv)) for i in range(k_iv + 1)]
    max_u = (1 << (c_nb - 2)) - 1
    taus_d0 = []
    edges_q = []
    for e in raw_edges:
        ti = min(max_u, max(1, int(round(e * float(1 << in_p)))))
        if not taus_d0 or ti > taus_d0[-1]:
            taus_d0.append(ti)
            edges_q.append(float(ti) * scale_x)
    if len(taus_d0) < 2:
        taus_d0 = [
            max(1, int(round(lo * float(1 << in_p)))),
            min(max_u, max(2, int(round(bnd * float(1 << in_p))))),
        ]
        edges_q = [float(ti) * scale_x for ti in taus_d0]

    consts = [_to_i64(int(round(_fval(edges_q[0]) * scale_y)))]
    for i in range(len(edges_q) - 1):
        v0 = _fval(edges_q[i])
        v1 = _fval(edges_q[i + 1])
        # Harmonic mean is minimax for strictly positive monotone functions.
        c_opt = (2.0 * v0 * v1) / (v0 + v1) if (v0 + v1) > 0.0 else 0.0
        consts.append(_to_i64(int(round(c_opt * scale_y))))
    consts.append(_to_i64(int(round(_fval(edges_q[-1]) * scale_y))))
    t_cnt = len(taus_d0)
    da0 = [_to_i64(consts[t] - consts[t + 1]) for t in range(t_cnt)]
    return (
        "deg0",
        np.asarray(taus_d0, dtype=np.int64),
        np.asarray(da0, dtype=np.int64),
        None,
        int(consts[-1]),
        0,
        c_nb,
    )


def step_spline_power_2r_gen(
    x,
    fn_name: str,
    *,
    bound: float,
    out_prec: int,
    out_scale: float = 1.0,
    rel_tol: float | None = None,
    deg0_intervals: int | None = None,
    max_chunk_bits: int = 0,
):
    """Round generator: exact 2-round Step spline for reciprocal/inv_sqrt."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _acct_compute
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.step import comparisons as step_comparisons

    if comm.get().get_world_size() < 2:
        raise ValueError("Step spline power gates require world_size >= 2")
    in_p = int(x.precision)
    out_p = int(out_prec)
    if rel_tol is None:
        rel_tol = 0.003 if fn_name == "reciprocal_ge1" else 0.004
    lo_d0 = (
        1.0
        if fn_name == "reciprocal_ge1"
        else (2.0 ** (-min(12, in_p)) if fn_name == "inv_sqrt" else 2.0**-8)
    )
    bnd = float(bound)
    if deg0_intervals is None:
        if fn_name == "inv_sqrt":
            deg0_intervals = 0
        else:
            octaves = max(4.0, math.log2(max(2.0, bnd / lo_d0)))
            deg0_intervals = max(160, int(round(12.0 * octaves)))

    mode, tau_c, da0, da1, aT0, aT1, c_nb = _step_power_spec_cached(
        fn_name,
        bnd,
        in_p,
        out_p,
        float(rel_tol),
        float(out_scale),
        int(deg0_intervals),
    )
    if mode == "deg1":
        return (
            yield from _step_spline_2r_from_spec_gen(
                x,
                fn_name,
                tau_c,
                da0,
                da1,
                aT0,
                aT1,
                c_nb,
                0,
                out_p,
                0,
                True,
                lo_d0,
                bnd,
                max_chunk_bits=max_chunk_bits,
                s_in=0,
            )
        )

    ringprobe.record_range(f"{fn_name}.step_spline_2r", x, lo_d0, bnd)
    k_thresh = int(tau_c.shape[0])
    shape = x.size()
    n = int(x.nelement())
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=out_p,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    mcb = int(max_chunk_bits)
    prev_cb = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    if mcb > 0:
        cfg.mpc.cmp_chunk_bits = mcb
    try:
        z = yield from step_comparisons.step_lt_multi_gen(
            x,
            tau_c,
            thresholds_are_raw=True,
            nbits=c_nb,
            widen=True,
            sum_mode=True,
        )
    finally:
        if mcb > 0:
            cfg.mpc.cmp_chunk_bits = prev_cb

    if is_symbolic_mode() or isinstance(z.share, _MetaShare):
        _acct_compute(elem_ops=k_thresh * n)
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=out_p,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    is_rank0 = comm.get().get_rank() == 0
    dev = replicated_device(x.device)
    da0_d = jax.device_put(jnp.asarray(da0, dtype=DATATYPE), dev)
    z_2d = to_jax(z.share, dtype=DATATYPE).reshape(k_thresh, n)
    y_flat = (da0_d[:, None] * z_2d).sum(axis=0)
    if is_rank0 and aT0 != 0:
        y_flat = y_flat + jnp.int64(aT0)
    return Array.from_shares(
        y_flat.reshape(shape),
        precision=out_p,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def step_spline_power_2r(
    x,
    fn_name: str,
    fcfg,
    *,
    out_scale: float = 1.0,
    out_prec: int | None = None,
):
    """Evaluate exact 2-round Step spline power gate on `x`."""
    from prix.communicator.lockstep import drive

    f = int(cfg.encoder.precision_bits)
    in_p = int(x.precision)
    defer = bool(
        getattr(cfg.encoder, "lut_defer_shift", False)
        or getattr(cfg.encoder, "power_defer_shift", False)
        or getattr(cfg.encoder, "spline_defer_shift", False)
    )
    if out_prec is None:
        if in_p == f:
            s_cap = 14 if fn_name == "inv_sqrt" else 18
            s_extra = min(s_cap, max(0, 52 - 2 * f))
            out_p = f + s_extra
        else:
            out_p = min(52 - in_p + 26, max(f + 16, in_p - 6))
        if cfg.encoder.truncation == "step_tele_2":
            out_p = min(out_p, 24 if defer else (f + 24))
    else:
        out_p = int(out_prec)
        defer = True
    mb = int(getattr(fcfg, "lut_max_bits", 6))
    sc_list = getattr(fcfg, "range_scales", None)
    sc0 = min(int(e) for e in sc_list) if sc_list else 0
    raw_hi = float(2 ** max(1, mb - sc0))
    max_hi = float(2 ** max(2, 60 - in_p))
    bnd = min(raw_hi, max_hi)
    arr = drive(
        step_spline_power_2r_gen(
            x,
            fn_name,
            bound=bnd,
            out_prec=out_p,
            out_scale=out_scale,
        )
    )
    if not defer and int(arr.precision) > f:
        return drive(
            protocols._trunc_shift_gen(
                arr, int(arr.precision) - f, out_precision=f
            )
        )
    return arr

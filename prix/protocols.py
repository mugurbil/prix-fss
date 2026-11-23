#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Arithmetic MPC ring protocols: Beaver, truncation, LUTs, and shuffling."""

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.distributed.sharding import infer_triple_devices
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import encode
from prix.encoder import replicated_device
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.ring import _eval_ring_op
from prix.ring import _int64_matmul
from prix.runtime.jit import locked_jit


@jax.jit
def _add_jit(x_share, y_share):
    return x_share + y_share


@jax.jit
def _sub_jit(x_share, y_share):
    return x_share - y_share


@jax.jit
def _neg_jit(x_share):
    return -x_share


@jax.jit
def _add_scalar_jit(x_share, y_int):
    return x_share + y_int


@jax.jit
def _rsub_scalar_jit(x_share, y_int):
    return y_int - x_share


@jax.jit
def _div_scalar_jit(x_share, y_int):
    return jax.lax.div(x_share, y_int)


@jax.jit
def _beaver_pre_same_shape(x_share, y_share, a_share, b_share):
    return jnp.stack([x_share - a_share, y_share - b_share], axis=0)


@jax.jit
def _beaver_pre_diff(x_share, y_share, a_share, b_share):
    return x_share - a_share, y_share - b_share


@locked_jit
def _beaver_mul_combine_ed(c_share, ed, a_share, b_share, is_rank0: bool):
    eps = ed[0]
    delta = ed[1]
    b_eff = jnp.where(is_rank0, b_share + delta, b_share)
    return c_share + eps * b_eff + a_share * delta


@locked_jit
def _beaver_mul_combine(c_share, eps, delta, a_share, b_share, is_rank0: bool):
    b_eff = jnp.where(is_rank0, b_share + delta, b_share)
    return c_share + eps * b_eff + a_share * delta


def _has_fraction(y):
    """Return True if public operand `y` has a non-integer element."""
    if isinstance(y, (bool, int, np.integer)):
        return False
    try:
        a = np.asarray(y)
    except Exception:  # noqa: BLE001
        return False
    if not np.issubdtype(a.dtype, np.floating):
        return False
    return bool(np.any(a != np.round(a)))


def _ndim(x):
    from prix.array import Array

    if isinstance(x, Array):
        return x.dim()
    return np.ndim(x)


def _matmul_promoting_1d(a, b, fn):
    """Apply matmul `fn(a, b)` with numpy semantics for 1-D operands."""
    from prix.array import Array

    a_dim, b_dim = _ndim(a), _ndim(b)
    if a_dim >= 2 and b_dim >= 2:
        return fn(a, b)
    if a_dim == 0 or b_dim == 0:
        raise ValueError(
            "matmul does not accept 0-d (scalar) operands; use * instead"
        )
    if a_dim == 1:
        a = (
            a.unsqueeze(0)
            if isinstance(a, Array)
            else np.expand_dims(np.asarray(a), 0)
        )
    if b_dim == 1:
        b = (
            b.unsqueeze(-1)
            if isinstance(b, Array)
            else np.expand_dims(np.asarray(b), -1)
        )
    out = fn(a, b)
    if b_dim == 1:
        out = out.squeeze(-1)
    if a_dim == 1:
        out = out.squeeze(-1 if b_dim == 1 else -2)
    return out


def _matmul_jit(fn):
    """`locked_jit` keyed on the active ring-matmul backend settings."""
    import functools
    import threading

    from prix.ring import _matmul_impl
    from prix.runtime.metal_loader import metal_active
    from prix.runtime.metal_loader import metal_matmul_impl_code

    cache = {}
    lock = threading.Lock()

    def _key():
        return (metal_active(), _matmul_impl(), metal_matmul_impl_code())

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        key = _key()
        with lock:
            jf = cache.get(key)
            if jf is None:
                jf = locked_jit(fn)
                cache[key] = jf
        return jf(*args, **kwargs)

    def _cache_size():
        with lock:
            jf = cache.get(_key())
        return 0 if jf is None else jf._cache_size()

    def _clear_cache():
        with lock:
            for jf in cache.values():
                jf.clear_cache()
            cache.clear()

    wrapper._cache_size = _cache_size
    wrapper.clear_cache = _clear_cache
    return wrapper


@_matmul_jit
def _beaver_matmul_combine_ed(c_share, ed, a_share, b_share, is_rank0: bool):
    eps = ed[0]
    delta = ed[1]
    b_eff = jnp.where(is_rank0, b_share + delta, b_share)
    lhs = jnp.stack([eps, a_share], axis=0)
    rhs = jnp.stack([b_eff, delta], axis=0)
    prods = _int64_matmul(lhs, rhs)
    return c_share + prods[0] + prods[1]


@_matmul_jit
def _beaver_matmul_combine(
    c_share, eps, delta, a_share, b_share, is_rank0: bool
):
    b_eff = jnp.where(is_rank0, b_share + delta, b_share)
    if eps.ndim > b_eff.ndim:
        pad = (1,) * (eps.ndim - b_eff.ndim)
        b_eff = b_eff.reshape(pad + b_eff.shape)
        delta = delta.reshape(pad + delta.shape)
    elif b_eff.ndim > eps.ndim:
        pad = (1,) * (b_eff.ndim - eps.ndim)
        eps = eps.reshape(pad + eps.shape)
        a_share = a_share.reshape(pad + a_share.shape)
    lhs = jnp.stack([eps, a_share], axis=0)
    rhs = jnp.stack([b_eff, delta], axis=0)
    prods = _int64_matmul(lhs, rhs)
    return c_share + prods[0] + prods[1]


@jax.jit
def _linear_mul_combine(c_share, eps, y_share):
    return c_share + eps * y_share


@_matmul_jit
def _linear_matmul_combine(c_share, eps, y_share):
    if eps.ndim > y_share.ndim:
        pad = (1,) * (eps.ndim - y_share.ndim)
        y_share = y_share.reshape(pad + y_share.shape)
    elif y_share.ndim > eps.ndim:
        pad = (1,) * (y_share.ndim - eps.ndim)
        eps = eps.reshape(pad + eps.shape)
    return c_share + _int64_matmul(eps, y_share)


def _dealer_mod():
    import prix.dealer as dealer

    return dealer


def _align_shares(x_sh, y_sh):
    sx = getattr(x_sh, "sharding", None)
    sy = getattr(y_sh, "sharding", None)
    nx = isinstance(sx, jax.sharding.NamedSharding)
    ny = isinstance(sy, jax.sharding.NamedSharding)
    if nx and not ny:
        y_sh = to_jax(
            y_sh, device=adapt_sharding(sx, y_sh.shape), dtype=y_sh.dtype
        )
    elif ny and not nx:
        x_sh = to_jax(
            x_sh, device=adapt_sharding(sy, x_sh.shape), dtype=x_sh.dtype
        )
    return x_sh, y_sh


def _w_src_kw(w):
    """Return `{"_w_src": r}` when static weight `w` is on rank `r != 0`."""
    src = int(getattr(w, "_w_src", 0) or 0)
    return {"_w_src": src} if src else {}


def _beaver_protocol(op, x, y, *args, **kwargs):
    """Perform Beaver protocol for additively secret-shared Arrays x and y."""
    from prix.array import Array

    if getattr(cfg.mpc, "protocol", "beaver") == "fss":
        comm.check_fss_parties()
    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    masked_weights = masked_weights_active()
    if (
        masked_weights
        and op == "mul"
        and getattr(x, "_is_parameter", False)
        and not getattr(y, "_is_parameter", False)
    ):
        x, y = y, x

    dev_a, dev_b, dev_c = infer_triple_devices(op, x, y)
    x_sh = (
        to_jax(x.share, device=dev_a, dtype=DATATYPE)
        if isinstance(dev_a, jax.sharding.NamedSharding)
        else x.share
    )
    y_sh = (
        to_jax(y.share, device=dev_b, dtype=DATATYPE)
        if isinstance(dev_b, jax.sharding.NamedSharding)
        else y.share
    )

    if masked_weights:
        if getattr(y, "_is_parameter", False) and (
            not getattr(dealer, "MASKED_WEIGHTS", False)
            or getattr(y, "_wview", None) is not None
        ):
            w_plain = getattr(y, "_plain_encoded", None)
            if w_plain is not None and isinstance(
                dev_b, jax.sharding.NamedSharding
            ):
                w_plain = to_jax(w_plain, device=dev_b, dtype=DATATYPE)
            a, c = dealer.generate_linear_triple(
                x.size(),
                y.size(),
                op,
                *args,
                device=(dev_a, dev_c),
                _w_plain=w_plain,
                _wview=getattr(y, "_wview", None),
                _dev_b=dev_b,
                **_w_src_kw(y),
                **kwargs,
            )
            eps_s = _sub_jit(x_sh, a.share)
            epsilon = comm.get().all_reduce(eps_s, op="sum")
            if op == "mul":
                c.share = _linear_mul_combine(c.share, epsilon, y_sh)
            elif op == "matmul":
                c.share = _linear_matmul_combine(c.share, epsilon, y_sh)
            else:
                z = _eval_ring_op(op, epsilon, y_sh, *args, **kwargs)
                c.share = c.share + z
            if isinstance(dev_c, jax.sharding.NamedSharding):
                c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
            return c
    if (
        op == "mul"
        and x.size() == y.size()
        and dev_a == dev_b
        and use_fused_kernels()
        and hasattr(dealer, "generate_mul_triple_and_pre")
        and not getattr(cfg.mpc, "active_security", False)
    ):
        ed_share, a_sh, b_sh, c_sh = dealer.generate_mul_triple_and_pre(
            x_sh, y_sh
        )
        ed = comm.get().all_reduce(ed_share, op="sum")
        out_share = _beaver_mul_combine_ed(c_sh, ed, a_sh, b_sh, is_rank0)
        return Array.from_shares(out_share, precision=0, device=dev_c)

    a, b, c = dealer.generate_additive_triple(
        x.size(), y.size(), op, *args, device=(dev_a, dev_b, dev_c), **kwargs
    )

    if getattr(cfg.mpc, "active_security", False):
        from prix.diagnostics.security import verify_beaver_sacrifice

        f, g, h = dealer.generate_additive_triple(
            x.size(),
            y.size(),
            op,
            *args,
            device=(dev_a, dev_b, dev_c),
            **kwargs,
        )
        verify_beaver_sacrifice(a, b, c, f, g, h, op, *args, **kwargs)

    if x.size() == y.size() and dev_a == dev_b:
        ed_share = _beaver_pre_same_shape(x_sh, y_sh, a.share, b.share)
        ed = comm.get().all_reduce(ed_share, op="sum")
        if op == "mul":
            c.share = _beaver_mul_combine_ed(
                c.share, ed, a.share, b.share, is_rank0
            )
            if isinstance(dev_c, jax.sharding.NamedSharding):
                c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
            return c
        elif op == "matmul":
            c.share = _beaver_matmul_combine_ed(
                c.share, ed, a.share, b.share, is_rank0
            )
            if isinstance(dev_c, jax.sharding.NamedSharding):
                c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
            return c
        epsilon, delta = ed[0], ed[1]
    else:
        eps_s, delta_s = _beaver_pre_diff(x_sh, y_sh, a.share, b.share)
        epsilon, delta = comm.get().all_reduce(
            [eps_s, delta_s], op="sum", batched=True
        )

    if op == "mul":
        c.share = _beaver_mul_combine(
            c.share, epsilon, delta, a.share, b.share, is_rank0
        )
    elif op == "matmul":
        c.share = _beaver_matmul_combine(
            c.share, epsilon, delta, a.share, b.share, is_rank0
        )
    else:
        z = _eval_ring_op(
            op, epsilon, b.share, *args, **kwargs
        ) + _eval_ring_op(op, a.share, delta, *args, **kwargs)
        if is_rank0:
            z = z + _eval_ring_op(op, epsilon, delta, *args, **kwargs)
        c.share = c.share + z
    if isinstance(dev_c, jax.sharding.NamedSharding):
        c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
    return c


@locked_jit
def _square_combine_jit(r_share, r2_share, eps, is_rank0: bool):
    res = r2_share + jnp.int64(2) * r_share * eps
    return res + jnp.where(is_rank0, eps * eps, jnp.int64(0))


def _square(x):
    from prix.array import Array

    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    if use_fused_kernels() and hasattr(dealer, "square_and_pre"):
        eps_share, r_sh, r2_sh = dealer.square_and_pre(x.share)
        epsilon = comm.get().all_reduce(eps_share, op="sum")
        out_share = _square_combine_jit(r_sh, r2_sh, epsilon, is_rank0)
        return Array.from_shares(out_share, precision=0, device=x.device)

    r, r2 = dealer.square(x.size(), device=x.device)
    eps_share = _sub_jit(x.share, r.share)
    epsilon = comm.get().all_reduce(eps_share, op="sum")
    r2.share = _square_combine_jit(r.share, r2.share, epsilon, is_rank0)
    return r2


def _square_and_mul_untruncated(x, w):
    """Compute untruncated `(x * x, x * w)` in a single communication round."""
    from prix.array import Array

    if getattr(cfg.mpc, "protocol", "beaver") == "fss":
        comm.check_fss_parties()
    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    if use_fused_kernels() and hasattr(dealer, "square_and_pre"):
        eps_sq_sh, r_sh, r2_sh = dealer.square_and_pre(x.share)
    else:
        r, r2 = dealer.square(x.size(), device=x.device)
        eps_sq_sh = _sub_jit(x.share, r.share)
        r_sh, r2_sh = r.share, r2.share

    use_masked_w = (
        masked_weights_active()
        and getattr(w, "_is_parameter", False)
        and (
            not getattr(dealer, "MASKED_WEIGHTS", False)
            or getattr(w, "_wview", None) is not None
        )
    )
    if use_masked_w:
        a_w, c_w = dealer.generate_linear_triple(
            x.size(),
            w.size(),
            "mul",
            device=(x.device, x.device),
            _w_plain=getattr(w, "_plain_encoded", None),
            _wview=getattr(w, "_wview", None),
            _dev_b=w.device,
            **_w_src_kw(w),
        )
        eps_w_sh = _sub_jit(x.share, a_w.share)
        opened = comm.get().all_reduce(
            jnp.stack([eps_sq_sh, eps_w_sh], axis=0), op="sum"
        )
        sq_sh = _square_combine_jit(r_sh, r2_sh, opened[0], is_rank0)
        xw_sh = _linear_mul_combine(c_w.share, opened[1], w.share)
    else:
        a_w, b_w, c_w = dealer.generate_additive_triple(
            x.size(),
            w.size(),
            "mul",
            device=(x.device, w.device, x.device),
        )
        eps_w_sh = _sub_jit(x.share, a_w.share)
        delta_w_sh = _sub_jit(w.share, b_w.share)
        if x.size() == w.size() and x.device == w.device:
            opened = comm.get().all_reduce(
                jnp.stack([eps_sq_sh, eps_w_sh, delta_w_sh], axis=0), op="sum"
            )
            eps_sq, eps_w, delta_w = opened[0], opened[1], opened[2]
        else:
            eps_sq, eps_w, delta_w = comm.get().all_reduce(
                [eps_sq_sh, eps_w_sh, delta_w_sh], op="sum", batched=True
            )
        sq_sh = _square_combine_jit(r_sh, r2_sh, eps_sq, is_rank0)
        xw_sh = _beaver_mul_combine(
            c_w.share, eps_w, delta_w, a_w.share, b_w.share, is_rank0
        )
    return (
        Array.from_shares(sq_sh, precision=0, device=x.device),
        Array.from_shares(xw_sh, precision=0, device=x.device),
    )


@locked_jit(static_argnames=("ring_bits", "m", "is_rank0"))
def _egk_pre_reveal(
    x_share,
    r_share,
    rp_share,
    b_share,
    ring_bits: int,
    m: int,
    is_rank0: bool,
):
    k = 64
    a_p = x_share + (jnp.int64(1) << (ring_bits - 1)) if is_rank0 else x_share
    rpp = (jnp.int64(1) << m) * r_share + rp_share
    return (jnp.int64(1) << (k - ring_bits - 1)) * (
        a_p + (jnp.int64(1) << ring_bits) * b_share + rpp
    )


@locked_jit(static_argnames=("ring_bits", "m", "is_rank0"))
def _egk_post_reveal(
    c, r_share, b_share, ring_bits: int, m: int, is_rank0: bool
):
    k = 64
    two_to_l = jnp.int64(1) << ring_bits
    c_p = c >> (k - ring_bits - 1)
    c_pl = (c_p >> ring_bits) & jnp.int64(1)
    v_share = b_share * (jnp.int64(1) - jnp.int64(2) * c_pl)
    if is_rank0:
        v_share = v_share + c_pl
    base = (jnp.int64(1) << (ring_bits - m)) * v_share - r_share
    if is_rank0:
        pub_offset = -(jnp.int64(1) << (ring_bits - m - 1)) + (
            (c_p % two_to_l) >> m
        )
        return base + pub_offset
    return base


def masked_weights_active():
    """Returns whether static-weight products use masked-weight correlations.

    Controlled by `mpc.masked_weights`: the weight's mask is opened once per
    model and every product with it costs one opening of the other operand.
    "auto" (default) uses them under FSS only, where they are part of the
    published protocols; True also under `protocol: beaver`. 2 parties,
    semi-honest only.
    """
    if getattr(cfg.mpc, "active_security", False):
        return False
    mode = getattr(cfg.mpc, "masked_weights", "auto")
    if isinstance(mode, str):
        mode = mode.strip().lower()
        if mode == "auto":
            return getattr(cfg.mpc, "protocol", "beaver") == "fss"
        if mode not in ("true", "false"):
            raise ValueError(
                f"mpc.masked_weights must be auto, true or false, got {mode!r}"
            )
        mode = mode == "true"
    if not mode:
        return False
    return True


def _secure_int_div(x, y):
    """Compute `[x / y]` for a public nonzero integer with truncation."""
    y_np = np.asarray(y, dtype=np.int64)
    if np.any(y_np == 0):
        raise ZeroDivisionError("Array.div by a public zero")
    if np.any(y_np == np.iinfo(np.int64).min):
        raise OverflowError("Array.div does not support -2^63 divisor")
    neg = y_np < 0
    d = np.abs(y_np)
    res = x.clone()
    if d.ndim == 0 and int(d) & (int(d) - 1) == 0:
        m = int(d).bit_length() - 1
        if m > 0:
            res = res.trunc_pr(62, m)
    else:
        f = int(cfg.encoder.precision_bits)
        if res.precision > f:
            res = res.trunc_pr(62, res.precision - f)
            res.precision = f
        k = f + 4 + int(np.ceil(np.log2(float(d.max()))))
        if k >= 62:
            raise OverflowError(
                f"Array.div divisor too large for 62-bit truncation (k={k})"
            )
        r = np.round(np.ldexp(1.0, k) / d.astype(np.float64)).astype(np.int64)
        res.share = res.share * jnp.asarray(r, dtype=DATATYPE)
        res = res.trunc_pr(62, k)
    if np.any(neg):
        res.share = jnp.where(jnp.asarray(neg), -res.share, res.share)
    return res


def _trunc_pr(x, ring_bits, m, impl_fn=None):
    """Apply interactive 1-round truncation by `m` bits."""
    fn = _trunc_pr_impl if impl_fn is None else impl_fn
    y = fn(x, ring_bits, m)
    if ringprobe.ENABLED:
        sig = (
            cfg.encoder.truncation in ("sigma_ars", "sigma_ars_floor")
            and comm.get().get_world_size() == 2
        )
        ringprobe.record_trunc_outcome(
            ringprobe.trunc_tag("trunc_sigma" if sig else "trunc_egk"),
            x.share,
            y.share,
            int(m),
            bits=True,
            l=(ringprobe.SIGMA_ARS_L if sig else int(ring_bits)),
        )
    return y


def _trunc_pr_impl(x, ring_bits, m):
    from prix.array import Array

    trunc_mode = cfg.encoder.truncation
    if trunc_mode not in ("egk", "sigma_ars", "sigma_ars_floor"):
        raise ValueError(
            f"Unknown encoder.truncation {trunc_mode!r}; expected one of "
            "egk, sigma_ars, sigma_ars_floor."
        )
    if comm.fss_active(trunc_mode in ("sigma_ars", "sigma_ars_floor")):
        from prix import fss

        return fss.sigma_ars_trunc(
            x, m, round_nearest=(trunc_mode == "sigma_ars")
        )
    rb, mi = int(ring_bits), int(m)
    if not (0 < mi < rb <= 62):
        raise ValueError(
            f"EGK trunc_pr requires 0 < m < ring_bits <= 62, got m={mi}, "
            f"ring_bits={rb}"
        )
    ringprobe.record("trunc_egk", x.share)
    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    if use_fused_kernels() and hasattr(dealer, "egk_rng_and_pre"):
        enc_c_share, r_sh, b_sh = dealer.egk_rng_and_pre(x.share, ring_bits, m)
        c = comm.get().all_reduce(enc_c_share, op="sum")
        y_share = _egk_post_reveal(
            c, r_sh, b_sh, int(ring_bits), int(m), is_rank0
        )
        return Array.from_shares(
            y_share, precision=x.precision, device=x.device
        )

    tensor_size = x.size()
    r, r_p, b = dealer.egk_trunc_pr_rng(
        tensor_size, ring_bits, m, device=x.device
    )
    enc_c_share = _egk_pre_reveal(
        x.share, r.share, r_p.share, b.share, int(ring_bits), int(m), is_rank0
    )
    c = comm.get().all_reduce(enc_c_share, op="sum")
    y_share = _egk_post_reveal(
        c, r.share, b.share, int(ring_bits), int(m), is_rank0
    )
    return Array.from_shares(y_share, precision=x.precision, device=x.device)


def _trunc_pr_batch(items, ring_bits=62):
    """Truncate `(x, m)` pairs together in a single communication round."""
    from prix.array import Array
    from prix.array import Ptype

    if len(items) == 1:
        x0, m0 = items[0]
        return (_trunc_pr(x0, ring_bits, m0),)

    trunc_mode = cfg.encoder.truncation
    if trunc_mode not in ("egk", "sigma_ars", "sigma_ars_floor"):
        raise ValueError(
            f"Unknown encoder.truncation {trunc_mode!r}; expected one of "
            "egk, sigma_ars, sigma_ars_floor."
        )
    use_sigma_ars = comm.fss_active(
        trunc_mode in ("sigma_ars", "sigma_ars_floor")
    )
    dealer = get_dealer()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    msgs = []
    meta = []

    if use_sigma_ars:
        from prix.fss.truncation import _ARS_GAP_BITS
        from prix.fss.truncation import _sigma_ars_eval_jit

        round_nearest = trunc_mode == "sigma_ars"
        for x, m in items:
            ringprobe.record("trunc_egk", x.share)
            f_i = int(m)
            x_flat = x.share.reshape(-1)
            if f_i <= 0 or int(x_flat.size) == 0:
                meta.append(("noop", x, None))
                continue
            key = dealer.generate_sigma_tr_key(
                x.size(), j_depth=f_i, device=x.device, with_msb=True
            )
            r_sh = key[0]
            offset = (1 << _ARS_GAP_BITS) + (
                (1 << (f_i - 1)) if round_nearest else 0
            )
            shifted = x_flat + jnp.int64(offset) if is_rank0 else x_flat
            msgs.append(shifted + r_sh.reshape(-1))
            meta.append(("sigma", x, (f_i, int(x_flat.size), key)))
        if msgs:
            opened_cat = comm.get().all_reduce(
                jnp.concatenate(msgs, axis=0), op="sum"
            )
        else:
            opened_cat = None
        outs = []
        offset = 0
        for kind, x, info in meta:
            if kind == "noop":
                outs.append(x)
                continue
            (
                f_i,
                n_i,
                (_, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh),
            ) = info
            x_hat = opened_cat[offset : offset + n_i]
            offset += n_i
            y_flat = _sigma_ars_eval_jit(
                x_hat,
                r_hi_sh.reshape(-1),
                msb_sh.reshape(-1),
                s_dcf,
                cw_dcf,
                v_cw_dcf,
                g_cw_dcf,
                party_id,
                f_i,
            )
            outs.append(
                Array.from_shares(
                    y_flat.reshape(x.size()),
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                )
            )
    else:
        fused = use_fused_kernels() and hasattr(dealer, "egk_rng_and_pre")
        for x, m in items:
            ringprobe.record("trunc_egk", x.share)
            m_i = int(m)
            x_flat = x.share.reshape(-1)
            if m_i <= 0 or int(x_flat.size) == 0:
                meta.append(("noop", x, None))
                continue
            if fused:
                enc_c_sh, r_sh, b_sh = dealer.egk_rng_and_pre(
                    x.share, ring_bits, m_i
                )
            else:
                r, r_p, b = dealer.egk_trunc_pr_rng(
                    x.size(), ring_bits, m_i, device=x.device
                )
                enc_c_sh = _egk_pre_reveal(
                    x.share,
                    r.share,
                    r_p.share,
                    b.share,
                    int(ring_bits),
                    m_i,
                    is_rank0,
                )
                r_sh, b_sh = r.share, b.share
            msgs.append(enc_c_sh.reshape(-1))
            meta.append(("egk", x, (m_i, int(x_flat.size), r_sh, b_sh)))
        if msgs:
            opened_cat = comm.get().all_reduce(
                jnp.concatenate(msgs, axis=0), op="sum"
            )
        else:
            opened_cat = None
        outs = []
        offset = 0
        for kind, x, info in meta:
            if kind == "noop":
                outs.append(x)
                continue
            m_i, n_i, r_sh, b_sh = info
            c_flat = opened_cat[offset : offset + n_i]
            offset += n_i
            y_sh = _egk_post_reveal(
                c_flat.reshape(x.size()),
                r_sh,
                b_sh,
                int(ring_bits),
                m_i,
                is_rank0,
            )
            outs.append(
                Array.from_shares(y_sh, precision=x.precision, device=x.device)
            )

    if ringprobe.ENABLED:
        sig = (
            cfg.encoder.truncation in ("sigma_ars", "sigma_ars_floor")
            and comm.get().get_world_size() == 2
        )
        tag = ringprobe.trunc_tag("trunc_sigma" if sig else "trunc_egk")
        l_val = ringprobe.SIGMA_ARS_L if sig else int(ring_bits)
        for (x, m), y in zip(items, outs, strict=True):
            if int(m) > 0:
                ringprobe.record_trunc_outcome(
                    tag, x.share, y.share, int(m), bits=True, l=l_val
                )
    return tuple(outs)


_LUT_DOT_CHUNK_ELEMS = 1 << 22


def _lut_dot_block(oh_block, sh_block, tbls):
    """Evaluate stacked LUT tables `tbls` `(M, S)` against one row block."""
    size = int(tbls.shape[-1])
    idx_dt = jnp.int32 if size < (1 << 30) else DATATYPE
    arange = jnp.arange(size, dtype=idx_dt)
    idx = (arange[None, :] + sh_block.astype(idx_dt)[:, None]) % size
    return tuple(
        jnp.einsum("rs,rs->r", oh_block, tbls[m, idx])
        for m in range(tbls.shape[0])
    )


def _lut_dot_1win(oh, sh, tbls):
    """Chunked dot of `one_hot_share` `(N, S)` with `tbls` `(M, S)`."""
    n, size = int(oh.shape[0]), int(tbls.shape[-1])
    m_tables = int(tbls.shape[0])
    chunk = max(1, _LUT_DOT_CHUNK_ELEMS // max(1, size))
    if n <= chunk:
        return _lut_dot_block(oh, sh, tbls)
    n_full = n // chunk
    init = tuple(jnp.zeros((n,), dtype=DATATYPE) for _ in range(m_tables))

    def body(i, acc):
        row0 = i * chunk
        oh_c = jax.lax.dynamic_slice(oh, (row0, 0), (chunk, size))
        sh_c = jax.lax.dynamic_slice(sh, (row0,), (chunk,))
        vals = _lut_dot_block(oh_c, sh_c, tbls)
        return tuple(
            jax.lax.dynamic_update_slice(a, v, (row0,))
            for a, v in zip(acc, vals, strict=True)
        )

    acc = jax.lax.fori_loop(0, n_full, body, init)
    rem = n - n_full * chunk
    if rem:
        row0 = n_full * chunk
        oh_c = oh[row0:]
        sh_c = sh[row0:]
        vals = _lut_dot_block(oh_c, sh_c, tbls)
        acc = tuple(
            jax.lax.dynamic_update_slice(a, v, (row0,))
            for a, v in zip(acc, vals, strict=True)
        )
    return acc


def _lut_dot_multi(oh, sh, tbls):
    """Dot `one_hot_share` `(K * W, S)` with stacked tables `(K, M, S)`."""
    k_wins, m_tables, size = (
        int(tbls.shape[0]),
        int(tbls.shape[1]),
        int(tbls.shape[2]),
    )
    n = int(oh.shape[0])
    w = n // k_wins
    init = tuple(jnp.zeros((n,), dtype=DATATYPE) for _ in range(m_tables))
    if w == 0:
        return init

    def body(k, acc):
        row0 = k * w
        oh_k = jax.lax.dynamic_slice(oh, (row0, 0), (w, size))
        sh_k = jax.lax.dynamic_slice(sh, (row0,), (w,))
        vals = _lut_dot_1win(oh_k, sh_k, tbls[k])
        return tuple(
            jax.lax.dynamic_update_slice(a, v, (row0,))
            for a, v in zip(acc, vals, strict=True)
        )

    return jax.lax.fori_loop(0, k_wins, body, init)


@jax.jit
def _lut_gather_dot(one_hot_share, z_revealed, lut):
    size = lut.shape[-1]
    sh = z_revealed % size
    if lut.ndim == 1:
        return _lut_dot_1win(one_hot_share, sh, lut[None, :])[0]
    return _lut_dot_multi(one_hot_share, sh, lut[:, None, :])[0]


@jax.jit
def _bior_lut_gather_dot(one_hot_share, z_revealed, luts):
    """`luts` is (2, size), or (K, 2, size) for K stacked windows."""
    size = luts.shape[-1]
    sh = z_revealed % size
    if luts.ndim == 2:
        return _lut_dot_1win(one_hot_share, sh, luts)
    return _lut_dot_multi(one_hot_share, sh, luts)


def _check_stacked_tables(x, luts, table_ndim):
    """Checks that K stacked tables come with x stacked K-fold along axis 0.

    Stacked tables have one more leading axis than a single table, and each
    block of x along axis 0 uses one window.
    """
    if luts.ndim == table_ndim + 1 and (
        x.dim() == 0 or x.size()[0] != luts.shape[0]
    ):
        raise ValueError(
            f"{luts.shape[0]} stacked tables need an input stacked along axis "
            f"0 with {luts.shape[0]} entries, got shape {tuple(x.size())}"
        )


def _evaluate_lut(x, lut):
    """Evaluate a 1D Wavelet Look-Up Table (Haar) on secret-shared Array x."""
    from prix.array import Array
    from prix.array import IgnoreEncodings

    lut = to_jax(lut, device=replicated_device(x.device), dtype=DATATYPE)
    size = int(lut.shape[-1])
    _check_stacked_tables(x, lut, 1)
    if comm.fss_active(
        cfg.encoder.lut_indexing == "wave"
        and size > 0
        and (size & (size - 1)) == 0
    ):
        from prix import fss

        return fss.wave_haar_lut(x, lut, truncation=0)
    dealer = get_dealer()
    shape = x.size()
    x_flat = x.flatten()

    r, one_hot_r = dealer.generate_one_hot(x_flat.size(), size, device=x.device)

    with IgnoreEncodings([x_flat, r]):
        z = x_flat - r
        z_revealed = z.reveal()

    if z_revealed.ndim > 0 and z_revealed.size > 0:
        res_share = _lut_gather_dot(one_hot_r.share, z_revealed, lut)
        result = Array.from_shares(
            res_share, precision=one_hot_r.precision, device=x.device
        )
    else:
        shift_amount = z_revealed % size
        one_hot_r = one_hot_r.roll(int(shift_amount.item()))
        lookup = one_hot_r * lut
        result = lookup.sum()
    return result.reshape(shape)


def _evaluate_bior_lut(x, luts, scale, bias):
    """Evaluate a Bior2.2 Wavelet Look-Up Table on secret-shared Array x."""
    from prix.array import Array
    from prix.array import IgnoreEncodings

    dealer = get_dealer()
    luts = to_jax(luts, device=replicated_device(x.device), dtype=DATATYPE)
    _check_stacked_tables(x, luts, 2)
    size = luts.shape[-1]
    shape = x.size()
    x_flat = x.flatten()
    bias = int(bias)
    defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
    l0, l1 = luts[..., 0, :], luts[..., 1, :]
    if defer:
        from prix.fss.wave import _lut_scale_bits

        f = int(cfg.encoder.precision_bits)
        s_out = _lut_scale_bits(bias) if bias > 0 else 0
        if bias == s_out:
            c0s = l0
        else:
            c0s = jnp.round(
                l0.astype(jnp.float64) / float(1 << (bias - s_out))
            ).astype(DATATYPE)
        if bias == 0:
            ds = jnp.zeros_like(c0s)
        else:
            ds = jnp.round(
                (l1 - l0).astype(jnp.float64) / float(1 << (2 * bias - s_out))
            ).astype(DATATYPE)
    elif bias > 0:
        half = jnp.int64(1 << (bias - 1))
        c0s = (l0 + half) >> jnp.int64(bias)
        ds = (l1 - l0 + half) >> jnp.int64(bias)
    else:
        c0s, ds = l0, l1 - l0
    luts_scaled = jnp.stack([c0s, ds], axis=-2)

    r, one_hot_r = dealer.generate_one_hot(x_flat.size(), size, device=x.device)

    with IgnoreEncodings([x_flat, r]):
        z = x_flat - r
        z_revealed = z.reveal()

    if z_revealed.ndim > 0 and z_revealed.size > 0:
        s0, s1 = _bior_lut_gather_dot(one_hot_r.share, z_revealed, luts_scaled)
        lut0 = Array.from_shares(
            s0, precision=one_hot_r.precision, device=x.device
        )
        dlut = Array.from_shares(
            s1, precision=one_hot_r.precision, device=x.device
        )
    else:
        shift_amount = z_revealed % size
        one_hot_r = one_hot_r.roll(int(shift_amount.item()))
        lut0 = (one_hot_r * luts_scaled[0]).sum()
        dlut = (one_hot_r * luts_scaled[1]).sum()

    with IgnoreEncodings([scale, lut0, dlut]):
        scaling = scale.flatten()
        if defer:
            lut = dlut * scaling + lut0
            result = lut.reshape(shape)
            result.precision = f + s_out
        else:
            lut = dlut * scaling + (2**bias) * lut0
            result = lut.trunc_pr(62, bias)
            result = result.reshape(shape)
            result.precision = x.precision
    return result


def _resolve_embed_method(method):
    """Return True if embedding lookup should use 2-party FSS DPF."""
    if method is None:
        m = "auto"
    elif isinstance(method, str):
        m = method.strip().lower()
    else:
        raise ValueError(
            f"Unknown embedding method {method!r}; "
            "expected 'auto', 'fss', or 'arithmetic'"
        )
    if m == "auto":
        return comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss")
    if m in ("fss", "dpf"):
        return comm.fss_active(True)
    if m in ("arithmetic", "one_hot", "beaver"):
        return False
    raise ValueError(
        f"Unknown embedding method {method!r}; "
        "expected 'auto', 'fss', or 'arithmetic'"
    )


def _unscale_embed_indices(x, use_fss: bool):
    """Unscale fixed-point indices `x` (`precision > 0`) to `precision == 0`."""
    if x.precision <= 0:
        return x
    from prix.array import Array

    p = int(x.precision)
    if x.nelement() == 0:
        return Array.from_shares(
            x.share, precision=0, device=x.device, ptype=x.ptype
        )
    if comm.get().get_world_size() == 1:
        return Array.from_shares(
            jax.lax.shift_right_arithmetic(x.share, jnp.int64(p)),
            precision=0,
            device=x.device,
            ptype=x.ptype,
        )
    if use_fss:
        from prix import fss

        return fss.sigma_tr_trunc(x, p)
    unscaled = x.trunc_pr(62, p)
    unscaled.precision = 0
    return unscaled


@jax.jit
def _shift_one_hot_rows(one_hot_share, shift_amount):
    size = one_hot_share.shape[1]
    arange = jnp.arange(size, dtype=DATATYPE)
    indices = (arange[None, :] - shift_amount[:, None]) % size
    return jnp.take_along_axis(one_hot_share, indices, axis=1)


_EMBED_ARITH_CHUNK_ELEMS = 1 << 22  # ~32 MiB of int64 shifted one-hot per chunk
_EMBED_LIMB_MAX_ELEMS = 1 << 23  # ~256 MiB of float64 16-bit RHS limbs per tile
_EMBED_LIMB_COL_TILE = 256


def _prepare_embed_lookup(x, table, return_one_hot: bool):
    """Validate `(vocab_size, embed_dim)` table and handle empty inputs."""
    from prix.array import Array
    from prix.array import Ptype

    is_private_table = isinstance(table, Array)
    embed_shape = table.size() if is_private_table else np.shape(table)
    if len(embed_shape) != 2:
        raise ValueError(
            f"Embedding table must be 2-D (vocab_size, embed_dim), "
            f"got shape {embed_shape}"
        )
    vocab_size = int(embed_shape[0])
    embed_dim = int(embed_shape[1])
    if vocab_size < 1:
        raise ValueError(f"Embedding vocab_size must be >= 1, got {vocab_size}")
    out_shape = x.size() + (embed_dim,)
    out_prec = (
        table.precision if is_private_table else int(cfg.encoder.precision_bits)
    )
    n_elems = int(x.nelement())
    if n_elems == 0:
        empty_out = Array.from_shares(
            jnp.zeros(out_shape, dtype=DATATYPE),
            precision=out_prec,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_one_hot:
            empty_oh = Array.from_shares(
                jnp.zeros((0, vocab_size), dtype=DATATYPE),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return None, (empty_out, empty_oh)
        return None, empty_out
    return (
        is_private_table,
        vocab_size,
        embed_dim,
        out_shape,
        out_prec,
        n_elems,
    ), None


def _public_embed_matmul_chunks(
    n_elems,
    chunk_size,
    oh_chunk_fn,
    table,
    out_prec,
    device,
    encoded_table=None,
):
    """Contract chunked `(N, V)` int64 one-hot shares with public `table`."""
    from prix.ring import _MATMUL_MAX_K_16
    from prix.ring import _MATMUL_MAX_K_22
    from prix.ring import _dot_i64_vec
    from prix.ring import _int64_matmul_presplit16
    from prix.ring import _split_u16_f64
    from prix.ring import _use_int8_matmul

    embed_enc = (
        encoded_table
        if encoded_table is not None
        else encode(table, precision=out_prec, device=replicated_device(device))
    )
    if n_elems == 1 and jax.default_backend() == "cpu":
        return _dot_i64_vec(oh_chunk_fn(0, 1), embed_enc)
    if n_elems <= chunk_size:
        return _int64_matmul(oh_chunk_fn(0, n_elems), embed_enc)

    vocab_size, embed_dim = int(embed_enc.shape[0]), int(embed_enc.shape[1])
    can_presplit16 = (
        not _use_int8_matmul()
        and _MATMUL_MAX_K_22 < vocab_size <= _MATMUL_MAX_K_16
    )
    if not can_presplit16:
        return jnp.concatenate(
            [
                _int64_matmul(
                    oh_chunk_fn(s, min(s + chunk_size, n_elems)), embed_enc
                )
                for s in range(0, n_elems, chunk_size)
            ],
            axis=0,
        )

    if vocab_size * embed_dim <= _EMBED_LIMB_MAX_ELEMS:
        b0, b1, b2, b3 = _split_u16_f64(embed_enc)
        return jnp.concatenate(
            [
                _int64_matmul_presplit16(
                    oh_chunk_fn(s, min(s + chunk_size, n_elems)),
                    b0,
                    b1,
                    b2,
                    b3,
                )
                for s in range(0, n_elems, chunk_size)
            ],
            axis=0,
        )

    oh_chunks = [
        oh_chunk_fn(s, min(s + chunk_size, n_elems))
        for s in range(0, n_elems, chunk_size)
    ]
    col_parts = []
    for d0 in range(0, embed_dim, _EMBED_LIMB_COL_TILE):
        d1 = min(d0 + _EMBED_LIMB_COL_TILE, embed_dim)
        b0, b1, b2, b3 = _split_u16_f64(embed_enc[:, d0:d1])
        col_parts.append(
            jnp.concatenate(
                [
                    _int64_matmul_presplit16(oh_c, b0, b1, b2, b3)
                    for oh_c in oh_chunks
                ],
                axis=0,
            )
        )
    return jnp.concatenate(col_parts, axis=1)


def _finish_embed_lookup(
    n_elems,
    chunk_size,
    oh_chunk_fn,
    table,
    meta,
    device,
    return_one_hot: bool = False,
    encoded_table=None,
):
    """Complete embedding contraction from `oh_chunk_fn(start, end)`."""
    from prix.array import Array
    from prix.array import Ptype

    is_private_table, _, _, out_shape, out_prec, _ = meta
    if not is_private_table and not return_one_hot:
        out_sh = _public_embed_matmul_chunks(
            n_elems,
            chunk_size,
            oh_chunk_fn,
            table,
            out_prec,
            device,
            encoded_table=encoded_table,
        )
        return Array.from_shares(
            out_sh.reshape(out_shape),
            precision=out_prec,
            device=device,
            ptype=Ptype.arithmetic,
        )

    if n_elems <= chunk_size:
        oh_sh = oh_chunk_fn(0, n_elems)
    else:
        oh_sh = jnp.concatenate(
            [
                oh_chunk_fn(s, min(s + chunk_size, n_elems))
                for s in range(0, n_elems, chunk_size)
            ],
            axis=0,
        )
    oh = Array.from_shares(
        oh_sh, precision=0, device=device, ptype=Ptype.arithmetic
    )
    if is_private_table:
        lookup = oh.matmul(table)
    else:
        out_sh = _public_embed_matmul_chunks(
            n_elems,
            n_elems,
            lambda _s, _e: oh_sh,
            table,
            out_prec,
            device,
            encoded_table=encoded_table,
        )
        lookup = Array.from_shares(
            out_sh,
            precision=out_prec,
            device=device,
            ptype=Ptype.arithmetic,
        )
    out = lookup.reshape(out_shape)
    if return_one_hot:
        return out, oh
    return out


def _evaluate_embed(
    x,
    embed,
    embed_obj=None,
    method=None,
    return_one_hot=False,
    encoded_table=None,
):
    """Evaluate an embedding lookup on secret-shared indices `x`.

    Dispatches between 2-party FSS (BGI16 arithmetic-leaf DPF, `O(N log V)`
    preprocessing) and `n`-party arithmetic one-hot Beaver lookup (`O(N V)`
    preprocessing), supporting both secret-shared (`Array`) and public
    (`jax.Array` / `np.ndarray`, 1 online round) embedding tables.
    """
    from prix.array import Array
    from prix.array import IgnoreEncodings

    if embed_obj is not None and not isinstance(embed, Array):
        table = embed_obj
        if isinstance(table, Array):
            table = table.clone()
            table.share = embed
    else:
        table = embed

    meta, empty = _prepare_embed_lookup(x, table, return_one_hot)
    use_fss = _resolve_embed_method(method)
    if meta is None:
        return empty

    x_idx = _unscale_embed_indices(x, use_fss)
    if use_fss:
        from prix import fss

        return fss.fss_embed(
            x_idx,
            table,
            return_one_hot=return_one_hot,
            encoded_table=encoded_table,
        )

    _, size, _, _, _, n_elems = meta
    dealer = get_dealer()
    x_flat = x_idx.flatten()
    r, one_hot_r = dealer.generate_one_hot(x_flat.size(), size, device=x.device)

    with IgnoreEncodings([x_flat, r]):
        z = x_flat - r
        shift_flat = (z.reveal() % size).reshape(-1)

    chunk = max(16, _EMBED_ARITH_CHUNK_ELEMS // max(1, size))
    oh_r_sh = one_hot_r.share
    return _finish_embed_lookup(
        n_elems,
        chunk,
        lambda s, e: _shift_one_hot_rows(oh_r_sh[s:e], shift_flat[s:e]),
        table,
        meta,
        x.device,
        return_one_hot=return_one_hot,
        encoded_table=encoded_table,
    )


# ------------------------------------------------------------------------------
# Dealer-assisted 2- and 3-round N-party comparisons (`mpc.cmp: "onehot"`)
# ------------------------------------------------------------------------------


def _cmp_method() -> str:
    """Return `mpc.cmp`: 'onehot' (default) or 'gmw'."""
    m = str(getattr(cfg.mpc, "cmp", "onehot") or "onehot").strip().lower()
    if m not in ("onehot", "gmw"):
        raise ValueError(f"mpc.cmp must be 'onehot' or 'gmw', got {m!r}")
    return m


def _onehot_rounds() -> int:
    """Return `mpc.cmp_rounds`: 3 (Pi_OneHot-3R) or 2 (Pi_OneHot-Cmp)."""
    r = int(getattr(cfg.mpc, "cmp_rounds", 3))
    if r not in (2, 3):
        raise ValueError(f"mpc.cmp_rounds must be 2 or 3, got {r!r}")
    return r


def _onehot_active() -> bool:
    """Return True when non-FSS comparisons use OneHot-Cmp (N >= 2 parties)."""
    return (
        comm.get().get_world_size() >= 2
        and getattr(cfg.mpc, "protocol", "beaver") != "fss"
        and _cmp_method() == "onehot"
    )


def _onehot_setup(x, kind, nbits=None, widen=False):
    """Resolve layout, chunk_bits, f2_monos, shape, and element count."""
    from prix import onehot_cmp

    if comm.get().get_world_size() < 2:
        raise ValueError("mpc.cmp: onehot needs at least 2 computing parties")
    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    if nbits is None:
        eff_bits = cfg_bits
    elif widen:
        eff_bits = min(64, int(nbits))
    else:
        eff_bits = min(cfg_bits, int(nbits))
    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    f2_monos = _onehot_rounds() == 3
    lay = onehot_cmp.resolve_layout(
        kind, eff_bits, chunk_bits, f2_monos=f2_monos
    )
    shape = x.size()
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    return lay, chunk_bits, f2_monos, shape, n


def _onehot_cmp(x, kind, nbits=None, widen=False):
    """Compute `[x < 0]` ('ltz') or `[x == 0]` ('eqz') via onehot_cmp."""
    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, f2_monos, shape, n = _onehot_setup(
        x, kind, nbits=nbits, widen=widen
    )
    ringprobe.record("cmp", x.share)
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    dealer = get_dealer()
    r, m, blk = dealer.generate_onehot_cmp(
        n,
        kind,
        lay.nbits,
        chunk_bits,
        mode="cmp",
        f2_monos=f2_monos,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e = fss.reveal_packed_bits(
        onehot_cmp.cdf_masked_bits(c, blk.share, m.share, lay)
    )
    if f2_monos:
        z_xor = onehot_cmp.f2_output_xor_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
        d_bit = onehot_cmp.extract_dabit_bit(m.share)
        u = fss.reveal_packed_bits(z_xor ^ d_bit)
        d_off = lay.total_words + onehot_cmp.mono_words(lay)
        z = onehot_cmp.f2_b2a_finish(u, blk.share[:, d_off], is_rank0)
    else:
        z = onehot_cmp.cdf_output_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
    return Array.from_shares(
        z.reshape(shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def _onehot_relu(x, return_ltz: bool = False):
    """Compute Beaver-free fused ReLU (3-round Pi_OneHot-3R or 2-round)."""
    ringprobe.record("cmp", x.share)
    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, f2_monos, shape, n = _onehot_setup(x, "ltz")
    if n == 0:
        relu_arr = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_ltz:
            ltz_arr = Array.from_shares(
                jnp.zeros(shape, dtype=DATATYPE),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return relu_arr, ltz_arr
        return relu_arr

    dealer = get_dealer()
    r, m, blk = dealer.generate_onehot_cmp(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode="relu",
        f2_monos=f2_monos,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e = fss.reveal_packed_bits(
        onehot_cmp.cdf_masked_bits(c, blk.share, m.share, lay)
    )
    if f2_monos:
        z_xor = onehot_cmp.f2_output_xor_share(
            c, e, blk.share, lay, is_rank0, col_offset=lay.total_words
        )
        d_bit = onehot_cmp.extract_dabit_bit(m.share)
        u = fss.reveal_packed_bits(z_xor ^ d_bit)
        d_off = lay.total_words + onehot_cmp.mono_words(lay)
        z, relu_sh, _ = onehot_cmp.f2_relu_finish(
            c,
            u,
            r.share,
            blk.share[:, d_off],
            blk.share[:, d_off + 1],
            x_flat,
            is_rank0,
        )
    else:
        z, relu_sh = onehot_cmp.cdf_relu_output_shares(
            c,
            e,
            blk.share,
            None,
            r.share,
            lay,
            is_rank0,
            x_share=x_flat,
            g_col_offset=lay.total_words,
        )
    relu_arr = Array.from_shares(
        relu_sh.reshape(shape),
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    if return_ltz:
        ltz_arr = Array.from_shares(
            z.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return relu_arr, ltz_arr
    return relu_arr


def _onehot_ltz_and_abs_lt(x, width, return_neg_part: bool = False):
    """Compute `(x < 0, |x| < width[, x * (x < 0)])` sharing r and CDF."""
    ringprobe.record("cmp", x.share)
    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, f2_monos, shape, n = _onehot_setup(x, "ltz")
    if n == 0:
        ltz_arr = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        if return_neg_part:
            neg_arr = Array.from_shares(
                jnp.zeros(shape, dtype=DATATYPE),
                precision=x.precision,
                device=x.device,
                ptype=Ptype.arithmetic,
            )
            return ltz_arr, check_arr, neg_arr
        return ltz_arr, check_arr

    mode = "ltz_abs_lt_neg" if return_neg_part else "ltz_abs_lt"
    dealer = get_dealer()
    r, m, blk = dealer.generate_onehot_cmp(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode=mode,
        f2_monos=f2_monos,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    w_int = int(round(float(width) * (1 << x.precision)))
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    e_3 = fss.reveal_packed_bits(
        onehot_cmp.cdf_ltz_abs_lt_masked_bits(c, w_int, blk.share, m.share, lay)
    )
    if f2_monos:
        w_i64 = jnp.asarray(w_int, dtype=DATATYPE)
        w_m1 = jnp.asarray(w_int - 1, dtype=DATATYPE)
        z_xor_3 = onehot_cmp.f2_multi_output_xor_shares(
            [c, c - w_i64, c + w_m1],
            e_3,
            blk.share,
            lay,
            is_rank0,
            col_offset=lay.total_words,
        )
        d_bit_3 = onehot_cmp.extract_dabit_bit(m.share).T
        u_3 = fss.reveal_packed_bits(z_xor_3 ^ d_bit_3)
        d_off = lay.total_words + 3 * onehot_cmp.mono_words(lay)
        z1 = onehot_cmp.f2_b2a_finish(u_3[1], blk.share[:, d_off + 1], is_rank0)
        z2 = onehot_cmp.f2_b2a_finish(u_3[2], blk.share[:, d_off + 2], is_rank0)
        check_sh = z1 - z2
        if return_neg_part:
            z0, _, neg_sh = onehot_cmp.f2_relu_finish(
                c,
                u_3[0],
                r.share,
                blk.share[:, d_off],
                blk.share[:, d_off + 3],
                x_flat,
                is_rank0,
            )
            return (
                Array.from_shares(
                    z0.reshape(shape),
                    precision=0,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                ),
                Array.from_shares(
                    check_sh.reshape(shape),
                    precision=0,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                ),
                Array.from_shares(
                    neg_sh.reshape(shape),
                    precision=x.precision,
                    device=x.device,
                    ptype=Ptype.arithmetic,
                ),
            )
        z0 = onehot_cmp.f2_b2a_finish(u_3[0], blk.share[:, d_off], is_rank0)
        return (
            Array.from_shares(
                z0.reshape(shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                check_sh.reshape(shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
        )

    out = onehot_cmp.cdf_ltz_abs_lt_output_shares(
        c,
        w_int,
        e_3,
        blk.share,
        r.share,
        lay,
        is_rank0,
        with_neg=return_neg_part,
        col_offset=lay.total_words,
    )
    if return_neg_part:
        z0, check_sh, neg_sh = out
        return (
            Array.from_shares(
                z0.reshape(shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                check_sh.reshape(shape),
                precision=0,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                neg_sh.reshape(shape),
                precision=x.precision,
                device=x.device,
                ptype=Ptype.arithmetic,
            ),
        )
    z0, check_sh = out
    return (
        Array.from_shares(
            z0.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        ),
        Array.from_shares(
            check_sh.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        ),
    )


def _onehot_lt_multi(
    x, thresholds, thresholds_are_raw: bool = False, nbits=None, widen=False
):
    """Compute stacked `[x < t_0, ..., x < t_{K-1}]` sharing r and CDF."""
    ringprobe.record("cmp", x.share)
    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, f2_monos, shape, n = _onehot_setup(
        x, "ltz", nbits=nbits, widen=widen
    )
    k = len(thresholds)
    if k == 0 or n == 0:
        return Array.from_shares(
            jnp.zeros((k,) + shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    if thresholds_are_raw:
        raw_t = [int(t) for t in thresholds]
    else:
        scale = float(1 << x.precision)
        raw_t = [int(round(float(t) * scale)) for t in thresholds]

    dealer = get_dealer()
    r, m, blk = dealer.generate_onehot_cmp(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode=f"multi_{k}",
        f2_monos=f2_monos,
        device=x.device,
    )
    is_rank0 = comm.get().get_rank() == 0
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = to_jax(comm.get().all_reduce(x_flat + r.share), dtype=DATATYPE)
    c_list = [c - jnp.asarray(t, dtype=DATATYPE) for t in raw_t]
    e_k = fss.reveal_packed_bits(
        onehot_cmp.cdf_multi_masked_bits(c_list, blk.share, m.share, lay)
    )
    if f2_monos:
        z_xor_k = onehot_cmp.f2_multi_output_xor_shares(
            c_list,
            e_k,
            blk.share,
            lay,
            is_rank0,
            col_offset=lay.total_words,
        )
        d_bit_k = onehot_cmp.extract_dabit_bit(m.share).T
        u_k = fss.reveal_packed_bits(z_xor_k ^ d_bit_k)
        d_off = lay.total_words + k * onehot_cmp.mono_words(lay)
        out_shares = onehot_cmp.f2_b2a_finish(
            u_k, blk.share[:, d_off : d_off + k].T, is_rank0
        )
    else:
        out_shares = onehot_cmp.cdf_multi_output_shares(
            c_list,
            e_k,
            blk.share,
            lay,
            is_rank0,
            col_offset=lay.total_words,
        )
    return Array.from_shares(
        out_shares.reshape((k,) + shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )

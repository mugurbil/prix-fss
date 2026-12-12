#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Arithmetic MPC ring protocols: Beaver, truncation, LUTs, and shuffling."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.config.config import SIGMA_ARS_MODES
from prix.config.config import STEP_ARS_MODES
from prix.config.config import STEP_TELE_MODES
from prix.config.config import TRUNCATION_MODES
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.diagnostics.breakdown import scoped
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


@scoped(lambda op, *a, **kw: str(op))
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
            from prix.diagnostics.cost_model import _MetaShare

            w_plain = getattr(y, "_plain_encoded", None)
            if (
                w_plain is not None
                and not getattr(dealer, "MASKED_WEIGHTS", False)
                and not isinstance(w_plain, _MetaShare)
            ):
                stage_dev = (
                    dev_b
                    if dev_b is not None
                    else (
                        jax.devices()[0]
                        if jax.default_backend() != "cpu"
                        else None
                    )
                )
                if stage_dev is not None:
                    w_plain = to_jax(w_plain, device=stage_dev, dtype=DATATYPE)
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
            from prix.diagnostics.cost_model import is_symbolic_mode

            if is_symbolic_mode():
                comm.get().all_reduce(x_sh - a.share, op="sum")
                return c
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
    if op == "matmul" and getattr(y, "_shared_weight_id", None) is not None:
        from prix.distributed.pipeline import staggered_shared_weight_beaver

        shared_out = staggered_shared_weight_beaver(x, y)
        if shared_out is not None:
            return shared_out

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

    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        if x.size() == y.size() and dev_a == dev_b:
            comm.get().all_reduce(
                _MetaShare((2,) + x.size(), np.int64), op="sum"
            )
        else:
            comm.get().all_reduce([x_sh, y_sh], op="sum", batched=True)
        return c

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
        b_eff = b.share + delta if is_rank0 else b.share
        z = _eval_ring_op(op, epsilon, b_eff, *args, **kwargs) + _eval_ring_op(
            op, a.share, delta, *args, **kwargs
        )
        c.share = c.share + z
    if isinstance(dev_c, jax.sharding.NamedSharding):
        c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
    return c


@locked_jit
def _square_combine_jit(r_share, r2_share, eps, is_rank0: bool):
    res = r2_share + jnp.int64(2) * r_share * eps
    return res + jnp.where(is_rank0, eps * eps, jnp.int64(0))


@locked_jit
def _bit_mul_pre_jit(x_share, b_share, rx_share, rb_share):
    from prix.communicator.bits import _pack_bits_1d_jit

    d = (x_share - rx_share).reshape(-1)
    u_bits = (
        jax.lax.bitcast_convert_type(b_share ^ rb_share, jnp.uint64)
        & jnp.uint64(1)
    ).reshape(-1)
    n = u_bits.shape[0]
    rem = n % 64
    if rem != 0:
        u_bits = jnp.pad(u_bits, (0, 64 - rem))
    return jnp.concatenate([d, _pack_bits_1d_jit(u_bits)], axis=0)


@functools.partial(jax.jit, static_argnames=("shape", "n", "is_rank0"))
def _bit_mul_post_jit(
    gathered, rx_share, rb_share, w_share, shape, n, is_rank0
):
    from prix.communicator.bits import _unpack_bits_1d_jit

    d = gathered[0][:n]
    u_packed = gathered[0][n:]
    for g in gathered[1:]:
        d = d + g[:n]
        u_packed = u_packed ^ g[n:]
    u = _unpack_bits_1d_jit(u_packed, n)
    rx = rx_share.reshape(-1)
    rb = rb_share.reshape(-1)
    w = w_share.reshape(-1)
    out = u * rx + (jnp.int64(1) - jnp.int64(2) * u) * (d * rb + w)
    if is_rank0:
        out = out + u * d
    return out.reshape(shape)


def _can_bit_mul(x, b) -> bool:
    import prix
    from prix.array import Array
    from prix.array import Ptype

    return (
        isinstance(x, Array)
        and isinstance(b, Array)
        and x.ptype == Ptype.arithmetic
        and b.ptype == Ptype.arithmetic
        and b.precision == 0
        and x.size() == b.size()
        and x.device == b.device
        and not isinstance(x.device, jax.sharding.NamedSharding)
        and not getattr(cfg.mpc, "active_security", False)
        and not (
            prix.is_grad_enabled() and (x.requires_grad or b.requires_grad)
        )
        and comm.get().get_world_size() >= 2
    )


def bit_mul_gen(x, b):
    """Round generator: 1-round `8.125 B/elem` multiply with binary `b`."""
    import prix
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if not _can_bit_mul(x, b):
        if (
            isinstance(x, Array)
            and isinstance(b, Array)
            and x.size() == b.size()
            and int(b.precision) == 0
            and comm.get().get_world_size() >= 2
            and getattr(cfg.mpc, "protocol", "beaver") != "fss"
            and not getattr(cfg.mpc, "active_security", False)
            and not (
                prix.is_grad_enabled() and (x.requires_grad or b.requires_grad)
            )
        ):
            out = yield from _beaver_mul_gen(x, b)
            out.precision = x.precision
            return out
        return x * b

    shape = x.size()
    n = int(x.nelement())
    if n == 0:
        return x.clone()

    dealer = get_dealer()
    r_b, r_x, w = dealer.generate_bit_mul_triple(shape, device=x.device)
    n_words = (n + 63) // 64
    if is_symbolic_mode() or isinstance(x.share, _MetaShare):
        yield comm.get().all_gather(
            _MetaShare((n + n_words,), np.int64), async_op=True
        )
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=x.precision,
            device=x.device,
        )

    payload = _bit_mul_pre_jit(x.share, b.share, r_x.share, r_b.share)
    gathered = yield comm.get().all_gather(payload, async_op=True)
    out_sh = _bit_mul_post_jit(
        tuple(gathered),
        r_x.share,
        r_b.share,
        w.share,
        shape,
        n,
        comm.get().get_rank() == 0,
    )
    return Array.from_shares(out_sh, precision=x.precision, device=x.device)


@scoped("bit_mul")
def bit_mul(x, b):
    """Multiply `x` by an exact `{0, 1}` arithmetic indicator `b` (8.125 B)."""
    if not _can_bit_mul(x, b):
        return x * b
    from prix.communicator.lockstep import drive

    return drive(bit_mul_gen(x, b))


@scoped("square")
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
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        comm.get().all_reduce(x.share - r.share, op="sum")
        return r2
    eps_share = _sub_jit(x.share, r.share)
    epsilon = comm.get().all_reduce(eps_share, op="sum")
    r2.share = _square_combine_jit(r.share, r2.share, epsilon, is_rank0)
    return r2


@scoped("square_and_mul")
def _square_and_mul_untruncated(x, w):
    """Compute untruncated `(x * x, x * w)` with one shared mask `r` for `x`."""
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if getattr(cfg.mpc, "protocol", "beaver") == "fss":
        comm.check_fss_parties()
    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    sym = is_symbolic_mode()

    use_masked_w = (
        masked_weights_active()
        and getattr(w, "_is_parameter", False)
        and (
            not getattr(dealer, "MASKED_WEIGHTS", False)
            or getattr(w, "_wview", None) is not None
        )
    )
    if use_masked_w:
        from prix.diagnostics.cost_model import _MetaShare

        w_plain = getattr(w, "_plain_encoded", None)
        if (
            w_plain is not None
            and not getattr(dealer, "MASKED_WEIGHTS", False)
            and not isinstance(w_plain, _MetaShare)
        ):
            stage_dev = (
                w.device
                if w.device is not None
                else (
                    jax.devices()[0] if jax.default_backend() != "cpu" else None
                )
            )
            if stage_dev is not None:
                w_plain = to_jax(w_plain, device=stage_dev, dtype=DATATYPE)
        r, r2, c_w = dealer.generate_square_and_linear_mul(
            x.size(),
            w.size(),
            device=(x.device, x.device),
            _w_plain=w_plain,
            _wview=getattr(w, "_wview", None),
            _dev_b=w.device,
            **_w_src_kw(w),
        )
        if sym:
            comm.get().all_reduce(_MetaShare(x.size(), np.int64), op="sum")
            return r2, c_w
        eps = comm.get().all_reduce(_sub_jit(x.share, r.share), op="sum")
        sq_sh = _square_combine_jit(r.share, r2.share, eps, is_rank0)
        xw_sh = _linear_mul_combine(c_w.share, eps, w.share)
    else:
        r, r2, b_w, c_w = dealer.generate_square_and_mul(
            x.size(),
            w.size(),
            device=(x.device, w.device, x.device),
        )
        if sym:
            if x.size() == w.size() and x.device == w.device:
                comm.get().all_reduce(
                    _MetaShare((2,) + x.size(), np.int64), op="sum"
                )
            else:
                comm.get().all_reduce(
                    [x.share, w.share], op="sum", batched=True
                )
            return r2, c_w
        eps_sh = _sub_jit(x.share, r.share)
        delta_sh = _sub_jit(w.share, b_w.share)
        if x.size() == w.size() and x.device == w.device:
            opened = comm.get().all_reduce(
                jnp.stack([eps_sh, delta_sh], axis=0), op="sum"
            )
            eps, delta = opened[0], opened[1]
        else:
            eps, delta = comm.get().all_reduce(
                [eps_sh, delta_sh], op="sum", batched=True
            )
        sq_sh = _square_combine_jit(r.share, r2.share, eps, is_rank0)
        xw_sh = _beaver_mul_combine(
            c_w.share, eps, delta, r.share, b_w.share, is_rank0
        )
    return (
        Array.from_shares(sq_sh, precision=0, device=x.device),
        Array.from_shares(xw_sh, precision=0, device=x.device),
    )


@locked_jit(static_argnames=("ring_bits", "m", "is_rank0"))
def _prob_trunc_pre_reveal(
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
def _prob_trunc_post_reveal(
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
        mask_l = two_to_l - jnp.int64(1)
        pub_offset = -(jnp.int64(1) << (ring_bits - m - 1)) + (
            (c_p & mask_l) >> m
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
    return bool(mode)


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
        from prix.diagnostics.cost_model import _MetaShare

        if not isinstance(res.share, _MetaShare):
            res.share = jnp.where(jnp.asarray(neg), -res.share, res.share)
    return res


@scoped("trunc")
def _trunc_pr(x, ring_bits, m, impl_fn=None):
    """Apply interactive truncation by `m` bits."""
    fn = _trunc_pr_impl if impl_fn is None else impl_fn
    y = fn(x, ring_bits, m)
    if ringprobe.enabled():
        tele_kw = STEP_TELE_MODES.get(cfg.encoder.truncation)
        sig = (
            cfg.encoder.truncation in SIGMA_ARS_MODES
            and comm.get().get_world_size() == 2
        ) or cfg.encoder.truncation in STEP_ARS_MODES
        if (
            tele_kw is not None
            and comm.get().get_world_size() >= 2
            and int(m) > 0
        ):
            from prix.step import tele_kernels

            lay = tele_kernels.resolve_tele_layout(
                int(m), max_chunks=tele_kw["max_chunks"]
            )
            ringprobe.record_trunc_outcome(
                ringprobe.trunc_tag("trunc_prob"),
                x.share,
                y.share,
                int(m),
                bits=True,
                l=ringprobe.SIGMA_ARS_L,
                tol=max(ringprobe.TRUNC_TOL, lay.c_chunks / 2.0 + 1.0),
            )
        else:
            ringprobe.record_trunc_outcome(
                ringprobe.trunc_tag("trunc_sigma" if sig else "trunc_prob"),
                x.share,
                y.share,
                int(m),
                bits=True,
                l=(ringprobe.SIGMA_ARS_L if sig else int(ring_bits)),
            )
    return y


def _trunc_pr_impl(x, ring_bits, m):
    from prix.array import Array
    from prix.protocol_registry import get_truncation
    from prix.protocol_registry import list_truncations

    trunc_mode = cfg.encoder.truncation
    custom_trunc = get_truncation(trunc_mode)
    if custom_trunc is not None:
        return custom_trunc.handler(x, int(ring_bits), int(m))
    if trunc_mode not in TRUNCATION_MODES:
        valid = (*TRUNCATION_MODES, *list_truncations())
        raise ValueError(
            f"Unknown encoder.truncation {trunc_mode!r}; expected one of "
            f"{', '.join(valid)}."
        )
    if trunc_mode in STEP_ARS_MODES:
        from prix import step

        return step.step_ars(x, int(m), **STEP_ARS_MODES[trunc_mode])
    if trunc_mode in STEP_TELE_MODES:
        from prix import step

        return step.step_tele(x, int(m), **STEP_TELE_MODES[trunc_mode])
    if comm.fss_active(trunc_mode in SIGMA_ARS_MODES):
        from prix import fss

        return fss.sigma_ars_trunc(
            x, m, round_nearest=(trunc_mode == "sigma_ars")
        )
    rb, mi = int(ring_bits), int(m)
    if not (0 < mi < rb <= 62):
        raise ValueError(
            f"Probabilistic trunc_pr requires 0 < m < ring_bits <= 62, got "
            f"m={mi}, ring_bits={rb}"
        )
    ringprobe.record("trunc_prob", x.share)
    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    if use_fused_kernels() and hasattr(dealer, "prob_trunc_rng_and_pre"):
        enc_c_share, r_sh, b_sh = dealer.prob_trunc_rng_and_pre(
            x.share, ring_bits, m
        )
        c = comm.get().all_reduce(enc_c_share, op="sum")
        y_share = _prob_trunc_post_reveal(
            c, r_sh, b_sh, int(ring_bits), int(m), is_rank0
        )
        return Array.from_shares(
            y_share, precision=x.precision, device=x.device
        )

    tensor_size = x.size()
    r, r_p, b = dealer.prob_trunc_rng(
        tensor_size, ring_bits, m, device=x.device
    )
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        comm.get().all_reduce(x.share, op="sum")
        return Array.from_shares(
            r.share, precision=x.precision, device=x.device
        )
    enc_c_share = _prob_trunc_pre_reveal(
        x.share, r.share, r_p.share, b.share, int(ring_bits), int(m), is_rank0
    )
    c = comm.get().all_reduce(enc_c_share, op="sum")
    y_share = _prob_trunc_post_reveal(
        c, r.share, b.share, int(ring_bits), int(m), is_rank0
    )
    return Array.from_shares(y_share, precision=x.precision, device=x.device)


@scoped("trunc")
def _trunc_pr_batch(items, ring_bits=62):
    """Truncate `(x, m)` pairs together in a single batched protocol call."""
    from prix.array import Array
    from prix.array import Ptype

    if len(items) == 1:
        x0, m0 = items[0]
        return (_trunc_pr(x0, ring_bits, m0),)

    trunc_mode = cfg.encoder.truncation
    from prix.protocol_registry import get_truncation
    from prix.protocol_registry import list_truncations

    custom_trunc = get_truncation(trunc_mode)
    if custom_trunc is not None:
        if custom_trunc.batch_handler is not None:
            return tuple(
                custom_trunc.batch_handler(items, ring_bits=int(ring_bits))
            )
        return tuple(
            custom_trunc.handler(x, int(ring_bits), int(m)) for x, m in items
        )
    if trunc_mode not in TRUNCATION_MODES:
        valid = (*TRUNCATION_MODES, *list_truncations())
        raise ValueError(
            f"Unknown encoder.truncation {trunc_mode!r}; expected one of "
            f"{', '.join(valid)}."
        )
    if trunc_mode in STEP_ARS_MODES:
        from prix import step

        outs = step.step_ars_batch(items, **STEP_ARS_MODES[trunc_mode])
        if ringprobe.enabled():
            tag = ringprobe.trunc_tag("trunc_sigma")
            for (x, m), y in zip(items, outs, strict=True):
                if int(m) > 0:
                    ringprobe.record_trunc_outcome(
                        tag,
                        x.share,
                        y.share,
                        int(m),
                        bits=True,
                        l=ringprobe.SIGMA_ARS_L,
                    )
        return outs
    if trunc_mode in STEP_TELE_MODES:
        from prix import step
        from prix.step import tele_kernels

        tele_kw = STEP_TELE_MODES[trunc_mode]
        outs = step.step_tele_batch(items, **tele_kw)
        if ringprobe.enabled():
            tag = ringprobe.trunc_tag("trunc_prob")
            for (x, m), y in zip(items, outs, strict=True):
                if int(m) > 0:
                    lay = tele_kernels.resolve_tele_layout(
                        int(m), max_chunks=tele_kw["max_chunks"]
                    )
                    ringprobe.record_trunc_outcome(
                        tag,
                        x.share,
                        y.share,
                        int(m),
                        bits=True,
                        l=ringprobe.SIGMA_ARS_L,
                        tol=max(ringprobe.TRUNC_TOL, lay.c_chunks / 2.0 + 1.0),
                    )
        return outs
    use_sigma_ars = comm.fss_active(trunc_mode in SIGMA_ARS_MODES)
    dealer = get_dealer()
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    msgs = []
    meta = []

    if use_sigma_ars:
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode
        from prix.fss.truncation import _ARS_GAP_BITS
        from prix.fss.truncation import _sigma_ars_eval_jit
        from prix.fss.truncation import _sigma_r1_mask_jit

        if is_symbolic_mode():
            total_n = 0
            outs = []
            for x, m in items:
                f_i = int(m)
                n_i = int(x.nelement())
                if f_i <= 0 or n_i == 0:
                    outs.append(x)
                    continue
                dealer.generate_sigma_tr_key(
                    x.size(), j_depth=f_i, device=x.device, with_msb=True
                )
                total_n += n_i
                outs.append(
                    Array.from_shares(
                        _MetaShare(x.size(), np.int64),
                        precision=x.precision,
                        device=x.device,
                        ptype=Ptype.arithmetic,
                    )
                )
            if total_n > 0:
                comm.get().all_reduce(
                    _MetaShare((total_n,), np.int64), op="sum"
                )
            return tuple(outs)

        round_nearest = trunc_mode == "sigma_ars"
        max_f = 61 if round_nearest else 62
        for x, m in items:
            ringprobe.record("trunc_prob", x.share)
            f_i = int(m)
            if f_i > max_f:
                raise ValueError(
                    f"SIGMA ARS truncation shift must be <= {max_f} "
                    f"(round_nearest={round_nearest}), got {f_i}"
                )
            x_flat = x.share.reshape(-1)
            if f_i <= 0 or int(x_flat.size) == 0:
                meta.append(("noop", x, None))
                continue
            key = dealer.generate_sigma_tr_key(
                x.size(), j_depth=f_i, device=x.device, with_msb=True
            )
            r_sh = key[0]
            half = (1 << (f_i - 1)) if round_nearest else 0
            offset = ((1 << _ARS_GAP_BITS) + half) if is_rank0 else 0
            msgs.append(
                _sigma_r1_mask_jit(x_flat, r_sh.reshape(-1), np.int64(offset))
            )
            meta.append(("sigma", x, (f_i, int(x_flat.size), key)))
        if msgs:
            r1_msg = (
                msgs[0] if len(msgs) == 1 else jnp.concatenate(msgs, axis=0)
            )
            opened_cat = comm.get().all_reduce(r1_msg, op="sum")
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
            x_hat = (
                opened_cat
                if (offset == 0 and n_i == int(opened_cat.size))
                else opened_cat[offset : offset + n_i]
            )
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
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        if is_symbolic_mode():
            total_n = 0
            outs = []
            for x, m in items:
                m_i = int(m)
                n_i = int(x.nelement())
                if m_i <= 0 or n_i == 0:
                    outs.append(x)
                    continue
                dealer.prob_trunc_rng(x.size(), ring_bits, m_i, device=x.device)
                total_n += n_i
                outs.append(
                    Array.from_shares(
                        _MetaShare(x.size(), np.int64),
                        precision=x.precision,
                        device=x.device,
                    )
                )
            if total_n > 0:
                comm.get().all_reduce(
                    _MetaShare((total_n,), np.int64), op="sum"
                )
            return tuple(outs)

        fused = use_fused_kernels() and hasattr(
            dealer, "prob_trunc_rng_and_pre"
        )
        for x, m in items:
            ringprobe.record("trunc_prob", x.share)
            m_i = int(m)
            x_flat = x.share.reshape(-1)
            if m_i <= 0 or int(x_flat.size) == 0:
                meta.append(("noop", x, None))
                continue
            rb = int(ring_bits)
            if not (0 < m_i < rb <= 62):
                raise ValueError(
                    f"TruncPr requires 0 < m < ring_bits <= 62, got "
                    f"m={m_i}, ring_bits={rb}"
                )
            if fused:
                enc_c_sh, r_sh, b_sh = dealer.prob_trunc_rng_and_pre(
                    x.share, ring_bits, m_i
                )
            else:
                r, r_p, b = dealer.prob_trunc_rng(
                    x.size(), ring_bits, m_i, device=x.device
                )
                enc_c_sh = _prob_trunc_pre_reveal(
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
            meta.append(("prob", x, (m_i, int(x_flat.size), r_sh, b_sh)))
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
            y_sh = _prob_trunc_post_reveal(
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

    if ringprobe.enabled():
        sig = (
            cfg.encoder.truncation in SIGMA_ARS_MODES
            and comm.get().get_world_size() == 2
        )
        tag = ringprobe.trunc_tag("trunc_sigma" if sig else "trunc_prob")
        l_val = ringprobe.SIGMA_ARS_L if sig else int(ring_bits)
        for (x, m), y in zip(items, outs, strict=True):
            if int(m) > 0:
                ringprobe.record_trunc_outcome(
                    tag, x.share, y.share, int(m), bits=True, l=l_val
                )
    return tuple(outs)


def _prob_trunc_gen(x, ring_bits: int, m: int):
    """Round generator for 1-round probabilistic TruncPr (live and symbolic)."""
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    m_i = int(m)
    n_i = int(x.nelement())
    if m_i <= 0 or n_i == 0:
        return x
    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    if is_symbolic_mode():
        dealer.prob_trunc_rng(x.size(), ring_bits, m_i, device=x.device)
        yield comm.get().all_reduce(
            _MetaShare((n_i,), np.int64), op="sum", async_op=True
        )
        return Array.from_shares(
            _MetaShare(x.size(), np.int64),
            precision=x.precision,
            device=x.device,
        )
    rb = int(ring_bits)
    if not (0 < m_i < rb <= 62):
        raise ValueError(
            f"TruncPr requires 0 < m < ring_bits <= 62, got m={m_i}, "
            f"ring_bits={rb}"
        )
    if use_fused_kernels() and hasattr(dealer, "prob_trunc_rng_and_pre"):
        enc_c_sh, r_sh, b_sh = dealer.prob_trunc_rng_and_pre(
            x.share, ring_bits, m_i
        )
    else:
        r, r_p, b = dealer.prob_trunc_rng(
            x.size(), ring_bits, m_i, device=x.device
        )
        enc_c_sh = _prob_trunc_pre_reveal(
            x.share, r.share, r_p.share, b.share, rb, m_i, is_rank0
        )
        r_sh, b_sh = r.share, b.share
    c = yield comm.get().all_reduce(
        enc_c_sh.reshape(-1), op="sum", async_op=True
    )
    y_sh = _prob_trunc_post_reveal(
        c.reshape(x.size()), r_sh, b_sh, rb, m_i, is_rank0
    )
    return Array.from_shares(y_sh, precision=x.precision, device=x.device)


def _sigma_ars_gen(x, m: int, round_nearest: bool = True):
    """Round generator for 1-round SIGMA ARS (live and symbolic)."""
    from prix.array import Array
    from prix.array import Ptype
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.fss.truncation import _ARS_GAP_BITS
    from prix.fss.truncation import _sigma_ars_eval_jit
    from prix.fss.truncation import _sigma_r1_mask_jit

    ringprobe.record("trunc_prob", x.share)
    f_i = int(m)
    n_i = int(x.nelement())
    if f_i <= 0 or n_i == 0:
        return x
    max_f = 61 if round_nearest else 62
    if f_i > max_f:
        raise ValueError(
            f"sigma_ars_trunc requires truncation <= {max_f} "
            f"(round_nearest={round_nearest}), got {f_i}"
        )
    dealer = get_dealer()
    if is_symbolic_mode():
        dealer.generate_sigma_tr_key(
            x.size(), j_depth=f_i, device=x.device, with_msb=True
        )
        yield comm.get().all_reduce(
            _MetaShare((n_i,), np.int64), op="sum", async_op=True
        )
        return Array.from_shares(
            _MetaShare(x.size(), np.int64),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
    party_id = comm.get().get_rank()
    is_rank0 = party_id == 0
    key = dealer.generate_sigma_tr_key(
        x.size(), j_depth=f_i, device=x.device, with_msb=True
    )
    r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh = key
    half = (1 << (f_i - 1)) if round_nearest else 0
    offset = ((1 << _ARS_GAP_BITS) + half) if is_rank0 else 0
    r1_msg = _sigma_r1_mask_jit(
        x.share.reshape(-1), r_sh.reshape(-1), np.int64(offset)
    )
    x_hat = yield comm.get().all_reduce(r1_msg, op="sum", async_op=True)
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
    return Array.from_shares(
        y_flat.reshape(x.size()),
        precision=x.precision,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def _trunc_shift_gen(x, shift: int, out_precision: int | None = None):
    """Round generator: active truncation by `shift` bits."""
    s_i = int(shift)
    if s_i <= 0:
        return x
    trunc_mode = cfg.encoder.truncation
    if trunc_mode in STEP_ARS_MODES:
        from prix.step import truncation as step_truncation

        (out,) = yield from step_truncation.step_ars_batch_gen(
            [(x, s_i)], **STEP_ARS_MODES[trunc_mode]
        )
    elif trunc_mode in STEP_TELE_MODES:
        from prix.step import truncation as step_truncation

        (out,) = yield from step_truncation.step_tele_batch_gen(
            [(x, s_i)], **STEP_TELE_MODES[trunc_mode]
        )
    elif comm.fss_active(trunc_mode in SIGMA_ARS_MODES):
        out = yield from _sigma_ars_gen(
            x, s_i, round_nearest=(trunc_mode == "sigma_ars")
        )
    else:
        out = yield from _prob_trunc_gen(x, 62, s_i)
    if out_precision is not None:
        out.precision = int(out_precision)
    return out


def _to_base_precision_gen(x):
    """Round-generator variant of `prix.array._to_base_precision`."""
    from prix.array import Array
    from prix.array import Ptype

    f = int(cfg.encoder.precision_bits)
    if not (
        isinstance(x, Array) and x.ptype == Ptype.arithmetic and x.precision > f
    ):
        return x
    return (
        yield from _trunc_shift_gen(x, int(x.precision) - f, out_precision=f)
    )


def _beaver_mul_gen(a, b):
    """Round generator: same-shape non-parameter Beaver elementwise multiply."""
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    shp = a.size()
    dev_a, dev_b, dev_c = infer_triple_devices("mul", a, b)
    aa, bb, cc = dealer.generate_additive_triple(
        shp, shp, "mul", device=(dev_a, dev_b, dev_c)
    )
    if is_symbolic_mode() or isinstance(a.share, _MetaShare):
        yield comm.get().all_reduce(
            _MetaShare((2,) + shp, np.int64), op="sum", async_op=True
        )
        return Array.from_shares(
            _MetaShare(shp, np.int64), precision=0, device=dev_c
        )
    a_sh = (
        to_jax(a.share, device=dev_a, dtype=DATATYPE)
        if isinstance(dev_a, jax.sharding.NamedSharding)
        else a.share
    )
    b_sh = (
        to_jax(b.share, device=dev_b, dtype=DATATYPE)
        if isinstance(dev_b, jax.sharding.NamedSharding)
        else b.share
    )
    ed_share = _beaver_pre_same_shape(a_sh, b_sh, aa.share, bb.share)
    ed = yield comm.get().all_reduce(ed_share, op="sum", async_op=True)
    out_sh = _beaver_mul_combine_ed(cc.share, ed, aa.share, bb.share, is_rank0)
    if isinstance(dev_c, jax.sharding.NamedSharding):
        out_sh = to_jax(out_sh, device=dev_c, dtype=DATATYPE)
    return Array.from_shares(out_sh, precision=0, device=dev_c)


def _beaver_matmul_trunc_gen(a, b, out_precision: int):
    """Round generator: Beaver `a @ b` followed by active truncation.

    Concatenates `(a - A, b - B)` into one 1D `int64` collective so
    `prix.communicator.lockstep` coalesces it with peer generators' Round-1
    openings.
    """
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    dealer = get_dealer()
    is_rank0 = comm.get().get_rank() == 0
    dev_a, dev_b, dev_c = infer_triple_devices("matmul", a, b)
    aa, bb, cc = dealer.generate_additive_triple(
        a.size(), b.size(), "matmul", device=(dev_a, dev_b, dev_c)
    )
    n_a = int(a.nelement())
    n_b = int(b.nelement())
    p_prod = int(a.precision) + int(b.precision)
    if is_symbolic_mode():
        yield comm.get().all_reduce(
            _MetaShare((n_a + n_b,), np.int64), op="sum", async_op=True
        )
        prod = Array.from_shares(
            _MetaShare(cc.shape, np.int64),
            precision=p_prod,
            device=dev_c,
        )
    else:
        eps_s, delta_s = _beaver_pre_diff(a.share, b.share, aa.share, bb.share)
        ed_cat = jnp.concatenate(
            [eps_s.reshape(-1), delta_s.reshape(-1)], axis=0
        )
        opened_cat = yield comm.get().all_reduce(
            ed_cat, op="sum", async_op=True
        )
        epsilon = opened_cat[:n_a].reshape(a.size())
        delta = opened_cat[n_a:].reshape(b.size())
        c_sh = _beaver_matmul_combine(
            cc.share, epsilon, delta, aa.share, bb.share, is_rank0
        )
        prod = Array.from_shares(c_sh, precision=p_prod, device=dev_c)

    return (
        yield from _trunc_shift_gen(
            prod, p_prod - int(out_precision), out_precision=out_precision
        )
    )


_LUT_DOT_CHUNK_ELEMS = 1 << 22
_LUT_DOT_CHUNK_ELEMS_GPU = 1 << 25
# 256K int64 elems = 2 MiB tile (keeps oh_t + idx + u32 table gathers well
# inside TPU's 32 MiB VMEM; for S=64, chunk=4096 divides 98304/196608/393216).
_LUT_DOT_CHUNK_ELEMS_TPU = 1 << 18


def _lut_dot_chunk_elems() -> int:
    backend = jax.default_backend()
    if backend == "tpu":
        return int(_LUT_DOT_CHUNK_ELEMS_TPU)
    if backend == "gpu":
        return int(_LUT_DOT_CHUNK_ELEMS_GPU)
    return int(_LUT_DOT_CHUNK_ELEMS)


def _lut_dot_block_accel(oh_block, sh_block, tbls):
    """Accelerator SoA `(S, chunk)` LUT dot with 32-bit gathers & u32 hi-sum."""
    size = int(tbls.shape[-1])
    m_tables = int(tbls.shape[0])
    oh_t = jax.lax.bitcast_convert_type(oh_block.T, jnp.uint64)
    oh_lo = oh_t.astype(jnp.uint32)
    oh_hi = (oh_t >> jnp.uint64(32)).astype(jnp.uint32)
    oh_lo_u64 = oh_lo.astype(jnp.uint64)

    tbl_u = jax.lax.bitcast_convert_type(tbls, jnp.uint64)
    t_lo = tbl_u.astype(jnp.uint32)
    t_hi = (tbl_u >> jnp.uint64(32)).astype(jnp.uint32)

    sh32 = sh_block.astype(jnp.int32)
    arange = jnp.arange(size, dtype=jnp.int32)
    if (size & (size - 1)) == 0:
        idx = (arange[:, None] + sh32[None, :]) & jnp.int32(size - 1)
    else:
        idx = (arange[:, None] + sh32[None, :]) % jnp.int32(size)

    outs = []
    for m in range(m_tables):
        tl = t_lo[m, idx]
        th = t_hi[m, idx]
        lo_sum = jnp.sum(oh_lo_u64 * tl.astype(jnp.uint64), axis=0)
        hi_sum = jnp.sum(oh_lo * th + oh_hi * tl, axis=0, dtype=jnp.uint32)
        out_m = lo_sum + (hi_sum.astype(jnp.uint64) << jnp.uint64(32))
        outs.append(jax.lax.bitcast_convert_type(out_m, DATATYPE))
    return tuple(outs)


def _lut_dot_block(oh_block, sh_block, tbls):
    """Evaluate stacked LUT tables `tbls` `(M, S)` against one row block."""
    size = int(tbls.shape[-1])
    m_tables = int(tbls.shape[0])
    backend = jax.default_backend()
    if backend == "tpu" and size < (1 << 30):
        return _lut_dot_block_accel(oh_block, sh_block, tbls)
    if backend == "gpu" and size < (1 << 30):
        # Gather-free contiguous slice from doubled table (single-pass on GPU).
        t2 = jnp.concatenate([tbls, tbls], axis=-1)
        sh32 = sh_block.astype(jnp.int32)
        z0 = jnp.int32(0)

        def row(oh_i, s_i):
            sl = jax.lax.dynamic_slice(t2, (z0, s_i), (m_tables, size))
            return tuple((oh_i * sl[m]).sum() for m in range(m_tables))

        return jax.vmap(row)(oh_block, sh32)

    idx_dt = jnp.int32 if size < (1 << 30) else DATATYPE
    arange = jnp.arange(size, dtype=idx_dt)
    if (size & (size - 1)) == 0:
        idx = (arange[None, :] + sh_block.astype(idx_dt)[:, None]) & idx_dt(
            size - 1
        )
    else:
        idx = (arange[None, :] + sh_block.astype(idx_dt)[:, None]) % size
    return tuple(
        (oh_block * tbls[m, idx]).sum(axis=-1) for m in range(m_tables)
    )


def _lut_dot_1win(oh, sh, tbls):
    """Chunked `lax.scan` dot of `(N, S)` shares with `(M, S)` tables."""
    n, size = int(oh.shape[0]), int(tbls.shape[-1])
    chunk = max(1, _lut_dot_chunk_elems() // max(1, size))
    if n <= chunk:
        return _lut_dot_block(oh, sh, tbls)
    n_full = n // chunk
    rem = n - n_full * chunk
    n_main = n_full * chunk
    xs = (
        oh[:n_main].reshape((n_full, chunk, size)),
        sh[:n_main].reshape((n_full, chunk)),
    )

    def step(_carry, item):
        oh_c, sh_c = item
        return None, _lut_dot_block(oh_c, sh_c, tbls)

    _, ys = jax.lax.scan(step, None, xs)
    out = tuple(y.reshape((n_main,)) for y in ys)
    if rem:
        tail_vals = _lut_dot_block(oh[n_main:], sh[n_main:], tbls)
        out = tuple(
            jnp.concatenate([a, b], axis=0)
            for a, b in zip(out, tail_vals, strict=True)
        )
    return out


def _lut_dot_multi(oh, sh, tbls):
    """Dot `one_hot_share` `(K * W, S)` with stacked tables `(K, M, S)`."""
    k_wins, m_tables, size = (
        int(tbls.shape[0]),
        int(tbls.shape[1]),
        int(tbls.shape[2]),
    )
    n = int(oh.shape[0])
    w = n // k_wins
    if w == 0:
        return tuple(jnp.zeros((n,), dtype=DATATYPE) for _ in range(m_tables))
    xs = (
        oh.reshape((k_wins, w, size)),
        sh.reshape((k_wins, w)),
        tbls,
    )

    def step(_carry, item):
        oh_k, sh_k, tbl_k = item
        return None, _lut_dot_1win(oh_k, sh_k, tbl_k)

    _, ys = jax.lax.scan(step, None, xs)
    return tuple(y.reshape((n,)) for y in ys)


def _lut_dot_ffi_ok(*arrs) -> bool:
    """Return True if XLA CPU FFI `prix_lut_dot_i64` can run on `arrs`."""
    from prix.runtime.csrc_loader import ensure_step_sum_ffi
    from prix.runtime.csrc_loader import step_c_enabled

    if jax.default_backend() != "cpu" or not step_c_enabled():
        return False
    for a in arrs:
        if isinstance(getattr(a, "sharding", None), jax.sharding.NamedSharding):
            return False
    return ensure_step_sum_ffi()


@functools.partial(
    jax.jit, static_argnames=("n_rows", "k_wins", "m_tables", "size")
)
def _lut_dot_cpu_ffi(
    one_hot_share,
    z_revealed,
    tbls_3d,
    n_rows: int,
    k_wins: int,
    m_tables: int,
    size: int,
):
    """Evaluate `prix_lut_dot_i64` zero-copy inside XLA CPU graphs."""
    if n_rows == 0:
        return jnp.zeros((m_tables, 0), dtype=DATATYPE)
    return jax.ffi.ffi_call(
        "prix_lut_dot_i64",
        jax.ShapeDtypeStruct((m_tables, n_rows), DATATYPE),
        vmap_method="sequential",
    )(
        jnp.asarray(one_hot_share, dtype=DATATYPE),
        jnp.asarray(z_revealed, dtype=DATATYPE),
        jnp.asarray(tbls_3d, dtype=DATATYPE),
    )


@jax.jit
def _lut_gather_dot_jit(one_hot_share, z_revealed, lut):
    size = int(lut.shape[-1])
    sh = (
        z_revealed & jnp.int64(size - 1)
        if (size & (size - 1)) == 0
        else z_revealed % size
    )
    if lut.ndim == 1:
        return _lut_dot_1win(one_hot_share, sh, lut[None, :])[0]
    return _lut_dot_multi(one_hot_share, sh, lut[:, None, :])[0]


def lut_dot(one_hot_share, z_revealed, lut):
    """Contract rotated one-hot shares with a public lookup table.

    Dispatches to the C/OpenMP `prix_lut_dot_i64` kernel on CPU and the chunked
    XLA gather-dot kernel on accelerators.

    Args:
        one_hot_share: `(N, size)` int64 secret-shared one-hot mask rows.
        z_revealed: `(N,)` int64 revealed shifted indices `x - r`.
        lut: `(size,)` or stacked `(K, size)` int64 table.

    Returns:
        `(N,)` int64 secret-shared lookup results.
    """
    if _lut_dot_ffi_ok(one_hot_share, z_revealed, lut):
        t3 = lut[None, None, :] if lut.ndim == 1 else lut[:, None, :]
        n_rows = int(one_hot_share.shape[0])
        k_wins, m_tables, size = (
            int(t3.shape[0]),
            int(t3.shape[1]),
            int(t3.shape[2]),
        )
        return _lut_dot_cpu_ffi(
            one_hot_share, z_revealed, t3, n_rows, k_wins, m_tables, size
        )[0]
    return _lut_gather_dot_jit(one_hot_share, z_revealed, lut)


@jax.jit
def _bior_lut_gather_dot_jit(one_hot_share, z_revealed, luts):
    """`luts` is (2, size), or (K, 2, size) for K stacked windows."""
    size = int(luts.shape[-1])
    sh = (
        z_revealed & jnp.int64(size - 1)
        if (size & (size - 1)) == 0
        else z_revealed % size
    )
    if luts.ndim == 2:
        return _lut_dot_1win(one_hot_share, sh, luts)
    return _lut_dot_multi(one_hot_share, sh, luts)


def bior_lut_dot(one_hot_share, z_revealed, luts):
    """Contract rotated one-hot shares with a pair of public lookup tables.

    Args:
        one_hot_share: `(N, size)` int64 secret-shared one-hot mask rows.
        z_revealed: `(N,)` int64 revealed shifted indices `x - r`.
        luts: `(2, size)` or stacked `(K, 2, size)` int64 table pair.

    Returns:
        Pair `(s0, s1)` of `(N,)` int64 secret-shared lookup results.
    """
    if _lut_dot_ffi_ok(one_hot_share, z_revealed, luts):
        t3 = luts[None, :, :] if luts.ndim == 2 else luts
        n_rows = int(one_hot_share.shape[0])
        k_wins, m_tables, size = (
            int(t3.shape[0]),
            int(t3.shape[1]),
            int(t3.shape[2]),
        )
        c_out = _lut_dot_cpu_ffi(
            one_hot_share, z_revealed, t3, n_rows, k_wins, m_tables, size
        )
        return c_out[0], c_out[1]
    return _bior_lut_gather_dot_jit(one_hot_share, z_revealed, luts)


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


def _reveal_mod_size(z, size: int, async_op: bool = False):
    """Reveal ``z mod size``, packing power-of-two tables into uint8/16/32."""
    from prix.communicator import AsyncCommHandle
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    sz = int(size)
    if z.share is None or z.share.size < 1:
        return z.reveal(async_op=async_op)
    if sz == 1:
        if is_symbolic_mode() or isinstance(z.share, _MetaShare):
            res = _MetaShare(z.share.shape, np.int64)
        else:
            res = jnp.zeros(z.share.shape, dtype=DATATYPE)
        if async_op:
            return AsyncCommHandle(lambda: res, lambda: True)
        return res
    if sz > 1 and (sz & (sz - 1)) == 0 and len(z.share.shape) > 0:
        b = sz.bit_length() - 1
        if b <= 32:
            if b <= 8:
                dt, np_dt = jnp.uint8, np.uint8
            elif b <= 16:
                dt, np_dt = jnp.uint16, np.uint16
            else:
                dt, np_dt = jnp.uint32, np.uint32
            if is_symbolic_mode() or isinstance(z.share, _MetaShare):
                h = comm.get().all_reduce(
                    _MetaShare(z.share.shape, np_dt),
                    op="sum",
                    async_op=async_op,
                )
                if async_op:
                    return AsyncCommHandle(
                        lambda: (h.wait(), _MetaShare(z.share.shape, np.int64))[
                            1
                        ],
                        h.is_completed,
                    )
                return _MetaShare(z.share.shape, np.int64)
            msg = z.share.astype(dt)
            h = comm.get().all_reduce(msg, op="sum", async_op=async_op)
            if async_op:
                return AsyncCommHandle(
                    lambda: to_jax(h.wait(), dtype=DATATYPE), h.is_completed
                )
            return to_jax(h, dtype=DATATYPE)
    return z.reveal(async_op=async_op)


@scoped("lut")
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
        z_revealed = _reveal_mod_size(z, size)

    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        return Array.from_shares(
            _MetaShare(shape, np.int64),
            precision=one_hot_r.precision,
            device=x.device,
        )

    if z_revealed.size == 0:
        return Array.from_shares(
            jnp.empty(shape, dtype=DATATYPE),
            precision=one_hot_r.precision,
            device=x.device,
        )
    if z_revealed.ndim > 0:
        res_share = lut_dot(one_hot_r.share, z_revealed, lut)
        result = Array.from_shares(
            res_share, precision=one_hot_r.precision, device=x.device
        )
    else:
        shift_amount = (
            z_revealed & jnp.int64(size - 1)
            if (size & (size - 1)) == 0
            else z_revealed % size
        )
        one_hot_r = one_hot_r.roll(int(shift_amount.item()))
        lookup = one_hot_r * lut
        result = lookup.sum()
    return result.reshape(shape)


_BIOR_SCALED_CACHE: dict = {}


@functools.partial(jax.jit, static_argnames=("bias", "defer", "s_out"))
def _bior_scale_tables_jit(luts, bias: int, defer: bool, s_out: int):
    """Fused scaling of public bior LUT rows `(..., 2, S)` -> `(..., 2, S)`."""
    l0, l1 = luts[..., 0, :], luts[..., 1, :]
    if defer:
        if bias == s_out:
            c0s = l0
        elif bias > s_out:
            sh0 = bias - s_out
            c0s = (l0 + jnp.int64(1 << (sh0 - 1))) >> jnp.int64(sh0)
        else:
            c0s = l0 << jnp.int64(s_out - bias)
        if bias == 0:
            ds = jnp.zeros_like(c0s)
        else:
            sh1 = 2 * bias - s_out
            if sh1 > 0:
                ds = (l1 - l0 + jnp.int64(1 << (sh1 - 1))) >> jnp.int64(sh1)
            elif sh1 == 0:
                ds = l1 - l0
            else:
                ds = (l1 - l0) << jnp.int64(-sh1)
    elif bias > 0:
        half = jnp.int64(1 << (bias - 1))
        c0s = (l0 + half) >> jnp.int64(bias)
        ds = (l1 - l0 + half) >> jnp.int64(bias)
    else:
        c0s, ds = l0, l1 - l0
    return jnp.stack([c0s, ds], axis=-2)


def _bior_lut_scaled_tables(x, luts, bias, s_out_cap: int | None = None):
    """Return `(luts_scaled, defer, s_out)` for `_evaluate_bior_lut`."""
    dev = replicated_device(x.device)
    bias = int(bias)
    defer = bool(getattr(cfg.encoder, "lut_defer_shift", False))
    s_out = 0
    if defer:
        from prix.fss.wave import _lut_scale_bits

        s_out = _lut_scale_bits(bias) if bias > 0 else 0
        if s_out_cap is not None:
            s_out = min(s_out, max(0, int(s_out_cap)))
    use_cache = isinstance(luts, jax.Array)
    cache_key = (id(luts), bias, defer, s_out, dev)
    if use_cache:
        cached = _BIOR_SCALED_CACHE.get(cache_key)
        if cached is not None and cached[0] is luts:
            _check_stacked_tables(x, cached[1], 2)
            return cached[1], defer, s_out

    luts_j = to_jax(luts, device=dev, dtype=DATATYPE)
    _check_stacked_tables(x, luts_j, 2)
    scaled = _bior_scale_tables_jit(luts_j, bias, defer, s_out)
    if use_cache:
        if len(_BIOR_SCALED_CACHE) >= 64:
            _BIOR_SCALED_CACHE.clear()
        _BIOR_SCALED_CACHE[cache_key] = (luts, scaled)
    return scaled, defer, s_out


def _bior_lut_open_gen(x, luts_scaled):
    """Round generator: open the one-hot index; return `(lut0, dlut)`.

    One round (`x - r` for the dealer's one-hot `r`), then local dot products
    of the rotated one-hot shares with the two scaled table rows.
    """
    from prix.array import Array
    from prix.array import IgnoreEncodings

    dealer = get_dealer()
    size = luts_scaled.shape[-1]
    x_flat = x.flatten()
    r, one_hot_r = dealer.generate_one_hot(x_flat.size(), size, device=x.device)

    with IgnoreEncodings([x_flat, r]):
        z = x_flat - r
    z_revealed = yield _reveal_mod_size(z, size, async_op=True)

    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        n_flat = (int(x_flat.nelement()),)
        lut0 = Array.from_shares(
            _MetaShare(n_flat, np.int64),
            precision=one_hot_r.precision,
            device=x.device,
        )
        dlut = Array.from_shares(
            _MetaShare(n_flat, np.int64),
            precision=one_hot_r.precision,
            device=x.device,
        )
    elif z_revealed.size == 0:
        empty = jnp.empty((0,), dtype=DATATYPE)
        lut0 = Array.from_shares(
            empty, precision=one_hot_r.precision, device=x.device
        )
        dlut = Array.from_shares(
            empty, precision=one_hot_r.precision, device=x.device
        )
    elif z_revealed.ndim > 0:
        s0, s1 = bior_lut_dot(one_hot_r.share, z_revealed, luts_scaled)
        lut0 = Array.from_shares(
            s0, precision=one_hot_r.precision, device=x.device
        )
        dlut = Array.from_shares(
            s1, precision=one_hot_r.precision, device=x.device
        )
    else:
        shift_amount = (
            z_revealed & jnp.int64(size - 1)
            if (size & (size - 1)) == 0
            else z_revealed % size
        )
        one_hot_r = one_hot_r.roll(int(shift_amount.item()))
        lut0 = (one_hot_r * luts_scaled[0]).sum()
        dlut = (one_hot_r * luts_scaled[1]).sum()
    return lut0, dlut


def _bior_lut_finish_gen(x, lut0, dlut, scale, bias, defer, s_out):
    """Non-blocking round generator for `_bior_lut_finish`."""
    from prix.array import Array
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    shape = x.size()
    bias_i = int(bias)
    scaling = (
        Array.from_shares(
            _MetaShare((int(scale.nelement()),), np.int64),
            precision=scale.precision,
            device=scale.device,
        )
        if isinstance(scale.share, _MetaShare)
        else scale.flatten()
    )
    prod = yield from _beaver_mul_gen(dlut, scaling)
    if is_symbolic_mode() or isinstance(prod.share, _MetaShare):
        lut_flat = Array.from_shares(
            _MetaShare(shape, np.int64), precision=0, device=x.device
        )
    elif defer:
        lut_flat = Array.from_shares(
            (prod.share + lut0.share).reshape(shape),
            precision=0,
            device=x.device,
        )
    else:
        lut_flat = Array.from_shares(
            (prod.share + (jnp.int64(1) << jnp.int64(bias_i)) * lut0.share),
            precision=0,
            device=x.device,
        )
    if defer:
        lut_flat.precision = int(cfg.encoder.precision_bits) + int(s_out)
        return lut_flat
    if bias_i > 0:
        lut_flat = yield from _trunc_shift_gen(lut_flat, bias_i)
    if not isinstance(lut_flat.share, _MetaShare):
        lut_flat = Array.from_shares(
            lut_flat.share.reshape(shape),
            precision=x.precision,
            device=x.device,
        )
    else:
        lut_flat.precision = x.precision
    return lut_flat


def _bior_lut_finish(x, lut0, dlut, scale, bias, defer, s_out):
    """Interpolate `lut0 + dlut * scale` after `_bior_lut_open_gen`.

    One product, plus a truncation unless `encoder.lut_defer_shift`; blocking.
    """
    from prix.array import IgnoreEncodings

    shape = x.size()
    bias = int(bias)
    with IgnoreEncodings([scale, lut0, dlut]):
        scaling = scale.flatten()
        if defer:
            lut = dlut * scaling + lut0
            result = lut.reshape(shape)
            result.precision = int(cfg.encoder.precision_bits) + s_out
        else:
            lut = dlut * scaling + (2**bias) * lut0
            result = lut.trunc_pr(62, bias)
            result = result.reshape(shape)
            result.precision = x.precision
    return result


@scoped("lut")
def _evaluate_bior_lut(x, luts, scale, bias, s_out_cap: int | None = None):
    """Evaluate a Bior2.2 Wavelet Look-Up Table on secret-shared Array x."""
    from prix.communicator.lockstep import drive

    luts_scaled, defer, s_out = _bior_lut_scaled_tables(
        x, luts, bias, s_out_cap=s_out_cap
    )
    lut0, dlut = drive(_bior_lut_open_gen(x, luts_scaled))
    return _bior_lut_finish(x, lut0, dlut, scale, bias, defer, s_out)


def _resolve_embed_method(method):
    """Return embedding mode: ``'fss'``, ``'f2'``, or ``'arithmetic'``."""
    if method is None:
        m = "auto"
    elif isinstance(method, str):
        m = method.strip().lower()
    else:
        raise ValueError(
            f"Unknown embedding method {method!r}; "
            "expected 'auto', 'fss', 'f2', or 'arithmetic'"
        )
    if m == "auto":
        return (
            "fss"
            if comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss")
            else "f2"
        )
    if m in ("fss", "dpf"):
        comm.fss_active(True)
        return "fss"
    if m in ("f2", "binary"):
        return "f2"
    if m in ("arithmetic", "one_hot", "beaver"):
        return "arithmetic"
    raise ValueError(
        f"Unknown embedding method {method!r}; "
        "expected 'auto', 'fss', 'f2', or 'arithmetic'"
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


@functools.partial(jax.jit, static_argnames=("vocab_size",))
def _shift_one_hot_rows(one_hot_share, shift_amount, vocab_size=None):
    v_pad = int(one_hot_share.shape[1])
    v_out = v_pad if vocab_size is None else int(vocab_size)
    arange = jnp.arange(v_out, dtype=jnp.int32)
    sh_i64 = shift_amount.astype(jnp.int64)
    if (v_pad & (v_pad - 1)) == 0:
        sh = (sh_i64 & jnp.int64(v_pad - 1)).astype(jnp.int32)
        indices = (arange[None, :] - sh[:, None]) & jnp.int32(v_pad - 1)
    else:
        sh = (sh_i64 % v_pad).astype(jnp.int32)
        indices = (arange[None, :] - sh[:, None]) % v_pad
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
    from prix.ring import _use_cpu_simd_matmul
    from prix.ring import _use_int8_matmul
    from prix.runtime.metal_loader import metal_active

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
        and not _use_cpu_simd_matmul()
        and not metal_active()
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

    is_private_table, vocab_size, _, out_shape, out_prec, _ = meta
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        oh = Array.from_shares(
            _MetaShare((n_elems, vocab_size), np.int64),
            precision=0,
            device=device,
            ptype=Ptype.arithmetic,
        )
        if is_private_table:
            out = oh.matmul(table).reshape(out_shape)
        else:
            out = Array.from_shares(
                _MetaShare(out_shape, np.int64),
                precision=out_prec,
                device=device,
                ptype=Ptype.arithmetic,
            )
        return (out, oh) if return_one_hot else out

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


def _arithmetic_embed(
    x,
    table,
    return_one_hot: bool = False,
    encoded_table=None,
):
    """Evaluate wrap-free arithmetic one-hot lookup (padded to 2^B)."""
    from prix.array import IgnoreEncodings
    from prix.communicator.bits import reveal_packed_mod
    from prix.step.embedding import embed_pad_bits

    meta, empty = _prepare_embed_lookup(x, table, return_one_hot)
    if meta is None:
        return empty
    _, size, _, _, _, n_elems = meta
    x_idx = _unscale_embed_indices(x, False)
    dealer = get_dealer()
    x_flat = x_idx.flatten()
    b_bits, v_pad = embed_pad_bits(size)
    r, one_hot_r = dealer.generate_one_hot(
        x_flat.size(), v_pad, device=x.device
    )

    with IgnoreEncodings([x_flat, r]):
        shift_flat = reveal_packed_mod(
            ((x_flat.share - r.share) & jnp.int64(v_pad - 1))[None, :],
            (b_bits,),
        )[0].reshape(-1)

    chunk = max(16, _EMBED_ARITH_CHUNK_ELEMS // max(1, v_pad))
    oh_r_sh = one_hot_r.share
    return _finish_embed_lookup(
        n_elems,
        chunk,
        lambda s, e: _shift_one_hot_rows(oh_r_sh[s:e], shift_flat[s:e], size),
        table,
        meta,
        x.device,
        return_one_hot=return_one_hot,
        encoded_table=encoded_table,
    )


def _evaluate_embed(
    x,
    embed,
    method=None,
    return_one_hot=False,
    encoded_table=None,
    encoded_kbits=None,
):
    """Evaluate an embedding lookup on secret-shared indices `x`.

    Dispatches between 2-party FSS (BGI16 arithmetic-leaf DPF, ``O(N log V)``
    preprocessing), ``n``-party binary F_2 lookup (``method='f2'``: bit-packed
    one-hot + F_2 XOR-dot + output-only B2A), and ``n``-party wrap-free
    arithmetic one-hot Beaver lookup (``method='arithmetic'``), supporting both
    secret-shared (``Array``) and public (``jax.Array`` / ``np.ndarray``)
    tables.
    """
    table = embed
    meta, empty = _prepare_embed_lookup(x, table, return_one_hot)
    resolved = _resolve_embed_method(method)
    if meta is None:
        return empty

    if resolved == "fss":
        from prix import fss

        x_idx = _unscale_embed_indices(x, True)
        return fss.fss_embed(
            x_idx,
            table,
            return_one_hot=return_one_hot,
            encoded_table=encoded_table,
        )

    is_private, _, _, _, _, _ = meta
    if (
        resolved == "f2"
        and not return_one_hot
        and (
            not is_private
            or (
                masked_weights_active()
                and getattr(table, "_is_parameter", False)
                and getattr(table, "_wview", None) is not None
            )
        )
    ):
        from prix.step.embedding import f2_embed

        return f2_embed(
            x,
            table,
            encoded_table=encoded_table,
            encoded_kbits=encoded_kbits,
        )

    return _arithmetic_embed(
        x,
        table,
        return_one_hot=return_one_hot,
        encoded_table=encoded_table,
    )
